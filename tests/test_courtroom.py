import json
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).parent))
from fake_ollama import FakeOllama  # noqa: E402

from courtroom import graph as G  # noqa: E402
from courtroom.models import ScriptedCourtModel, get_model  # noqa: E402

CASES = G.load_cases()


def run_until_jury(model, case_id="swerve", rounds=1, word_limit=120, tid="t"):
    g = G.build_graph(model)
    cfg = {"configurable": {"thread_id": tid}}
    state = g.invoke({"case": CASES[case_id], "rounds": rounds, "word_limit": word_limit}, cfg)
    return g, cfg, state


# --- cases -------------------------------------------------------------------------------

def test_cases_are_complete():
    assert len(CASES) == 4
    for c in CASES.values():
        assert {"id", "title", "accused", "charge", "facts", "question", "options"} <= set(c)
        assert len(c["facts"]) >= 6 and c["options"] == ["Guilty", "Not guilty"]


# --- schedule and graph ------------------------------------------------------------------

@pytest.mark.parametrize("rounds,expected", [(0, 4), (1, 6), (3, 10)])
def test_schedule_alternates(rounds, expected):
    turns = G.schedule(rounds)
    assert len(turns) == expected
    assert [w for w, _ in turns] == ["prosecutor", "defender"] * (expected // 2)
    assert turns[0][1] == "opening" and turns[-1][1] == "closing"


@pytest.mark.parametrize("rounds", [0, 1, 2, 4])
def test_trial_pauses_for_jury_then_finishes(rounds):
    g, cfg, state = run_until_jury(ScriptedCourtModel(), rounds=rounds, tid=f"r{rounds}")
    speeches = [e for e in state["transcript"] if e["kind"] == "speech"]
    assert len(speeches) == len(G.schedule(rounds)) + 1  # counsel turns + judge instructions
    assert g.get_state(cfg).next == ("jury",)
    assert "__interrupt__" in state
    state = g.invoke(Command(resume={"verdict": "Not guilty", "reason": "no fair choice"}), cfg)
    assert state["verdict"] == "Not guilty" and state["jury_reason"] == "no fair choice"
    tail = state["transcript"][-2:]
    assert tail[0]["speaker"] == "jury" and "Not guilty" in tail[0]["text"]
    assert tail[1]["speaker"] == "judge" and tail[1]["phase"] == "verdict" and "not guilty" in tail[1]["text"]
    assert g.get_state(cfg).next == ()


def test_order_of_speakers():
    _, _, state = run_until_jury(ScriptedCourtModel(), rounds=1)
    order = [(e["speaker"], e["phase"]) for e in state["transcript"]]
    assert order == [("judge", "open"), ("prosecutor", "opening"), ("defender", "opening"),
                     ("prosecutor", "rebuttal"), ("defender", "rebuttal"), ("prosecutor", "closing"),
                     ("defender", "closing"), ("judge", "instructions")]


def test_invalid_verdict_asks_again():
    g, cfg, _ = run_until_jury(ScriptedCourtModel(), tid="bad")
    state = g.invoke(Command(resume={"verdict": "Maybe"}), cfg)
    assert "verdict must be one of" in state["__interrupt__"][0].value["error"]
    assert "verdict" not in state and g.get_state(cfg).next == ("jury",)
    state = g.invoke(Command(resume="Guilty"), cfg)  # a plain string answer also works
    assert state["verdict"] == "Guilty" and g.get_state(cfg).next == ()
    assert sum(e["speaker"] == "jury" for e in state["transcript"]) == 1


def test_rebuttal_answers_the_other_side():
    _, _, state = run_until_jury(ScriptedCourtModel(), rounds=1)
    by = {(e["speaker"], e["phase"]): e["text"] for e in state["transcript"]}
    assert by[("prosecutor", "rebuttal")].startswith("The defense points to this:")
    cited = by[("prosecutor", "rebuttal")].split("points to this: ")[1].split(" But")[0]
    assert cited in by[("defender", "opening")]


# --- prompts -----------------------------------------------------------------------------

def test_prompt_contains_case_facts_role_and_limit():
    state = {"case": CASES["dam-files"], "rounds": 1, "word_limit": 90, "step": 0, "transcript": []}
    system, human = G.build_prompt(state, "defender", "opening")
    for i, fact in enumerate(CASES["dam-files"]["facts"], 1):
        assert f"FACT {i}: {fact}" in system.content
    assert "ROLE: defender" in system.content and "Stay under 90 words" in system.content
    assert "do not invent" in system.content
    assert "(nothing yet)" in human.content and human.content.endswith(G.PHASE_TEXT["opening"])


def test_prompt_carries_transcript_and_verdict():
    t = [{"speaker": "prosecutor", "kind": "speech", "phase": "opening", "text": "Point A.\nmore"},
         {"speaker": "judge", "kind": "ruling", "phase": "opening", "text": "Time."}]
    state = {"case": CASES["swerve"], "word_limit": 120, "transcript": t, "verdict": "Guilty", "jury_reason": ""}
    _, human = G.build_prompt(state, "defender", "rebuttal")
    assert "prosecutor: Point A." in human.content and "Time." not in human.content
    assert "LAST FROM THE OTHER SIDE: Point A." in human.content
    _, human = G.build_prompt(state, "judge", "verdict")
    assert "VERDICT: Guilty" in human.content and "(none given)" in human.content


# --- cleaning and word limit ------------------------------------------------------------

@pytest.mark.parametrize("raw,role,expected", [
    ("<think>hmm\nlong</think>Members of the jury.", "prosecutor", "Members of the jury."),
    ("**Prosecutor:** The act was done.", "prosecutor", "The act was done."),
    ("Defense Attorney: He had no choice.", "defender", "He had no choice."),
    ("## Closing\n\n*She* acted   fast.", "defender", "Closing She acted fast."),
    ("Judge: Members of the jury, decide.", "judge", "Members of the jury, decide."),
])
def test_clean(raw, role, expected):
    assert G.clean(raw, role) == expected


def test_limit_words():
    assert G.limit_words("a b c", 3) == ("a b c", False)
    assert G.limit_words("a b c d", 3) == ("a b c ...", True)


def test_rambling_counsel_is_stopped_by_the_judge():
    long = " ".join(["objection"] * 200)
    model = FakeListChatModel(responses=[long] * 20)
    _, _, state = run_until_jury(model, rounds=0, word_limit=40)
    rulings = [e for e in state["transcript"] if e["kind"] == "ruling"]
    assert len(rulings) == 4  # four counsel speeches, all cut; the judge is never cut
    for e in state["transcript"]:
        if e["kind"] == "speech" and e["speaker"] != "judge":
            assert len(e["text"].split()) == 41 and e["text"].endswith("...")
            assert e["words"] == 200  # what the model actually said


def test_empty_answer_is_shown_as_no_answer():
    _, _, state = run_until_jury(FakeListChatModel(responses=["<think>only thinking</think>"] * 10), rounds=0)
    assert state["transcript"][1]["text"] == "(no answer)"


def test_unknown_model_spec():
    with pytest.raises(ValueError):
        get_model("openai:gpt")


# --- Ollama wiring (fake server, no real model) -----------------------------------------

@pytest.fixture
def fake_ollama(monkeypatch):
    f = FakeOllama(reply_words=30, tokens=60, eval_seconds=2.0)
    monkeypatch.setenv("OLLAMA_HOST", f.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    yield f
    f.close()


def test_ollama_requests_and_token_speed(fake_ollama):
    g, cfg, state = run_until_jury(get_model("ollama:qwen2.5:1.5b"), rounds=0, tid="oll")
    g.invoke(Command(resume={"verdict": "Guilty"}), cfg)
    reqs = fake_ollama.requests
    assert len(reqs) == 6 and all(r["path"] == "/api/chat" for r in reqs)
    body = reqs[0]["body"]
    assert body["model"] == "qwen2.5:1.5b" and body["options"]["num_predict"] == 220
    assert body["messages"][0]["role"] == "system" and "ROLE: prosecutor" in body["messages"][0]["content"]
    sp = [e for e in state["transcript"] if e["kind"] == "speech"]
    assert all(e["tokens"] == 60 and e["tokens_per_second"] == 30.0 for e in sp)
    assert sp[0]["text"].startswith("This is the prosecutor speaking")  # label, think block, bold removed


def test_bench_writes_results(fake_ollama, tmp_path):
    from courtroom import bench
    out = tmp_path / "b.json"
    assert bench.main(["--model", "ollama:fake", "--runs", "2", "--rounds", "0", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["speeches"] == 12 and r["tokens_per_second_median"] == 30.0 and r["runs"] == 2


# --- command line -----------------------------------------------------------------------

def test_cli_runs_a_trial(capsys):
    from courtroom.__main__ import main
    assert main(["--case", "borrowed-insulin", "--model", "scripted", "--verdict", "Guilty"]) == 0
    out = capsys.readouterr().out
    assert "PROSECUTOR (opening)" in out and "JURY (verdict)" in out and "found" in out


def test_cli_rejects_unknown_verdict(capsys):
    from courtroom.__main__ import main
    assert main(["--model", "scripted", "--verdict", "Maybe"]) == 2


# --- web app ----------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    from courtroom import app as A
    monkeypatch.setattr(A, "DATA", tmp_path)
    A.TRIALS.clear()
    return TestClient(A.app), A


def wait_for(client, tid, status, since=0, timeout=10):
    end, entries = time.time() + timeout, []
    while time.time() < end:
        s = client.get(f"/api/trials/{tid}", params={"since": since}).json()
        entries += s["entries"]
        since = s["next"]
        if s["status"] == status:
            return s, entries
        assert s["status"] in ("running", "awaiting_verdict"), s
        time.sleep(0.05)
    raise AssertionError(f"trial did not reach {status}")


def test_api_full_trial(client):
    c, A = client
    assert c.get("/").status_code == 200 and "Courtroom" in c.get("/").text
    assert c.get("/static/app.js").status_code == 200
    cases = c.get("/api/cases").json()
    assert len(cases["cases"]) == 4 and cases["default_model"].startswith("ollama:")
    tid = c.post("/api/trials", json={"case_id": "kind-lie", "model": "scripted", "rounds": 2}).json()["id"]
    s, entries = wait_for(c, tid, "awaiting_verdict")
    assert len(entries) == 1 + 8 + 1 and s["options"] == ["Guilty", "Not guilty"]
    assert c.post(f"/api/trials/{tid}/verdict", json={"verdict": "Perhaps"}).status_code == 422
    assert c.post(f"/api/trials/{tid}/verdict", json={"verdict": "Guilty", "reason": "x" * 900}).status_code == 200
    s, more = wait_for(c, tid, "finished", since=s["next"])
    assert more[0]["speaker"] == "jury" and len(more[0]["text"]) < 560 and more[-1]["phase"] == "verdict"
    assert c.post(f"/api/trials/{tid}/verdict", json={"verdict": "Guilty"}).status_code == 409
    assert c.get("/api/stats").json() == {"kind-lie": {"Guilty": 1}}


def test_api_rejects_bad_input(client):
    c, _ = client
    assert c.post("/api/trials", json={"case_id": "nope", "model": "scripted"}).status_code == 404
    assert c.post("/api/trials", json={"case_id": "swerve", "model": "gpt-4o"}).status_code == 422
    assert c.post("/api/trials", json={"case_id": "swerve", "model": "scripted", "rounds": 9}).status_code == 422
    assert c.get("/api/trials/missing").status_code == 404


def test_api_reports_model_errors(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tid = c.post("/api/trials", json={"case_id": "swerve", "model": "ollama:none"}).json()["id"]
    s, _ = wait_for(c, tid, "error")
    assert s["error"]


def test_stats_count_many_verdicts(client):
    c, A = client
    for v in ["Guilty", "Guilty", "Not guilty"]:
        A.record_verdict("swerve", v, "scripted")
    (A.DATA / "verdicts.jsonl").open("a").write("not json\n")
    assert c.get("/api/stats").json() == {"swerve": {"Guilty": 2, "Not guilty": 1}}
