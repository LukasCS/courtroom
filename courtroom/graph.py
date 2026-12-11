"""The trial as a LangGraph state graph.

open_court -> prosecutor <-> defender (opening, rebuttal rounds, closing)
           -> judge_instructions -> jury (pauses for the human verdict) -> judge_verdict
"""

import json
import operator
import re
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

CASES_FILE = Path(__file__).resolve().parent.parent / "cases" / "cases.json"


def load_cases(path: Path = CASES_FILE) -> dict[str, dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    return {c["id"]: c for c in cases}


class Trial(TypedDict, total=False):
    case: dict
    rounds: int
    word_limit: int
    step: int
    transcript: Annotated[list[dict], operator.add]
    verdict: str
    jury_reason: str


def schedule(rounds: int) -> list[tuple[str, str]]:
    turns = [("prosecutor", "opening"), ("defender", "opening")]
    turns += [("prosecutor", "rebuttal"), ("defender", "rebuttal")] * rounds
    turns += [("prosecutor", "closing"), ("defender", "closing")]
    return turns


ROLE_TEXT = {
    "prosecutor": "You are the prosecutor. Argue that the accused is guilty of the charge.",
    "defender": "You are the defense lawyer. Argue that the accused is not guilty.",
    "judge": "You are the judge. Be neutral, brief and plain.",
}
PHASE_TEXT = {
    "opening": "Give your opening statement.",
    "rebuttal": "Answer the other side's last argument directly, then make one new point.",
    "closing": "Give your closing argument and ask the jury for your verdict.",
    "instructions": "Summarize the strongest point of each side in two sentences each, without "
                    "saying which side is right, and tell the jury to decide.",
    "verdict": "Announce the jury's verdict in one sentence, then say in two sentences what it means for the accused.",
}


def build_prompt(state: Trial, role: str, phase: str) -> list:
    case = state["case"]
    facts = "\n".join(f"FACT {i + 1}: {f}" for i, f in enumerate(case["facts"]))
    system = (
        f"{ROLE_TEXT[role]}\n"
        "This is a courtroom debate shown to a human jury. Use only the facts listed; do not invent "
        "new facts, witnesses or numbers. Speak directly, in plain sentences, no headings or lists. "
        f"Stay under {state.get('word_limit', 120)} words.\n\n"
        f"ROLE: {role}\nPHASE: {phase}\nCASE: {case['title']}\nACCUSED: {case['accused']}\n"
        f"CHARGE: {case['charge']}\nQUESTION FOR THE JURY: {case['question']}\n{facts}"
    )
    lines = [f"{e['speaker']}: {e['text']}" for e in state.get("transcript", []) if e["kind"] == "speech"]
    other = "defender" if role == "prosecutor" else "prosecutor"
    last_other = next((e["text"] for e in reversed(state.get("transcript", []))
                       if e["speaker"] == other and e["kind"] == "speech"), "")
    human = "TRANSCRIPT SO FAR:\n" + ("\n".join(lines[-6:]) or "(nothing yet)")
    if last_other:
        human += f"\n\nLAST FROM THE OTHER SIDE: {last_other.splitlines()[0]}"
    if role == "judge" and phase == "verdict":
        human += f"\n\nVERDICT: {state['verdict']}\nJURY REASON: {state.get('jury_reason') or '(none given)'}"
    human += f"\n\n{PHASE_TEXT[phase]}"
    return [SystemMessage(system), HumanMessage(human)]


def clean(text: str, role: str) -> str:
    """Remove things small models add: thinking blocks, a leading role label, markdown."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(rf"^\s*\**\s*({role}|prosecutor|defense|defender|judge)[^:\n]{{0,20}}:\s*\**", "", text, flags=re.I)
    text = re.sub(r"[*#_`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def limit_words(text: str, limit: int) -> tuple[str, bool]:
    words = text.split()
    if len(words) <= limit:
        return text, False
    return " ".join(words[:limit]) + " ...", True


def speak(model: BaseChatModel, state: Trial, role: str, phase: str) -> dict:
    t0 = time.perf_counter()
    msg = model.invoke(build_prompt(state, role, phase))
    seconds = time.perf_counter() - t0
    text = clean(str(msg.content), role) or "(no answer)"
    meta = getattr(msg, "response_metadata", {}) or {}
    entry = {"speaker": role, "kind": "speech", "phase": phase, "text": text, "seconds": round(seconds, 3),
             "words": len(text.split())}
    if meta.get("eval_count") and meta.get("eval_duration"):  # Ollama reports these
        entry["tokens"] = meta["eval_count"]
        entry["tokens_per_second"] = round(meta["eval_count"] / (meta["eval_duration"] / 1e9), 2)
    return entry


def build_graph(model: BaseChatModel, checkpointer=None):
    def open_court(state: Trial) -> dict:
        c = state["case"]
        text = (f"Court is in session in the case of {c['title']}. The accused: {c['accused']}. "
                f"The charge: {c['charge']}. The jury will decide one question: {c['question']}")
        return {"step": 0, "transcript": [{"speaker": "judge", "kind": "procedure", "phase": "open", "text": text}]}

    def counsel(role: str):
        def node(state: Trial) -> dict:
            who, phase = schedule(state["rounds"])[state["step"]]
            assert who == role
            entry = speak(model, state, role, phase)
            out = [entry]
            limit = state.get("word_limit", 120)
            entry["text"], cut = limit_words(entry["text"], limit)
            if cut:
                out.append({"speaker": "judge", "kind": "ruling", "phase": phase,
                            "text": f"Time. The court stops counsel at {limit} words."})
            return {"step": state["step"] + 1, "transcript": out}
        return node

    def next_turn(state: Trial) -> str:
        turns = schedule(state["rounds"])
        return turns[state["step"]][0] if state["step"] < len(turns) else "judge_instructions"

    def judge_instructions(state: Trial) -> dict:
        return {"transcript": [speak(model, state, "judge", "instructions")]}

    def jury(state: Trial) -> dict:
        options = state["case"]["options"]
        ask: dict = {"question": state["case"]["question"], "options": options}
        while True:  # a wrong answer pauses again and asks again
            answer: Any = interrupt(ask)
            verdict = answer.get("verdict") if isinstance(answer, dict) else answer
            if verdict in options:
                break
            ask = dict(ask, error=f"verdict must be one of {options}, got {verdict!r}")
        reason = str(answer.get("reason") or "").strip()[:500] if isinstance(answer, dict) else ""
        text = f"The jury finds: {verdict}." + (f" Reason given: {reason}" if reason else "")
        return {"verdict": verdict, "jury_reason": reason,
                "transcript": [{"speaker": "jury", "kind": "verdict", "phase": "verdict", "text": text}]}

    def judge_verdict(state: Trial) -> dict:
        return {"transcript": [speak(model, state, "judge", "verdict")]}

    g = StateGraph(Trial)
    g.add_node("open_court", open_court)
    g.add_node("prosecutor", counsel("prosecutor"))
    g.add_node("defender", counsel("defender"))
    g.add_node("judge_instructions", judge_instructions)
    g.add_node("jury", jury)
    g.add_node("judge_verdict", judge_verdict)
    g.add_edge(START, "open_court")
    for src in ("open_court", "prosecutor", "defender"):
        g.add_conditional_edges(src, next_turn, ["prosecutor", "defender", "judge_instructions"])
    g.add_edge("judge_instructions", "jury")
    g.add_edge("jury", "judge_verdict")
    g.add_edge("judge_verdict", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
