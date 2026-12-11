"""Web app: pick a case, watch the agents argue, then give your verdict as the jury.

    COURTROOM_MODEL=ollama:qwen2.5:1.5b uvicorn courtroom.app:app --port 8000
"""

import json
import os
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel, Field

from .graph import build_graph, load_cases
from .models import DEFAULT_MODEL, get_model

STATIC = Path(__file__).resolve().parent / "static"
DATA = Path(os.environ.get("COURTROOM_DATA", Path(__file__).resolve().parent.parent / "data"))
CASES = load_cases()


class Runner:
    """Runs one trial in a background thread and keeps its transcript for polling."""

    def __init__(self, case: dict, model_spec: str, rounds: int, word_limit: int):
        self.id = uuid.uuid4().hex[:12]
        self.case, self.model_spec = case, model_spec
        self.graph = build_graph(get_model(model_spec))
        self.config = {"configurable": {"thread_id": self.id}}
        self.entries: list[dict] = []
        self.status = "running"
        self.error = ""
        self.started = time.time()
        self.lock = threading.Lock()
        self._start({"case": case, "rounds": rounds, "word_limit": word_limit})

    def _start(self, graph_input) -> None:
        threading.Thread(target=self._run, args=(graph_input,), daemon=True).start()

    def _run(self, graph_input) -> None:
        try:
            for update in self.graph.stream(graph_input, self.config, stream_mode="updates"):
                for node, value in update.items():
                    if node == "__interrupt__":
                        with self.lock:
                            self.status = "awaiting_verdict"
                        return
                    for e in (value or {}).get("transcript", []):
                        with self.lock:
                            self.entries.append(e)
            with self.lock:
                self.status = "finished"
        except Exception as exc:  # shown to the user in the page
            with self.lock:
                self.status, self.error = "error", f"{type(exc).__name__}: {exc}"

    def give_verdict(self, verdict: str, reason: str) -> None:
        with self.lock:
            if self.status != "awaiting_verdict":
                raise HTTPException(409, "the jury is not being asked for a verdict now")
            if verdict not in self.case["options"]:
                raise HTTPException(422, f"verdict must be one of {self.case['options']}")
            self.status = "running"
        record_verdict(self.case["id"], verdict, self.model_spec)
        self._start(Command(resume={"verdict": verdict, "reason": reason}))

    def snapshot(self, since: int) -> dict:
        with self.lock:
            return {"id": self.id, "status": self.status, "error": self.error,
                    "entries": self.entries[since:], "next": len(self.entries),
                    "question": self.case["question"], "options": self.case["options"]}


def record_verdict(case_id: str, verdict: str, model: str) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "verdicts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"case": case_id, "verdict": verdict, "model": model, "time": int(time.time())}) + "\n")


def verdict_stats() -> dict:
    counts: dict[str, Counter] = {}
    path = DATA / "verdicts.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            counts.setdefault(r["case"], Counter())[r["verdict"]] += 1
    return {case: dict(c) for case, c in counts.items()}


app = FastAPI(title="Courtroom")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
TRIALS: dict[str, Runner] = {}


class NewTrial(BaseModel):
    case_id: str
    model: str | None = None
    rounds: int = Field(1, ge=0, le=4)
    word_limit: int = Field(120, ge=30, le=300)


class Verdict(BaseModel):
    verdict: str
    reason: str = ""


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/cases")
def cases():
    return {"cases": list(CASES.values()), "default_model": os.environ.get("COURTROOM_MODEL", DEFAULT_MODEL)}


@app.post("/api/trials")
def new_trial(req: NewTrial):
    if req.case_id not in CASES:
        raise HTTPException(404, "no such case")
    spec = req.model or os.environ.get("COURTROOM_MODEL", DEFAULT_MODEL)
    if not (spec == "scripted" or spec.startswith("ollama:")):
        raise HTTPException(422, "model must be 'scripted' or 'ollama:<name>'")
    runner = Runner(CASES[req.case_id], spec, req.rounds, req.word_limit)
    TRIALS[runner.id] = runner
    return {"id": runner.id}


@app.get("/api/trials/{trial_id}")
def trial(trial_id: str, since: int = 0):
    if trial_id not in TRIALS:
        raise HTTPException(404, "no such trial")
    return TRIALS[trial_id].snapshot(since)


@app.post("/api/trials/{trial_id}/verdict")
def verdict(trial_id: str, v: Verdict):
    if trial_id not in TRIALS:
        raise HTTPException(404, "no such trial")
    TRIALS[trial_id].give_verdict(v.verdict, v.reason[:500])
    return {"ok": True}


@app.get("/api/stats")
def stats():
    return verdict_stats()
