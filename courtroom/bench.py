"""Measure how fast a local model argues a whole trial on this computer.

    python -m courtroom.bench --model ollama:qwen2.5:1.5b --runs 2

Prints seconds per speech and tokens per second (from Ollama's own eval counts),
and writes the numbers to bench-results.json so they can go in the README.
"""

import argparse
import json
import os
import platform
import statistics
import time

from langgraph.types import Command

from .graph import build_graph, load_cases
from .models import get_model


def one_trial(model_spec: str, case: dict, rounds: int, word_limit: int, run_id: str) -> list[dict]:
    graph = build_graph(get_model(model_spec))
    config = {"configurable": {"thread_id": run_id}}
    graph.invoke({"case": case, "rounds": rounds, "word_limit": word_limit}, config)
    state = graph.invoke(Command(resume={"verdict": case["options"][0], "reason": ""}), config)
    return [e for e in state["transcript"] if "seconds" in e]


def main(argv=None) -> int:
    cases = load_cases()
    p = argparse.ArgumentParser(prog="python -m courtroom.bench")
    p.add_argument("--model", required=True)
    p.add_argument("--case", choices=sorted(cases), default="swerve")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--word-limit", type=int, default=120)
    p.add_argument("--out", default="bench-results.json")
    a = p.parse_args(argv)
    speeches, totals = [], []
    for i in range(a.runs):
        t0 = time.perf_counter()
        speeches += one_trial(a.model, cases[a.case], a.rounds, a.word_limit, f"bench-{i}")
        totals.append(time.perf_counter() - t0)
    secs = [s["seconds"] for s in speeches]
    tps = [s["tokens_per_second"] for s in speeches if "tokens_per_second" in s]
    result = {
        "model": a.model, "case": a.case, "runs": a.runs, "rounds": a.rounds,
        "speeches": len(speeches),
        "trial_seconds_median": round(statistics.median(totals), 2),
        "speech_seconds_median": round(statistics.median(secs), 2),
        "speech_seconds_max": round(max(secs), 2),
        "tokens_per_second_median": round(statistics.median(tps), 2) if tps else None,
        "machine": {"system": platform.system(), "cpu": platform.processor() or platform.machine(),
                    "cpus": os.cpu_count()},
    }
    print(json.dumps(result, indent=2))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
