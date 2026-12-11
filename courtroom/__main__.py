"""Run one trial in the terminal; you are the jury.

    python -m courtroom --case swerve --model ollama:qwen2.5:1.5b
    python -m courtroom --case swerve --model scripted --verdict "Not guilty"
"""

import argparse
import sys

from langgraph.types import Command

from .graph import build_graph, load_cases
from .models import DEFAULT_MODEL, get_model

NAMES = {"prosecutor": "PROSECUTOR", "defender": "DEFENSE", "judge": "JUDGE", "jury": "JURY"}


def show(entry: dict) -> None:
    head = f"{NAMES[entry['speaker']]} ({entry['phase']})"
    if "seconds" in entry:
        head += f"  [{entry['seconds']:.1f} s, {entry['words']} words"
        head += f", {entry['tokens_per_second']} tokens/s]" if "tokens_per_second" in entry else "]"
    print(f"\n{head}\n{entry['text']}", flush=True)


def main(argv=None) -> int:
    cases = load_cases()
    p = argparse.ArgumentParser(prog="python -m courtroom")
    p.add_argument("--case", choices=sorted(cases), default="swerve")
    p.add_argument("--model", default=DEFAULT_MODEL, help="ollama:<name> or scripted")
    p.add_argument("--rounds", type=int, default=1, help="rebuttal rounds (0-4)")
    p.add_argument("--word-limit", type=int, default=120)
    p.add_argument("--verdict", help="skip the question and give this verdict")
    p.add_argument("--reason", default="")
    a = p.parse_args(argv)
    case = cases[a.case]
    graph = build_graph(get_model(a.model))
    config = {"configurable": {"thread_id": "cli"}}

    def run(inp):
        for update in graph.stream(inp, config, stream_mode="updates"):
            for node, value in update.items():
                if node != "__interrupt__":
                    for e in (value or {}).get("transcript", []):
                        show(e)

    run({"case": case, "rounds": max(0, min(4, a.rounds)), "word_limit": a.word_limit})
    verdict, reason = a.verdict, a.reason
    if verdict is None:
        print(f"\nYOU ARE THE JURY. {case['question']}")
        for i, opt in enumerate(case["options"], 1):
            print(f"  {i}. {opt}")
        while verdict is None:
            raw = input("Your verdict (number): ").strip()
            if raw.isdigit() and 1 <= int(raw) <= len(case["options"]):
                verdict = case["options"][int(raw) - 1]
        reason = input("Your reason (optional): ").strip()
    if verdict not in case["options"]:
        print(f"verdict must be one of {case['options']}", file=sys.stderr)
        return 2
    run(Command(resume={"verdict": verdict, "reason": reason}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
