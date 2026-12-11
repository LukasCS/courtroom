"""Build the static demo in site/: the page plus recorded trials from the scripted model.

The demo text is NOT written by an AI model. It comes from ScriptedCourtModel, fixed
sentence patterns filled with case facts, so the page works on GitHub Pages without a server.
"""

import json
import shutil
import sys
from pathlib import Path

from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtroom.graph import build_graph, load_cases  # noqa: E402
from courtroom.models import ScriptedCourtModel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"


def record(case: dict) -> dict:
    endings = {}
    before = None
    for verdict in case["options"]:
        g = build_graph(ScriptedCourtModel())
        cfg = {"configurable": {"thread_id": verdict}}
        state = g.invoke({"case": case, "rounds": 1, "word_limit": 120}, cfg)
        before = before or state["transcript"]
        state = g.invoke(Command(resume={"verdict": verdict, "reason": ""}), cfg)
        endings[verdict] = state["transcript"][-1]
    for e in [*before, *endings.values()]:
        e.pop("seconds", None)  # timings of the scripted text mean nothing
        e.pop("words", None)
    return {"before": before, "endings": endings}


def main() -> None:
    cases = load_cases()
    demo = {"note": "Recorded from the scripted stand-in model (no AI). Run the app locally for real agents.",
            "delay": 900, "cases": list(cases.values()),
            "trials": {cid: record(c) for cid, c in cases.items()}}
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "static").mkdir(parents=True)
    for f in ("app.js", "style.css"):
        shutil.copy(ROOT / "courtroom" / "static" / f, SITE / "static" / f)
    shutil.copy(ROOT / "courtroom" / "static" / "index.html", SITE / "index.html")
    (SITE / "demo.json").write_text(json.dumps(demo, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"site/ written: {len(cases)} cases, {sum(len(t['before']) + 2 for t in demo['trials'].values())} entries")


if __name__ == "__main__":
    main()
