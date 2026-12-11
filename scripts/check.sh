#!/usr/bin/env bash
# Runs every check without a real model: unit and graph tests, the Ollama wiring against a
# fake Ollama server, the web API, the command line, the demo build and the page script.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
start=$(date +%s)
"$PY" -m pytest -q tests
"$PY" scripts/build_site.py
git diff --quiet -- site 2>/dev/null || echo "note: site/ changed after rebuild"
node tools/page_test.mjs
"$PY" -m courtroom --case dam-files --model scripted --verdict "Not guilty" > /tmp/courtroom-cli.txt
grep -q "JUDGE (verdict)" /tmp/courtroom-cli.txt && echo "cli: ok"
echo "all checks passed in $(( $(date +%s) - start )) s"
