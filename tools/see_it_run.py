"""Runs Courtroom on this computer: the checks, then real trials with a local model through Ollama.

    python tools/see_it_run.py [ollama:MODEL]          (default ollama:llama3.2:3b)
    python tools/see_it_run.py --checks-only           (what GitHub Actions runs: no model)

1. In Docker (tools/Dockerfile.check: Python 3.13 and Node 24, limited to 4 CPUs) on a copy of the project:
   scripts/check.sh (tests, the fake Ollama server, the web API, the command line, the demo build, the page script).
2. With a real model, on this computer, in .venv (made here from requirements.txt):
   - the model is loaded only when the graphics card has room for it plus a reserve (read from nvidia-smi each time);
   - Ollama is started (`ollama serve`, no window) only if it is not already running, and stopped again at the end;
   - courtroom.bench: 3 whole trials, written to bench-results/;
   - the web page on 127.0.0.1:18010 in Chrome: a trial with the model, the jury's verdict, the judge's closing;
   - the model is unloaded once at the end.
Exit code 1 when a check fails.
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OLLAMA = "http://127.0.0.1:11434"
PORT = 18010
RESERVE_MIB = 2500
results = []


def check(name, good, detail=""):
    results.append(bool(good))
    print(("ok   " if good else "FAIL ") + name, detail, flush=True)


def docker_checks():
    subprocess.run(["docker", "build", "-q", "-t", "courtroom-check", "-f", str(ROOT / "tools" / "Dockerfile.check"), str(ROOT / "tools")],
                   capture_output=True, timeout=900, check=True)
    script = ("mkdir /w && cd /src && tar --exclude=./.venv --exclude=./data -cf - . | tar --no-same-owner -xf - -C /w && cd /w"
              " && git config --global --add safe.directory /w && pip install -q -r requirements.txt 2>&1 | tail -1;"
              " python --version; node --version; bash scripts/check.sh 2>&1; echo \"check exit $?\"")
    ran = subprocess.run(["docker", "run", "--rm", "--cpus=4", "-v", f"{ROOT}:/src:ro", "-v", "courtroom-pip:/root/.cache/pip",
                          "courtroom-check", "bash", "-c", script], capture_output=True, timeout=1800)
    said = ran.stdout.decode("utf-8", "replace") + ran.stderr.decode("utf-8", "replace")
    print("     " + (re.search(r"Python \S+", said) or re.search(r"$", said)).group(0) + ", Node "
          + (re.search(r"^v(\d+\.\d+\.\d+)", said, re.M) or re.search(r"()$", said)).group(1))
    for line in re.findall(r"^(?:\d+ passed.*|.*page.*(?:ok|passed).*|cli: ok|note: .*|all checks passed in .*)$", said, re.M):
        print("     " + line.strip()[:200])
    check("scripts/check.sh passes", "check exit 0" in said, "" if "check exit 0" in said else said[-2500:])


def ollama_up():
    try:
        return urllib.request.urlopen(OLLAMA + "/api/version", timeout=3).status == 200
    except OSError:
        return False


def post(path, body, timeout=600):
    req = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


GAMES = ("maplestory", "skyrimse", "skyrim", "gunz", "aetherseed", "tibia", "idleon", "palworld", "snap")


def game_running():
    names = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=30).stdout.lower()
    return sorted({g for g in GAMES if g in names})


def model_check(model):
    """Room on the graphics card for the model plus a reserve, read now; never while a game runs."""
    games = game_running()
    if games:
        return False, f"a game is running ({', '.join(games)}): no model is loaded"
    tags = json.loads(urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10).read())
    size = next((m["size"] for m in tags["models"] if m["name"] in (model, model + ":latest")), None)
    if size is None:
        return False, f"{model} is not on this computer (ollama list)"
    used, total = [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                                  capture_output=True, text=True, timeout=30).stdout.split(",")]
    need = size // 2**20 + RESERVE_MIB
    room = total - used >= need and used + size // 2**20 <= 20 * 1024  # used plus the model stays under 20 GB
    return room, f"{model} {size / 2**30:.1f} GB; graphics card {used} of {total} MiB used, needs {need} MiB free and 20 GB at most"


def venv_python():
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    if not py.exists():
        subprocess.run(["py", "-3.13", "-m", "venv", str(ROOT / ".venv")], check=True, timeout=300)
    subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")], check=True, timeout=1200)
    return str(py)


def with_model(spec):
    model = spec.split(":", 1)[1]
    started = None
    server = None
    if not ollama_up():
        started = subprocess.Popen([shutil.which("ollama") or "ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(60):
            if ollama_up():
                break
            time.sleep(1)
    try:
        version = json.loads(urllib.request.urlopen(OLLAMA + "/api/version", timeout=5).read())["version"]
        room, detail = model_check(model)
        check("the graphics card has room for the model", room, detail)
        if not room:
            return
        py = venv_python()
        (ROOT / "bench-results").mkdir(exist_ok=True)
        out = ROOT / "bench-results" / f"laptop-{time.strftime('%Y-%m-%d')}-{model.replace(':', '-')}.json"
        out.unlink(missing_ok=True)
        env = dict(os.environ, NO_PROXY="127.0.0.1,localhost", PYTHONIOENCODING="utf-8")
        ran = subprocess.run([py, "-m", "courtroom.bench", "--model", spec, "--runs", "3", "--out", str(out)], cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600, env=env)
        print("     Ollama " + version)
        for line in ran.stdout.strip().splitlines()[-8:]:
            print("     " + line[:200])
        check("courtroom.bench: 3 whole trials with the model", ran.returncode == 0 and out.exists(), "" if ran.returncode == 0 else ran.stderr[-1500:])

        server = subprocess.Popen([py, "-m", "uvicorn", "courtroom.app:app", "--host", "127.0.0.1", "--port", str(PORT)], cwd=ROOT,
                                  env=dict(env, COURTROOM_MODEL=spec), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2)
                break
            except OSError:
                time.sleep(1)
        from playwright.sync_api import sync_playwright
        problems = []
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1100, "height": 1000})
            page.on("pageerror", lambda e: problems.append(str(e)))
            page.goto(f"http://127.0.0.1:{PORT}/")
            page.wait_for_function("document.getElementById('case').options.length > 0")
            page.select_option("#case", "swerve")
            page.fill("#rounds", "1")
            page.fill("#model", spec)
            t = time.time()
            page.click("#start")
            page.wait_for_selector("#jury:not(.hidden)", timeout=900000)
            before = page.locator("#transcript > *").count()
            took = time.time() - t
            check("the agents argue the case with the model and the trial waits for the jury", before >= 6,
                  f"{before} entries in {took:.0f} s; {page.locator('#mode').inner_text()}")
            page.screenshot(path=ROOT / "bench-results" / "trial-jury.png", full_page=True)
            verdict = page.locator("#options button").first.inner_text()
            page.locator("#options button").first.click()
            page.wait_for_selector("#after:not(.hidden)", timeout=600000)
            text = page.inner_text("#transcript")
            check("after the verdict the judge closes the case", page.locator("#transcript > *").count() > before
                  and f"The jury finds: {verdict}" in text and "Something went wrong" not in page.inner_text("body"),
                  page.inner_text("#stats"))
            page.screenshot(path=ROOT / "bench-results" / "trial-closed.png", full_page=True)
            check("no script errors", not problems, "; ".join(problems)[:300])
            browser.close()
    finally:
        if server:
            server.terminate()
            server.wait(timeout=30)
        if ollama_up():
            try:
                post("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)  # unload once, at the end
            except OSError:
                pass
        if started:
            started.terminate()
            started.wait(timeout=30)


def main():
    docker_checks()
    if "--checks-only" not in sys.argv:
        spec = next((a for a in sys.argv[1:] if a.startswith("ollama:")), "ollama:llama3.2:3b")
        with_model(spec)
    print(sum(results), "of", len(results))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
