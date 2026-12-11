# Courtroom

Three AI agents put a moral dilemma on trial. A prosecutor and a defense lawyer argue it out
in turns, a judge keeps order and instructs the jury, and **you are the jury**: the trial
pauses until you give the verdict, then the judge closes the case.

Built with **LangGraph** (state graph, conditional edges, human-in-the-loop `interrupt`,
checkpointing) and **LangChain** chat models. The agents run on a **free open model on your
own computer** through [Ollama](https://ollama.com), CPU only is fine. No paid API.

## The trial as a graph

```
START -> open_court -> prosecutor <-> defender      (opening, N rebuttal rounds, closing)
                    -> judge_instructions -> jury   (interrupt: waits for the human verdict)
                    -> judge_verdict -> END
```

- `courtroom/graph.py` holds the state (`Trial`), the turn schedule and the nodes. A conditional
  edge after each speech picks who speaks next from the schedule.
- Each speech is one model call with a role, the phase, the case facts and the last six speeches.
  The prompt tells counsel to use only the listed facts.
- Small models add extras, so `clean()` removes `<think>` blocks, a leading "Prosecutor:" label
  and markdown.
- The judge enforces a word limit: a speech over the limit is cut and the judge adds a ruling
  ("Time. The court stops counsel at 120 words.").
- The `jury` node calls `interrupt()`. The graph is saved by a checkpointer and resumed with
  `Command(resume={"verdict": ..., "reason": ...})`. A verdict that is not one of the options
  pauses again and asks again.
- When Ollama answers, each speech records its time and Ollama's own `eval_count` and
  `eval_duration`, so the page shows tokens per second for every speech.

## Cases

Four original dilemmas in `cases/cases.json`, each with six facts, a charge and a yes or
no question:

| Case | The accused | The charge |
|---|---|---|
| The Borrowed Insulin | Tomas Reyes | burglary of a closed pharmacy |
| The Kind Lie | a hospital AI assistant and the hospital that runs it | deceiving a patient to obtain consent |
| The Swerve | Halden Motors, maker of a self-driving car | injuring its own passenger through a programmed choice |
| The Dam Files | Irene Vasquez, a civil engineer | theft of confidential company documents |

Add a case by adding an object to the JSON file.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull qwen2.5:1.5b                                   # free, open (Apache 2.0)

.venv/bin/uvicorn courtroom.app:app --port 8000            # web page at http://localhost:8000
.venv/bin/python -m courtroom --case swerve                # or in the terminal
```

Any Ollama model works: `--model ollama:<name>` on the command line, the Model box on the page,
or `COURTROOM_MODEL=ollama:<name>` for the server. `--model scripted` runs without any model
(see below).

The web page polls the server while the agents speak, shows the jury buttons when the graph
pauses, and keeps a count of every verdict given on this computer in `data/verdicts.jsonl`.

## Model and speed

The model download site was not reachable from the machine where this was built, so the first
version ran no real model. On a laptop on 2026-12-11 it ran with **llama3.2:3b** (Meta's Llama 3.2,
3B, already on that laptop; `qwen2.5:1.5b` was not downloaded) through Ollama 0.40.18 on its
graphics card (RTX 5090 Laptop), with `python tools/see_it_run.py`:

| | |
|---|---|
| `courtroom.bench`, 3 trials of The Swerve, 1 rebuttal round | 24 speeches, median 3.39 s per speech, 26.7 s per trial, 68 tokens per second (Ollama's own count) |
| Slowest speech | 119.6 s, most likely the first one, which also loads the model (the bench file does not separate it) |
| The page in Chrome | a whole trial with the model, the jury's verdict and the judge's closing; 6 of 6 checks |

Caveats: another program was using the graphics card heavily during the run (17.5 GB and 97% load
before the model was loaded), so these times are from a shared card. The 3B model went over the
120-word limit in every counsel speech of the trial shown below (152 to 189 words), so the judge
cut each one; a larger model may keep to it.

![A whole trial with llama3.2:3b, closed by the judge](bench-results/trial-closed.png)

To measure it on your computer:

```bash
.venv/bin/python -m courtroom.bench --model ollama:qwen2.5:1.5b --runs 3
```

It runs whole trials (6 counsel speeches and 2 judge speeches each) and writes the median seconds
per speech, the slowest speech and Ollama's tokens per second to `bench-results.json`, with the
CPU it ran on.

## The scripted stand-in (not AI)

`ScriptedCourtModel` in `courtroom/models.py` is a LangChain chat model that is **not AI**. It
fills fixed sentence patterns with the case facts. It exists so the tests and the static demo run
anywhere, and its text is labelled as scripted wherever it appears. The live demo in `site/`
replays trials recorded from it, so it shows the flow of a trial and the jury step, not model
output.

## Checks

```bash
./scripts/check.sh
```

Measured on the build machine (4 CPUs): **30 tests passed**, **6 page checks passed**, all checks
in **7 s**. On the laptop in Docker (`tools/Dockerfile.check`: Python 3.13, Node 24, 4 CPUs) the same
30 tests and 6 page checks passed in 6 s; GitHub Actions runs them with `tools/see_it_run.py --checks-only`.
They cover:

- the turn schedule, the order of speakers and the pause for the jury for 0 to 4 rounds;
- resuming with a verdict, a wrong verdict being asked again, and the judge's closing;
- prompts carrying the facts, the role, the word limit, the transcript and the verdict;
- `clean()` on five kinds of model noise, and the judge cutting a rambling model at the limit;
- the Ollama wiring against a small fake Ollama server (`tests/fake_ollama.py`, no model): the
  request body, the model name, the options and the tokens per second read back;
- the bench script, the command line, and the web API end to end (a full trial, bad input,
  a model that cannot be reached, verdict counts);
- the page script (`tools/page_test.mjs`) in demo mode for all four cases and in live mode
  against a fake API.

## Files

```
courtroom/graph.py      the LangGraph trial
courtroom/models.py     Ollama model, scripted stand-in
courtroom/app.py        FastAPI server and web API
courtroom/static/       the page
courtroom/__main__.py   command line
courtroom/bench.py      speed measurement
cases/cases.json        the dilemmas
scripts/build_site.py   builds the static demo in site/
site/                   static demo (GitHub Pages)
tests/, tools/          checks
```

## License

MIT
