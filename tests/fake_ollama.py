"""A tiny stand-in for the Ollama HTTP server (POST /api/chat), for tests only.

It runs no model. It answers with a fixed sentence that names the speaker's role, and
reports made-up eval counts, so the tests can check that the app talks to Ollama the
right way and reads its token counts. It records every request it gets.
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    def __init__(self, reply_words: int = 30, tokens: int = 60, eval_seconds: float = 2.0):
        self.requests: list[dict] = []
        self.reply_words, self.tokens, self.eval_ns = reply_words, tokens, int(eval_seconds * 1e9)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                outer.requests.append({"path": self.path, "body": body})
                if self.path != "/api/chat":
                    self.send_response(404)
                    self.end_headers()
                    return
                text = "\n".join(m.get("content", "") for m in body.get("messages", []))
                role = (re.search(r"^ROLE: (\w+)", text, re.M) or [None, "unknown"])[1]
                phase = (re.search(r"^PHASE: (\w+)", text, re.M) or [None, "unknown"])[1]
                words = [f"{role.capitalize()}:", "<think>plan the answer</think>",
                         f"**This** is the {role} speaking in the {phase}."]
                words += ["word"] * max(0, outer.reply_words - 8)
                pieces = [" ".join(words[:2]), " " + " ".join(words[2:])]
                base = {"model": body.get("model", ""), "created_at": "2026-01-01T00:00:00Z"}
                final = dict(base, message={"role": "assistant", "content": ""}, done=True, done_reason="stop",
                             total_duration=self.eval_total(), eval_count=outer.tokens,
                             eval_duration=outer.eval_ns, prompt_eval_count=100, prompt_eval_duration=10**8)
                self.send_response(200)
                if body.get("stream", True):
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    for p in pieces:
                        chunk = dict(base, message={"role": "assistant", "content": p}, done=False)
                        self.wfile.write((json.dumps(chunk) + "\n").encode())
                    self.wfile.write((json.dumps(final) + "\n").encode())
                else:
                    final["message"]["content"] = "".join(pieces)
                    data = json.dumps(final).encode()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def eval_total(self):
                return outer.eval_ns + 10**8

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
