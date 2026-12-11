// Runs the page script (courtroom/static/app.js) under a small fake DOM, in both modes:
//  demo: the API is missing, so it replays site/demo.json;
//  live: fetch answers like the Python server would.
// Usage: node tools/page_test.mjs
import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";

class El {
  constructor(tag, id) { this.tag = tag; this.id = id; this.children = []; this._text = ""; this.value = "";
    this.disabled = false; this.className = ""; const self = this;
    this.classList = { set: new Set(), add(c) { this.set.add(c); }, remove(c) { this.set.delete(c); },
      contains(c) { return this.set.has(c); } };
    this.parent = null; }
  set textContent(t) { this._text = String(t); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(" "); }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  append(...cs) { cs.forEach((c) => this.appendChild(c)); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this); }
  scrollIntoView() {}
}

function page(html) {
  const ids = [...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]);
  const els = Object.fromEntries(ids.map((id) => [id, new El("div", id)]));
  for (const m of html.matchAll(/<(\w+) id="([^"]+)" class="([^"]*)"/g)) m[3].split(" ").forEach((c) => els[m[2]].classList.add(c));
  els.rounds.value = "1";
  const document = { getElementById: (id) => els[id] ?? (els[id] = null),
    createElement: (tag) => new El(tag) };
  return { els, document };
}

async function settle(ms = 50) { for (let i = 0; i < 40; i++) await new Promise((r) => setTimeout(r, ms / 40)); }
const entries = (els) => els.transcript.children.filter((c) => c.className.startsWith("entry"));
const html = fs.readFileSync("courtroom/static/index.html", "utf8");
const code = fs.readFileSync("courtroom/static/app.js", "utf8");
let passed = 0;

// ---- demo mode ----
{
  const demo = JSON.parse(fs.readFileSync("site/demo.json", "utf8"));
  demo.delay = 0;
  const { els, document } = page(html);
  const fetch = async (url) => url === "demo.json" ? { ok: true, json: async () => demo }
                                                   : { ok: false, status: 404, json: async () => ({}) };
  const ctx = { document, fetch, window: {}, setTimeout, clearTimeout, console };
  vm.runInNewContext(code, ctx);
  await settle();
  assert.match(els.mode.textContent, /Demo: recorded scripted text, no AI model/);
  assert.equal(els.case.children.length, 4); passed++;
  for (const c of demo.cases) {
    els.case.value = c.id; document.getElementById("case").onchange();
    assert.match(els.caseinfo.textContent, new RegExp(c.facts[0].slice(0, 20).replace(/[.*+?^${}()|[\]\\']/g, "\\$&")));
    els.start.onclick(); await settle(100);
    assert.equal(entries(els).length, demo.trials[c.id].before.length);
    assert.ok(!els.jury.classList.contains("hidden"));
    const verdict = c.id === "swerve" ? "Not guilty" : "Guilty";
    els.reason.value = "test reason";
    els.options.children.find((b) => b.textContent === verdict).onclick(); await settle(100);
    const all = entries(els);
    assert.match(all.at(-2).textContent, new RegExp(`The jury finds: ${verdict}. Reason given: test reason`));
    assert.match(all.at(-1).textContent, new RegExp(verdict.toLowerCase()));
    assert.ok(!els.after.classList.contains("hidden"));
    assert.match(els.stats.textContent, /Demo mode/);
    els.again.onclick();
    assert.ok(!els.setup.classList.contains("hidden")); passed++;
  }
}

// ---- live mode against a fake API ----
{
  const cases = JSON.parse(fs.readFileSync("cases/cases.json", "utf8"));
  const { els, document } = page(html);
  const log = [];
  let polls = 0;
  const script = [
    { speaker: "judge", kind: "procedure", phase: "open", text: "Court is in session." },
    { speaker: "prosecutor", kind: "speech", phase: "opening", text: "Guilty as charged.", seconds: 12.34, words: 3, tokens_per_second: 9.5 },
  ];
  const fetch = async (url, opts = {}) => {
    log.push([opts.method || "GET", url, opts.body]);
    const ok = (data) => ({ ok: true, json: async () => data });
    if (url === "api/cases") return ok({ cases, default_model: "ollama:qwen2.5:1.5b" });
    if (url === "api/trials") return ok({ id: "abc" });
    if (url.startsWith("api/trials/abc?")) {
      polls++;
      if (polls === 1) return ok({ status: "running", entries: script.slice(0, 1), next: 1 });
      if (polls === 2) return ok({ status: "awaiting_verdict", entries: script.slice(1), next: 2, question: "Q?", options: ["Guilty", "Not guilty"] });
      return ok({ status: "finished", entries: [{ speaker: "judge", kind: "speech", phase: "verdict", text: "Found guilty.", seconds: 3, words: 2 }], next: 3 });
    }
    if (url === "api/trials/abc/verdict") return ok({ ok: true });
    if (url === "api/stats") return ok({ swerve: { Guilty: 3 } });
    throw new Error("unexpected " + url);
  };
  const ctx = { document, fetch, window: {}, setTimeout: (f, ms) => setTimeout(f, 1), clearTimeout, console };
  vm.runInNewContext(code, ctx);
  await settle();
  assert.match(els.mode.textContent, /Live/);
  assert.equal(els.model.value, "ollama:qwen2.5:1.5b");
  els.case.value = "swerve"; els.case.onchange(); els.rounds.value = "2";
  els.start.onclick(); await settle(200);
  const sent = JSON.parse(log.find((l) => l[1] === "api/trials")[2]);
  assert.deepEqual(sent, { case_id: "swerve", rounds: 2, model: "ollama:qwen2.5:1.5b" });
  assert.equal(entries(els).length, 2);
  assert.match(entries(els)[1].textContent, /12\.3 s, 3 words, 9\.5 tokens\/s/);
  assert.equal(els.question.textContent, "Q?");
  els.options.children[0].onclick(); await settle(200);
  assert.deepEqual(JSON.parse(log.find((l) => l[1] === "api/trials/abc/verdict")[2]), { verdict: "Guilty", reason: "" });
  assert.match(entries(els).at(-1).textContent, /Found guilty/);
  assert.match(els.stats.textContent, /Guilty 3/); passed++;
}
console.log(`page test: ${passed} passed`);
