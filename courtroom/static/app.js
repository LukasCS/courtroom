"use strict";
// Works two ways: against the Python server (live model), or, when there is no server,
// as a demo that replays a recorded trial from demo.json (scripted text, no AI model).
const $ = (id) => document.getElementById(id);
const NAMES = { prosecutor: "Prosecutor", defender: "Defense", judge: "Judge", jury: "Jury" };
const PHASES = { open: "opens the court", opening: "opening", rebuttal: "rebuttal", closing: "closing",
                 instructions: "instructions to the jury", verdict: "verdict" };
let cases = {}, demo = null, trialId = null, since = 0, polling = null, currentCase = null;

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function addEntry(e) {
  const div = document.createElement("div");
  div.className = `entry ${e.speaker} ${e.kind}`;
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = `${NAMES[e.speaker] || e.speaker}, ${PHASES[e.phase] || e.phase}`;
  if (e.seconds !== undefined) {
    const meta = document.createElement("span");
    meta.className = "meta";
    let m = `${e.seconds.toFixed(1)} s, ${e.words} words`;
    if (e.tokens_per_second) m += `, ${e.tokens_per_second} tokens/s`;
    meta.textContent = m;
    who.appendChild(meta);
  }
  const text = document.createElement("div");
  text.textContent = e.text;
  div.append(who, text);
  $("transcript").appendChild(div);
  div.scrollIntoView({ behavior: "smooth", block: "end" });
}

function waiting(on) {
  let w = $("wait");
  if (on && !w) {
    w = document.createElement("p");
    w.id = "wait"; w.className = "waiting"; w.textContent = "The court is thinking...";
    $("transcript").appendChild(w);
  } else if (!on && w) { w.remove(); }
}

function showCase() {
  const c = cases[$("case").value];
  currentCase = c;
  const info = $("caseinfo");
  info.textContent = "";
  const p = document.createElement("p");
  p.textContent = `The accused: ${c.accused}. The charge: ${c.charge}.`;
  const ul = document.createElement("ul");
  for (const f of c.facts) { const li = document.createElement("li"); li.textContent = f; ul.appendChild(li); }
  info.append(p, ul);
}

function showJury(question, options) {
  $("question").textContent = question;
  const box = $("options");
  box.textContent = "";
  for (const opt of options) {
    const b = document.createElement("button");
    b.textContent = opt;
    b.className = "primary";
    b.onclick = () => deliver(opt);
    box.appendChild(b);
  }
  $("jury").classList.remove("hidden");
}

async function showStats() {
  let text = "";
  if (!demo) {
    try {
      const s = await (await fetch("api/stats")).json();
      const c = s[currentCase.id] || {};
      text = "Verdicts given by juries on this computer for this case: " +
        (Object.entries(c).map(([k, v]) => `${k} ${v}`).join(", ") || "none yet");
    } catch (e) { text = ""; }
  } else {
    text = "Demo mode: verdicts are not saved.";
  }
  $("stats").textContent = text;
  $("after").classList.remove("hidden");
}

async function start() {
  $("start").disabled = true;
  $("setup").classList.add("hidden");
  $("transcript").textContent = "";
  $("error").classList.add("hidden");
  if (demo) return demoStart();
  const body = { case_id: currentCase.id, rounds: Number($("rounds").value), model: $("model").value.trim() || null };
  const r = await fetch("api/trials", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) return fail((await r.json()).detail || r.statusText);
  trialId = (await r.json()).id; since = 0;
  poll();
}

async function poll() {
  waiting(true);
  const s = await (await fetch(`api/trials/${trialId}?since=${since}`)).json();
  waiting(false);
  s.entries.forEach(addEntry);
  since = s.next;
  if (s.status === "error") return fail(s.error);
  if (s.status === "awaiting_verdict") return showJury(s.question, s.options);
  if (s.status === "finished") return showStats();
  waiting(true);
  polling = setTimeout(poll, 700);
}

async function deliver(verdict) {
  $("jury").classList.add("hidden");
  const reason = $("reason").value.trim();
  if (demo) return demoVerdict(verdict, reason);
  const r = await fetch(`api/trials/${trialId}/verdict`, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ verdict, reason }) });
  if (!r.ok) return fail((await r.json()).detail || r.statusText);
  poll();
}

function fail(msg) {
  waiting(false);
  $("error").textContent = "Something went wrong: " + msg;
  $("error").classList.remove("hidden");
  $("after").classList.remove("hidden");
}

async function demoStart() {
  const rec = demo.trials[currentCase.id];
  for (const e of rec.before) { waiting(true); await sleep(demo.delay); waiting(false); addEntry(e); }
  showJury(currentCase.question, currentCase.options);
}

async function demoVerdict(verdict, reason) {
  const rec = demo.trials[currentCase.id];
  addEntry({ speaker: "jury", kind: "verdict", phase: "verdict",
             text: `The jury finds: ${verdict}.` + (reason ? ` Reason given: ${reason}` : "") });
  waiting(true); await sleep(demo.delay); waiting(false);
  addEntry(rec.endings[verdict]);
  showStats();
}

function again() {
  clearTimeout(polling);
  $("after").classList.add("hidden");
  $("jury").classList.add("hidden");
  $("reason").value = "";
  $("setup").classList.remove("hidden");
  $("start").disabled = false;
}

async function init() {
  let data;
  try {
    const r = await fetch("api/cases");
    if (!r.ok) throw new Error(String(r.status));
    data = await r.json();
    $("model").value = data.default_model;
    $("mode").textContent = "Live: each speech is written by the model you pick";
  } catch (e) {
    demo = await (await fetch("demo.json")).json();
    data = { cases: demo.cases };
    $("modelLabel").classList.add("hidden");
    $("rounds").disabled = true;
    $("mode").textContent = "Demo: recorded scripted text, no AI model. Run the app locally for real agents.";
  }
  for (const c of data.cases) {
    cases[c.id] = c;
    const o = document.createElement("option");
    o.value = c.id; o.textContent = c.title;
    $("case").appendChild(o);
  }
  $("case").value = data.cases[0].id;
  showCase();
}

$("case").onchange = showCase;
$("start").onclick = start;
$("again").onclick = again;
window.__courtroom = { get demo() { return demo; }, cases };
init();
