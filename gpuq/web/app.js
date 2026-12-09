"use strict";
// gpuq dashboard. Every value from the server is put into the page with
// textContent or setAttribute (never parsed as HTML), so job names, users and
// reasons can never become markup or script.
const STATIC = window.GQ_STATIC || null;
const $ = (s, el = document) => el.querySelector(s);
const SVGNS = "http://www.w3.org/2000/svg";
const STATES = ["running", "starting", "queued", "held", "trigger", "blocked", "done", "failed", "cancelled"];
const QUEUED = new Set(["PENDING", "HELD"]);
const css = v => getComputedStyle(document.documentElement).getPropertyValue("--" + v).trim();
const fmtMem = mb => (+mb >= 1024 ? (+mb / 1024).toFixed(1) + "G" : (+mb || 0) + "M");
const fmtT = t => t ? new Date(t * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit", hour12: false}) : "–";
let S = null, win = [6, 18], openJob = null, token = "";

// Build elements. props: class, text, title, data (object), on (object), style (object), any attribute.
function h(tag, props, ...kids) { return build(document.createElement(tag), props, kids); }
function sv(tag, props, ...kids) { return build(document.createElementNS(SVGNS, tag), props, kids); }
function build(el, props, kids) {
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "text") el.textContent = String(v);
    else if (k === "class") el.setAttribute("class", v);
    else if (k === "data") for (const [dk, dv] of Object.entries(v)) el.dataset[dk] = String(dv);
    else if (k === "on") for (const [ev, fn] of Object.entries(v)) el.addEventListener(ev, fn);
    else if (k === "style") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of kids.flat(Infinity)) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}
const fill = (el, ...kids) => { el.replaceChildren(); return build(el, null, kids); };
const stateVar = st => STATES.includes(st) ? `var(--${st})` : "var(--blocked)";

// token: from the URL once, then kept for this tab only
(function () {
  const u = new URL(location.href), t = u.searchParams.get("t");
  if (t) { sessionStorage.setItem("gq_token", t); u.searchParams.delete("t"); history.replaceState(null, "", u); }
  token = sessionStorage.getItem("gq_token") || "";
})();

async function api(path, body) {
  const r = await fetch(path, {method: body ? "POST" : "GET", headers: {"X-Gq-Token": token, "Content-Type": "application/json"},
                               body: body ? JSON.stringify(body) : undefined});
  const j = await r.json().catch(() => ({error: "bad answer"}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.style.display = "block"; clearTimeout(t._h); t._h = setTimeout(() => t.style.display = "none", 3500); }
function userColor(u) {  // stable, well-separated hue per user name
  let x = 2166136261; for (const c of String(u)) { x ^= c.charCodeAt(0); x = Math.imul(x, 16777619) >>> 0; }
  return `hsl(${(x % 12) * 30 + 15} 62% 50%)`;
}
const dot = u => h("span", {class: "udot", style: {background: userColor(u)}});
function jobState(j) {
  if (j.state === "PENDING") return String(j.reason || "").startsWith("trigger") ? "trigger" : "queued";
  return String(j.state).toLowerCase();
}
function mine(j) { return S && j.uid === S.me.uid; }
function notMineWhy(j) { return `Belongs to ${j.user}: only ${j.user} can change it`; }

// ---------------------------------------------------------------- theme
function applyTheme(t) {
  const dark = t === "dark" || (t !== "light" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}
$("#theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  if (!STATIC) api("/api/prefs", {theme: next}).catch(() => {});
});

// ---------------------------------------------------------------- refresh
async function refresh() {
  if (STATIC) { S = STATIC; render(); return; }
  if (document.visibilityState !== "visible") return;
  try { S = await api("/api/state"); render(); if (openJob) showJob(openJob, true); }
  catch (e) { fill($("#clock"), h("b", {class: "off-text", text: "offline"}), " " + e.message); }
}

function filtered() {
  const q = $("#search").value.trim().toLowerCase(), onlyMine = $("#mine").checked;
  return j => (!onlyMine || mine(j)) && (!q || `${j.id} ${j.name} ${j.user} ${j.state}`.toLowerCase().includes(q));
}

function render() {
  if (!S.prefs) S.prefs = {};
  if (!render.themed) { applyTheme(S.prefs.theme || "auto"); render.themed = true; }
  fill($("#who"), dot(S.me.user), h("b", {text: S.me.user}), S.me.admin ? " · operator" : "");
  fill($("#mode"), h("b", {text: S.me.mode === "system" ? "system" : "private"}), S.me.mode === "system" ? " daemon" : " · only you");
  $("#clock").textContent = (STATIC ? "snapshot " : "") + new Date(S.now * 1000).toLocaleTimeString();
  renderCards(); renderGantt(); renderTable();
  if (!STATIC && !S.prefs.tour_seen && !render.toured) { render.toured = true; setTimeout(tour, 400); }
}

// ---------------------------------------------------------------- GPU cards
function renderCards() {
  const k = S.cores;
  $("#coresum").textContent = `· cores: ${k.free} free of ${k.pool} (${k.used} given to jobs) · allowed GPUs: ${S.config.gpus}`;
  fill($("#cards"), S.gpus.map(c => {
    const pct = x => (100 * x / Math.max(1, c.total)).toFixed(1) + "%";
    const other = Math.max(0, c.total - c.free - c.ours_used - c.foreign_used);
    const jobs = c.jobs.map(id => {
      const j = S.jobs.find(x => x.id === id) || {user: "?", name: ""}, res = c.reserved_by.includes(id);
      return h("span", {class: "jobchip", title: `#${id} ${j.name} (${j.user})${res ? " · reserved GPU" : ""}`, on: {click: () => showJob(id)}},
        dot(j.user), `#${id} ${String(j.name).split(" ")[0]}${res ? " 🔒" : ""}`);
    });
    return h("div", {class: "card" + (c.allowed ? "" : " off"), title: c.allowed ? null : "Not in the allowed GPU set: gpuq does not use it"},
      h("div", {class: "top"}, h("span", {class: "name", text: `GPU ${c.index}`}), h("span", {class: "small", text: `util ${c.util}%${c.allowed ? "" : " · not used"}`})),
      h("div", {class: "meter", title: "blue: our jobs · light blue: reserved for ramping jobs · red: foreign processes · grey: other"},
        h("span", {style: {width: pct(c.ours_used), background: "var(--ours)"}}),
        h("span", {style: {width: pct(c.reserved), background: "var(--res)"}}),
        h("span", {style: {width: pct(c.foreign_used), background: "var(--foreign)"}}),
        h("span", {style: {width: pct(other), background: "var(--blocked)"}})),
      h("div", {class: "small", text: `${fmtMem(c.avail)} available · ${fmtMem(c.free)} free of ${fmtMem(c.total)} · reserved ${fmtMem(c.reserved)}`}),
      h("div", {class: "jobchips"}, jobs.length ? jobs : h("span", {class: "small", text: "no gpuq jobs"})),
      c.foreign.map(f => h("div", {class: "foreign", text: `foreign: ${f.user} pid ${f.pid} · ${fmtMem(f.mem)}`})));
  }));
}

// ---------------------------------------------------------------- Gantt
function layout(bars, lanes) {
  return lanes.map(lane => {
    let rows;
    if (lane === "wait") rows = bars.filter(b => b.start == null).map(b => [b]);
    else {
      rows = [];
      bars.filter(b => b.start != null && b.gpus.includes(lane)).sort((a, b) => a.start - b.start)
        .forEach(b => { const r = rows.find(r => r[r.length - 1].end <= b.start); r ? r.push(b) : rows.push([b]); });
    }
    return [lane, rows.length ? rows : [[]]];
  });
}
function renderGantt() {
  const keep = filtered(), byId = Object.fromEntries(S.jobs.map(j => [j.id, j]));
  const bars = S.bars.filter(b => keep(byId[b.id] || {id: b.id, name: b.name, user: b.user, uid: b.uid, state: b.state}));
  const lanes = S.gpus.filter(c => c.allowed).map(c => c.index).concat(["wait"]);
  const W = Math.max(640, $("#ganttwrap").clientWidth - 4), L = 92, RH = 24, now = S.now;
  let t0 = now - win[0] * 3600, t1 = now + win[1] * 3600;
  if (win === "fit") {
    const ts = bars.filter(b => b.start != null).flatMap(b => [b.start, b.service ? b.start : b.end]);
    t0 = Math.min(now - 1800, ...ts); t1 = Math.max(now + 1800, ...ts);
  }
  const X = t => L + (Math.min(Math.max(t, t0), t1) - t0) / (t1 - t0) * (W - L - 10);
  const colorOf = b => $("#colorby").value === "user" ? userColor(b.user) : stateVar(b.state);
  const out = [], pos = {};
  let y = 26;
  for (let i = 0; i <= 8; i++) {
    const t = t0 + i / 8 * (t1 - t0);
    out.push(sv("text", {class: "axis", x: X(t), y: 14, "text-anchor": "middle", text: fmtT(t)}),
             sv("line", {x1: X(t), x2: X(t), y1: 18, y2: "100%", stroke: "var(--line)"}));
  }
  for (const [lane, rows] of layout(bars, lanes)) {
    const c = S.gpus.find(g => g.index === lane);
    out.push(sv("text", {class: "lane-label", x: 6, y: y + 16, text: lane === "wait" ? "Waiting" : "GPU " + lane}));
    if (c && c.foreign.length) out.push(sv("text", {x: 6, y: y + 29, "font-size": 10, fill: "var(--foreign)", text: `foreign ${c.foreign.length}`}));
    rows.forEach((row, i) => row.forEach(b => {
      const yy = y + i * RH, a = b.start == null ? X(now) + 4 : X(b.start);
      const z = b.start == null ? Math.min(W - 10, X(now) + 220) : Math.max(X(b.end), a + 3);
      pos[b.id] = pos[b.id] || [a, z, yy + RH / 2 - 1];
      const label = "#" + b.id + " " + b.name + (b.service ? " (service)" : "") + (b.start == null ? " · " + (b.reason || b.state) : "");
      const g = sv("g", {class: "bar", on: {mousemove: e => tip(e, b), mouseleave: () => { $("#tip").style.display = "none"; }, click: () => showJob(b.id)}},
        sv("rect", {class: "fill", x: a, y: yy, width: z - a, height: RH - 5, rx: 4, fill: colorOf(b),
                    "fill-opacity": b.est ? .55 : b.forecast && b.state === "queued" ? .75 : 1,
                    stroke: b.forecast ? "var(--text)" : "none", "stroke-opacity": b.forecast ? .55 : null,
                    "stroke-dasharray": b.forecast ? "4 3" : null}),
        b.mode === "reserved" ? sv("rect", {x: a, y: yy, width: z - a, height: RH - 5, rx: 4, fill: "url(#hatch)"}) : null,
        sv("text", {x: a + 5, y: yy + 13, "font-size": 11, fill: "#fff", "pointer-events": "none",
                    text: label.slice(0, Math.max(0, (z - a - 8) / 6))}));
      out.push(g);
    }));
    y += rows.length * RH + 8;
    out.push(sv("line", {x1: 0, x2: W, y1: y - 4, y2: y - 4, stroke: "var(--line)"}));
  }
  for (const b of bars) for (const d of b.deps) if (pos[d] && pos[b.id]) {
    const [, xa, ya] = pos[d], [xb, , yb] = pos[b.id];
    out.push(sv("path", {d: `M${xa},${ya} C${xa + 24},${ya} ${xb - 24},${yb} ${xb},${yb}`, fill: "none", stroke: "var(--muted)", "marker-end": "url(#arr)"}));
  }
  out.push(sv("line", {x1: X(now), x2: X(now), y1: 18, y2: y, stroke: "var(--failed)", "stroke-width": 2}, sv("title", {text: "now"})));
  const svg = $("#gantt");
  svg.setAttribute("height", y + 6); svg.setAttribute("width", W);
  const defs = sv("defs", null,
    sv("pattern", {id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"},
      sv("line", {x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#000", "stroke-opacity": .35, "stroke-width": 2})),
    sv("marker", {id: "arr", markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: "auto"},
      sv("path", {d: "M0,0 L8,4 L0,8z", fill: "var(--muted)"})));
  fill(svg, defs, out);
  fill($("#legend"), STATES.map(s => h("span", null, h("i", {style: {background: `var(--${s})`}}), s)),
    h("span", null, h("i", {style: {background: "repeating-linear-gradient(45deg,#888 0 2px,transparent 2px 5px)"}}), "reserved GPU"),
    h("span", null, h("i", {style: {border: "1px dashed var(--text)"}}), "forecast"),
    h("span", null, h("i", {style: {background: "var(--failed)", width: "2px"}}), "now"));
}
function tip(e, b) {
  const rows = [["job", `#${b.id} ${b.name}`], ["user", b.user], ["state", b.state + (b.reason ? ` (${b.reason})` : "")],
    ["prio", b.prio], ["mode", b.mode], ["GPUs", b.gpus.join(",") || `${b.ngpus}× not chosen yet`],
    ["memory", fmtMem(b.mem_mb) + (b.used ? " · using " + Object.values(b.used).map(fmtMem).join("/") : "")],
    ["cores", b.cpus || "–"], ["start", fmtT(b.start) + (b.forecast && b.state === "queued" ? " (forecast)" : "")],
    ["end", b.service ? "service: runs until stopped" : fmtT(b.end) + (b.forecast ? " (forecast" + (b.est ? ", estimated duration" : "") + ")" : "")],
    ["after", b.deps.join(", ") || "–"]];
  const t = $("#tip");
  fill(t, h("table", null, rows.map(([k, v]) => h("tr", null, h("td", null, h("b", {text: k})), h("td", {text: v})))));
  t.style.display = "block";
  t.style.left = Math.min(e.clientX + 14, innerWidth - 390) + "px"; t.style.top = Math.min(e.clientY + 14, innerHeight - 260) + "px";
}

// ---------------------------------------------------------------- job table + drag
function renderTable() {
  const keep = filtered(), byBar = Object.fromEntries(S.bars.map(b => [b.id, b]));
  const order = {RUNNING: 0, STARTING: 0, ADMITTED: 0, PENDING: 1, HELD: 2, DONE: 3, FAILED: 3, CANCELLED: 3};
  const rows = S.jobs.filter(keep).sort((a, b) => (order[a.state] ?? 3) - (order[b.state] ?? 3) || b.prio - a.prio || a.seq - b.seq || b.id - a.id);
  const trs = rows.map(j => {
    const st = jobState(j), b = byBar[j.id] || {}, drag = !STATIC && QUEUED.has(j.state) && mine(j);
    const mem = j.learning ? h("span", {title: "First run: memory is measured now", text: "learning"})
      : (j.mode === "reserved" && !j.mem_mb ? "whole GPU" : fmtMem(j.mem_mb));
    const tr = h("tr", {class: "row", data: {id: j.id, prio: j.prio}, draggable: drag ? "true" : null},
      h("td", null, drag ? h("span", {class: "grip", title: "Drag to reorder (same priority only)", text: "⠿"}) : null),
      h("td", {text: j.id}), h("td", null, dot(j.user), j.user),
      h("td", {title: j.hidden ? "Command hidden: not your job" : j.cmd.join(" "), text: j.name + (j.service ? " (service)" : "")}),
      h("td", null, h("span", {class: "state", style: {background: stateVar(st)}, text: st})), h("td", {text: j.prio}),
      h("td", {text: j.mode === "reserved" ? "🔒 reserved" : "shareable"}),
      h("td", null, mem, j.peak_mb ? " / " + fmtMem(j.peak_mb) : ""),
      h("td", {text: j.gpus || (j.gpu_ids ? "[" + j.gpu_ids + "]" : j.ngpus + "×")}),
      h("td", {title: j.cpus ? "cores " + j.cpus : "asks for " + j.cores + " cores", text: j.cpus ? j.cpus.split(",").length + " given" : j.cores}),
      h("td", {text: fmtT(j.start_ts || b.start) + (!j.start_ts && b.start ? "*" : "")}),
      h("td", {text: j.service && !j.end_ts ? "service" : fmtT(j.end_ts || b.end) + (!j.end_ts && b.end ? "*" : "")}),
      h("td", {class: "reason", title: j.reason || "", text: j.reason || ""}));
    tr.addEventListener("click", () => showJob(j.id));
    if (drag) {
      tr.addEventListener("dragstart", e => { e.dataTransfer.setData("text/plain", String(j.id)); tr.style.opacity = .4; });
      tr.addEventListener("dragend", () => { tr.style.opacity = 1; });
    }
    tr.addEventListener("dragover", e => { e.preventDefault(); const after = e.offsetY > tr.offsetHeight / 2;
      tr.classList.toggle("drop-after", after); tr.classList.toggle("drop-before", !after); });
    tr.addEventListener("dragleave", () => tr.classList.remove("drop-after", "drop-before"));
    tr.addEventListener("drop", async e => {
      e.preventDefault(); const after = tr.classList.contains("drop-after"); tr.classList.remove("drop-after", "drop-before");
      const id = +e.dataTransfer.getData("text/plain"), other = j.id;
      if (!id || id === other) return;
      try { await api(`/api/job/${id}/move`, after ? {after: other} : {before: other}); toast(`#${id} moved`); refresh(); }
      catch (err) { toast(err.message); }
    });
    return tr;
  });
  fill($("#jobs tbody"), trs.length ? trs : h("tr", null, h("td", {colspan: 13, class: "small emptyrow"}, "No jobs. Queue one with ", h("code", {text: "gpuq python train.py"}))));
}

// ---------------------------------------------------------------- detail panel
async function showJob(id, quiet) {
  openJob = id;
  let d;
  if (STATIC) { d = Object.assign({events: [], log_tail: "(not in a snapshot)"}, S.jobs.find(j => j.id === id)); d.mine = false; }
  else { try { d = await api(`/api/job/${id}`); } catch (e) { if (!quiet) toast(e.message); return; } }
  const p = $("#detail"), st = jobState(d), can = d.mine || (S && S.me.admin);
  if (quiet && p.dataset.id == id) {  // live update: keep inputs, refresh the rest
    $("#d_log", p).textContent = d.log_tail; $("#d_state", p).textContent = st; $("#d_hist", p).textContent = d.events.join("\n"); return;
  }
  p.dataset.id = id;
  const queued = QUEUED.has(d.state), done = ["DONE", "FAILED", "CANCELLED"].includes(d.state);
  const why = t => d.mine ? t : notMineWhy(d);
  const btn = (a, label, title, onlyOwner, cls) => {
    const ok = onlyOwner ? d.mine : can;
    return h("button", {class: cls || null, disabled: !ok, title: ok ? title : notMineWhy(d), text: label, on: {click: () => act(d, a)}});
  };
  const field = (label, tip, input, key) => [h("label", {title: tip, text: label}), input,
    h("button", {disabled: !d.mine, title: d.mine ? "Save" : notMineWhy(d), text: "Set", on: {click: () => saveField(d, key)}})];
  const sel = h("select", {id: "e_mode", disabled: !d.mine}, ["shareable", "reserved"].map(m => h("option", {selected: d.mode === m, text: m})));
  const dl = [["command", d.hidden ? "(hidden: not your job)" : d.cmd.join(" ")], ["folder", d.cwd || "–"],
    ["mode", d.mode + (d.require_idle ? " (waits for idle GPU)" : "")],
    ["GPUs", d.gpus || (d.gpu_ids ? "pinned to " + d.gpu_ids : d.ngpus + " needed")],
    ["memory", (d.learning ? "learning (first run)" : fmtMem(d.mem_mb)) + (d.peak_mb ? " · peak " + fmtMem(d.peak_mb) : "")],
    ["cores", d.cpus || d.cores + (d.cores_flex ? " (flexible)" : "")],
    ["after", [...d.after_ok, ...d.after_any.map(x => x + " (any end)")].join(", ") || "–"],
    ["trigger", d.when_file || d.when_log || "–"], ["attempt", d.attempt + (d.attempt ? " (retried after OOM)" : "")],
    ["times", `queued ${fmtT(d.submit_ts)} · start ${fmtT(d.start_ts)} · end ${d.service && !d.end_ts ? "service" : fmtT(d.end_ts)}`],
    ["note", d.reason || "–"], ["log", d.log || "–"]];
  fill(p,
    h("div", {class: "rowhead"},
      h("div", null, h("h3", {text: `#${d.id} ${d.name}`}), h("span", {class: "state", id: "d_state", style: {background: stateVar(st)}, text: st}),
        h("span", {class: "small"}, " by ", dot(d.user), d.user)),
      h("button", {id: "d_close", title: "Close (Esc)", text: "✕", on: {click: closeJob}})),
    h("div", {class: "actions act"},
      d.state === "PENDING" ? btn("hold", "Hold", "Keep it queued but do not start it") : null,
      d.state === "HELD" ? btn("release", "Release", "Let it start again") : null,
      !done ? btn("cancel", "Cancel…", "Stop it (asks first). Running jobs get SIGTERM, then SIGKILL.", false, "danger") : null,
      done ? btn("retry", "Retry", "Queue a new copy of this job", true) : null),
    queued ? h("div", {class: "edit act"},
      field("Priority", "Higher runs first", h("input", {id: "e_prio", type: "number", value: d.prio, disabled: !d.mine}), "prio"),
      field("GPU pin", "Only these GPUs, e.g. 2,3; empty = any allowed GPU", h("input", {id: "e_gpu", value: d.gpu_ids || "", placeholder: "any", disabled: !d.mine}), "gpu"),
      field("Mode", "shareable: shares a GPU by memory; reserved: GPU alone (timing runs)", sel, "mode"),
      field("Estimate", "Expected duration, for the forecast (e.g. 2h)", h("input", {id: "e_est", placeholder: "e.g. 2h", disabled: !d.mine}), "est")) : null,
    h("dl", null, dl.map(([k, v]) => [h("dt", {text: k}), h("dd", {text: v})])),
    h("h4", {class: "h4", text: "History"}), h("pre", {id: "d_hist", text: d.events.join("\n")}),
    h("h4", {class: "h4", text: "Log (live tail)"}), h("pre", {id: "d_log", text: d.log_tail}));
  p.classList.add("open");
}
function saveField(d, key) {
  const body = {prio: () => ({prio: +$("#e_prio").value}), gpu: () => ({gpu_ids: $("#e_gpu").value || "any"}),
                mode: () => ({mode: $("#e_mode").value}), est: () => ({est: $("#e_est").value})}[key]();
  send(`/api/job/${d.id}/set`, body, "saved");
}
function closeJob() { openJob = null; $("#detail").classList.remove("open"); }
async function send(path, body, ok) { try { await api(path, body); toast(ok); refresh(); } catch (e) { toast(e.message); } }
function ask(text) {
  return new Promise(res => { const d = $("#confirm"); $("#confirmtext").textContent = text; d.showModal();
    $("#confirmyes").onclick = () => { d.close(); res(true); }; $("#confirmno").onclick = () => { d.close(); res(false); }; });
}
async function act(d, a) {
  if (a === "cancel" && !await ask(`Cancel job #${d.id} "${d.name}"?` + (d.state === "RUNNING" ? " It is running: it will be stopped." : ""))) return;
  send(`/api/job/${d.id}/${a}`, a === "cancel" ? {confirm: true} : {}, a === "retry" ? "queued again" : a + " done");
}

// ---------------------------------------------------------------- settings
$("#settingsbtn").addEventListener("click", () => {
  const c = S.config, d = $("#settings");
  $("#s_gpus").value = c.gpus; $("#s_cores").value = c.cores; $("#s_reserve").value = c.reserve || ""; $("#s_head").value = c.headroom || "";
  const ro = !S.me.admin;
  d.querySelectorAll("input").forEach(i => { i.disabled = ro; }); $("#s_save").disabled = ro;
  $("#settingsnote").textContent = ro ? "Only root or the gpuq operators group can change these. You can still see them."
    : "These settings are shared by all users. Each change is logged with your name.";
  d.showModal();
});
$("#s_cancel").addEventListener("click", () => $("#settings").close());
$("#s_save").addEventListener("click", async () => {
  await send("/api/config", {gpus: $("#s_gpus").value, cores: $("#s_cores").value, reserve: $("#s_reserve").value, headroom: $("#s_head").value}, "settings saved");
  $("#settings").close();
});

// ---------------------------------------------------------------- tour
const TOUR = [
  ["#gpusec", "GPUs", "One card per GPU. The bar shows memory: blue = our jobs, light blue = memory kept for jobs that are still growing, red = processes outside gpuq."],
  ["#jobsec", "The queue", "All jobs of all users. Click a row for details, the live log and the actions. Your own jobs have the buttons; other users' jobs are read-only and their commands are hidden."],
  ["#jobsec", "Reorder", "Drag a queued job by its ⠿ handle to change its place within the same priority. To jump ahead of other priorities, open it and change the priority."],
  ["#ganttsec", "The timeline", "One lane per GPU. Solid bars are real; dashed bars are the forecast of the scheduler. Hatched = reserved GPU. The red line is now."]];
function tour(i = 0) {
  document.querySelectorAll(".tour").forEach(e => e.remove());
  document.querySelectorAll(".tour-hl").forEach(e => e.classList.remove("tour-hl"));
  if (i >= TOUR.length) { api("/api/prefs", {tour_seen: true}).catch(() => {}); return; }
  const [selector, title, text] = TOUR[i], el = $(selector); el.classList.add("tour-hl"); el.scrollIntoView({block: "center"});
  const r = el.getBoundingClientRect();
  const box = h("div", {class: "tour"}, h("div", {class: "small", text: `Step ${i + 1} of ${TOUR.length}`}), h("b", {text: title}),
    h("p", {class: "tourtext", text: text}),
    h("div", {class: "actions right"},
      h("button", {title: "Do not show the tour again", text: "Skip", on: {click: () => tour(TOUR.length)}}),
      h("button", {class: "primary", text: i + 1 < TOUR.length ? "Next" : "Done", on: {click: () => tour(i + 1)}})));
  document.body.append(box);
  const bh = box.offsetHeight;  // below the element, else above it, else top right
  const top = r.bottom + bh + 12 < innerHeight ? r.bottom + 12 : r.top - bh - 12 > 60 ? r.top - bh - 12 : 70;
  box.style.top = top + "px";
  box.style.left = (top === 70 ? innerWidth - 360 : Math.max(10, Math.min(r.left + 30, innerWidth - 350))) + "px";
}
$("#tourbtn").addEventListener("click", () => tour(0));

// ---------------------------------------------------------------- wiring
document.querySelectorAll("[data-win]").forEach(b => b.addEventListener("click", () => {
  win = b.dataset.win === "fit" ? "fit" : b.dataset.win.split(",").map(Number); renderGantt(); }));
["search", "mine", "colorby"].forEach(id => $("#" + id).addEventListener("input", () => { renderGantt(); renderTable(); }));
addEventListener("keydown", e => { if (e.key === "Escape") closeJob(); });
addEventListener("resize", () => S && renderGantt());
if (STATIC) document.body.classList.add("static");
refresh().then(() => { const m = location.hash.match(/job=(\d+)/); if (m) showJob(+m[1]); });
if (!STATIC) { setInterval(refresh, 2000); document.addEventListener("visibilitychange", refresh); }
