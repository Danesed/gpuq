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
let S = null, openJob = null, token = "";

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
function userHue(u) {  // stable, well-separated hue per user name
  let x = 2166136261; for (const c of String(u)) { x ^= c.charCodeAt(0); x = Math.imul(x, 16777619) >>> 0; }
  return (x % 12) * 30 + 15;
}
const userColor = u => `hsl(${userHue(u)} 62% 50%)`;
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
  $("#who").title = S.me.mode === "system" ? "System mode: one scheduler for all users of this server" : "Private mode: only your jobs are scheduled";
  const n = st => S.jobs.filter(j => st.includes(j.state)).length;
  fill($("#sum"), h("b", {text: n(["RUNNING", "STARTING", "ADMITTED"])}), " running · ", h("b", {text: n(["PENDING"])}), " queued",
    n(["HELD"]) ? [" · ", h("b", {text: n(["HELD"])}), " held"] : null);
  $("#clock").textContent = (STATIC ? "snapshot " : "updated ") + new Date(S.now * 1000).toLocaleTimeString([], {hour12: false});
  renderCards(); renderGantt(); renderTable();
  if (!STATIC && !S.prefs.tour_seen && !render.toured) { render.toured = true; setTimeout(tour, 400); }
}

// ---------------------------------------------------------------- GPU cards
function renderCards() {
  const k = S.cores;
  $("#coresum").textContent = `CPU: ${k.used} of ${k.pool} cores given to jobs`;
  fill($("#cards"), S.gpus.map(c => {
    const pct = x => (100 * x / Math.max(1, c.total)).toFixed(1) + "%";
    const other = Math.max(0, c.total - c.free - c.ours_used - c.foreign_used);
    const jobs = c.jobs.map(id => {
      const j = S.jobs.find(x => x.id === id) || {user: "?", name: ""}, res = c.reserved_by.includes(id);
      return h("span", {class: "jobchip", title: `#${id} ${j.name} (${j.user})${res ? " · reserved GPU" : ""}`, on: {click: () => showJob(id)}},
        dot(j.user), `#${id} ${String(j.name).split(" ")[0]}${res ? " 🔒" : ""}`);
    });
    return h("div", {class: "card" + (c.allowed ? "" : " off"), title: c.allowed ? null : "Not in the allowed GPU set: gpuq does not use it"},
      h("div", {class: "top"}, h("span", {class: "name", text: `GPU ${c.index}`}),
        h("span", {class: "free", title: `A new job can get ${fmtMem(c.avail)}. Free now: ${fmtMem(c.free)} of ${fmtMem(c.total)}; kept for running jobs that still grow: ${fmtMem(c.reserved)}`},
          h("b", {text: c.allowed ? fmtMem(c.avail) : "not used"}), c.allowed ? " free" : "")),
      h("div", {class: "meter", title: "blue: gpuq jobs · light blue: kept for running jobs that still grow · red: processes outside gpuq · grey: other"},
        h("span", {style: {width: pct(c.ours_used), background: "var(--ours)"}}),
        h("span", {style: {width: pct(c.reserved), background: "var(--res)"}}),
        h("span", {style: {width: pct(c.foreign_used), background: "var(--foreign)"}}),
        h("span", {style: {width: pct(other), background: "var(--blocked)"}})),
      h("div", {class: "jobchips"}, jobs.length ? jobs : h("span", {class: "small", text: "idle"}),
        h("span", {class: "small util", title: "GPU load now", text: `${c.util}%`})),
      c.foreign.map(f => h("div", {class: "foreign", title: "A process that does not use gpuq; gpuq leaves its memory alone", text: `outside gpuq: ${f.user} pid ${f.pid} · ${fmtMem(f.mem)}`})));
  }));
}

// ---------------------------------------------------------------- Gantt
// One lane per GPU: a memory strip (stacked by job, GPU size = full height) and
// the jobs below it, in sub-lanes when they share the GPU. Then one lane for the
// CPU core pool (cores in use over time) and one for jobs with no forecast.
// The window is kept relative to now (view.back / view.ahead, in seconds), so
// it follows the clock between refreshes.
const ZOOM = {"1h": [900, 2700], "6h": [5400, 16200], "24h": [21600, 64800], "3d": [86400, 172800]};
const G = {L: 178, AX: 46, BH: 21, RH: 26, MEM: 22, CPU: 30, GAP: 14};
const STEPS = [300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800];
let view = {back: ZOOM["24h"][0], ahead: ZOOM["24h"][1], preset: "24h"}, hoverId = null, anim = null, geom = null;

function fmtDur(s) {
  s = Math.max(0, Math.round(s / 60));
  if (s < 60) return s + "m";
  if (s < 1440) return Math.floor(s / 60) + "h" + (s % 60 ? " " + (s % 60) + "m" : "");
  return Math.floor(s / 1440) + "d" + (Math.floor(s % 1440 / 60) ? " " + Math.floor(s % 1440 / 60) + "h" : "");
}
const hhmm = t => new Date(t * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", hour12: false});
const dayName = t => new Date(t * 1000).toLocaleDateString([], {weekday: "short", day: "numeric", month: "short"});
const live = b => b.state === "running" || b.state === "starting";
function byUser() { return $("#colorby").value !== "state"; }
function solid(b) { return byUser() ? userColor(b.user) : stateVar(b.state); }
function paint(b) { return byUser() ? `url(#ug${userHue(b.user)})` : `url(#sg-${STATES.includes(b.state) ? b.state : "blocked"})`; }
const MEASURE = {ctx: null, cache: new Map()};
function textW(s, bold) {  // label width in px (canvas measure, cached)
  const key = (bold ? "b" : "n") + s;
  let w = MEASURE.cache.get(key);
  if (w === undefined) {
    if (!MEASURE.ctx) MEASURE.ctx = document.createElement("canvas").getContext("2d");
    MEASURE.ctx.font = `${bold ? 600 : 400} 11.5px ${getComputedStyle(document.body).fontFamily}`;
    if (MEASURE.cache.size > 5000) MEASURE.cache.clear();
    w = MEASURE.ctx.measureText(s).width; MEASURE.cache.set(key, w);
  }
  return w;
}
function fitText(s, px, bold) {  // the longest prefix (with "…") that fits in px
  if (textW(s, bold) <= px) return s;
  let lo = 0, hi = s.length;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (textW(s.slice(0, m) + "…", bold) <= px) lo = m; else hi = m - 1; }
  return lo ? s.slice(0, lo) + "…" : "";
}
function coresOf(b) { return b.cpus ? String(b.cpus).split(",").filter(Boolean).length : 0; }
function memOn(b, c) { return b.mode === "reserved" && !b.mem_mb ? (c ? c.total : 0) : +b.mem_mb || 0; }

function rowsOf(list) {  // first fit: a bar goes in the first sub-lane where it fits
  const rows = [];
  list.slice().sort((a, b) => a.start - b.start || a.id - b.id).forEach(b => {
    const r = rows.find(r => r[r.length - 1].end <= b.start + 1); r ? r.push(b) : rows.push([b]);
  });
  return rows;
}

function ticks(t0, t1, px) {
  const step = STEPS.find(s => s / (t1 - t0) * px >= 92) || STEPS[STEPS.length - 1];
  const off = new Date(t0 * 1000).getTimezoneOffset() * 60, out = [];
  for (let t = Math.ceil((t0 - off) / step) * step + off; t <= t1; t += step) out.push(t);
  return [out, step];
}

function renderGantt() {
  const wrap = $("#ganttwrap"), svg = $("#gantt"), now = S.now;
  const keep = filtered(), byId = Object.fromEntries(S.jobs.map(j => [j.id, j]));
  const all = S.bars.filter(b => keep(byId[b.id] || b));
  const W = Math.max(720, wrap.clientWidth), L = G.L, R = W - 14;
  const t0 = now - view.back, t1 = now + view.ahead, span = t1 - t0;
  const X = t => L + (Math.min(Math.max(t, t0), t1) - t0) / span * (R - L);
  const endOf = b => b.service && live(b) ? t1 : b.end;
  const inWin = b => b.start != null && b.start < t1 && endOf(b) > t0;
  const placed = all.filter(inWin), waiting = all.filter(b => b.start == null);
  const cards = S.gpus.filter(c => c.allowed || placed.some(b => b.gpus.includes(c.index)));
  const out = [], over = [], pos = {}, hues = new Set();
  geom = {t0, t1, L, R, W};

  // axis, past shade, grid
  const [ts, step] = ticks(t0, t1, R - L);
  let y = G.AX;
  out.push(sv("rect", {x: L, y: G.AX - 8, width: Math.max(0, X(now) - L), height: 99999, fill: "var(--past)"}));
  for (const t of ts) {
    const d = new Date(t * 1000), midnight = d.getHours() === 0 && d.getMinutes() === 0;
    out.push(sv("line", {x1: X(t), x2: X(t), y1: G.AX - 10, y2: 99999, class: midnight ? "g-grid2" : "g-grid"}));
    if (Math.abs(X(t) - X(now)) > 46) out.push(sv("text", {class: midnight ? "g-day" : "g-tick", x: X(t), y: G.AX - 16, "text-anchor": "middle",
                         text: midnight || step >= 86400 ? dayName(t) : hhmm(t)}));
  }
  out.push(sv("text", {class: "g-day", x: L, y: 14, text: dayName(t0)}));
  out.push(sv("text", {class: "g-sub", x: R, y: 14, "text-anchor": "end", text: `window ${fmtDur(span)} · ${hhmm(t0)} → ${hhmm(t1)}`}));

  const laneBg = (h, i) => out.push(sv("rect", {x: 0, y: y - 6, width: W, height: h + 12, fill: i % 2 ? "var(--lane)" : "none"}));
  const head = (title, sub, meter) => {
    out.push(sv("text", {class: "g-lane", x: 12, y: y + 14, text: title}));
    sub.forEach((s, i) => out.push(sv("text", {class: "g-sub", x: 12, y: y + 30 + i * 14, text: s})));
    if (meter) {  // [[fraction, colour], ...] as a small bar under the title
      const mx = 12, mw = L - 34, my = y + 33 + (sub.length - 1) * 14 + 4;
      out.push(sv("rect", {x: mx, y: my, width: mw, height: 5, rx: 2.5, fill: "var(--track)"}));
      let a = mx;
      for (const [f, col] of meter) { const w = Math.max(0, Math.min(f, 1)) * mw; out.push(sv("rect", {x: a, y: my, width: w, height: 5, fill: col})); a += w; }
    }
  };

  // a strip of stacked areas over time: items [bar, amount]; cap = full height
  function strip(items, cap, yy, hh, extra) {
    out.push(sv("rect", {x: L, y: yy, width: R - L, height: hh, rx: 4, fill: "var(--track)"}));
    const pts = [...new Set([t0, t1, ...items.flatMap(([b]) => [b.start, endOf(b)]).filter(t => t > t0 && t < t1)])].sort((a, b) => a - b);
    for (let i = 0; i + 1 < pts.length; i++) {
      const a = pts[i], z = pts[i + 1];
      let base = 0;
      for (const [b, amount] of items) {
        if (!(b.start <= a && endOf(b) >= z) || !amount) continue;
        const h = Math.min(hh - base, amount / Math.max(cap, 1) * hh);
        if (h <= 0) break;
        out.push(sv("rect", {x: X(a), y: yy + hh - base - h, width: Math.max(0.5, X(z) - X(a)), height: h, fill: solid(b),
                             "fill-opacity": a >= now - 1 && !live(b) ? .38 : live(b) && a >= now - 1 ? .6 : .85}));
        base += h;
      }
    }
    if (extra) extra();
  }

  function bar(b, yy) {
    const a = X(b.start), z = Math.max(X(endOf(b)), a + 4), w = z - a, run = live(b);
    if (byUser()) hues.add(userHue(b.user));
    const g = sv("g", {class: "bar " + b.state, data: {id: b.id}});
    const done = ["done", "failed", "cancelled"].includes(b.state), queued = !run && !done;
    g.append(sv("rect", {class: "base" + (run ? " remain" : ""), x: a, y: yy, width: w, height: G.BH, rx: 6,
      fill: b.state === "cancelled" ? "var(--cancelled)" : paint(b),
      "fill-opacity": run ? .34 : queued ? .2 : b.state === "cancelled" ? .35 : .5,
      stroke: b.state === "failed" ? "var(--failed)" : queued ? solid(b) : "none", "stroke-width": b.state === "failed" ? 1.6 : 1.2,
      "stroke-dasharray": queued ? "4 3" : null}));
    if (run) {
      const p = Math.max(X(Math.min(now, endOf(b))) - a, 0);
      g.append(sv("rect", {x: a, y: yy, width: Math.min(p, w), height: G.BH, rx: 6, fill: paint(b)}));
      if (p > 3 && p < w - 2) g.append(sv("rect", {x: a + p - 2, y: yy, width: 2, height: G.BH, fill: "#fff", "fill-opacity": .75}));
    }
    if (b.mode === "reserved") g.append(sv("rect", {x: a, y: yy, width: w, height: G.BH, rx: 6, fill: "url(#hatch)"}));
    if (b.service && run) g.append(sv("text", {class: "g-lbl", x: z - 4, y: yy + 15, "text-anchor": "end", text: "∞"}));
    // label: name first, then owner and the time that matters for this state
    const room = w - 14;
    if (room >= 14) {
      const gone = Math.max(0, now - b.start), dur = endOf(b) - b.start;
      const when = run ? (b.service ? "service" : `ends ${hhmm(b.end)} · ${Math.min(99, Math.round(100 * gone / Math.max(dur, 1)))}%`)
        : queued ? `starts ${hhmm(b.start)}` : b.state === "failed" ? "failed" : fmtDur(dur);
      const main = (b.state === "failed" ? "✕ " : "") + (b.mode === "reserved" ? "🔒 " : "") + `#${b.id} ${b.name}`;
      const rest = ` · ${b.user} · ${when}`;
      const label = cls => {
        let nm = fitText(main, room, true);
        if (nm.length < String(b.id).length + 3) nm = textW(`#${b.id}`, true) <= room ? `#${b.id}` : "";
        const t = sv("text", {class: cls, x: a + 7, y: yy + 15}, sv("tspan", {class: "nm", text: nm}));
        const left = room - textW(main, true);
        if (left > 36) t.append(sv("tspan", {class: "dim", text: fitText(rest, left, false)}));
        return t;
      };
      if (run) {  // white on the part done so far, dark on the rest
        const p = Math.min(Math.max(X(Math.min(now, endOf(b))) - a, 0), w), cid = `pc${b.id}-${Math.round(yy)}`;
        g.append(sv("clipPath", {id: cid + "a"}, sv("rect", {x: a, y: yy, width: p, height: G.BH})),
                 sv("clipPath", {id: cid + "b"}, sv("rect", {x: a + p, y: yy, width: Math.max(0, w - p), height: G.BH})));
        g.append(build(label("g-lbl on"), {"clip-path": `url(#${cid}a)`}, []), build(label("g-lbl"), {"clip-path": `url(#${cid}b)`}, []));
      } else g.append(label("g-lbl"));
    }
    g.addEventListener("mouseenter", e => hover(b, e));
    g.addEventListener("mousemove", e => moveTip(e));
    g.addEventListener("mouseleave", () => hover(null));
    g.addEventListener("click", () => showJob(b.id));
    over.push(g);
    pos[b.id] = pos[b.id] || [a, z, yy + G.BH / 2];
  }

  // GPU lanes
  cards.forEach((c, li) => {
    const mine = placed.filter(b => b.gpus.includes(c.index)), rows = rowsOf(mine);
    const h = G.MEM + 8 + Math.max(1, rows.length) * G.RH;
    laneBg(Math.max(h, 64), li);
    const used = c.total - c.free, fm = c.foreign_used;
    head(`GPU ${c.index}`, [`${fmtMem(used)} / ${fmtMem(c.total)} · util ${c.util}%` + (c.allowed ? "" : " · not shared")],
         [[c.ours_used / c.total, "var(--ours)"], [fm / c.total, "var(--foreign)"], [Math.max(0, used - c.ours_used - fm) / c.total, "var(--blocked)"]]);
    if (fm) out.push(sv("text", {class: "g-sub g-foreign", x: 12, y: y + 58, text: `foreign ${fmtMem(fm)} (${c.foreign.length} proc)`}));
    strip(mine.map(b => [b, memOn(b, c)]), c.total, y, G.MEM, () => {
      if (fm) out.push(sv("rect", {x: X(now), y: y, width: R - X(now), height: fm / c.total * G.MEM, fill: "url(#fhatch)"}));
    });
    // idle gaps: no job of ours on this GPU
    const busy = mine.map(b => [Math.max(b.start, t0), Math.min(endOf(b), t1)]).sort((p, q) => p[0] - q[0]);
    let cur = t0;
    const gaps = [];
    for (const [a, z] of busy) { if (a > cur) gaps.push([cur, a]); cur = Math.max(cur, z); }
    if (cur < t1) gaps.push([cur, t1]);
    const by = y + G.MEM + 8;
    for (const [a, z] of gaps) {
      const xa = X(a) + 2, xz = X(z) - 2;
      if (xz - xa < 46 || z - a < 900) continue;
      out.push(sv("rect", {class: "g-idle", x: xa, y: by, width: xz - xa, height: G.BH, rx: 6}));
      if (xz - xa > 70) out.push(sv("text", {class: "g-idletext", x: (xa + xz) / 2, y: by + 14.5, "text-anchor": "middle",
        text: (z >= t1 - 1 && a >= now ? `idle from ${hhmm(a)}` : `idle ${fmtDur(z - a)}`)}));
    }
    rows.forEach((row, i) => row.forEach(b => bar(b, by + i * G.RH)));
    y += Math.max(h, 64) + G.GAP;
  });

  // CPU core pool
  const k = S.cores;
  laneBg(G.CPU + 22, cards.length);
  head("CPU cores", [`${k.used} given / ${k.pool} in pool`], [[k.used / Math.max(1, k.pool), "var(--accent)"]]);
  const seen = new Set();
  strip(placed.filter(b => !seen.has(b.id) && seen.add(b.id)).map(b => [b, coresOf(b)]), k.pool, y, G.CPU);
  y += G.CPU + 22 + G.GAP;
  const yNow = y - G.GAP + 4;

  // jobs with no forecast: pills, several per line
  if (waiting.length) {
    let px = L, py = y, lines = 1;
    const pills = waiting.map(b => {
      const tag = {held: "held", trigger: "waits for trigger"}[b.state] || b.reason || "blocked";
      const text = `#${b.id} ${b.name} · ${b.user} · ${tag}`, w = Math.min(360, 30 + textW(text, false));
      if (px + w > R && px > L) { px = L; py += G.RH; lines++; }
      const p = [b, px, py, w, text]; px += w + 6; return p;
    });
    laneBg(lines * G.RH + 6, cards.length + 1);
    head("Waiting", [`${waiting.length} job${waiting.length > 1 ? "s" : ""}, no forecast`]);
    for (const [b, x0, y0, w, text] of pills) {
      if (byUser()) hues.add(userHue(b.user));
      const g = sv("g", {class: "bar " + b.state, data: {id: b.id}},
        sv("rect", {class: "base", x: x0, y: y0, width: w, height: G.BH, rx: 10.5, fill: paint(b), "fill-opacity": .18,
                    stroke: b.state === "held" ? "var(--held)" : solid(b), "stroke-dasharray": "2 3"}),
        sv("circle", {cx: x0 + 10, cy: y0 + G.BH / 2, r: 3.5, fill: b.state === "held" ? "var(--held)" : b.state === "trigger" ? "var(--trigger)" : "var(--blocked)"}),
        sv("text", {class: "g-lbl", x: x0 + 19, y: y0 + 15, text: fitText(text, w - 27, false)}));
      g.addEventListener("mouseenter", e => hover(b, e));
      g.addEventListener("mousemove", e => moveTip(e));
      g.addEventListener("mouseleave", () => hover(null));
      g.addEventListener("click", () => showJob(b.id));
      over.push(g);
      pos[b.id] = pos[b.id] || [x0, x0 + w, y0 + G.BH / 2];
    }
    y += lines * G.RH + 6 + G.GAP;
  }
  // now: under the bars (a running bar shows it as a white tick), its pill on top
  const xn = X(now), showNow = now >= t0 && now <= t1;
  if (showNow) out.push(sv("line", {class: "g-now", x1: xn, x2: xn, y1: G.AX - 6, y2: yNow}));
  out.push(...over);

  // dependencies: from the end of the earlier job to the start of the later one
  for (const b of all) for (const d of b.deps) if (pos[d] && pos[b.id]) {
    const [, xa, ya] = pos[d], [xb, , yb] = pos[b.id], dx = Math.max(24, Math.abs(xb - xa) / 2);
    out.push(sv("path", {class: "dep", data: {a: d, b: b.id}, d: `M${xa},${ya} C${xa + dx},${ya} ${xb - dx},${yb} ${xb - 2},${yb}`,
                         fill: "none", stroke: "var(--muted)", "stroke-width": 1.2, "marker-end": "url(#arr)"}));
  }

  // now
  if (showNow) {
    const pw = textW("now " + hhmm(now), true) + 18;
    out.push(sv("rect", {x: xn - pw / 2, y: 20, width: pw, height: 18, rx: 9, fill: "var(--now)"}));
    out.push(sv("text", {class: "g-nowtext", x: xn, y: 33, "text-anchor": "middle", text: "now " + hhmm(now)}));
  }

  const defs = sv("defs", null,
    [...hues].map(hh => sv("linearGradient", {id: "ug" + hh, x1: 0, y1: 0, x2: 0, y2: 1},
      sv("stop", {offset: 0, "stop-color": `hsl(${hh} 78% 62%)`}), sv("stop", {offset: 1, "stop-color": `hsl(${hh} 66% 46%)`}))),
    STATES.map(s => sv("linearGradient", {id: "sg-" + s, x1: 0, y1: 0, x2: 0, y2: 1},
      sv("stop", {offset: 0, "stop-color": `var(--${s})`}), sv("stop", {offset: 1, "stop-color": `var(--${s})`, "stop-opacity": .78}))),
    sv("pattern", {id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"},
      sv("line", {x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#000", "stroke-opacity": .28, "stroke-width": 2})),
    sv("pattern", {id: "fhatch", width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(-45)"},
      sv("rect", {width: 5, height: 5, fill: "var(--foreign)", "fill-opacity": .25}),
      sv("line", {x1: 0, y1: 0, x2: 0, y2: 5, stroke: "var(--foreign)", "stroke-width": 1.6})),
    sv("marker", {id: "arr", markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: "auto"},
      sv("path", {d: "M0,0 L8,4 L0,8z", fill: "var(--muted)"})));
  svg.setAttribute("height", y); svg.setAttribute("width", W);
  fill(svg, defs, out);
  if (hoverId != null) mark(hoverId);
  renderLegend(all);
  document.querySelectorAll("[data-win]").forEach(x => x.classList.toggle("on", x.dataset.win === view.preset));
}

function renderLegend(bars) {
  const keys = [["run", "running"], ["fc", "planned"], ["done", "finished"], ["fail", "failed"], ["now", "now"]];
  const users = [...new Set(bars.map(b => b.user))].sort((a, b) => (b === S.me.user) - (a === S.me.user) || a.localeCompare(b));
  fill($("#legend"),
    byUser() ? users.map(u => h("span", {class: "lu"}, dot(u), u + (u === S.me.user ? " (you)" : "")))
      : STATES.map(s => h("span", null, h("i", {style: {background: `var(--${s})`}}), s)),
    h("span", {class: "lsep"}), keys.map(([k, t]) => h("span", null, h("i", {class: "lk " + k}), t)));
}

function related(id) {
  const ids = new Set([id]), b = S.bars.find(x => x.id === id);
  if (b) b.deps.forEach(d => ids.add(d));
  S.bars.forEach(x => { if (x.deps.includes(id)) ids.add(x.id); });
  return ids;
}
function mark(id) {
  const svg = $("#gantt"), ids = id == null ? null : related(id);
  svg.classList.toggle("hovering", id != null);
  svg.querySelectorAll(".bar").forEach(g => g.classList.toggle("hl", !!ids && ids.has(+g.dataset.id)));
  svg.querySelectorAll(".dep").forEach(p => p.classList.toggle("hl", !!ids && (+p.dataset.a === id || +p.dataset.b === id)));
}
function hover(b, e) {
  hoverId = b ? b.id : null;
  mark(hoverId);
  if (!b) { $("#tip").style.display = "none"; return; }
  tip(b); moveTip(e);
}
function moveTip(e) {
  const t = $("#tip");
  if (t.style.display !== "block") return;
  const r = t.getBoundingClientRect();
  t.style.left = Math.max(8, Math.min(e.clientX + 16, innerWidth - r.width - 12)) + "px";
  t.style.top = (e.clientY + 18 + r.height < innerHeight ? e.clientY + 18 : Math.max(8, e.clientY - r.height - 14)) + "px";
}
function tip(b) {
  const now = S.now, run = live(b), c = S.gpus.find(g => b.gpus.includes(g.index));
  const mem = memOn(b, c), pct = c && mem ? ` (${Math.round(100 * mem / c.total)}% of GPU ${c.index})` : "";
  const fc = b.forecast && b.state === "queued" ? " · forecast" : "";
  const rows = [
    ["user", b.user], ["GPUs", b.gpus.join(", ") || `${b.ngpus} needed, not chosen yet`],
    ["memory", (b.mode === "reserved" && !b.mem_mb ? "whole GPU" : fmtMem(b.mem_mb) + " per GPU" + pct)
      + (b.used && Object.keys(b.used).length ? " · using " + Object.values(b.used).map(fmtMem).join(" / ") : "")],
    ["cores", b.cpus ? `${coresOf(b)} (${b.cpus})` : "–"], ["mode", b.mode + " · prio " + b.prio],
    ["start", b.start == null ? "–" : `${fmtT(b.start)}${fc}` + (b.start > now ? ` (in ${fmtDur(b.start - now)})` : "")],
    ["end", b.service ? "service: runs until stopped" : b.end == null ? "–"
      : `${fmtT(b.end)}${b.forecast ? " · forecast" + (b.est ? " (estimated duration)" : "") : ""}` + (b.end > now ? ` (in ${fmtDur(b.end - now)})` : "")],
    ["duration", b.start != null && b.end != null && !b.service ? fmtDur(b.end - b.start) + (run ? ` · ${Math.round(100 * Math.min(1, (now - b.start) / Math.max(1, b.end - b.start)))}% done` : "") : "–"],
    ["after", b.deps.join(", ") || "–"], ["note", b.reason || "–"]];
  fill($("#tip"),
    h("div", {class: "tiphead"}, dot(b.user), h("b", {text: `#${b.id} ${b.name}`}),
      h("span", {class: "state", style: {background: stateVar(b.state)}, text: b.state})),
    h("table", null, rows.filter(([k, v]) => v !== "–" || ["start", "end"].includes(k)).map(([k, v]) =>
      h("tr", null, h("td", {class: "tk", text: k}), h("td", {text: v})))),
    h("div", {class: "small", text: "click for details"}));
  $("#tip").style.display = "block";
}

// zoom and pan: buttons, ctrl+wheel (zoom at the pointer), shift+wheel or drag (pan)
function setView(back, ahead, preset, animate) {
  const span = Math.min(14 * 86400, Math.max(600, back + ahead)), c = (back - ahead) / 2;
  back = span / 2 + c; ahead = span / 2 - c;
  const from = {back: view.back, ahead: view.ahead};
  view = {back, ahead, preset: preset || null};
  if (anim) cancelAnimationFrame(anim);
  if (!animate || matchMedia("(prefers-reduced-motion: reduce)").matches) { renderGantt(); return; }
  const t0 = performance.now(), to = {back, ahead};
  const stepFn = t => {
    const p = Math.min(1, (t - t0) / 240), e = 1 - Math.pow(1 - p, 3);
    view.back = from.back + (to.back - from.back) * e; view.ahead = from.ahead + (to.ahead - from.ahead) * e;
    renderGantt();
    anim = p < 1 ? requestAnimationFrame(stepFn) : null;
  };
  anim = requestAnimationFrame(stepFn);
}
function fitView() {
  const keep = filtered(), byId = Object.fromEntries(S.jobs.map(j => [j.id, j]));
  const ts = S.bars.filter(b => b.start != null && keep(byId[b.id] || b)).flatMap(b => [b.start, b.service ? b.start : b.end]);
  const a = Math.min(S.now - 1800, ...ts), z = Math.max(S.now + 1800, ...ts), pad = (z - a) * .03;
  return [S.now - a + pad, z - S.now + pad];
}
(function wireZoom() {
  const wrap = $("#ganttwrap");
  document.querySelectorAll("[data-win]").forEach(b => b.addEventListener("click", () => {
    const w = b.dataset.win, [bk, ah] = w === "fit" ? fitView() : ZOOM[w];
    setView(bk, ah, w, true);
  }));
  wrap.addEventListener("wheel", e => {
    if (!S || !geom) return;
    const span = view.back + view.ahead, spp = span / (geom.R - geom.L);
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      const r = wrap.getBoundingClientRect(), f = Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * .006);
      const at = Math.min(Math.max((e.clientX - r.left - geom.L) / (geom.R - geom.L), 0), 1);
      const tc = -view.back + at * span, ns = Math.min(14 * 86400, Math.max(600, span * f));
      setView(-(tc - at * ns), tc + (1 - at) * ns, null, false);
    } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      e.preventDefault();
      const d = (e.shiftKey ? e.deltaY : e.deltaX) * spp;
      setView(view.back - d, view.ahead + d, null, false);
    }
  }, {passive: false});
  let drag = null;
  wrap.addEventListener("pointerdown", e => {
    if (e.button !== 0 || e.target.closest(".bar")) return;
    drag = {x: e.clientX, back: view.back, ahead: view.ahead}; wrap.classList.add("dragging"); wrap.setPointerCapture(e.pointerId);
  });
  wrap.addEventListener("pointermove", e => {
    if (!drag || !geom) return;
    const d = (e.clientX - drag.x) * (drag.back + drag.ahead) / (geom.R - geom.L);
    if (!anim) anim = requestAnimationFrame(() => { anim = null; setView(drag ? drag.back + d : view.back, drag ? drag.ahead - d : view.ahead, null, false); });
  });
  const end = () => { drag = null; wrap.classList.remove("dragging"); };
  wrap.addEventListener("pointerup", end); wrap.addEventListener("pointercancel", end);
  wrap.addEventListener("dblclick", e => { if (!e.target.closest(".bar")) setView(...ZOOM["24h"], "24h", true); });
})();

// ---------------------------------------------------------------- job table + drag
const RECENT = 5;  // finished jobs shown before "show all"
let showAll = false;
function endKind(b) {  // how the end of a bar is known (the same rule as the terminal views)
  if (b.service && (live(b) || b.state === "queued")) return "service";
  if (live(b) && (b.end_src === "over" || b.end_src === "default" || b.reason === "over estimate")) return "unknown";
  return b.end_src === "history" || b.end_src === "default" || (b.end_src == null && b.est) ? "estimate" : "known";
}
function waits(reason) {  // the scheduler's reason, as a person would say it
  const [kind, what] = String(reason).split(": ");
  if (kind === "wait" && /^after(-any)? /.test(what || "")) return "after #" + what.split(" ")[1];
  if (kind === "wait" && /^behind starving job /.test(what || "")) return `behind #${what.split(" ")[3]}, which has waited long`;
  if (kind === "wait") return "waits for " + (what === "GPU free" || what === "GPU" ? "a free GPU" : what);
  if (kind === "trigger") return "waits for a " + what;
  return reason;
}
function infoText(j, b, now) {  // what a user wants to know next about a job
  const st = jobState(j), bits = [], today = new Date(now * 1000).toDateString();
  const tm = t => new Date(t * 1000).toDateString() === today ? hhmm(t) : fmtT(t);
  if ((st === "running" || st === "starting") && b.start != null && live(b)) {
    const k = endKind(b);
    bits.push(k === "unknown" ? "ends ?" : k === "service" ? "service (no end)" : `ends ${k === "estimate" ? "~" : ""}${tm(b.end)} (in ${fmtDur(b.end - now)})`);
  } else if (st === "queued" || st === "trigger") {
    if (b.state === "queued" && b.start) bits.push("starts ~" + tm(b.start));
    if (j.reason) bits.push(waits(j.reason));
  } else if (st === "held") bits.push(String(j.reason || "").startsWith("held: ") ? j.reason : "held");
  else if (st === "done") bits.push("ended " + tm(j.end_ts));
  else if (st === "failed") bits.push(j.reason || "failed");
  return bits.join(" · ");
}
// ---------------------------------------------------------------- changing queued jobs
const picked = new Set();  // ids ticked in the table
const unfolded = new Set();  // groups shown one line per job (the ids of their jobs)
const canEdit = j => !STATIC && QUEUED.has(j.state) && mine(j);
function gpuChoices(n) {  // "any", and every set of n allowed GPUs
  const sets = (k, from) => k === 0 ? [[]] : from.flatMap((g, i) => sets(k - 1, from.slice(i + 1)).map(r => [g, ...r]));
  return ["any", ...sets(n, S.gpus.filter(c => c.allowed).map(c => c.index)).slice(0, 40).map(r => r.join(","))];
}
function gpuSelect(value, n, first, onpick) {
  const opts = gpuChoices(n);
  if (value && !opts.includes(value)) opts.push(value);
  return h("select", {class: "cell", title: "Run it only on this GPU", on: {click: e => e.stopPropagation(),
    change: e => { const v = e.target.value; e.target.blur(); if (first) e.target.value = ""; if (v) onpick(v); }}},
    first ? h("option", {value: "", text: first}) : null, opts.map(o => h("option", {value: o, selected: o === value, text: o})));
}
function prioInput(value, onpick) {  // the arrows, or a number and Enter
  return h("input", {class: "cell", type: "number", step: 1, value: value, placeholder: "–", title: "Priority: higher runs first", on: {
    click: e => e.stopPropagation(), keydown: e => { if (e.key === "Enter") e.target.blur(); }, blur: () => refresh(),
    change: e => { if (/^-?\d+$/.test(e.target.value)) onpick(+e.target.value); }}});
}
async function changeJobs(ids, action, body, text) {  // then say what it means for the first one
  try { await api(`/api/jobs/${action}`, {ids: ids, ...body}); } catch (e) { toast(e.message); refresh(); return; }
  await refresh();
  const j = S.jobs.find(x => x.id === ids[0]), b = S.bars.find(x => x.id === ids[0]) || {};
  toast((ids.length > 1 ? ids.length + " jobs" : "#" + ids[0]) + " " + text + (ids.length === 1 && j ? " · " + infoText(j, b, S.now) : ""));
}
function renderBulk() {
  const jobs = S.jobs.filter(j => picked.has(j.id) && canEdit(j)), ids = jobs.map(j => j.id), box = $("#bulk");
  for (const id of [...picked]) if (!ids.includes(id)) picked.delete(id);
  if (box.dataset.ids === ids.join() && ids.length) return;  // keep a control that is in use
  box.dataset.ids = ids.join();
  if (!ids.length) { fill(box); return; }
  const n = ids.length + (ids.length > 1 ? " jobs" : " job");
  const btn = (text, title, fn, cls) => h("button", {class: cls || null, title: title, text: text, on: {click: fn}});
  fill(box, h("b", {text: n + " selected"}),
    h("label", null, "GPU ", gpuSelect(null, Math.max(...jobs.map(j => j.ngpus)), "choose…", v => changeJobs(ids, "set", {gpu_ids: v}, "GPU " + v))),
    h("label", null, "Priority ", prioInput("", v => changeJobs(ids, "set", {prio: v}, "priority " + v))),
    btn("Move first", "Ahead of your other queued jobs", () => changeJobs(ids, "move", {first: true}, "moved first")),
    btn("Move last", "Behind your other queued jobs", () => changeJobs(ids, "move", {last: true}, "moved last")),
    jobs.some(j => j.state === "PENDING") ? btn("Hold", "Keep them queued but do not start them", () => changeJobs(jobs.filter(j => j.state === "PENDING").map(j => j.id), "hold", {}, "held")) : null,
    jobs.some(j => j.state === "HELD") ? btn("Release", "Let them start again", () => changeJobs(jobs.filter(j => j.state === "HELD").map(j => j.id), "release", {}, "released")) : null,
    btn("Cancel…", "Asks first", async () => { if (await ask(`Cancel ${n}? ` + ids.map(i => "#" + i).join(" "))) changeJobs(ids, "cancel", {confirm: true}, "cancelled"); }, "danger"),
    btn("Clear", "Select nothing", () => { picked.clear(); renderTable(); }));
}

function renderTable() {
  renderBulk();
  const used = document.activeElement;  // never pull a cell away while it is being changed
  if (used && used.classList.contains("cell") && $("#jobs").contains(used)) return;
  const keep = filtered(), byBar = Object.fromEntries(S.bars.map(b => [b.id, b]));
  const order = {RUNNING: 0, STARTING: 0, ADMITTED: 0, PENDING: 1, HELD: 2, DONE: 3, FAILED: 3, CANCELLED: 3};
  const all = S.jobs.filter(keep).sort((a, b) => (order[a.state] ?? 3) - (order[b.state] ?? 3)
    || (order[a.state] === 3 ? (b.end_ts || 0) - (a.end_ts || 0) : b.prio - a.prio || a.seq - b.seq) || b.id - a.id);
  const searching = $("#search").value.trim() !== "";
  const active = all.filter(j => order[j.state] !== 3), done = all.filter(j => order[j.state] === 3);
  const rows = showAll || searching ? all : active.concat(done.filter(j => j.state !== "CANCELLED").slice(0, RECENT));
  const hidden = all.length - rows.length;
  // Similar queued jobs share a line (S.groups, made by view.fold): its controls act on all of them.
  const groups = searching ? [] : S.groups || [], lead = new Map(groups.map(g => [g.ids[0], g]));
  const folded = new Set(groups.filter(g => !g.ids.some(i => unfolded.has(i))).flatMap(g => g.ids));
  const toggle = g => h("button", {class: "link fold", title: folded.has(g.ids[0]) ? "Show each job on its line" : "Show them on one line",
    text: `${g.ids.length} jobs ${folded.has(g.ids[0]) ? "▸" : "▾"}`, on: {click: e => { e.stopPropagation();
      const open = folded.has(g.ids[0]); g.ids.forEach(i => unfolded[open ? "add" : "delete"](i)); renderTable(); }}});
  const trs = rows.filter(j => !folded.has(j.id) || lead.has(j.id)).map(j => {
    const g = lead.get(j.id), one = !folded.has(j.id), ids = one ? [j.id] : g.ids;
    const st = jobState(j), b = byBar[j.id] || {}, drag = canEdit(j), fin = order[j.state] === 3;
    const asked = j.mode === "reserved" && !j.mem_mb ? "whole GPU" : fmtMem(j.mem_mb);
    const used = Math.max(0, ...Object.values(j.used || {})) || j.peak_mb || 0;
    const mem = fin && !j.start_ts ? "–" : j.learning ? h("span", {title: "First run: its memory is measured now", text: "learning"})
      : h("span", {title: used ? "used / asked" : "asked", text: used && j.mem_mb ? (used / 1024).toFixed(1) + " / " + asked : asked});
    const gpu = j.gpus || (fin ? "–" : j.gpu_ids ? "[" + j.gpu_ids + "]" : j.ngpus > 1 ? j.ngpus + " GPUs" : "any");
    const time = j.start_ts ? fmtDur((j.end_ts || S.now) - j.start_ts) : "–";
    const tr = h("tr", {class: "row" + (fin ? " fin" : "") + (mine(j) ? " mine" : ""), data: {id: j.id, prio: j.prio}, draggable: drag ? "true" : null},
      h("td", null, drag ? [h("span", {class: "grip", title: "Drag to reorder. It takes the priority of its new place", text: "⠿"}),
        h("input", {type: "checkbox", title: "Select, to change several jobs together", on: {click: e => { e.stopPropagation();
          ids.forEach(i => picked[e.target.checked ? "add" : "delete"](i)); renderBulk(); }}})] : null),
      h("td", {class: "num", text: one ? j.id : g.text}),
      h("td", null, h("span", {class: "state", style: {background: stateVar(st)}, text: st})),
      h("td", {class: "jname", title: j.hidden ? "Command hidden: not your job" : j.cmd.join(" "), text: (one ? j.name : g.name) + (j.service ? " (service)" : "")}, g ? toggle(g) : null),
      h("td", null, dot(j.user), j.user),
      h("td", {title: j.cpus ? "cores " + j.cpus : "asks for " + j.cores + " cores", text: drag ? null : gpu + (j.mode === "reserved" ? " 🔒" : "")},
        drag ? [gpuSelect(j.gpu_ids || "any", j.ngpus, null, v => changeJobs(ids, "set", {gpu_ids: v}, "GPU " + v)), j.mode === "reserved" ? " 🔒" : ""] : null),
      h("td", {class: "num"}, drag ? prioInput(j.prio, v => changeJobs(ids, "set", {prio: v}, "priority " + v)) : fin ? "–" : j.prio),
      h("td", null, mem), h("td", {text: time}),
      h("td", {class: "reason" + (st === "failed" ? " bad" : ""), title: j.reason || "", text: infoText(j, b, S.now)}));
    if (drag) $("input[type=checkbox]", tr).checked = ids.every(i => picked.has(i));
    tr.addEventListener("click", () => showJob(j.id));
    if (drag) {
      tr.addEventListener("dragstart", e => { e.dataTransfer.setData("text/plain", ids.join()); tr.style.opacity = .4; });
      tr.addEventListener("dragend", () => { tr.style.opacity = 1; });
    }
    tr.addEventListener("dragover", e => { e.preventDefault(); const after = e.offsetY > tr.offsetHeight / 2;
      tr.classList.toggle("drop-after", after); tr.classList.toggle("drop-before", !after); });
    tr.addEventListener("dragleave", () => tr.classList.remove("drop-after", "drop-before"));
    tr.addEventListener("drop", async e => {
      e.preventDefault(); const after = tr.classList.contains("drop-after"); tr.classList.remove("drop-after", "drop-before");
      const moved = e.dataTransfer.getData("text/plain").split(",").map(Number).filter(Boolean);
      if (!moved.length || moved.some(i => ids.includes(i))) return;
      changeJobs(moved, "move", after ? {after: ids[ids.length - 1]} : {before: ids[0]}, "moved");
    });
    return tr;
  });
  const more = hidden > 0 || (showAll && !searching && done.length > RECENT) ? h("tr", null, h("td", {colspan: 10, class: "small morerow"},
    h("button", {class: "link", text: showAll ? "Show only the active and the newest finished jobs" : `Show ${hidden} more finished jobs`,
      on: {click: () => { showAll = !showAll; renderTable(); }}}))) : null;
  fill($("#jobs tbody"), trs.length ? [trs, more] : h("tr", null, h("td", {colspan: 10, class: "emptyrow"},
    h("b", {text: searching ? "No job matches the search." : "No jobs yet."}), searching ? null : [" Put gpuq in front of your command: ", h("code", {text: "gpuq python train.py"})])));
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
    ["after", [...d.after_ok, ...d.after_any.map(x => x + " (any end)")].join(", ")],
    ["starts when", d.when_file || d.when_log], ["attempt", d.attempt ? d.attempt + " (retried after OOM)" : ""],
    ["times", `queued ${fmtT(d.submit_ts)} · start ${fmtT(d.start_ts)} · end ${d.service && !d.end_ts ? "service" : fmtT(d.end_ts)}`],
    ["note", d.reason], ["log", d.log]].filter(([, v]) => v);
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
      field("Memory", "Peak GPU memory per GPU, e.g. 20G", h("input", {id: "e_mem", value: d.learning ? "" : fmtMem(d.mem_mb), placeholder: "learned", disabled: !d.mine}), "mem"),
      field("Mode", "shareable: shares a GPU by memory; reserved: GPU alone (timing runs)", sel, "mode"),
      field("Estimate", "Expected duration, for the forecast (e.g. 2h)", h("input", {id: "e_est", placeholder: "e.g. 2h", disabled: !d.mine}), "est")) : null,
    h("dl", null, dl.map(([k, v]) => [h("dt", {text: k}), h("dd", {text: v})])),
    h("h4", {class: "h4", text: "History"}), h("pre", {id: "d_hist", text: d.events.join("\n")}),
    h("h4", {class: "h4", text: "Log (live tail)"}), h("pre", {id: "d_log", text: d.log_tail}));
  p.classList.add("open");
}
function saveField(d, key) {
  const body = {prio: () => ({prio: +$("#e_prio").value}), gpu: () => ({gpu_ids: $("#e_gpu").value || "any"}),
                mem: () => ({mem: $("#e_mem").value}), mode: () => ({mode: $("#e_mode").value}), est: () => ({est: $("#e_est").value})}[key]();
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
  ["#gpusec", "GPUs", "One card per GPU, with the memory a new job can get. The bar: blue = gpuq jobs, light blue = memory kept for jobs that still grow, red = processes outside gpuq."],
  ["#jobsec", "The queue", "The active jobs first, then the newest finished ones. Click a row for details, the live log and the actions. Your own jobs have the buttons; other users' jobs are read-only and their commands are hidden."],
  ["#jobsec", "Change the queue", "In the row of a queued job, choose its GPU and its priority (higher runs first), or drag it by its ⠿ handle to another place. Tick several jobs to change them together."],
  ["#ganttsec", "The timeline", "One lane per GPU: on top, its memory over time; below, the jobs, coloured by user. Running jobs are solid up to now; dashed bars are the forecast. The red line is now. Drag to pan, ctrl + wheel to zoom, hover a bar for details."]];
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
["search", "mine", "colorby"].forEach(id => $("#" + id).addEventListener("input", () => { renderGantt(); renderTable(); }));
addEventListener("keydown", e => { if (e.key === "Escape") closeJob(); });
addEventListener("resize", () => S && renderGantt());
if (STATIC) document.body.classList.add("static");
refresh().then(() => { const m = location.hash.match(/job=(\d+)/); if (m) showJob(+m[1]); });
if (!STATIC) { setInterval(refresh, 2000); document.addEventListener("visibilitychange", refresh); }
