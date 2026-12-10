"""The plain terminal views: `gq` (home: GPUs and jobs at a glance), `gq ls`
and `gq show`. One look, little text: the state is a glyph and a colour, a
column that says nothing is left out, and the last line says what to type
next. Colour follows gantt.color_mode (none in a pipe or with NO_COLOR)."""
import shutil
import sys
import textwrap
import time

from . import gantt, store
from .gantt import (CYAN, GREY, LIVE, ORANGE, PLAIN, RED, STATE_RGB, YELLOW, Grid, S, dur, hm,
                    mid_cut)
from .store import clean, fmt_mem

STATE = {"PENDING": "queued", "HELD": "held", "ADMITTED": "starting", "STARTING": "starting",
         "RUNNING": "running", "DONE": "done", "FAILED": "failed", "CANCELLED": "cancelled"}
GLYPH = {"running": "●", "starting": "●", "queued": "◌", "held": "‖", "done": "✓",
         "failed": "✕", "cancelled": "–"}
ORDER = {"running": 0, "starting": 0, "queued": 1, "held": 2}
BAR = 16  # cells of a GPU memory bar
ACCENT, SELBG = CYAN, (44, 49, 60)
INFO_COLOR = ("running", "starting", "queued", "held")


def load_rgb(util):
    """GPU load: idle grey, working green, full yellow."""
    return GREY if util < 10 else YELLOW if util >= 90 else STATE_RGB["running"]


def free_rgb(avail, total):
    """Free memory: plenty green, little orange, almost none red."""
    f = avail / max(1, total)
    return RED if f < 0.08 else ORANGE if f < 0.3 else STATE_RGB["running"]


def width():
    """The terminal's width; wide when piped, so that grep sees whole names."""
    return shutil.get_terminal_size((120, 40)).columns if sys.stdout.isatty() else 200


def gb(mb):
    return f"{mb / 1024:.0f}G"


def state_of(r):
    return STATE.get(r["state"], r["state"].lower())


def sort_jobs(rows):
    """Running, then the queue in start order, then finished (newest first)."""
    def key(r):
        st = state_of(r)
        if st in ORDER:
            return (ORDER[st], -r["prio"], r.get("seq") or 0, r["id"])
        return (3, -(r.get("end_ts") or 0), 0, -r["id"])
    return sorted(rows, key=key)


def waits(reason):
    """The scheduler's reason, as a person would say it."""
    kind, _, what = reason.partition(": ")
    if kind == "wait" and what.startswith(("after ", "after-any ")):
        return "after #" + what.split(" ", 1)[1]
    if kind == "wait":
        return "waits for " + ("a free GPU" if what in ("GPU free", "GPU") else what)
    if kind == "trigger":
        return f"waits for a {what}"
    return reason


def when_text(r, bar, now):
    """What a user wants to know next about a job, in a few words."""
    st, bits = state_of(r), []
    if st in LIVE and bar and bar["state"] in LIVE:
        kind, end = gantt.end_info(bar)
        bits.append({"unknown": "ends ?", "service": "service (no end)"}.get(kind)
                    or f"ends {'~' if kind == 'estimate' else ''}{hm(end, now)}"
                       f" (in {dur(end - now)})")
    elif st == "queued":
        if bar and bar["state"] == "queued" and bar["start"]:
            bits.append(f"starts ~{hm(bar['start'], now)}")
        if r["reason"]:
            bits.append(waits(r["reason"]))
    elif st == "held":
        bits.append(f"held: gq release {r['id']}")
    elif st == "done" and r.get("end_ts"):
        bits.append(f"ended {hm(r['end_ts'], now)}")
    elif st == "failed":
        bits.append((r["reason"] or "failed") + ("" if r.get("hidden") else f": gq logs {r['id']}"))
    if r["prio"]:
        bits.append(f"prio {r['prio']}")
    return clean(" · ".join(bits))


def mem_text(r):
    if state_of(r) not in ORDER and not r["start_ts"]:
        return "-"
    if r.get("learning"):
        return "learning"
    asked = fmt_mem(r["mem_mb"]) if r["mem_mb"] else ("GPU" if r["mode"] == "reserved" else "-")
    used = max((r.get("used") or {}).values(), default=0) or r.get("peak_mb") or 0
    return f"{used / 1024:.1f}/{asked}" if used and r["mem_mb"] else asked


def gpu_text(r):
    if state_of(r) not in ORDER and not r["gpus"]:
        return "-"
    gp = r["gpus"] or (f"[{r['gpu_ids']}]" if r["gpu_ids"] else
                       (f"{r['ngpus']} GPUs" if r["ngpus"] > 1 else "any"))
    if r["mode"] == "reserved":
        return "alone" if gp == "any" else gp + " alone"
    return gp


def run_time(r, now):
    if not r["start_ts"]:
        return "-"
    t = (r["end_ts"] or now) - r["start_ts"]
    return dur(t) if t >= 60 else f"{int(max(0, t))}s"


def job_table(g, rows, bars, now, me, mode, sel=None):
    """One line per job. USER is left out when every job is yours.
    sel (gq top): a job id; its row is marked, and every row gets a gutter."""
    bar = {}
    for b in bars:
        bar.setdefault(b["id"], b)
    others = any(r["user"] != me for r in rows)
    heads = ["ID", "STATE", "NAME", "GPU", "MEM", "TIME"] + (["USER"] if others else []) + ["INFO"]
    data = []
    for r in rows:
        st = state_of(r)
        data.append([str(r["id"]), f"{GLYPH.get(st, '?')} {st}", clean(r["name"]).strip(),
                     gpu_text(r), mem_text(r), run_time(r, now)]
                    + ([clean(r["user"])] if others else [])
                    + [when_text(r, bar.get(r["id"]), now)])
    n = len(heads)
    wid = [max([len(heads[i])] + [len(d[i]) for d in data]) for i in range(n)]
    gut = 0 if sel is None else 2
    fixed = sum(wid[i] + 2 for i in range(n) if i not in (2, n - 1))
    rest = g.w - fixed - 2 - gut
    wid[2] = max(8, min(wid[2], 40, rest - 2 - min(wid[n - 1], 22)))
    wid[n - 1] = max(4, min(wid[n - 1], rest - 2 - wid[2]))
    ln, x = g.line(), gut
    for i in range(n):
        x = g.text(ln, x, heads[i].ljust(wid[i]) + "  ", S(fg=GREY if mode else None, bold=True))
    colors = gantt.user_colors([r["user"] for r in rows], me)
    for r, d in zip(rows, data):
        st = state_of(r)
        faint = bool(mode) and st in ("done", "cancelled")
        ln, x = g.line(), gut
        on = sel is not None and r["id"] == sel
        bg = SELBG if on and mode else None
        if on:
            g.text(ln, 0, "▸ " + " " * (g.w - 2), S(fg=ACCENT if mode else None, bg=bg, bold=True))
        for i in range(n):
            style = S(fg=GREY if faint else None, bg=bg)
            if i == 1 and mode:
                style = S(fg=STATE_RGB.get(st, GREY), bold=st in LIVE, dim=faint, bg=bg)
            elif i == 2 and not faint and r["user"] == me:
                style = S(bold=True, bg=bg)
            elif heads[i] == "USER" and mode and not faint:
                style = S(fg=colors.get(r["user"], GREY), bg=bg)
            elif i == n - 1 and mode:
                style = S(fg=RED if st == "failed" else STATE_RGB[st] if st in INFO_COLOR else GREY,
                          bg=bg)
            v = mid_cut(d[i], wid[i]) if i == 2 else d[i][:wid[i]]
            x = g.text(ln, x, v.ljust(wid[i]) + "  ", style)


def counts(rows):
    c = {}
    for r in rows:
        c[state_of(r)] = c.get(state_of(r), 0) + 1
    c["running"] = c.get("running", 0) + c.pop("starting", 0)
    return " · ".join(f"{c.get(k, 0)} {k}" for k in ("running", "queued", "held", "done", "failed",
                                              "cancelled") if c.get(k) or k in ("running", "queued"))


def gpu_lines(g, snap, mode):
    """One line per GPU: memory bar, the memory a new job can get, load, jobs."""
    seen = set()
    for c in snap["gpus"]:
        tot = max(1, c["total"])
        cells = []
        for key, ch, rgb in (("ours_used", "█", STATE_RGB["running"]), ("foreign_used", "▓", ORANGE),
                             ("reserved", "▒", GREY)):
            k = min(BAR - len(cells), int(round(BAR * c[key] / tot)) or (1 if c[key] > tot / 50 else 0))
            if k:
                seen.add(key)
            cells += [(ch, S(fg=rgb) if mode else PLAIN)] * k
        cells += [("·", S(fg=GREY, dim=True) if mode else PLAIN)] * (BAR - len(cells))
        dim = S(fg=GREY) if mode else PLAIN
        ln = g.line()
        x = g.text(ln, 0, f"GPU {c['index']}  ", S(bold=True) if c["allowed"] else dim)
        for ch, st in cells:
            x = g.text(ln, x, ch, st if c["allowed"] else dim)
        live = bool(mode) and c["allowed"]
        x = g.text(ln, x, f"  {gb(c['avail']):>4} free",
                   S(fg=free_rgb(c["avail"], c["total"]), bold=True) if live else dim)
        x = g.text(ln, x, f" of {gb(c['total'])}  ", dim)
        x = g.text(ln, x, f"{c['util']:>3}%  ", S(fg=load_rgb(c["util"])) if live else dim)
        if not c["allowed"]:
            x = g.text(ln, x, "not used by gpuq  ", dim)
        jobs = " ".join(("▣" if j in c["reserved_by"] else "") + f"#{j}" for j in c["jobs"])
        if jobs:
            x = g.text(ln, x, jobs + "  ", S(fg=STATE_RGB["running"], bold=True) if mode else PLAIN)
        if c["foreign"]:
            g.text(ln, x, "foreign: " + ", ".join(
                clean(f"pid {f['pid']} {f.get('user', '?')} {fmt_mem(f['mem'])}")
                for f in c["foreign"]), S(fg=ORANGE) if mode else PLAIN)
    k = snap["cores"]
    legend = [t for key, t in (("ours_used", "█ jobs"), ("foreign_used", "▓ foreign (not gpuq)"),
                               ("reserved", "▒ kept for running jobs")) if key in seen]
    g.text(g.line(), 0, f"CPU    {k['used']} of {k['pool']} cores given to jobs"
           + ("      " + "  ".join(legend) if legend else ""), S(fg=GREY) if mode else PLAIN)


def gpu_tree(g, snap, mode, cap=3, hist=None):
    """`gq top`: each GPU as a labstatus dashboard shows it, its jobs and the
    processes outside gpuq as a tree under it (at most cap lines each).
    hist: GPU index -> the last utilisation samples (a sparkline)."""
    jobs = {j["id"]: j for j in snap["jobs"]}
    users = [j["user"] for j in snap["jobs"]] + [f.get("user", "?") for c in snap["gpus"]
                                                 for f in c["foreign"]]
    colors = gantt.user_colors(users, snap["me"]["user"])
    dim = S(fg=GREY) if mode else PLAIN
    for c in snap["gpus"]:
        ln, x = gantt.gpu_head(g, c["index"], dict(c, spark=(hist or {}).get(c["index"])), mode,
                               x0=2)
        on = bool(mode) and c["allowed"]
        if c["allowed"]:
            x = g.text(ln, x, f"   {gb(c['avail'])} free",
                       S(fg=free_rgb(c["avail"], c["total"]), bold=True) if on else PLAIN)
        else:
            x = g.text(ln, x, "   not used by gpuq", dim)
        items = []
        for jid in c["jobs"]:
            j = jobs.get(jid)
            if j:
                items.append([(("▣" if jid in c["reserved_by"] else "") + f"#{jid}", S(bold=True)),
                              (clean(j["user"]), S(fg=colors.get(j["user"])) if mode else PLAIN),
                              (mem_text(j), PLAIN), (run_time(j, snap["now"]), dim),
                              (clean(j["name"]).strip(), dim)])
        for f in c["foreign"]:
            u = clean(f.get("user", "?"))
            items.append([(f"pid {f['pid']}", dim),
                          (u, S(fg=colors.get(f.get("user", "?"))) if mode else PLAIN),
                          (fmt_mem(f["mem"]), PLAIN),
                          ("not gpuq", S(fg=ORANGE) if mode else PLAIN)])
        if len(items) > cap:  # the last line names the rest
            items = items[:cap - 1] + [[("… " + " ".join(it[0][0] for it in items[cap - 1:]), dim)]]
        wid = [max((len(it[k][0]) for it in items if len(it) > k), default=0) for k in range(4)]
        for n, it in enumerate(items):
            ln = g.line()
            x = g.text(ln, 6, ("└─ " if n == len(items) - 1 else "├─ "), dim)
            for k, (t, st) in enumerate(it):
                x = g.text(ln, x, (t.ljust(wid[k]) if k < 4 else t) + "  ", st)


def hint(g, text, mode):
    g.text(g.line(), 0, text, S(fg=GREY) if mode else PLAIN)


def home(snap, color=None, w=None, finished=5, queued=8):
    """`gq`: the GPUs, the live jobs, the last finished ones, what to type next."""
    mode, g = gantt.color_mode(color), Grid(w or width())
    now, me = snap["now"], snap["me"]["user"]
    rows = sort_jobs(snap["jobs"])
    live = [r for r in rows if state_of(r) in ORDER]
    done = [r for r in rows if state_of(r) not in ORDER]
    recent = [r for r in done if state_of(r) != "cancelled"][:finished]
    ln = g.line()
    x = g.text(ln, 0, "gpuq", S(bold=True))
    g.text(ln, x, f" · {clean(me)} · {time.strftime('%a %d %b %H:%M', time.localtime(now))}"
           f" · {counts(live)}", S(fg=GREY) if mode else PLAIN)
    g.line()
    gpu_lines(g, snap, mode)
    g.line()
    if not rows:
        g.text(g.line(), 0, "No jobs yet. Put gpuq in front of your command:")
        g.text(g.line(), 0, "  gpuq python train.py", S(bold=True))
        g.line()
        hint(g, "all commands: gq help   ·   recipes: gq examples", mode)
        return g.render(mode)
    run = [r for r in live if state_of(r) in LIVE]
    wait = [r for r in live if state_of(r) not in LIVE]
    job_table(g, run + wait[:queued] + recent, snap["bars"], now, me, mode)
    more = [f"{n} more {what}" for n, what in ((len(wait) - queued, "queued or held"),
                                              (len(done) - len(recent), "finished")) if n > 0]
    if more:
        hint(g, "… " + " and ".join(more) + " jobs: gq ls -a", mode)
    g.line()
    hint(g, "gq logs ID   ·   gq show ID   ·   gq gantt   ·   gq top   ·   gq help", mode)
    return g.render(mode)


def listing(rows, snap, everything, color=None, w=None):
    """`gq ls`: the job table alone."""
    mode, g = gantt.color_mode(color), Grid(w or width())
    used = {j["id"]: j.get("used") for j in snap["jobs"]}
    rows = sort_jobs([dict(r, used=used.get(r["id"])) for r in rows])
    job_table(g, rows, snap["bars"], snap["now"], snap["me"]["user"], mode)
    g.line()
    hint(g, counts(rows), mode)
    hint(g, ("" if everything else "active and last hour (all: gq ls -a)   ·   ")
         + "one job: gq show ID   ·   its log: gq logs ID", mode)
    return g.render(mode)


def wrap(text, w, lines=3):
    """text in at most `lines` lines of w chars; the cut is marked."""
    out = textwrap.wrap(text, w, break_on_hyphens=False) or [""]
    if len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][:w - 2] + " …"
    return out


def detail(r, events, now, color=None, w=None):
    """`gq show ID`: what the job is, where it runs, where its output is."""
    mode, g = gantt.color_mode(color), Grid(w or min(width(), 110))
    st, jid = state_of(r), r["id"]
    grey = S(fg=GREY) if mode else PLAIN
    ln = g.line()
    x = g.text(ln, 0, f"#{jid} {clean(r['name']).strip()}  ", S(bold=True))
    x = g.text(ln, x, f"{GLYPH.get(st, '?')} {st}",
               S(fg=STATE_RGB.get(st, GREY), bold=True) if mode else PLAIN)
    g.text(ln, x, f" · {clean(r['user'])}" + (f" · {run_time(r, now)}" if r["start_ts"] else ""), grey)

    def row(label, value):
        if value in (None, "", []):
            return
        room = max(20, g.w - 12)
        for k, part in enumerate(wrap(clean(value), room)):
            ln = g.line()
            g.text(ln, 2, label if k == 0 else "", grey)
            g.text(ln, 12, part)

    ts = lambda t: time.strftime("%a %d %b %H:%M", time.localtime(t)) if t else None  # noqa: E731
    cmd = "(hidden: not your job)" if r.get("hidden") else " ".join(r["cmd"])
    row("command", cmd)
    row("folder", r.get("cwd"))
    row("GPU", f"{gpu_text(r)} · memory {mem_text(r)}"
        + (" (used/asked)" if "/" in mem_text(r) else ""))
    row("cores", (f"{len(r['cpus'].split(','))} ({r['cpus']})" if r.get("cpus")
                  else (f"{r['cores']} asked" if r["cores"] else "not pinned")))
    row("after", " ".join(f"#{d}" for d in (r.get("after_ok") or []) + (r.get("after_any") or [])))
    row("queued", ts(r["submit_ts"]))
    row("started", ts(r["start_ts"]))
    row("ended", ts(r["end_ts"]))
    if r.get("est_s") and st in ORDER:
        row("estimate", store.fmt_dur(r["est_s"]))
    row("note", r.get("reason"))
    row("log", r.get("log"))
    row("stdout", r.get("out"))
    row("stderr", r.get("err"))
    for k, e in enumerate([e for e in events if " ADOPT " not in e][-5:]):
        row("history" if k == 0 else " ", e)
    g.line()
    nxt = [f"gq logs {jid}"] + ([] if r.get("hidden") else
                                [f"gq cancel {jid}" if st in ORDER else f"gq retry {jid}"]) \
        + [f"every field: gq show {jid} -v"]
    hint(g, "   ·   ".join(nxt), mode)
    return g.render(mode)
