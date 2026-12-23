"""`gq gantt`: past and running jobs with real times, queued jobs by forecast.

The forecast replays the daemon's own policy (sched.choose and sched.Pool)
on the current state, with each job's declared or estimated duration.
"""
import functools
import os
import shutil
import sys
import time

from . import sched, store
from .store import ints

WAIT_LANE = "WAIT"


def forecast(db, gpus, now=None, topo=None, finished=1000):
    """Return (bars, foreign). A bar is a dict; times are epoch seconds.
    finished: bars of finished jobs at most (the newest of the last 7 days).
    Only the first GPUQ_FORECAST_MAX (200) queued jobs are simulated: each
    simulated end scans the queue again, so the work grows with the square
    of the queue. The jobs after them are shown without a forecast."""
    now = now or time.time()
    pool, running, cpool = sched.live_pool(db, gpus, topo=topo)
    allowed = sched.allowed_gpus(db, gpus)
    states = dict(db.execute("SELECT id, state FROM jobs").fetchall())
    bars, sim_end, active = [], {}, []

    def bar(j, state, start, end, gpus_, cpus, est, forecast_, reason=None):
        deps = store.jlist(j["after_ok"]) + store.jlist(j["after_any"])
        b = dict(id=j["id"], user=j["user"], uid=j["uid"], name=j["name"], prio=j["prio"],
                 pubname=dict(j).get("pubname"),
                 gpus=gpus_, mem_mb=j["mem_mb"], used=j.get("used"), cpus=cpus, start=start, end=end, state=state,
                 est=est, forecast=forecast_, deps=deps, mode=j["mode"], ngpus=j["ngpus"],
                 reason=reason or j["reason"], trigger=j["when_file"] or j["when_log"],
                 service=bool(j.get("service")))
        bars.append(b)
        return b

    for r in db.execute("SELECT * FROM jobs WHERE end_ts > ? AND state IN ('DONE','FAILED',"
                        "'CANCELLED') AND start_ts IS NOT NULL ORDER BY end_ts DESC LIMIT ?",
                        (now - 7 * 86400, finished)):
        j = dict(r)
        bar(j, j["state"].lower(), j["start_ts"], j["end_ts"] or now, ints(j["gpus"]),
            j["cpus"], False, False)
    for j in running:
        d, est, src = sched.duration(db, j, src=True)
        end = j["start_ts"] + d if j["start_ts"] else now + d
        over = end <= now
        end = max(end, now + 60)
        b = bar(j, "running" if j["state"] == "RUNNING" else "starting",
                j["start_ts"] or now, end, ints(j["gpus"]), j["cpus"],
                est or over, True, "over estimate" if over else None)
        # where the end comes from: given, history, default or over (both: unknown)
        b["end_src"] = "over" if over else src
        held = max([j["mem_mb"]] + list((j["used"] or {}).values()))
        active.append([end, j, ints(j["gpus"]), store.parse_cpus(j["cpus"] or ""), held])
        sim_end[j["id"]] = end
        b["end_forecast"] = True

    t = now

    def dep(d, any_end):
        s = states.get(d)
        if s == "DONE" or (any_end and s in store.TERMINAL):
            return "ok"
        if s in (None, "FAILED", "CANCELLED"):
            return "dead"
        return "ok" if d in sim_end and sim_end[d] <= t else "wait"

    queue = sched.order_pending(db)
    sched.close_gpus(queue, sched.closed_gpus(db))
    cap = int(sched.env_float("GPUQ_FORECAST_MAX", 200))
    queue, later = queue[:cap], queue[cap:]
    reasons = {}
    barriers = sched.load_barriers(db)  # a copy: the forecast never stores one
    for _ in range(100000):
        picks, reasons = sched.choose(queue, pool, allowed, dep, t, None, barriers)
        for j, g, c in picks:
            d, est, src = sched.duration(db, j, src=True)
            bar(j, "queued", t, t + d, g, ",".join(map(str, sorted(c))), est, True)["end_src"] = src
            sim_end[j["id"]] = t + d
            active.append([t + d, j, g, c, j["mem_mb"]])
            queue.remove(j)
        for j in [j for j in queue if reasons.get(j["id"], "").startswith("dependency")]:
            bar(j, "blocked", None, None, [], "", False, True, reasons[j["id"]])
            queue.remove(j)
        future = [a for a in active if a[0] > t]
        if not queue or not future:
            break
        t = min(a[0] for a in future)
        for a in active:
            if a[0] <= t and a[4] is not None:
                pool.give(a[1], a[2], a[3], a[4], cpool)
                a[4] = None
    for j in queue:
        why = reasons.get(j["id"], "")
        bar(j, "trigger" if why.startswith("trigger") else "blocked", None, None, [], "",
            False, True, why)
    for j in later:
        bar(j, "blocked", None, None, [], "", False, True,
            f"not in the forecast (more than {cap} jobs ahead)")
    for j in sched.order_pending(db, ("HELD",)):
        bar(j, "held", None, None, [], "", False, True, "held")
    foreign = {g: pool.foreign[g] for g in gpus}
    return bars, foreign


def select(bars, gpus=None, states=None, since=None, until=None):
    out = []
    for b in bars:
        if states and b["state"] not in states:
            continue
        if gpus and b["gpus"] and not set(b["gpus"]) & set(gpus):
            continue
        if b["start"] is not None and ((until and b["start"] > until) or
                                       (since and b["end"] < since)):
            continue
        out.append(b)
    return out


def layout(bars, lanes):
    """Place bars in lanes and rows. Return [(lane, [[bar, ...] per row])]."""
    out = []
    for lane in lanes:
        if lane == WAIT_LANE:
            mine = [b for b in bars if b["start"] is None]
            out.append((lane, [[b] for b in mine] or [[]]))
            continue
        mine = sorted((b for b in bars if b["start"] is not None and lane in b["gpus"]),
                      key=lambda b: b["start"])
        rows = []
        for b in mine:
            for row in rows:
                if row[-1]["end"] <= b["start"]:
                    row.append(b)
                    break
            else:
                rows.append([b])
        out.append((lane, rows or [[]]))
    return out


def window(bars, now, since=None, until=None):
    t0 = since or min([b["start"] for b in bars if b["start"]] + [now - 3600])
    t1 = until or max([b["end"] for b in bars if b["end"]] + [now + 3600])
    return t0, max(t1, t0 + 60)


def mem_text(b):
    used = b.get("used") or {}
    u = "/".join(store.fmt_mem(v) for v in used.values())
    return store.fmt_mem(b["mem_mb"]) + (f" used {u}" if u else "")


def info(b):
    """All job info as (key, value) pairs, for tables and tooltips."""
    ts = lambda x: time.strftime("%m-%d %H:%M", time.localtime(x)) if x else "-"  # noqa
    est = "~" if b["est"] else ""
    end = "service (no end)" if b.get("service") and b["state"] in ("running", "queued") \
        else ts(b["end"]) + ("*" if b["forecast"] else "") + est
    return [("id", b["id"]), ("user", b["user"]), ("name", b["name"]), ("prio", b["prio"]),
            ("state", b["state"]), ("mode", b["mode"]),
            ("gpus", ",".join(map(str, b["gpus"])) or f"{b['ngpus']}x ?"),
            ("mem", mem_text(b)), ("cores", b["cpus"] or "-"),
            ("start", ts(b["start"]) + ("*" if b["forecast"] and b["state"] == "queued" else "")),
            ("end", end),
            ("after", ",".join(map(str, b["deps"])) or "-"),
            ("note", b["reason"] or (b["trigger"] or ""))]


# ---------------------------------------------------------------- terminal
#
# A grid of cells (char, style); one style change per run when printed. The
# look is that of a labstatus dashboard: the One Dark palette, whose six main
# colours print as the plain 8 ANSI colours (the terminal's own theme), grey as
# dim; other shades are truecolor (COLORTERM=truecolor or 24bit) or the xterm
# 256 palette. Plain text (no escape at all) for NO_COLOR, TERM=dumb, a pipe,
# or --color never. Sections open with a bar: ━━━ name ━━━  meta.
# Each user has one colour (you: always the first, blue); the state is the
# shape: running = solid up to now, then its forecast rest (darker) or, when
# its end is unknown, a fade and "ends ?"; queued = dashed; finished = a thin
# faint line; failed = red.

WINDOWS = {"1h": (900, 2700), "6h": (5400, 16200), "24h": (21600, 64800),
           "3d": (86400, 172800)}  # seconds before and after now
RED, GREEN, YELLOW = (224, 108, 117), (152, 195, 121), (229, 192, 123)
BLUE, MAGENTA, CYAN = (97, 175, 239), (198, 120, 221), (86, 182, 194)
ORANGE, BG = (209, 154, 102), (26, 29, 35)
GREY = (150, 156, 168)  # secondary text: contrast >= 6 on the dark background, never dim
ANSI = {RED: 31, GREEN: 32, YELLOW: 33, BLUE: 34, MAGENTA: 35, CYAN: 36}
PALETTE = [BLUE, MAGENTA, CYAN, YELLOW, GREEN, ORANGE, RED, (171, 178, 191)]
NOWC, INK = RED, BG
STATE_RGB = {"running": GREEN, "starting": GREEN, "queued": CYAN, "held": YELLOW,
             "trigger": MAGENTA, "blocked": GREY, "done": GREY, "failed": RED, "cancelled": GREY,
             "killed": ORANGE}
LIVE = ("running", "starting")
SPARK = " ▁▂▃▄▅▆▇█"
WAIT_GLYPH = {"held": "‖", "trigger": "◇"}


def color_mode(color=None):
    """None (plain), "256" or "true". color: True, False or None (auto)."""
    if color is False:
        return None
    if color is None and (os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb"
                          or not sys.stdout.isatty()):
        return None
    ct = os.environ.get("COLORTERM", "").lower()
    return "true" if ct in ("truecolor", "24bit") else "256"


_LEVELS = (0, 95, 135, 175, 215, 255)
_X256 = [(16 + 36 * i + 6 * j + k, (_LEVELS[i], _LEVELS[j], _LEVELS[k]))
         for i in range(6) for j in range(6) for k in range(6)] + \
        [(232 + i, (8 + 10 * i,) * 3) for i in range(24)]


@functools.lru_cache(maxsize=1024)  # asked for every cell of a screen
def _x256(rgb):
    """The nearest xterm-256 colour (cube or grey ramp), so dark stays dark."""
    return min(_X256, key=lambda e: sum((a - b) ** 2 for a, b in zip(e[1], rgb)))[0]


def _lum(rgb):
    """Relative luminance (WCAG 2)."""
    c = [v / 255 for v in rgb]
    c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)))
    return (lb + 0.05) / (la + 0.05)


def ink_on(bg, fg=None):
    """Text colour on bg: fg if it reads well (contrast >= 4.5), else black or white."""
    if fg is not None and fg != GREY and contrast(fg, bg) >= 4.5:
        return fg
    return (0, 0, 0) if contrast((0, 0, 0), bg) >= contrast((255, 255, 255), bg) else (255, 255, 255)


def _sgr(st, mode):
    """Style (fg, bg, bold, dim) -> escape sequence. Text on a background always gets
    maximum contrast: never dim, never a terminal-theme colour, black or white if needed."""
    fg, bg, bold, dim = st
    if bg is not None:
        fg, dim = ink_on(bg, fg), False
    codes = ["0"] + (["1"] if bold else [])   # no dim (2): it lowers contrast
    for base, rgb in ((38, fg), (48, bg)):
        if rgb in ANSI and bg is None:
            codes.append(str(ANSI[rgb] + base - 38))
        elif rgb:
            codes.append(f"{base};2;{rgb[0]};{rgb[1]};{rgb[2]}" if mode == "true"
                         else f"{base};5;{_x256(rgb)}")
    return "\x1b[" + ";".join(codes) + "m"


def S(fg=None, bg=None, bold=False, dim=False):
    return (fg, bg, bold, dim)


PLAIN = S()


class Grid:
    """Lines of cells; each cell is [char, style]."""

    def __init__(self, width):
        self.w, self.lines = width, []

    def line(self):
        ln = [[" ", PLAIN] for _ in range(self.w)]
        self.lines.append(ln)
        return ln

    def text(self, ln, x, text, st=PLAIN):
        for i, ch in enumerate(text):
            if 0 <= x + i < self.w:
                ln[x + i] = [ch, st]
        return x + len(text)

    def render(self, mode):
        out = []
        for ln in self.lines:
            while ln and ln[-1][0] == " " and ln[-1][1][1] is None:
                ln = ln[:-1]
            if not mode:
                out.append("".join(c for c, _ in ln))
                continue
            parts, cur = [], PLAIN
            for ch, st in ln:
                if st != cur:
                    parts.append(_sgr(st, mode))
                    cur = st
                parts.append(ch)
            out.append("".join(parts) + ("\x1b[0m" if cur != PLAIN else ""))
        return "\n".join(out)


def shade(rgb, f):
    return tuple(min(255, int(c * f)) for c in rgb)


def user_colors(users, me):
    """You: the first colour; the others in name order (distinct up to 8 users)."""
    out = {me: PALETTE[0]} if me else {}
    k = 1
    for u in sorted(set(users)):
        if u not in out:
            out[u] = PALETTE[k % len(PALETTE)] if len(out) < len(PALETTE) else \
                PALETTE[1 + sum(map(ord, u)) % (len(PALETTE) - 1)]
            k += 1
    return out


def hm(t, now=None):
    """HH:MM, with the weekday when t is not on the day of now."""
    lt = time.localtime(t)
    if now is not None and time.localtime(now)[:3] != lt[:3]:
        return time.strftime("%a %H:%M", lt)
    return time.strftime("%H:%M", lt)


def dur(s):
    """A compact age: 3d5h, 4h12m, 4h, 7m, <1m."""
    s = int(max(0, s)) // 60
    if s < 1:
        return "<1m"
    if s < 60:
        return f"{s}m"
    if s < 1440:
        return f"{s // 60}h" + (f"{s % 60}m" if s % 60 else "")
    return f"{s // 1440}d" + (f"{s % 1440 // 60}h" if s % 1440 // 60 else "")


def level_rgb(p, mid=30, high=70):
    """A load or a fill in %: green, yellow from mid, red from high."""
    return RED if p >= high else YELLOW if p >= mid else GREEN


def meter(p, n=10):
    """A bar of n cells for p %: █ full, ░ empty."""
    k = int(max(0, min(100, p)) * n // 100)
    return "█" * k + "░" * (n - k)


def header(g, name, meta="", mode=None):
    """A section bar: ━━━ name ━━━  meta (name bold, meta dim). Return the next x."""
    ln = g.line()
    x = g.text(ln, 0, "━━━ ", S(fg=CYAN if mode else None))
    x = g.text(ln, x, name, S(fg=CYAN if mode else None, bold=True))
    x = g.text(ln, x, " ━━━", S(fg=CYAN if mode else None))
    if meta:
        x = g.text(ln, x, "  " + meta, S(fg=GREY if mode else None))
    return ln, x


def mid_cut(s, n):
    """At most n chars; the cut is in the middle, so a run's tail (its
    variant: _cfg3.4, --seed 7) stays visible."""
    if len(s) <= n:
        return s
    if n <= 1:
        return "…"[:n]
    tail = (n - 1) * 2 // 5
    return s[:n - 1 - tail] + "…" + (s[-tail:] if tail else "")


def end_info(b):
    """How the end of a bar is known: (kind, ts). kind: known, estimate,
    unknown (a running job past its estimate, or with no estimate at all),
    service or done."""
    if b.get("service") and b["state"] in LIVE + ("queued",):
        return "service", None
    if b["state"] not in LIVE + ("queued",):
        return "done", b["end"]
    src = b.get("end_src")
    if b["state"] in LIVE and (src in ("over", "default") or b.get("reason") == "over estimate"):
        return "unknown", None
    if src in ("history", "default") or (src is None and b["est"]):
        return "estimate", b["end"]
    return "known", b["end"]


def bar_label(b, now, room, me):
    """The fullest label that fits in room chars. Kept in this order of
    importance: #id, the name (cut in the middle: at least 16 chars, or 6
    when it is alone), the end or start, the run time, the user."""
    kind, end = end_info(b)
    st, ident = b["state"], f"#{b['id']}"
    if st == "failed":
        ident = "✕" + ident
    if b["mode"] == "reserved" and st in LIVE + ("queued",):
        ident = "▣" + ident
    if st in LIVE:
        when = {"unknown": "ends ?", "service": "service", "estimate": f"ends ~{hm(end, now)}",
                "known": f"ends {hm(end, now)}"}[kind]
        extra = [when, dur(now - b["start"])]
    elif st == "queued":
        extra = [f"at {hm(b['start'], now)}", ("~" if kind == "estimate" else "") + dur(b["end"] - b["start"])]
    elif st == "failed":
        extra = [(b["reason"] or "failed")[:24]]
    elif st == "cancelled":
        extra = ["cancelled"]
    else:
        extra = [dur(b["end"] - b["start"])]
    user = [] if b["user"] == me else [b["user"]]
    name = clean_name(b["name"])
    for keep in (extra + user, extra[:2], extra[:1], []):
        tail = "".join(" · " + x for x in keep)
        left = room - len(ident) - 1 - len(tail)
        if left >= min(16 if keep else 6, len(name)):
            return f"{ident} {mid_cut(name, left)}{tail}"
    return ident if len(ident) <= room else ""


def clean_name(name):
    return store.clean(name).strip()


def ticks(t0, t1, cols, min_gap=9):
    steps = [300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400]
    span = max(t1 - t0, 1)
    step = next((s for s in steps if s / span * cols >= min_gap), 86400)
    off = time.localtime(t0).tm_gmtoff
    t = ((int(t0) + off) // step + 1) * step - off
    out = []
    while t <= t1:
        out.append(t)
        t += step
    return out


def render_text(bars, foreign, gpu_list, now, since=None, until=None, color=None,
                width=None, table=True, cards=None, cores=None, me=None, all_rows=False,
                height=None, head=True, room=None, picked=(), look=None):
    """The timeline for a terminal. Default window: 6 h back, 18 h ahead.
    head=False leaves out the title and the legend (gq top has its own).
    room: the lines for all the GPUs together; each GPU keeps its line, the
    jobs that do not fit are counted (+3). picked: ids of jobs to light up;
    they always show.
    look: a looks.Look (gq top), with the colours and the shape of the bars;
    it also draws a finer ruler and puts the other users before the names of
    their jobs.
    cards (the snapshot's GPU cards) add the memory strip and the GPU header;
    cores (the snapshot's core counts) add the CPU lane."""
    mode = look.mode if look else color_mode(color)
    grey, red, nowc = (look.grey, look.bad, look.now) if look else (GREY, RED, NOWC)
    ink, dark, shape = (look.bg, look.shade, look.bars) if look else (INK, shade, "solid")
    now_mark = look.nowline if look else "┃"
    width = max(60, width or shutil.get_terminal_size((120, 40)).columns)
    t0 = since if since is not None else now - WINDOWS["24h"][0]
    t1 = until if until is not None else now + WINDOWS["24h"][1]
    t1 = max(t1, t0 + 60)
    lab = 12 if width >= 100 else 11
    cw = width - lab - 1  # chart columns
    col = lambda t: int((t - t0) / (t1 - t0) * cw)  # noqa: E731
    ncol = col(now) if t0 <= now <= t1 else None
    colors = look.people if look else user_colors([b["user"] for b in bars], me)
    if look:
        bars = [b if b["user"] == me else dict(b, name=f"{b['user']}: {clean_name(b['name'])}") for b in bars]
    ucol = lambda u: colors.get(u, grey) if mode else None  # noqa: E731
    by_gpu = {c["index"]: c for c in cards or []}
    g = Grid(width)
    X0 = lab + 1

    # title and legend
    if head:
        nrun = sum(b["state"] in LIVE for b in bars)
        nq = sum(b["state"] == "queued" for b in bars)
        nwait = sum(b["start"] is None for b in bars)
        ln, x = header(g, "gpuq gantt", f"{time.strftime('%a %d %b %H:%M', time.localtime(now))}"
                                        f"  ·  {hm(t0, now)} → {hm(t1, now)}", mode)
        right = [(f"● {nrun} running", STATE_RGB["running"]), (f"◌ {nq} queued", STATE_RGB["queued"]),
                 (f"‖ {nwait} waiting", STATE_RGB["held"])]
        rtext = "   ".join(t for t, _ in right)
        x = max(x + 3, width - len(rtext))
        for t, c in right:
            x = g.text(ln, x, t, S(fg=c if mode else None, bold=True)) + 3
        ln = g.line()
        x = 0
        for u in sorted(colors, key=lambda u: (u != me, u)):
            x = g.text(ln, x, "● ", S(fg=ucol(u)))
            x = g.text(ln, x, u + (" (you)" if u == me else "") + "  ", S(bold=u == me))
        keys = [("██", "running"), ("▓▓", "forecast rest"), ("▓▒░", "end unknown"), ("╌╌", "queued"),
                ("──", "finished"), ("✕", "failed"), ("▣", "reserved"), ("▁▄█", "GPU memory"),
                ("·", "idle"), ("┃", "now")]
        x += 1
        for glyph, word in keys:
            if x + len(glyph) + len(word) + 3 > width:
                break
            x = g.text(ln, x, glyph, S(fg=(NOWC if glyph == "┃" else PALETTE[0]) if mode else None))
            x = g.text(ln, x, " " + word + "  ", S(fg=GREY if mode else None))

    # time axis: labels, then a ruler with the now mark
    ln, rule = g.line(), g.line()
    if room is None:
        g.text(ln, 0, time.strftime("%a %d %b", time.localtime(t0)), S(bold=True))
    else:
        look.head(g, ln, "TIMELINE")
    marks = []
    for k in range(cw) if not look else ():
        rule[X0 + k] = ["─", S(fg=GREY if mode else None, dim=bool(mode))]
    for t in ticks(t0, t1, cw, 2) if look else ():
        rule[X0 + min(cw - 1, col(t))] = ["╷", look.ink("hair")]
    for t in ticks(t0, t1, cw):
        c = col(t)
        lt = time.localtime(t)
        day = lt.tm_hour == 0 and lt.tm_min == 0
        text = time.strftime("%a %d" if day else "%H:%M", lt)
        if ncol is not None and (-9 < c - ncol < 5 if look and mode else -12 < c - ncol < 11):  # the time now
            continue
        if X0 + c + len(text) <= width:
            g.text(ln, X0 + c, text, S(bold=day))
            rule[X0 + c] = ["│" if look else "┬", S(fg=grey if mode else None, bold=day)]
            marks.append(X0 + c)
    if ncol is not None:
        chip = bool(look and mode)
        now_t = f" {hm(now)} " if chip else "now " + hm(now)
        g.text(ln, max(X0, min(X0 + ncol - 2 - chip, width - len(now_t))), now_t,
               S(fg=ink, bg=nowc, bold=True) if chip else S(fg=nowc if mode else None, bold=True))
        rule[X0 + ncol] = [now_mark if look else "▼", S(fg=nowc if mode else None, bold=True)]

    def lane_rows(lane_bars, most=None):
        """Sub-rows with no overlap of bars or labels: each bar reserves at
        least its id plus one blank, and a running bar with an unknown end
        its fade. Then each label may use the room up to the next bar.
        most: the rows at most; what runs has a place first, then your jobs,
        and a bar that finds none is left out."""
        items = []
        for b in lane_bars:
            kind, _ = end_info(b)
            a = max(0, col(b["start"]))
            ends = now if kind == "unknown" else (t1 if kind == "service" else b["end"])
            z = max(a + 1, min(cw, col(ends)))
            if kind == "unknown" and ncol is not None:
                z = max(z, min(cw, ncol + 3))
            items.append([b, a, z, max(z, a + len(str(b["id"])) + 2) + 1, kind])
        items.sort(key=lambda i: (i[1], i[0]["id"]))
        rows = fill(items)
        if most is not None and len(rows) > most:
            items.sort(key=lambda i: (i[0]["state"] not in LIVE, i[0]["user"] != me))
            rows = [sorted(r, key=lambda i: i[1]) for r in fill(items, most)]
        return rows

    def fill(items, most=None):
        """Each item in the first row that is free from its start to its end."""
        rows = []
        for it in items:
            for r in rows:
                if all(o[3] <= it[1] or it[3] <= o[1] for o in reversed(r)):
                    r.append(it)
                    break
            else:
                if most is None or len(rows) < most:
                    rows.append([it])
        return rows

    def draw_bar(ln, it, room):
        b, a, z, _, kind = it
        st, u = b["state"], ucol(b["user"])
        mine = b["user"] == me
        nc = ncol if ncol is not None else (cw if now > t1 else -1)
        cells = []  # (char, style) for columns a..z-1
        for k in range(a, z):
            if mode and shape == "hatch" and (st == "queued" or st in LIVE and k >= nc and kind != "unknown"):
                cells.append(("╌" if st == "queued" else "╱", S(fg=dark(u, .7))))
            elif mode and shape == "line" and st in LIVE and (k < nc or kind != "unknown"):
                cells.append(("━", S(fg=u, bg=dark(u, .26))) if k < nc else ("─", S(fg=dark(u, .8), bg=dark(u, .13))))
            elif mode and shape in ("soft", "gradient") and st in LIVE and (k < nc or kind != "unknown"):
                far = (k - a) / max(1, nc - a) if k < nc else (k - nc) / max(1, z - nc)
                f = (.6 if k < nc else .3) if shape == "soft" else .45 + .55 * far if k < nc else .42 - .27 * far
                cells.append((" ", S(fg=ink, bg=dark(u, f), bold=k < nc)))
            elif st in LIVE:
                if k < nc:
                    cells.append(("█" if not mode else " ", S(fg=ink, bg=u, bold=True)))
                elif kind == "unknown":
                    cells.append(("▓▒░"[min(2, k - nc)], S(fg=u)))
                else:
                    ch = "▓" if not mode else " "
                    cells.append((ch, S(fg=(235, 235, 240), bg=dark(u, .42)) if mode else PLAIN))
            elif st == "queued":
                cells.append(("╌", S(fg=dark(u, .75), bg=dark(u, .24)) if mode else PLAIN))
            elif st == "failed":
                cells.append(("─", S(fg=red, bg=dark(red, .2)) if mode else PLAIN))
            else:
                c0 = u if st == "done" else grey
                cells.append(("─", S(fg=dark(c0, .6), bg=dark(c0, .16)) if mode else PLAIN))
        # plain text: the first cell keeps the state glyph, the label follows
        lead = 0 if mode or st == "failed" else 1
        label = store.clean(bar_label(b, now, room - lead, b["user"] if look else me))
        if lead:
            label = {"queued": "╌", "done": "─", "cancelled": "─"}.get(st, "█") + label
        if kind == "unknown":  # the fade goes after the label, so both show
            f0 = max(nc, a + len(label))
            cells = [c for c in cells if c[0] not in "▓▒░"]
            cells += [(" ", PLAIN)] * max(0, f0 - a - len(cells))
            cells += [("▓▒░"[i], S(fg=u)) for i in range(max(0, min(3, a + room - f0)))]
        for k, c in enumerate(cells):
            if a + k < cw:
                ln[X0 + a + k] = list(c)
        for i, ch in enumerate(label):
            k = a + i
            if k >= cw:
                break
            if k < z:
                base = cells[k - a][1]
                if st in LIVE and base[0] == " " and base[1] is None:  # past the bar
                    stl = S(fg=u, bold=True)
                elif st in LIVE and base[1] is not None:
                    stl = base if k < nc else S(fg=(245, 245, 250), bg=base[1], bold=mine)
                elif st in LIVE:  # on the fade: text in the user's colour
                    stl = S(fg=u, bold=True)
                elif st == "queued":
                    stl = S(fg=u, bg=base[1], bold=mine)
                elif st == "failed":
                    stl = S(fg=red if mode else None, bg=base[1], bold=True)
                else:
                    stl = S(fg=(200, 200, 205) if mode else None, bg=base[1])
            else:  # the part of a label past its bar: quieter than the bar
                c0 = red if st == "failed" else (u if st != "cancelled" else grey)
                stl = S(fg=dark(c0, .9 if look else .8) if mode else None,
                        dim=st in ("done", "cancelled") and bool(mode))
            ln[X0 + k] = [ch, stl]
        if b["id"] in picked and mode:
            for k in range(a, min(cw, max(z, a + len(label)))):
                ln[X0 + k][1] = look.chip("pick") if k < z else look.ink("pick", True)

    def spark(ln, lane_bars, amount, cap):
        """One row: per column, the sum of amount(b) of the bars active then,
        against cap; coloured by the user who holds the most. '·' = idle."""
        cols = []
        for k in range(cw):
            tc = t0 + (k + .5) / cw * (t1 - t0)
            # a job with an unknown end still holds its memory: never "idle"
            act = [b for b in lane_bars if b["start"] <= tc < (
                t1 + 1 if end_info(b)[0] in ("unknown", "service") else b["end"])]
            tot = sum(amount(b) for b in act)
            top = max(act, key=amount)["user"] if act else None
            cols.append((tot, top, tc))
        k = 0
        while k < cw:
            tot, top, tc = cols[k]
            if tot <= 0:
                j = k
                while j < cw and cols[j][0] <= 0:
                    j += 1
                for q in range(k, j):
                    ln[X0 + q] = ["·", S(fg=GREY if mode else None, dim=bool(mode))]
                span_s = (j - k) / cw * (t1 - t0)
                text = (f" idle {dur(span_s)} " if j < cw or k == 0 else
                        f" idle from {hm(cols[k][2] - (t1 - t0) / cw / 2, now)} ")
                if k == 0 and j == cw:
                    text = " idle "
                if j - k >= len(text) + 2 and span_s >= 900:
                    g.text(ln, X0 + k + (j - k - len(text)) // 2, text, S(fg=GREY if mode else None))
                k = j
                continue
            lvl = max(1, min(8, int(round(tot / max(cap, 1) * 8))))
            ln[X0 + k] = [SPARK[lvl], S(fg=ucol(top), dim=bool(mode) and tc > now)]
            k += 1

    def now_column(lines):
        if ncol is None:
            return
        for ln in lines:
            ch, st = ln[X0 + ncol]
            if (ch == " " and st == PLAIN) or ch == "·":  # never inside a label
                ln[X0 + ncol] = [now_mark, S(fg=nowc if mode else None, bold=True)]

    # GPU lanes (a blank line before each)
    placed = [b for b in bars if b["start"] is not None and b["start"] < t1 and
              (b["end"] if end_info(b)[0] not in ("unknown", "service") else now) >= t0 - 1]
    most, gap = {}, True
    if room is not None:
        most, gap = share([(lane, len(lane_rows([b for b in placed if lane in b["gpus"] and b["state"] in LIVE])),
                            len(lane_rows([b for b in placed if lane in b["gpus"]]))) for lane in gpu_list], room)
    for lane in gpu_list:
        mine_b = [b for b in placed if lane in b["gpus"]]
        rows = lane_rows(mine_b, most.get(lane))
        c = by_gpu.get(lane)
        fm = sum(m for _, m in foreign.get(lane, []))
        above = [g.line()] if gap else []
        if c:
            gpu_head(g, lane, c, mode, f"+{fm / 1024:.0f}G foreign" if fm else "")
        lines = []
        if c:
            sl = g.line()
            g.text(sl, 2, "mem", S(fg=GREY if mode else None))
            spark(sl, mine_b, lambda b, c=c: c["total"] if b["mode"] == "reserved" and not b["mem_mb"]
                  else (b["mem_mb"] or 0), c["total"])
            lines.append(sl)
        for r in rows:
            ln = g.line()
            for i, it in enumerate(r):
                nxt = r[i + 1][1] if i + 1 < len(r) else cw
                draw_bar(ln, it, max(it[2] - it[1], nxt - it[1] - 1))
            lines.append(ln)
        drawn = {it[0]["id"] for r in rows for it in r}
        for b in mine_b:  # a picked job with no line of its own: over the last one
            if b["id"] in picked and b["id"] not in drawn:
                it = lane_rows([b])[0][0]
                draw_bar(lines[-1], it, max(it[2] - it[1], min(cw - it[1], 30)))
                drawn.add(b["id"])
        if not c:  # no card (gq top): the name in the label column, as compact as before
            while len(lines) < min(1 + bool(fm and mine_b), most.get(lane, 2)):
                lines.append(g.line())
            g.text(lines[0], 0, f"GPU {lane}"[:lab], S(bold=True))
            if fm and not mine_b:
                g.text(lines[0], max(X0, X0 + (ncol or 0) + 2), f"{fm / 1024:.0f}G used outside gpuq",
                       S(fg=grey if mode else None))
            rest = len({b["id"] for b in mine_b} - drawn)
            if fm and mine_b and len(lines) > 1:
                g.text(lines[1], 0, f"+{fm / 1024:.0f}G" + " foreign" * (not rest), S(fg=red if mode else None))
            if rest:
                g.text(lines[-1], lab - 1 - len(f"+{rest}"), f"+{rest}", S(fg=grey if mode else None))
            lines = above + lines
            hours = {"dots": "·", "crosses": "+", "none": " "}.get(look and look.grid, "│")
            for ln in lines if mode else ():  # the hours go down through the empty cells
                for k in marks:
                    if ln[k] == [" ", PLAIN] and hours != " ":
                        ln[k] = [hours, S(fg=dark(grey, .33 if hours == "│" else .6))]
        now_column(lines)

    # CPU core pool
    if cores and cores.get("pool"):
        g.line()
        ln = g.line()
        g.text(ln, 0, f"CPU {cores['used']}/{cores['pool']}"[:lab], S(bold=True))
        seen, uniq = set(), []
        for b in placed:
            if b["id"] not in seen:
                seen.add(b["id"])
                uniq.append(b)
        spark(ln, uniq, lambda b: len([c for c in str(b["cpus"] or "").split(",") if c]),
              cores["pool"])
        now_column([ln])

    # jobs with no forecast: one compact flow, at most 3 lines
    waiting = [b for b in bars if b["start"] is None]
    if waiting:
        g.line()
        lines, x, ln = 0, cw, None
        shown = 0
        for b in waiting:
            glyph = WAIT_GLYPH.get(b["state"], "⋯")
            why = store.clean(b["reason"] or b["state"])
            text = f"#{b['id']} {mid_cut(clean_name(b['name']), 24)}" + \
                ("" if look or b["user"] == me else f" · {b['user']}") + f" ({why})"
            text = text[:cw - 3]
            if x + len(text) + 4 > cw:
                if lines == 3:
                    break
                ln, x, lines = g.line(), 0, lines + 1
                if lines == 1:
                    g.text(ln, 0, f"WAIT {len(waiting)}", S(bold=True))
            g.text(ln, X0 + x, glyph, look.state(b["state"], True) if look else
                   S(fg=STATE_RGB.get(b["state"], GREY) if mode else None, bold=True))
            x = g.text(ln, X0 + x + 2, text, S(fg=ucol(b["user"]))) - X0 + 3
            shown += 1
        if shown < len(waiting):
            g.text(ln, max(X0, width - 12), f"… +{len(waiting) - shown} more",
                   S(fg=grey if mode else None))

    if table:
        g.line()
        header(g, "jobs", f"{sum(b['state'] in LIVE for b in bars)} running · "
                          f"{sum(b['state'] == 'queued' for b in bars)} queued", mode)
        job_table(g, bars, now, t0, mode, ucol, me, all_rows)
        if not bars:
            g.text(g.line(), 0, "(no jobs)")
    text = g.render(mode)
    if height:
        text = "\n".join(text.split("\n")[:height])
    return text


def share(needs, room):
    """Divide room lines among the GPUs. needs: (GPU, rows of its running
    jobs, rows of all its jobs). One line each, then the running jobs, then
    the others. Return ({GPU: rows}, a blank line above each GPU?)."""
    gap = room - len(needs) >= sum(max(live, min(3, every), 1) for _, live, every in needs)
    got = {lane: 1 for lane, _, _ in needs}
    left = room - len(needs) * (2 if gap else 1)
    for goal in ({lane: live for lane, live, _ in needs}, {lane: every for lane, _, every in needs}):
        while left > 0 and any(got[lane] < goal[lane] for lane in got):
            got[min((lane for lane in got if got[lane] < goal[lane]), key=got.get)] += 1
            left -= 1
    return got, gap


def gpu_head(g, lane, c, mode, extra="", x0=0):
    """One GPU, as a labstatus dashboard shows it:
    GPU 0  util ████████░░  85%   mem ░░░░░░░░░░  1121/16380 MB.
    c: the snapshot's card (None: the name alone). Return (line, next x)."""
    ln = g.line()
    x = g.text(ln, x0, f"GPU {lane}", S(bold=True))
    on = bool(mode) and (c is None or c.get("allowed", True))
    dim = S(fg=GREY if mode else None)
    if c:
        u = c.get("util", 0)
        used, tot = c["total"] - c["free"], max(1, c["total"])
        m = used * 100 // tot
        x = g.text(ln, x, "  util ", dim)
        load, fill = level_rgb(u), level_rgb(m)
        x = g.text(ln, x, meter(u), S(fg=load) if on else dim)
        x = g.text(ln, x, f" {u:>3}%", S(fg=load) if on else dim)
        x = g.text(ln, g.text(ln, x, "   mem ", dim), meter(m), S(fg=fill) if on else dim)
        x = g.text(ln, x, f" {used / 1024:.0f}/{tot / 1024:.0f}G", PLAIN if on else dim)
    if extra:
        x = g.text(ln, x, "   " + extra, S(fg=RED if mode else None))
    return ln, x


def job_table(g, bars, now, t0, mode, ucol, me, all_rows):
    """Running, queued and waiting jobs, then the last 5 finished in the
    window (all of them with all_rows). Columns shrink to the width."""
    seen, rows = set(), []
    for b in bars:
        if b["id"] not in seen:
            seen.add(b["id"])
            rows.append(b)
    order = {"running": 0, "starting": 0, "queued": 1, "held": 2, "trigger": 2, "blocked": 2}
    live = sorted((b for b in rows if b["state"] in order),
                  key=lambda b: (order[b["state"]], b["start"] or 0, b["id"]))
    done = sorted((b for b in rows if b["state"] not in order and (all_rows or b["end"] >= t0)),
                  key=lambda b: -b["end"])
    hidden = 0 if all_rows else max(0, len(done) - 5)
    done = done if all_rows else done[:5]
    if not all_rows:  # all running jobs; the next 8 queued and 4 waiting
        cap = {"queued": 8, "held": 4, "trigger": 4, "blocked": 4}
        seen_n, kept = {}, []
        for b in live:
            grp = "wait" if b["state"] in ("held", "trigger", "blocked") else b["state"]
            seen_n[grp] = seen_n.get(grp, 0) + 1
            if seen_n[grp] <= cap.get(b["state"], 10 ** 9):
                kept.append(b)
        more = len(live) - len(kept)
        live = kept
    else:
        more = 0

    def cells(b):
        kind, end = end_info(b)
        used = b.get("used") or {}
        mem = store.fmt_mem(b["mem_mb"]) if b["mem_mb"] else ("GPU" if b["mode"] == "reserved" else "-")
        if used:
            mem = f"{max(used.values()) / 1024:.1f}/" + mem
        st = b["state"]
        start = "-" if b["start"] is None else ("~" if st == "queued" else "") + hm(b["start"], now)
        if st in LIVE:
            tm = dur(now - b["start"])
            endt = {"unknown": "?", "service": "service", "estimate": "~" + hm(end, now),
                    "known": hm(end, now)}[kind]
            if kind in ("known", "estimate"):
                endt += f" ({dur(end - now)})"
        elif st == "queued":
            tm = ("~" if kind == "estimate" else "") + dur(b["end"] - b["start"])
            endt = "~" + hm(b["end"], now)
            if b.get("end_src") == "default":  # not known: no invented time
                tm = endt = "?"
        elif b["start"] is None:
            tm, endt = "-", "-"
        else:
            tm, endt = dur(b["end"] - b["start"]), hm(b["end"], now)
        gp = ",".join(map(str, b["gpus"])) or f"{b['ngpus']}×?"
        return [str(b["id"]), b["user"], clean_name(b["name"]), st, gp, mem, start, tm, endt,
                store.clean(b["reason"] or "")]

    heads = ["ID", "USER", "NAME", "STATE", "GPU", "MEM", "START", "TIME", "END", "NOTE"]
    data = [cells(b) for b in live + done]
    w = g.w
    keep = list(range(10))
    if w < 120:
        keep.remove(9)  # NOTE
    if w < 90:
        keep.remove(6)  # START
    wid = {i: max([len(heads[i])] + [len(r[i]) for r in data]) for i in keep}
    wid[1] = min(wid[1] + 2, 12)  # + the coloured dot
    fixed = sum(wid[i] + 2 for i in keep if i not in (2, 9))
    rest = w - fixed - 2
    if 9 in keep:
        wid[9] = max(4, min(wid[9], rest - min(wid[2], 36)))
        rest -= wid[9] + 2
    wid[2] = max(8, min(wid[2], rest))
    ln = g.line()
    x = 0
    for i in keep:
        x = g.text(ln, x, heads[i].ljust(wid[i]) + "  ", S(fg=GREY if mode else None, bold=True))
    for b, r in zip(live + done, data):
        ln = g.line()
        x = 0
        faint = b["state"] in ("done", "cancelled")
        for i in keep:
            v = mid_cut(r[i], wid[i]) if i == 2 else r[i][:wid[i]]
            st = S(dim=faint and bool(mode))
            if i == 1:
                g.text(ln, x, "●", S(fg=ucol(b["user"])) if mode else PLAIN)
                v = r[i][:wid[i] - 2]
                st = S(bold=b["user"] == me, dim=faint and bool(mode))
                x += 2
                x = g.text(ln, x, v.ljust(wid[i] - 2) + "  ", st)
                continue
            if i == 3 and mode:
                st = S(fg=STATE_RGB.get(b["state"], GREY), bold=b["state"] in LIVE)
            if i == 2 and b["user"] == me and not faint:
                st = S(bold=True)
            x = g.text(ln, x, v.ljust(wid[i]) + "  ", st)
    if hidden or more:
        g.text(g.line(), 0, "… " + " and ".join(
            x for x in (f"{more} more queued or waiting" if more else "",
                        f"{hidden} older finished" if hidden else "") if x)
            + " jobs: gq gantt --all", S(fg=GREY if mode else None))


# One Dark, as the terminal views and a labstatus dashboard
FILL = {"done": "#4b5263", "failed": "#e06c75", "cancelled": "#3e4451",
        "running": "#98c379", "starting": "#98c379", "queued": "#56b6c2", "held": "#e5c07b",
        "trigger": "#c678dd", "blocked": "#5c6370"}
PAGE_BG, PAGE_FG, PAGE_DIM, PAGE_LINE = "#1a1d23", "#cdd6df", "#7f848e", "#2c313c"



# ---------------------------------------------------------------- matplotlib

def render_image(bars, foreign, gpu_list, now, path, since=None, until=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.dates import DateFormatter, date2num
    except ImportError:
        raise SystemExit("matplotlib is not installed: pip install matplotlib "
                         "(or use the terminal or --html output)")
    import datetime as dt
    t0, t1 = window(bars, now, since, until)
    D = lambda t: date2num(dt.datetime.fromtimestamp(t))  # noqa
    lay = layout(bars, gpu_list + [WAIT_LANE])
    nrows = sum(max(1, len(r)) for _, r in lay)
    plt.rcParams.update({"font.family": "monospace", "text.color": PAGE_FG,
                         "axes.labelcolor": PAGE_FG, "xtick.color": PAGE_DIM,
                         "ytick.color": PAGE_FG, "axes.edgecolor": PAGE_LINE})
    fig, ax = plt.subplots(figsize=(12, 1.2 + 0.42 * nrows), facecolor=PAGE_BG)
    ax.set_facecolor(PAGE_BG)
    y, ticks, labels, pos = 0, [], [], {}
    for lane, rows in lay:
        h = max(1, len(rows))
        ticks.append(y + h / 2 - 0.5)
        fm = foreign.get(lane, []) if lane != WAIT_LANE else []
        labels.append("Waiting" if lane == WAIT_LANE else
                      f"GPU {lane}" + (f"\nforeign {len(fm)}p" if fm else ""))
        for i, row in enumerate(rows):
            for b in row:
                a, z = ((now, now + (t1 - t0) * 0.2) if b["start"] is None
                        else (b["start"], b["end"]))
                ax.barh(y + i, D(z) - D(a), left=D(a), height=0.8,
                        color=FILL[b["state"]], alpha=0.6 if b["est"] else 1.0,
                        hatch="//" if b["mode"] == "reserved" else None,
                        edgecolor=PAGE_BG, linestyle="--" if b["forecast"] else "-",
                        linewidth=0.8)
                ax.text(D(a), y + i, store.clean(f" #{b['id']} {b['name']}") +
                        (" (service)" if b.get("service") else ""), va="center", fontsize=7,
                        clip_on=True, color=PAGE_FG if b["state"] in ("done", "cancelled",
                                                                       "blocked") else PAGE_BG)
                pos.setdefault(b["id"], (D(a), D(z), y + i))
        y += h
        ax.axhline(y - 0.5, color=PAGE_LINE, linewidth=0.8)
    for b in bars:
        for d in b["deps"]:
            if d in pos and b["id"] in pos:
                ax.annotate("", xy=(pos[b["id"]][0], pos[b["id"]][2]),
                            xytext=(pos[d][1], pos[d][2]),
                            arrowprops=dict(arrowstyle="->", color=PAGE_DIM, lw=0.8))
    ax.axvline(D(now), color=FILL["failed"], linewidth=1.5)
    ax.set_xlim(D(t0), D(t1))
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_yticks(ticks, labels)
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
    ax.set_title("━━━ gpuq gantt ━━━  dashed edge = forecast · pale = estimated duration · "
                 "hatched = reserved · red = now", fontsize=9, loc="left", color=PAGE_FG)
    fig.tight_layout()
    fig.savefig(path, facecolor=PAGE_BG)
    plt.close(fig)
