"""`gq top`: a live view with keys (standard library, no curses).

One screen, top to bottom: the GPUs, each with what runs on it (two jobs on a
line in a low window); a few rows of the queue; the timeline, with a bar for
each job; the job under the cursor, and its bar lit; the keys.
Colours, bars and layout are the user's own choice (looks.py): m opens the
setup in the place of the queue.
Enter opens the card of a queued job: its GPU, priority, memory, mode and
place, changed with the arrows or by typing. Space marks several jobs; then a
key or the card acts on all of them. The last line names the keys that work
on the job under the cursor; ? lists every key (HELP).
Finished jobs are hidden until f (or a search) asks for them. t (the whole
timeline), l (a log) and ? take the whole screen and scroll.
Without a terminal (or with --once) it prints one frame.
"""
import itertools
import os
import re
import select
import shutil
import sys
import time

from . import adapters, api, gantt, looks, store, view
from .gantt import LIVE, PLAIN, Grid, S, hm, mid_cut
from .ops import UserError
from .store import clean, fmt_mem, parse_mem

UP, DOWN = (b"\x1b[A", b"\x1bOA", b"k"), (b"\x1b[B", b"\x1bOB", b"j")
LEFT, RIGHT = (b"\x1b[D", b"\x1bOD"), (b"\x1b[C", b"\x1bOC")
PGUP, PGDN = (b"\x1b[5~",), (b"\x1b[6~",)
HOME, LAST = (b"\x1b[H", b"\x1bOH", b"\x1b[1~", b"\x1b[7~"), (b"\x1b[F", b"\x1bOF", b"\x1b[4~", b"\x1b[8~")

HISTORY = 24  # samples of the load of a GPU
QUEUED = ("PENDING", "HELD")
END = (("m", "setup"), ("?", "all keys"), ("q", "quit"))
HELP = (
    ("move", (("↑ ↓  j k", "one row; PgUp PgDn: ten rows; Home End: the first, the last"),)),
    ("the job under the cursor, or every marked one", (
        ("Space", "mark it (Esc: unmark all)"),
        ("Enter", "change it: GPU, priority, memory, mode, place"),
        ("+  -", "raise or lower its priority"), ("[  ]", "move it up or down in the queue"),
        ("p", "pin it to GPUs"),
        ("h", "hold a queued job, or release a held one"), ("c", "cancel (asks first)"),
        ("R", "requeue: stop it if it runs (asks first), then queue it again, same id"),
        ("r", "retry: queue a copy of a finished job, with a new id"),
        ("l", "its log, live"))),
    ("the view", (
        ("m", "setup: your theme, bars, marks, layout and colours"),
        ("/", "search by id, name or user (empty: all)"), ("u", "only my jobs"),
        ("f", "show or hide finished jobs"),
        ("x", "similar queued jobs: one line for all (a key acts on all), or one each"),
        ("t", "the whole timeline (+3 beside a GPU: jobs with no room on the small one)"))),
    ("the GPUs", (
        ("F", "close a GPU to your jobs (gq free), or open it again"),
        ("g", "change the shared GPU set"))))
SETUP_KEYS = (("↑↓", "field"), ("←→", "change"), ("Tab", "page"), ("Enter", "save"), ("Esc", "as it was"))
CARD_KEYS = (("↑↓", "field"), ("←→", "change"), ("0-9", "type a value"), ("Enter", "save"),
             ("Esc", "close"))


def keys_for(j, marked=0):
    """The keys that do something for the job under the cursor (or the marked ones)."""
    if j is None:
        return (("/", "search"), ("t", "timeline"), ("f", "finished")) + END
    if not j.get("mine") and not marked:
        return (("↑↓", "select"), ("u", "only my jobs"), ("/", "search"), ("t", "timeline"), ("f", "finished")) + END
    mark = (("Space", f"{marked} marked" if marked else "mark"),)
    if j["state"] in QUEUED:  # the first ones are those a narrow window keeps
        own = (("Enter", "change"),) + mark + (
            ("+-", "priority"), ("c", "cancel"),
            ("h", "hold" if j["state"] == "PENDING" else "release"), ("[ ]", "move"))
    elif j["state"] in store.TERMINAL:
        own = (("l", "log"), ("R", "requeue"), ("r", "retry")) + mark
    else:
        own = (("l", "log"), ("c", "cancel"), ("R", "requeue")) + mark
    return own + (("/", "search"), ("t", "timeline"), ("f", "finished")) + END


def key_rows(pairs, w, most):
    """The keys in rows of w cells, and the blanks between two of them: 3, or
    2 if that saves a row. If they need more than most rows, the ones before
    END are left out."""
    pairs = list(pairs)
    while True:
        best = None
        for gap in (3, 2):
            rows, x = [[]], 0
            for key, word in pairs:
                n = len(key) + 1 + len(word)
                if x and x + n > w:
                    rows.append([])
                    x = 0
                rows[-1].append((key, word))
                x += n + gap
            if best is None or len(rows) < len(best[0]):
                best = rows, gap
        if len(best[0]) <= most or len(pairs) <= len(END):
            return best
        pairs.pop(-len(END) - 1)


def chips(g, pairs, look, most=1):
    """The keys, in most rows at most: the key bright, what it does grey."""
    rows, gap = key_rows(pairs, g.w, most)
    for row in rows:
        ln, x = g.line(), 0
        for key, word in row:
            x = g.text(ln, x, key, look.ink("accent", True))
            x = g.text(ln, x, " " + word + " " * gap, look.ink("grey"))


class Card:
    """What can change in queued jobs, one field a line: ← → step through the
    usual values, typing writes any value. A field whose jobs differ shows
    "various" and changes nothing until it is touched."""

    def __init__(self, jobs, gpus):
        self.jobs, self.ids, self.at = jobs, [j["id"] for j in jobs], 0
        n = max(j["ngpus"] for j in jobs)
        pins = ["any"] + [",".join(map(str, c)) for c in itertools.combinations(gpus, n)]

        def same(value):
            vals = {value(j) for j in jobs}
            return vals.pop() if len(vals) == 1 else None
        self.fields = [  # name, what set_job calls it, value, steps, characters to type, hint
            ["GPU", "gpu_ids", same(lambda j: j["gpu_ids"] or "any"), pins, "0123456789,",
             "any, or GPUs to choose from, e.g. 2,3" if n == 1 else f"any, or at least {n} GPUs"],
            ["priority", "prio", same(lambda j: str(j["prio"])), 1, "-0123456789", "higher runs first"],
            ["memory", "mem", same(lambda j: "learning" if j["learning"] else fmt_mem(j["mem_mb"])),
             1, "0123456789.MGT", "peak per GPU, e.g. 20G"],
            ["mode", "mode", same(lambda j: j["mode"]), ["shareable", "reserved"], "",
             "reserved: a GPU alone, for timing runs"],
            ["place", None, "as now", ["as now", "first", "last"], "", "among your queued jobs"]]
        self.old, self.fresh = [f[2] for f in self.fields], True

    def key(self, k):
        """Take one key. Return "save", "close" or None."""
        f = self.fields[self.at]
        if k in (b"\n", b"\r"):
            return "save"
        if k in (b"\x1b", b"q"):
            return "close"
        if k in UP + DOWN:
            self.at, self.fresh = (self.at + (1 if k in DOWN else -1)) % len(self.fields), True
        elif k in LEFT + RIGHT:
            f[2], self.fresh = self.step(f, 1 if k in RIGHT else -1), True
        elif k in (b"\x7f", b"\b"):
            f[2], self.fresh = (f[2] or "")[:-1] if f[4] else f[2], False
        elif len(k) == 1 and chr(k[0]).upper() in f[4]:  # the first one replaces the value
            f[2], self.fresh = ("" if self.fresh else f[2] or "") + chr(k[0]).upper(), False

    @staticmethod
    def step(f, way):
        if isinstance(f[3], list):
            at = f[3].index(f[2]) if f[2] in f[3] else (0 if way < 0 else -1)
            return f[3][(at + way) % len(f[3])]
        if f[1] == "prio":
            return str(int(f[2]) + way) if re.fullmatch(r"-?\d+", f[2] or "") else "0"
        try:
            return f"{max(1, parse_mem(f[2] or '') // 1024 + way)}G"
        except ValueError:
            return "8G"

    def save(self):
        """Apply the fields that changed to every job."""
        kw = {f[1]: f[2] or "any" if f[1] == "gpu_ids" else f[2]
              for f, old in zip(self.fields, self.old) if f[1] and f[2] != old}
        if "prio" in kw:
            if not re.fullmatch(r"-?\d+", kw["prio"]):
                raise UserError("the priority is a whole number, e.g. 5")
            kw["prio"] = int(kw["prio"])
        if kw:
            api.each(self.ids, lambda i: api.call("set_job", id=i, **kw))
        if self.fields[-1][2] != "as now":
            api.move_jobs(self.ids, **{self.fields[-1][2]: True})

    def lines(self, g, look):
        j = self.jobs[0]
        title(g, f"CHANGE #{j['id']} {clean(j['name']).strip()[:40]}" if len(self.ids) == 1
              else f"CHANGE {len(self.ids)} JOBS", look, [("" if len(self.ids) == 1 else
              " ".join(f"#{i}" for i in self.ids), look.ink("grey"))])
        for k, (name, _, val, _, _, tip) in enumerate(self.fields):
            ln, on, new = g.line(), k == self.at, val != self.old[k]
            g.text(ln, 0, look.cursor if on else " ", look.ink("accent", True))
            g.text(ln, 2, name, S(bold=on))
            text = "various" if val is None else val
            x = g.text(ln, 13, f"‹ {text} ›" if on else f"  {text}  ",
                       look.ink("held", True) if new else S(bold=on))
            was = f"was {self.old[k] or 'various'} · " if new and self.fields[k][1] else ""
            g.text(ln, max(x + 2, 32), was + tip, look.ink("grey"))


def gantt_plain(line):
    """The text of a rendered line, without colour codes and spaces."""
    return re.sub("\x1b\\[[0-9;]*m", "", line).strip()


def shown(snap, query="", mine_only=False, finished=False, folded=True):
    """The rows the cursor moves over: the running jobs as they stand under
    the GPUs, then the queue, where similar jobs are one row (view.fold)."""
    rows = view.sort_jobs([j for j in snap["jobs"]
                           if (finished or query or view.state_of(j) in view.ORDER)
                           and (not mine_only or j["uid"] == snap["me"]["uid"])
                           and (not query or query.lower()
                                in f"{j['id']} {j['name']} {j['user']}".lower())])
    place = {}
    for i in (i for c in snap["gpus"] for i in c["jobs"]):
        place.setdefault(i, len(place))
    rows.sort(key=lambda r: place.get(r["id"], len(place)))
    return view.fold(rows) if folded else rows


def row_at(rows, cur, sel):
    """The number of the row that holds the job cur, else sel if there is such a row."""
    return next((n for n, r in enumerate(rows) if cur in view.ids_of(r)),
                max(0, min(sel, len(rows) - 1)))


def cut(s, n):
    return s if len(s) <= n else s[:max(0, n - 1)] + "…"[:n]


def widths(rows, name, w):
    """Column widths for rows of texts, 2 blanks apart. If they are too wide,
    the column `name` gives way first, then the last one."""
    wid = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    wid[name] = min(wid[name], max(40, w // 3))
    for i, least in ((name, 12), (-1, 0), (name, 4)):
        over = sum(wid) + 2 * (len(wid) - 1) - w
        if over > 0:
            wid[i] = max(min(least, wid[i]), wid[i] - over)
    return wid


def put(g, ln, x, cells, wid, name, right, bg):
    """One table row: cells of (text, style)."""
    for i, (text, st) in enumerate(cells):
        t = mid_cut(text, wid[i]) if i == name else cut(text, wid[i])
        g.text(ln, x, t.rjust(wid[i]) if i in right else t, (st[0], bg, st[2], st[3]))
        x += wid[i] + 2


def title(g, name, look, parts=()):
    """The head of a section: ┼ NAME  parts ─────┼. parts: (text, style); what
    does not fit is left out."""
    ln = g.line()
    x = look.head(g, ln, name) + 1
    for text, st in parts:
        if text and x + 3 + len(text) <= g.w:
            x = g.text(ln, x + 1, text, st) + 1
    look.rest(g, ln, x)


def dots(values):
    """A finer sparkline of values in % (0..100): two of them in a cell."""
    v = [0] * (len(values) % 2) + [max(1, min(4, round(p / 25))) if p >= 5 else 0 for p in values]
    left, right = (0, 0x40, 0x44, 0x46, 0x47), (0, 0x80, 0xa0, 0xb0, 0xb8)
    return "".join(chr(0x2800 + left[a] + right[b]) for a, b in zip(v[::2], v[1::2]))


def gpu_line(g, c, items, history, closed, look):
    """One GPU: its load, its memory, what is free. items: what runs on it.
    closed: to the jobs of this user. Return (line, next x)."""
    ln, grey = g.line(), look.ink("grey")
    ink = lambda role, bold=False: look.ink(role, bold) if c["allowed"] else grey  # noqa: E731
    used = c["total"] - c["free"]
    x = g.text(ln, 2, f"GPU {c['index']}", S(bold=True))
    x = g.text(ln, x, "  LOAD ", grey)
    x = g.text(ln, x, f"{c['util']:>3}%", ink("run" if c["util"] >= 5 else "grey"))
    n = HISTORY // 2
    if history is not None and look.load == "bar":
        kind = "line" if look.memory == "jobs" else look.memory
        x = cells_at(g, ln, x + 1, look.bar(c["util"], n, ink("run")[0], kind))
    elif history is not None and look.load != "off":
        text = dots(history) if look.load == "dots" else "".join(
            gantt.SPARK[max(1, min(8, round(p * 8 / 100)))] for p in history[-n:])
        x = g.text(ln, x + 1, text.rjust(n), ink("run"))
    x = g.text(ln, x, "   MEM ", grey)
    n, full = max(10, min(look.length, g.w - x - (46 if closed else 21))), 100 * used / max(1, c["total"])
    x = cells_at(g, ln, x, look.job_bar(c, items, n) if look.memory == "jobs" and c["allowed"] else
                 look.bar(full, n, ink(look.fill(full))[0], "line" if look.memory == "jobs" else None))
    x = g.text(ln, x, f" {used / 1024:.0f}/{view.gb(c['total'])}".ljust(8), PLAIN if c["allowed"] else grey)
    if not c["allowed"]:
        return ln, g.text(ln, x, "  not used by gpuq", grey)
    free, shut = f"  {view.gb(c['avail']):>3} free", "  closed to your jobs: F" if closed else ""
    if x + len(free + shut) > g.w:
        free, shut = "" if closed else free, "  closed: F" if closed else ""
    x = g.text(ln, x, free, ink(looks.free(c["avail"], c["total"]), True))
    return ln, g.text(ln, x, shut, ink("held", True))


def cells_at(g, ln, x, cells):
    for ch, st in cells:
        x = g.text(ln, x, ch, st)
    return x


def gutter(g, ln, on, marked, look):
    """The cursor and the mark, before a row. Return the background of the row."""
    bg = look.row if on else None
    if on:
        g.text(ln, 0, " " * g.w, S(bg=bg))
    g.text(ln, 0, (look.cursor if on else " ") + ("■" if marked else " "), look.ink("accent", True, bg))
    return bg


def gpu_part(g, snap, bars, room, picked, cur, marks, hist, look, across=1, air=False):
    """The GPUs, each with its jobs and the processes outside gpuq under it,
    in at most room lines (0: named beside the GPU). What has no line of its
    own is named in the last one. picked: the ids that the search leaves.
    across: 2 puts two on a line, each with its name, memory and end.
    air: a blank line between the GPUs."""
    jobs, me, now = {j["id"]: j for j in snap["jobs"]}, snap["me"]["user"], snap["now"]
    groups = [(c, [jobs[i] for i in c["jobs"] if i in jobs] + c["foreign"]) for c in snap["gpus"]]
    others = any(x.get("user", "?") != me for _, items in groups for x in items)
    grey, green = look.ink("grey"), look.ink("run")
    ends, twig = {"lines": ("├─", "└─"), "round": ("├─", "╰─"), "dots": ("··", "··"), "none": ("", "")}[look.tree], 4
    caps = [0] * len(groups)
    for n in range(max((len(items) for _, items in groups), default=0)):
        for i, (_, items) in enumerate(groups):
            caps[i] += len(items) > n and sum(caps) < room * across

    def half(c, x):
        """The cells of a job when two share a line."""
        u = x.get("user", "?")
        if "pid" in x and "state" not in x:
            return [("pid", grey), (f"{x['pid']} {clean(u)}" + " not gpuq" * wide, look.ink("alien")),
                    (fmt_mem(x["mem"]), PLAIN), ("", PLAIN)][:3 + wide]
        ident, *_, name, mem, _, _, _ = cells(c, x)
        end = view.ends(bars.get(x["id"]), now, False)
        return [ident, name if u == me else (f"{clean(u)}: {name[0]}", look.user(u)),
                mem, (end, green)][:3 + wide]

    def cells(c, x):
        u = x.get("user", "?")
        user = [(clean(u), look.user(u))] if others else []
        if "pid" in x and "state" not in x:
            return [(f"pid {x['pid']}", grey)] + user + [
                ("not gpuq", look.ink("alien")), (fmt_mem(x["mem"]), PLAIN)] + \
                [("", PLAIN)] * 3
        far = x["id"] not in picked  # the search does not mean it
        over = view.over_memory(x)
        return [(("▣" if x["id"] in c["reserved_by"] else "") + f"#{x['id']}", grey if far else S(bold=True)),
                *user, (clean(x["name"]).strip(), grey if far else S(bold=u == me)),
                (view.mem_text(x) + ("!" if over else ""), look.ink("bad", True) if over else PLAIN),
                (view.run_time(x, now), grey), (view.ends(bars.get(x["id"]), now, g.w >= 99),
                                                grey if far else green),
                (f"prio {x['prio']}" if x["prio"] else "", grey)]
    wide = g.w >= 119
    table = [[(half if across > 1 else cells)(c, x) for x in items] for c, items in groups]
    name = 2 if others and across == 1 else 1
    every = [[t for t, _ in r] for rows in table for r in rows]
    step = (g.w - 7) // across                             # from one job of a line to the next
    wid = widths(every, name, step - 4 * (across - 1)) if every else []
    for (c, items), rows, cap in zip(groups, table, caps):
        if air and c is not groups[0][0]:
            g.line()
        history = (hist or {}).get(c["index"]) if room and g.w >= 70 or g.w >= 99 else None
        ln, x = gpu_line(g, c, items, history, c["index"] in snap.get("closed", ()), look)
        if not cap:
            beside(g, ln, max(x + 3, 80 if g.w >= 99 else 0), items, rows, cur, marks, look)
            continue
        full = cap if cap == len(items) else cap - 1
        for n in range(full):
            jid = items[n].get("id")
            on, x = jid is not None and jid == cur, 7 + n % across * step
            if across == 1:
                ln = g.line()
                bg = gutter(g, ln, on, jid in marks, look)
            else:
                ln = g.line() if n % across == 0 else ln
                bg, at = look.row if on else None, 0 if x == 7 else x - 3
                if on:
                    g.text(ln, x - 1, " " * (sum(wid) + 2 * len(wid)), S(bg=bg))
                g.text(ln, at, (look.cursor if on else " ") + ("■" if jid in marks else " "), look.ink("accent", True))
            if x == 7:
                g.text(ln, twig, ends[n + across >= len(items)],
                       (grey[0], bg if across == 1 else None, False, False))
            put(g, ln, x, rows[n], wid, name, (name + 1, name + 2) if across == 1 else (name + 1,), bg)
        if full < len(items):
            ln = g.line()
            x = g.text(ln, twig, ends[1].ljust(2), grey)
            gutter(g, ln, False, False, look)
            for n in range(full, len(items)):
                on = items[n].get("id") is not None and items[n]["id"] == cur
                if on:
                    g.text(ln, 0, look.cursor, look.ink("accent", True))
                x = g.text(ln, x, " " + rows[n][0][0], S(bg=look.row, bold=True) if on else grey)


def beside(g, ln, x, items, rows, cur, marks, look):
    """The jobs of a GPU by id, on its own line; the one under the cursor
    always, a … for those that do not fit."""
    at = next((n for n, i in enumerate(items) if i.get("id") is not None and i["id"] == cur), None)
    if at is not None:
        g.text(ln, 0, look.cursor, look.ink("accent", True))
    names, first = [r[0][0] for r in rows], 0
    while first < (at or 0) and x + len(" ".join(names[first:at + 1])) + 4 > g.w:
        first += 1
    if first:
        x = g.text(ln, x, "… ", look.ink("grey"))
    for n in range(first, len(items)):
        if x + len(names[n]) + 2 * (n < len(items) - 1) > g.w:
            g.text(ln, x, "…", look.ink("grey"))
            break
        live = items[n].get("id") is not None
        x = g.text(ln, x, names[n], look.chip("pick") if n == at else
                   look.ink("held", True) if live and items[n]["id"] in marks else
                   S(bold=True) if live else look.ink("grey")) + 1


def waits_for(r):
    """Why a job of the queue does not run, without the words that the column says."""
    why = r["reason"] or ""
    if r["state"] == "HELD":
        return why[6:] if why.startswith("held: ") else "h releases it" if r["mine"] else "its user"
    why = view.waits(why)
    return why[10:] if why.startswith("waits for ") else why.replace(", which has waited long", "")


def starts(r, bars, now, wide=True):
    """The planned start of a row of the queue (several jobs: first → last,
    or first … if not wide)."""
    if r["state"] == "HELD":
        return "held"
    bs = [b for b in (bars.get(i) for i in view.ids_of(r)) if b and b["state"] == "queued" and b["start"]]
    if not bs:
        return "?"
    at = sorted(bs, key=lambda b: b["start"])
    first, last = ("now" if b["start"] - now < 60 else "~" + hm(b["start"], now) for b in (at[0], at[-1]))
    if len(view.ids_of(r)) > 1:
        return first + ("" if last == first else f" → {last}" if wide else " …")
    return f"{first} · GPU {','.join(map(str, at[0]['gpus']))}"


def queue_part(g, rows, top, room, snap, bars, cur, marks, look):
    """room lines of the queue (and what else is in rows: finished jobs) from
    row top on. The columns are those of all the rows: they do not move."""
    me, now = snap["me"]["user"], snap["now"]
    live = all(view.state_of(r) in view.ORDER for r in rows)
    keep = {"USER": any(r["user"] != me for r in rows), "PRIO": any(r["prio"] for r in rows),
            "GPU": g.w >= 99 and any(view.gpu_text(r) != "any" for r in rows)}
    heads = [h for h in ("ID", "NAME", "USER", "GPU", "MEM", "PRIO", "STARTS" if live else "WHEN",
                         "WAITS FOR" if live else "NOTE") if keep.get(h, True)]
    data = []
    for r in rows:
        st, n = view.state_of(r), len(view.ids_of(r))
        faint = look.ink("grey") if st in ("done", "cancelled") else PLAIN
        col = look.state(st)
        if st in view.ORDER:
            when, why = (view.ends(bars.get(r["id"]), now), "") if st in LIVE else \
                (starts(r, bars, now, g.w >= 99), waits_for(r))
        else:
            when = f"{st} {hm(r['end_ts'], now)}" if r["end_ts"] else st
            why = " · ".join(t for t in (f"ran {view.run_time(r, r['end_ts'])}" if r["start_ts"] else "",
                                         r["reason"] or "") if t and t != st)
        cell = {"ID": (f"{view.GLYPH.get(st, '?')} #{view.id_text(r)}", (col[0], None, True, False)),
                "NAME": ((f"{n}× " if n > 1 else "") + clean(r["name"]).strip(),
                         faint if faint != PLAIN else S(bold=r["user"] == me)),
                "USER": (clean(r["user"]), look.user(r["user"])),
                "GPU": (view.gpu_text(r), faint), "MEM": (view.mem_text(r), faint),
                "PRIO": (str(r["prio"]), faint)}
        data.append([cell[h] for h in heads[:-2]] + [(when, col), (clean(why), look.ink("grey"))])
    right = [heads.index(h) for h in ("MEM", "PRIO") if h in heads]
    wid = widths([heads] + [[t for t, _ in d] for d in data], 1, g.w - 2)
    put(g, g.line(), 2, [(h, look.ink("grey", True)) for h in heads], wid, 1, right, None)
    for r, d in list(zip(rows, data))[top:top + room]:
        ln = g.line()
        bg = gutter(g, ln, cur in view.ids_of(r), any(i in marks for i in view.ids_of(r)), look)
        put(g, ln, 2, d, wid, 1, right, bg)


def command(cmd):
    """The command as text; long settings before it (env A=B ...) are left out."""
    try:
        bare = adapters.peel(cmd)[0] if cmd else cmd
    except ValueError:  # an env option that gpuq does not know
        bare = cmd
    return ("… " if len(bare) < len(cmd) else "") + " ".join(bare or cmd)


def about_part(g, r, snap, bar, last, n, look):
    """The job under the cursor in n lines: what it does now and what it
    waits for, its command, the last line of its log."""
    now, st, many = snap["now"], view.state_of(r), len(view.ids_of(r))
    grey, plain = look.ink("grey"), PLAIN
    col = look.state(st, True)
    parts = [(f"#{view.id_text(r)} {clean(r['name']).strip()}", S(bold=True)),
             (f"  {view.GLYPH.get(st, '?')} {f'{many} ' if many > 1 else ''}{st}", col)]
    if st in LIVE:
        parts += [(f" on GPU {r['gpus']} for {view.run_time(r, now)} · {view.ends(bar, now) or 'ends ?'}", plain),
                  (f" · memory {view.mem_text(r)}", plain)]
        if view.over_memory(r):
            parts.append((": over what it asked", look.ink("bad", True)))
    elif st in view.ORDER:
        why = [view.next_start(r, bar, now)] if st == "queued" and bar and bar["start"] else []
        why.append(waits_for(r) if why or st == "held" else view.waits(r["reason"] or ""))
        parts += [(f", place {view.places(snap).get(r['id'])}" + "".join(f" · {t}" for t in why if t), plain),
                  (f" · asks {view.mem_text(r)} on " + ("any GPU" if view.gpu_text(r) == "any" else
                                                        f"GPU {view.gpu_text(r)}"), plain)]
    else:
        parts.append((f" {hm(r['end_ts'], now) if r['end_ts'] else ''}"
                      + (f" after {view.run_time(r, r['end_ts'])}" if r["start_ts"] else "")
                      + (f" · {r['reason']}" if r["reason"] else ""), plain))
    parts += [(f" · prio {r['prio']}" if r["prio"] else "", plain),
              (f" · {r['cores']} cores" if r["cores"] else "", plain),
              (f" · estimate {gantt.dur(r['est_s'])}" if r.get("est_s") and st in view.ORDER else "", plain),
              ("" if r["mine"] else f" · {r['user']}", plain)]
    cmd = "(command hidden: not your job)" if r.get("hidden") else command(r.get("cmd") or [])
    rows = [parts, [("$ ", grey), (cmd, plain)]]
    if last and n == 1:                                    # its state is already under its GPU
        rows[0] = [parts[0], ("  log ", grey), (last, plain)]
    elif last:
        rows.insert(2 if n > 2 else 1, [("log ", grey), (last, plain)])
    for row in rows[:n]:
        ln, x = g.line(), 1
        bg = look.row
        g.text(ln, 0, " " * g.w, S(bg=bg))
        for text, style in row:
            text = cut(clean(text), g.w - 1 - x)
            x = g.text(ln, x, text, (style[0], bg, style[2], False))


def frame(snap, sel=0, width=120, height=40, query="", mine_only=False, msg="", color=False,
          timeline=True, finished=False, hist=None, cur=None, marks=(), card=None, folded=True,
          last=None, look=None, setup=None):
    """Return (lines, job ids in the order of the cursor; the first one of a
    row with several). Always `height` lines.
    hist: GPU index -> the last utilisation samples. cur: the id of the job
    under the cursor (if it is not shown, the row number sel). marks: the ids
    chosen with space. card: an open Card, in the place of the timeline.
    look: the user's own (default: the default one). setup: an open
    looks.Setup, in the place of the queue.
    last: the last line of the log of the job under the cursor ("": none);
    None: leave out the lines about that job."""
    look = (look or looks.Look(None, gantt.color_mode(color))).meet(snap)
    me, now = snap["me"], snap["now"]
    rows = shown(snap, query, mine_only, finished, folded)
    ids = [j["id"] for j in rows]
    sel = row_at(rows, cur, sel)
    cur = ids[sel] if ids else None
    bars = {}
    for b in snap["bars"]:
        bars.setdefault(b["id"], b)
    treed = {i for c in snap["gpus"] for i in c["jobs"]}
    queue = [r for r in rows if r["id"] not in treed]
    grey = look.ink("grey")

    g = Grid(width - 1)
    k = snap["cores"]
    ln = g.line()
    x = g.text(ln, 0, " GPUQ TOP ", look.chip())
    x = g.text(ln, x, f"  {clean(me['user'])}  {time.strftime('%H:%M:%S', time.localtime(now))}", grey)
    live = [j for j in snap["jobs"] if view.state_of(j) in view.ORDER]
    for st in ("running", "queued", "held"):
        here = [j for j in live if view.state_of(j) in ((st, "starting") if st == "running" else (st,))]
        own = sum(j["uid"] == me["uid"] for j in here)
        if here or st != "held":
            x = g.text(ln, x + 3, f"{view.GLYPH[st]} {len(here)} {st}", look.state(st, True))
            x = g.text(ln, x, f" ({own} yours)" if 0 < own < len(here) and g.w >= 99 else "", grey)
    flt = " · ".join(t for t in (f"search: {query}" if query else "",
                                 "my jobs only" if mine_only else "") if t)
    if flt:
        x = g.text(ln, x, "   " + flt, look.ink("held", True))
    if x + 20 < g.w:
        x = g.text(ln, x, f"   cores {k['used']}/{k['pool']}", grey)
    look.rest(g, ln, x + 2)
    if height >= 40:
        g.line()

    f = Grid(width - 1)                                    # the lines below: the card, the keys
    if card:
        card.lines(f, look)
    for part in view.wrap(clean(msg), width - 3, 2) if msg else ():
        f.text(f.line(), 0, f" {part} ", look.chip("held"))
    tall = 1
    if card or setup:
        if not msg:
            chips(f, CARD_KEYS if card else SETUP_KEYS, look)
    else:                                                  # as many rows for every job: the screen does not move
        most = 2 if height >= 20 else 1
        tall = len(key_rows(keys_for({"state": "HELD", "mine": True}, len(marks)), f.w, most)[0])
        if not msg:
            chips(f, keys_for(rows[sel] if rows else None, len(marks)), look, most)
        f.lines[:0] = [[[" ", PLAIN]] for _ in range(tall - len(f.lines))]

    # Who gets the lines. The best arrangement that leaves enough of them to
    # the timeline: jobs under their GPU one or two on a line, a queue of 5 or
    # 3 rows, 1 to 3 lines about the job under the cursor.
    lanes = [c["index"] for c in snap["gpus"] if c["allowed"]]
    items = [len(c["jobs"]) + len(c["foreign"]) for c in snap["gpus"]]
    one, two = sum(items), sum((n + 1) // 2 for n in items)
    about = 0 if card or setup or last is None or not rows or height < 20 else \
        look.about if look.about != "auto" else 3 if height >= 40 else 3 - tall
    air = (len(snap["gpus"]) - 1) * (look.air == "spaced" and height >= 30)
    fixed, chart = len(g.lines) + len(snap["gpus"]) + air + 3 + 3 + len(f.lines), []
    many = min(look.queue, max(5, height - fixed - one - about - 2 * len(lanes) - 3))
    few, short, least = (looks.Setup.HEIGHT - 2,) * 3 if setup else (min(len(queue) or 1, n) for n in (many, 3, 4))
    fits = two <= height - fixed + 2 - about - least       # what runs, without a timeline
    if timeline and look.place != "off" and not card and not finished and width >= 80 and lanes and any(
            b["start"] for b in snap["bars"]):
        for under, across, room, n, goal in (
                (one, 1, few, about, 2 * len(lanes) + 2), (one, 1, short, min(about, 1), 2 * len(lanes) + 2),
                (two, 2, few, about, 2 * len(lanes) + 2), (two, 2, short, min(about, 1), len(lanes) + 1),
                (0, 1, short, min(about, 1), 2 * len(lanes))):
            spare = height - fixed - under - room - n - (n != 1)
            if spare >= goal and (under or not fits):      # what runs goes before the timeline
                about = n
                chart = whole(snap, lanes, width - 1, look, waiting=False, room=spare,
                              picked=view.ids_of(rows[sel]) if rows else ())
                room = room if setup else min(room + spare + 2 - len(chart), look.queue + 3)
                break
    if not chart:
        room = height - fixed + 2 - about
        across = 2 if width >= 80 and fits and one > room - least else 1
        under = two if across == 2 else max(0 if setup else min(len(items), one), min(one, room - least))
        room = max(3, room - under)
    gpu_part(g, snap, bars, under, {i for r in rows for i in view.ids_of(r)}, cur, marks, hist, look,
             across, air)
    if about:
        a = Grid(width - 1)
        about_part(a, rows[sel], snap, bars.get(cur), last, about, look)
        f.lines[:0] = [[[" ", PLAIN]] for _ in range(about - len(a.lines))] + a.lines  # the screen does not move
    at = next((n for n, r in enumerate(queue) if r["id"] == cur), 0)
    top = max(0, min(at - room // 2, len(queue) - room))
    here = queue[top:top + room]
    below, ended = len(queue) - top - len(here), snap["ended"]
    body = []
    if chart and look.place == "above":
        body, g = g.render(look.mode).split("\n") + [""] + chart, Grid(width - 1)
    g.line()
    if setup:
        setup.lines(g, look, title)
    else:
        title(g, "QUEUE" if all(view.state_of(r) in view.ORDER for r in queue) else "JOBS", look, (
            (view.counts([j for j in queue for _ in view.ids_of(j)], ()) or "nothing waits", grey),
            (f"↑ {top} above" if top else "", S(bold=True)),
            (f"↓ {below} below" if below else "", S(bold=True)),
            (f"f: {ended['count']} finished" if ended["count"] and not finished and not query else "", grey),
            (f"{ended['failed_today']} of yours failed today" if ended["failed_today"]
             and not finished and not query else "", look.ink("bad", True))))
        if here:
            queue_part(g, queue, top, room, snap, bars, cur, marks, look)
        elif not rows:
            g.text(g.line(), 0, "  Nothing runs or waits." if not query else
                   "  No job matches. Clear the search with / and Enter.", grey)
    body += g.render(look.mode).split("\n")
    if chart and look.place == "below":
        body += [""] + chart
    foot = f.render(look.mode).split("\n")
    body = body[:height - len(foot)]
    return body + [""] * (height - len(foot) - len(body)) + foot, ids


def whole(snap, lanes, w, look, waiting=True, room=None, picked=()):
    """The timeline with a bar for each job. waiting: name also the jobs with
    no planned start. room, picked: see gantt.render_text."""
    now, step = snap["now"], look.meet(snap).hours * 600   # a sixth of them before now
    foreign = {c["index"]: [(f["pid"], f["mem"]) for f in c["foreign"]] for c in snap["gpus"]}
    bars = [b for b in snap["bars"] if b["state"] not in ("done", "failed", "cancelled")
            and (b["start"] or waiting)]
    lines = gantt.render_text(bars, foreign, lanes, now, now - step, now + 5 * step, width=w, table=False,
                              me=snap["me"]["user"], head=False, room=room, picked=picked, look=look).split("\n")
    while lines and not gantt_plain(lines[-1]):
        lines.pop()
    return lines


def page(name, meta, lines, off, width, height, look, fixed=0, end=False):
    """A screen of its own that scrolls: (its lines, the offset it could use).
    fixed: how many first lines stay. end: off counts from the last line."""
    g = Grid(width - 1)
    title(g, name.upper(), look, [(meta, look.ink("grey"))])
    head, lines = lines[:fixed], lines[fixed:]
    room = max(1, height - 2 - fixed)
    off = max(0, min(off, len(lines) - room))
    top = max(0, len(lines) - room - off) if end else off
    body = g.render(look.mode).split("\n") + head + lines[top:top + room]
    f = Grid(width - 1)
    more = len(lines) - top - room
    chips(f, ((("↑↓", "scroll"), ("PgUp PgDn", "faster")) if top or more > 0 else ())
          + ((f"↑ {top}", "lines"),) * bool(top) + ((f"↓ {more}", "lines"),) * (more > 0)
          + (("Esc", "back"), ("q", "back")), look)
    return body + [""] * (height - 1 - len(body)) + f.render(look.mode).split("\n"), off


def help_lines(look):
    g = Grid(100)
    for title, keys in HELP:
        g.text(g.line(), 0, title, S(bold=True))
        for key, word in keys:
            ln = g.line()
            g.text(ln, 2, key, look.ink("accent", True))
            g.text(ln, 12, word)
    return g.render(look.mode).split("\n")


def log_lines(j, w):
    """The end of a job's log; long lines go on in the next row."""
    out = []
    for ln in api.log_tail(j, 0).splitlines():
        ln = clean(ln).rstrip()
        out += [ln[i:i + w] for i in range(0, len(ln), w)] or [""]
    return out


def last_line(j):
    """The last line of the log of a job that started, for the lines about it."""
    if not j or not j["start_ts"] or j.get("hidden") or not j["mine"]:
        return ""
    return next((t for t in (clean(ln).strip() for ln in reversed(api.log_tail(j, 20).splitlines())) if t), "")


def main(once=False, width=None, height=None):
    conf = looks.load(store.load_prefs())
    look = looks.Look(conf, gantt.color_mode())
    if once or not sys.stdout.isatty() or not sys.stdin.isatty():
        lines, _ = frame(api.call("snapshot", finished=0), width=width or 140, height=height or 40, look=look)
        text = "\n".join(look.paint("\n".join(lines).rstrip("\n").split("\n")))
        print(text + "\x1b[0m" * text.endswith("\x1b[K"))
        return
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l")                     # alternate screen, no cursor
    try:
        tty.setcbreak(fd)
        _loop(fd, out, old, conf, look)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        out.flush()


def ready(fd, seconds=None):
    """Wait for a key (poll(), as in the rest of gpuq). seconds None: no limit."""
    p = select.poll()
    p.register(fd, select.POLLIN)
    return bool(p.poll(None if seconds is None else int(seconds * 1000)))


def draw(out, lines):
    out.write("\x1b[H" + "\x1b[K\n".join(lines) + "\x1b[K\x1b[J")
    out.flush()


def split_keys(raw):
    """The keys of one read: two quick presses arrive together."""
    return re.findall(rb"\x1b[\[O][0-9;]*[A-Za-z~]|\x1b[^\x1b]|[^\x00]", raw, re.S)


def _loop(fd, out, cooked, conf, look):
    import termios
    import tty
    sel, cur, query, mine_only, msg, snap, last = 0, None, "", False, "", None, 0.0
    finished, marks, card, setup, folded = False, set(), None, None, True
    screen, off, log = "", 0, []                          # "", keys, timeline or log; its scroll
    hist, typed = {}, []                                  # GPU -> last 12 utilisations; keys to do
    tail = None, ""                                       # (job and refresh, last line of its log)

    def prompt(text):
        """Ask on the last line; the terminal edits the line (cooked mode)."""
        typed.clear()
        h = shutil.get_terminal_size((120, 40)).lines
        out.write(f"\x1b[{h};1H" + look.paint([f"\x1b[K\x1b[1m{text}\x1b[0m "])[0] + "\x1b[?25h")
        out.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, cooked)
        try:
            return os.read(fd, 1024).decode(errors="replace").strip()
        finally:
            tty.setcbreak(fd)
            out.write("\x1b[?25l")

    def change(ids, act):
        """Do act(), then say what it changed."""
        old = snap
        try:
            act()
        finally:
            fresh = api.call("snapshot", finished=0)
        text = view.changed(ids, old, fresh).split("\n")
        return text[0] + (f"   (and {len(text) - 1} more)" if len(text) > 1 else "")

    while True:
        if time.time() - last >= look.every:
            try:
                snap = api.call("snapshot", finished=1000 if finished or query else 0)
                last = time.time()
                for c in snap["gpus"]:
                    hist[c["index"]] = (hist.get(c["index"], []) + [c["util"]])[-HISTORY:]
            except UserError as e:
                msg, last = str(e), time.time()
        size = shutil.get_terminal_size((120, 40))
        w, h = size.columns, size.lines
        if snap:
            table = shown(snap, query, mine_only, finished, folded)
            sel = row_at(table, cur, sel)
            j = table[sel] if table else None
            if j and tail[0] != (j["id"], last) and not typed:
                tail = (j["id"], last), last_line(j)
            if screen == "keys":
                lines, off = page("keys", "", help_lines(look), off, w, h, look)
            elif screen == "timeline":
                lanes = [c["index"] for c in snap["gpus"] if c["allowed"]]
                step = look.hours * 600
                lines, off = page("timeline", f"{hm(snap['now'] - step)} → {hm(snap['now'] + 5 * step)}",
                                  whole(snap, lanes, w - 1, look), off, w, h, look, fixed=2)
            elif screen == "log" and j:
                if not off:                               # scrolled up: it stays as it is
                    log = log_lines(j, w - 1)
                lines, off = page(f"log of #{j['id']}", clean(j["name"]).strip()[:w // 2] + "  "
                                  + ("End: follow it again" if off else view.state_of(j)),
                                  log, off, w, h, look, end=True)
            else:
                lines, _ = frame(snap, sel, w, h, query, mine_only, msg, look=look, setup=setup, finished=finished,
                                 hist=hist, cur=cur, marks=marks, card=card, folded=folded,
                                 last=tail[1] if j and tail[0] and tail[0][0] == j["id"] else "")
            ids = [r["id"] for r in table]
        else:
            lines, ids, table = [msg or "waiting for gpuq ..."], [], []
        draw(out, look.paint(lines))
        if not typed:
            if not ready(fd, 1.0):
                continue
            typed += split_keys(os.read(fd, 64))
            if not typed:
                continue
        k = typed.pop(0)
        msg = ""
        sel = row_at(table, cur, sel)
        jid = cur = ids[sel] if ids else None             # the cursor stays on its job
        rows = {x["id"]: x for x in snap["jobs"]} if snap else {}
        there = [i for r in table for i in view.ids_of(r)]
        marks &= set(there)
        j = rows.get(jid)
        todo = [i for i in there if i in marks] or (view.ids_of(table[sel]) if table else [])
        try:
            if card:
                did = card.key(k)
                if did == "save":
                    msg = change(card.ids, card.save)
                if did:
                    card, marks, last = None, set(), 0.0
                continue
            if setup:
                did = setup.key(k, UP, DOWN, LEFT, RIGHT)
                if did == "save":
                    try:
                        store.save_prefs(top=setup.result())
                    except OSError as e:
                        raise UserError(f"not saved: {e}")
                    conf, msg = setup.result(), f"saved in {store.prefs_path()}"
                setup = None if did else setup
                look = setup.look(look.mode) if setup else looks.Look(conf, look.mode)
                continue
            step = next((n for keys, n in ((UP, -1), (DOWN, 1), (PGUP, -10), (PGDN, 10),
                                           (HOME, -10**6), (LAST, 10**6)) if k in keys), 0)
            if screen:                                    # any other key closes it
                step *= -1 if screen == "log" else 1
                off, screen = (max(0, off + step), screen) if step else (0, "")
                continue
            if step:
                sel = max(0, min(sel + step, len(ids) - 1))
                cur = ids[sel] if ids else None
                continue                                  # nothing changed: no new request
            if k == b"\x1b" and marks:
                marks = set()
            elif k in (b"q", b"\x1b"):
                return
            elif k in (b"?", b"t"):
                screen, off = "keys" if k == b"?" else "timeline", 0
                continue
            elif k == b"m" and snap:
                setup = looks.Setup(conf)
                continue
            elif k == b"x":
                folded = not folded
            elif k == b"f":
                finished = not finished
            elif k == b"/":
                query, sel, cur = prompt("search (empty: all jobs):"), 0, None
            elif k == b"u":
                mine_only = not mine_only
            elif k == b"g":
                v = prompt(f"shared GPU set (now {snap['config']['gpus']}), e.g. 1,2,3 or all:")
                if v:
                    api.call("set_config", gpus=v)
            elif k == b"F":
                shut = " ".join(map(str, snap.get("closed", ())))
                v = prompt(f"GPUs to close to your jobs, or to open again (closed now: {shut or 'none'}):")
                if v:
                    on = not set(v.replace(",", " ").split()) <= set(shut.split())
                    r = api.call("free", gpus=v, on=on)
                    msg = "closed to your jobs: " + (" ".join(f"GPU {i}" for i in r["closed"]) or "no GPU")
                    if on and r["running"] and prompt(
                            f"{len(r['running'])} of your jobs run there: stop them and start them again "
                            "from zero elsewhere? [y/N]").lower() == "y":
                        api.each(r["running"], lambda i: api.call("requeue", id=i))
            elif j is None:
                continue
            elif k == b" ":
                if not j["mine"]:
                    raise UserError(f"#{jid} belongs to {j['user']}")
                row = set(view.ids_of(table[sel]))
                marks = marks - row if row <= marks else marks | row
                sel = min(sel + 1, len(ids) - 1)
                cur = ids[sel]
            elif k in (b"\n", b"\r"):
                bad = next((rows[i] for i in todo if rows[i]["state"] not in QUEUED
                            or not rows[i]["mine"]), None)
                if bad:
                    raise UserError(f"#{bad['id']} " + (
                        f"is {view.state_of(bad)}: only queued jobs can change" if bad["mine"]
                        else f"belongs to {bad['user']}"))
                card = Card([rows[i] for i in todo],
                            [c["index"] for c in snap["gpus"] if c["allowed"]])
            elif k == b"h":
                on = any(rows[i]["state"] == "PENDING" for i in todo)
                api.each([i for i in todo if rows[i]["state"] != "HELD" or not on],
                         lambda i: api.call("hold", id=i, on=on))
            elif k == b"c":
                what = f"#{jid} {clean(j['name'])}" if len(todo) == 1 else \
                    f"{len(todo)} jobs ({' '.join(f'#{i}' for i in todo)[:w - 40]})"
                if prompt(f"cancel {what}? [y/N]").lower() == "y":
                    api.each(todo, lambda i: api.call("cancel", id=i, grace=10))
            elif k == b"r":
                new = []
                api.each(todo, lambda i: new.append(api.call("retry", id=i)["id"]))
                msg = "queued again as " + " ".join(f"#{i}" for i in new)
            elif k == b"R":
                live = [i for i in todo if view.state_of(rows[i]) in LIVE]
                if not live or prompt(f"stop {' '.join(f'#{i}' for i in live)[:w - 60]} and start again "
                                      "from zero, same id? [y/N]").lower() == "y":
                    api.each(todo, lambda i: api.call("requeue", id=i))
                    msg = "queued again: " + " ".join(f"#{i}" for i in todo)
                    api.ensure_agent()
            elif k in (b"+", b"-"):
                msg = change(todo, lambda: api.each(todo, lambda i: api.call(
                    "set_job", id=i, prio=rows[i]["prio"] + (1 if k == b"+" else -1))))
            elif k in (b"[", b"]"):
                own = {i for i, x in rows.items() if x["state"] in QUEUED and x["mine"]}
                bad = next((i for i in todo if i not in own), None)
                if bad:
                    raise UserError(f"#{bad}: only your queued jobs can move")
                place = lambda i: (-rows[i]["prio"], rows[i]["seq"])  # noqa: E731
                todo.sort(key=place)
                # past all the jobs of the next row of yours, also one that a search hides
                near = [[i for i in view.ids_of(r) if i in own and i not in todo]
                        for r in shown(snap, folded=folded)]
                if k == b"[":
                    near = [r[0] for r in near if r and place(r[0]) < place(todo[0])]
                    where = {"before": max(near, key=place)} if near else None
                else:
                    near = [r[-1] for r in near if r and place(r[-1]) > place(todo[-1])]
                    where = {"after": min(near, key=place)} if near else None
                if where:
                    msg = change(todo, lambda: api.move_jobs(todo, **where))
            elif k == b"p":
                v = prompt(f"pin {' '.join(f'#{i}' for i in todo)} to GPUs (e.g. 2,3; 'any'):")
                if v:
                    msg = change(todo, lambda: api.each(todo, lambda i: api.call(
                        "set_job", id=i, gpu_ids=v)))
            elif k == b"l":
                screen, off = "log", 0
                continue
            last = 0.0
        except (UserError, ValueError) as e:
            msg = str(e).replace("\n", " · ")
