"""`gq top`: a live view with keys (standard library, no curses).

One screen, top to bottom: the GPUs (each with its jobs as a tree, in the
look of a labstatus dashboard), the jobs (the same table as `gq`), the
timeline, the keys. Colours are those of `gq` and `gq gantt`.
Enter opens the card of a queued job: its GPU, priority, memory, mode and
place, changed with the arrows or by typing. Space marks several jobs; then a
key or the card acts on all of them. The last line names the keys that work
on the job under the cursor; ? lists every key (HELP).
Finished jobs are hidden until f (or a search) asks for them.
Without a terminal (or with --once) it prints one frame.
"""
import itertools
import os
import re
import select
import shutil
import sys
import time

from . import api, gantt, store, view
from .gantt import GREY, PLAIN, Grid, S
from .ops import UserError
from .store import clean, fmt_mem, parse_mem

UP, DOWN = (b"\x1b[A", b"\x1bOA", b"k"), (b"\x1b[B", b"\x1bOB", b"j")
LEFT, RIGHT = (b"\x1b[D", b"\x1bOD"), (b"\x1b[C", b"\x1bOC")

QUEUED = ("PENDING", "HELD")
END = (("?", "all keys"), ("q", "quit"))
HELP = (("↑ ↓  j k", "select a job"), ("Enter", "change it: GPU, priority, memory, mode, place"),
        ("Space", "mark it; the keys below then act on every marked job (Esc: unmark)"),
        ("+  -", "raise or lower its priority"), ("[  ]", "move it up or down in the queue"),
        ("p", "pin it to GPUs"), ("m", "switch shareable / reserved (GPU alone)"),
        ("h", "hold a queued job, or release a held one"), ("c", "cancel (asks first)"),
        ("r", "queue it again"), ("l", "the end of its log"),
        ("g", "change the shared GPU set"),
        ("/", "search by id, name or user (empty: all)"), ("u", "only my jobs"),
        ("f", "show or hide finished jobs"),
        ("x", "similar queued jobs: one line for all (a key acts on all), or one each"),
        ("t", "timeline on or off"), ("q  Esc", "quit"))
CARD_KEYS = (("↑↓", "field"), ("←→", "change"), ("0-9", "type a value"), ("Enter", "save"),
             ("Esc", "close"))


def keys_for(j, marked=0):
    """The keys that do something for the job under the cursor (or the marked ones)."""
    if j is None:
        return (("/", "search"), ("f", "finished")) + END
    if not j.get("mine") and not marked:
        return (("↑↓", "select"), ("u", "only my jobs"), ("/", "search"), ("f", "finished")) + END
    mark = (("Space", f"{marked} marked" if marked else "mark"),)
    if j["state"] in QUEUED:  # the first ones are those a narrow window keeps
        own = (("Enter", "change"),) + mark + (
            ("+-", "priority"), ("c", "cancel"),
            ("h", "hold" if j["state"] == "PENDING" else "release"), ("[ ]", "move"))
    elif j["state"] in store.TERMINAL:
        own = (("r", "retry"), ("l", "log")) + mark
    else:
        own = (("l", "log"), ("c", "cancel")) + mark
    return own + (("/", "search"), ("f", "finished")) + END


def chips(g, pairs, mode):
    """A line of keys: the key bright, what it does grey. The last two always fit."""
    pairs = list(pairs)
    while len(pairs) > 2 and sum(len(k) + len(w) + 4 for k, w in pairs) > g.w + 3:
        pairs.pop(-3)
    ln, x = g.line(), 0
    for key, word in pairs:
        x = g.text(ln, x, key, S(fg=view.ACCENT if mode else None, bold=True))
        x = g.text(ln, x, " " + word + "   ", S(fg=GREY) if mode else PLAIN)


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

    def lines(self, g, mode):
        j = self.jobs[0]
        gantt.header(g, f"change #{j['id']} {clean(j['name']).strip()[:40]}" if len(self.ids) == 1
                     else f"change {len(self.ids)} jobs", "" if len(self.ids) == 1 else
                     " ".join(f"#{i}" for i in self.ids), mode)
        for k, (name, _, val, _, _, tip) in enumerate(self.fields):
            ln, on, new = g.line(), k == self.at, val != self.old[k]
            g.text(ln, 0, "▸ " if on else "  ", S(fg=view.ACCENT if mode else None, bold=True))
            g.text(ln, 2, name, S(bold=on))
            text = "various" if val is None else val
            x = g.text(ln, 13, f"‹ {text} ›" if on else f"  {text}  ",
                       S(fg=view.YELLOW if new and mode else None, bold=on or new))
            was = f"was {self.old[k] or 'various'} · " if new and self.fields[k][1] else ""
            g.text(ln, max(x + 2, 32), was + tip, S(fg=GREY) if mode else PLAIN)


def gantt_plain(line):
    """The text of a rendered line, without colour codes and spaces."""
    return re.sub("\x1b\\[[0-9;]*m", "", line).strip()


def shown(snap, query="", mine_only=False, finished=False, folded=True):
    """The rows of the job table: jobs, or similar queued jobs together (view.fold)."""
    rows = view.sort_jobs([j for j in snap["jobs"]
                           if (finished or query or view.state_of(j) in view.ORDER)
                           and (not mine_only or j["uid"] == snap["me"]["uid"])
                           and (not query or query.lower()
                                in f"{j['id']} {j['name']} {j['user']}".lower())])
    return view.fold(rows) if folded else rows


def row_at(rows, cur, sel):
    """The number of the row that holds the job cur, else sel if there is such a row."""
    return next((n for n, r in enumerate(rows) if cur in view.ids_of(r)),
                max(0, min(sel, len(rows) - 1)))


def frame(snap, sel=0, width=120, height=40, query="", mine_only=False, msg="", color=False,
          timeline=True, keys=False, finished=False, hist=None, cur=None, marks=(), card=None,
          folded=True):
    """Return (lines, job ids in list order; the first one of a row with
    several). Always `height` lines.
    hist: GPU index -> the last utilisation samples. cur: the id of the job
    under the cursor (if it is not shown, the row number sel). marks: the ids
    chosen with space. card: an open Card, in the place of the timeline."""
    mode = gantt.color_mode(color)
    me, now = snap["me"], snap["now"]
    jobs = shown(snap, query, mine_only, finished, folded)
    ids = [j["id"] for j in jobs]
    sel = row_at(jobs, cur, sel)

    g = Grid(width - 1)
    k = snap["cores"]
    ln, x = gantt.header(g, "gpuq top", f"{clean(me['user'])}  "
                         f"{time.strftime('%H:%M:%S', time.localtime(now))}", mode)
    live = [j for j in snap["jobs"] if view.state_of(j) in view.ORDER]
    for st in ("running", "queued", "held"):
        n = sum(view.state_of(j) in ((st, "starting") if st == "running" else (st,)) for j in live)
        if n or st != "held":
            x = g.text(ln, x, "   " + f"{view.GLYPH[st]} {n} {st}",
                       S(fg=gantt.STATE_RGB[st], bold=True) if mode else PLAIN)
    flt = " · ".join(t for t in (f"search: {query}" if query else "",
                                 "my jobs only" if mine_only else "") if t)
    x = g.text(ln, x, f"   cores {k['used']}/{k['pool']}", S(fg=GREY) if mode else PLAIN)
    if flt:
        g.text(ln, x, "   " + flt, S(fg=view.YELLOW, bold=True) if mode else PLAIN)
    ngpu = max(1, len(snap["gpus"]))
    view.gpu_tree(g, snap, mode, cap=max(1, min(3, (height - 32) // ngpu)), hist=hist)
    g.line()
    head = len(g.lines) + 1                               # + the jobs bar

    if keys:
        gantt.header(g, "keys", "", mode)
        for key, word in HELP:
            ln = g.line()
            g.text(ln, 2, key, S(fg=view.ACCENT if mode else None, bold=True))
            g.text(ln, 14, word)
        body, chart = g.render(mode).split("\n"), []
    else:
        # The timeline shows what runs and what waits; finished jobs are in the table.
        lanes = [c["index"] for c in snap["gpus"] if c["allowed"]]
        chart = []
        if card:
            panel = Grid(width - 1)
            panel.line()
            card.lines(panel, mode)
            chart = panel.render(mode).split("\n")
        elif timeline and height >= 24 and width >= 80 and lanes:
            foreign = {c["index"]: [(f["pid"], f["mem"]) for f in c["foreign"]]
                       for c in snap["gpus"]}
            bars = [b for b in snap["bars"] if b["state"] not in ("done", "failed", "cancelled")]
            bar = Grid(width - 1)
            gantt.header(bar, "timeline", f"{gantt.hm(now - 2 * 3600)} → "
                                          f"{gantt.hm(now + 10 * 3600)}", mode)
            chart = ["", bar.render(mode)] + gantt.render_text(
                bars, foreign, lanes, now, now - 2 * 3600, now + 10 * 3600,
                color=color, width=width - 1, table=False, me=me["user"], head=False,
            ).split("\n")
            while chart and not gantt_plain(chart[-1]):
                chart.pop()
        need = min(len(jobs), 6) + 4                       # table head, a few rows, the "below" line
        if not card:                                       # the card is always whole
            chart = chart[:max(0, height - head - need - 1)]
            if len(chart) < 6:
                chart = []
        room = max(3, height - head - 5 - len(chart))     # table head, 2 hint lines, gap, keys
        room = min(room, max(3, len(jobs)))
        top = max(0, min(sel - room + 1, len(jobs) - room))
        gantt.header(g, "jobs", view.counts([j for j in jobs for _ in view.ids_of(j)])
                     if jobs else "", mode)
        if jobs:
            view.job_table(g, jobs[top:top + room], snap["bars"], now, me["user"], mode,
                           sel=ids[sel], marks=marks)
            rest = len(jobs) - top - room
            if top or rest > 0:
                view.hint(g, "  " + " · ".join(t for t in (f"↑ {top} above" if top else "",
                                                           f"↓ {rest} below" if rest > 0 else "")
                                               if t), mode)
        else:
            view.hint(g, "Nothing runs or waits." if not query else
                      "No job matches. Clear the search with / and Enter.", mode)
        if snap["ended"]["count"] and not finished and not query:
            bad = snap["ended"]["failed_today"]
            ln = g.line()
            x = g.text(ln, 2, f"{snap['ended']['count']} finished jobs hidden", S(fg=GREY) if mode else PLAIN)
            if bad:
                x = g.text(ln, x, f" · {bad} of yours failed today", S(fg=gantt.RED, bold=True)
                           if mode else PLAIN)
            g.text(ln, x, " · f shows them", S(fg=GREY) if mode else PLAIN)
        body = g.render(mode).split("\n")
    f = Grid(width - 1)
    for part in view.wrap(clean(msg), width - 3, 2) if msg else ():
        f.text(f.line(), 0, f" {part} ", S(fg=gantt.INK, bg=view.YELLOW, bold=True)
               if mode else PLAIN)
    foot = max(2, len(f.lines))                          # one empty line above the keys
    if card:                                               # a low window: the card stays
        body = body[:max(0, height - foot - len(chart))]
    lines = (body + chart)[:height - foot]
    lines += [""] * (height - max(1, len(f.lines)) - len(lines))
    if not msg:
        chips(f, CARD_KEYS if card else keys_for(jobs[sel] if jobs else None, len(marks)), mode)
    return lines + f.render(mode).split("\n"), ids


def main(once=False, width=None, height=None):
    if once or not sys.stdout.isatty() or not sys.stdin.isatty():
        lines, _ = frame(api.call("snapshot", finished=0), width=width or 140, height=height or 40,
                         color=None if sys.stdout.isatty() else False)
        print("\n".join(lines).rstrip("\n"))
        return
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l")                     # alternate screen, no cursor
    try:
        tty.setcbreak(fd)
        _loop(fd, out, old)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write("\x1b[?25h\x1b[?1049l")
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


def _loop(fd, out, cooked):
    import termios
    import tty
    sel, cur, query, mine_only, msg, snap, last = 0, None, "", False, "", None, 0.0
    timeline, keys, finished, marks, card, folded = True, False, False, set(), None, True
    hist, typed = {}, []                                  # GPU -> last 12 utilisations; keys to do

    def prompt(text):
        """Ask on the last line; the terminal edits the line (cooked mode)."""
        typed.clear()
        h = shutil.get_terminal_size((120, 40)).lines
        out.write(f"\x1b[{h};1H\x1b[K\x1b[1m{text}\x1b[0m \x1b[?25h")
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
        if time.time() - last >= 2:
            try:
                snap = api.call("snapshot", finished=1000 if finished or query else 0)
                last = time.time()
                for c in snap["gpus"]:
                    hist[c["index"]] = (hist.get(c["index"], []) + [c["util"]])[-gantt.SPARK_W:]
            except UserError as e:
                msg, last = str(e), time.time()
        size = shutil.get_terminal_size((120, 40))
        w, h = size.columns, size.lines
        if snap:
            lines, ids = frame(snap, sel, w, h, query, mine_only, msg, color=None,
                               timeline=timeline, keys=keys, finished=finished, hist=hist,
                               cur=cur, marks=marks, card=card, folded=folded)
            table = shown(snap, query, mine_only, finished, folded)
        else:
            lines, ids, table = [msg or "waiting for gpuq ..."], [], []
        draw(out, lines)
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
            if keys:                                      # any key closes the key list
                keys = False
            elif k == b"\x1b" and marks:
                marks = set()
            elif k in (b"q", b"\x1b"):
                return
            elif k in DOWN + UP:
                sel = max(0, min(sel + (1 if k in DOWN else -1), len(ids) - 1))
                cur = ids[sel] if ids else None
                continue                                  # nothing changed: no new request
            elif k == b"?":
                keys = True
            elif k == b"t":
                timeline = not timeline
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
            elif k == b"m":
                to = "reserved" if j["mode"] == "shareable" else "shareable"
                msg = change(todo, lambda: api.each(todo, lambda i: api.call(
                    "set_job", id=i, mode=to)))
            elif k == b"l":
                d = api.call("job_detail", id=jid)
                tail = [clean(ln)[:w - 1] for ln in api.log_tail(d, h - 2).splitlines()[-(h - 2):]]
                tail += [""] * (h - 1 - len(tail))
                draw(out, tail + [f"\x1b[7m log of #{jid} · any key to go back \x1b[0m"])
                typed.clear()
                ready(fd)
                os.read(fd, 64)
            last = 0.0
        except (UserError, ValueError) as e:
            msg = str(e).replace("\n", " · ")
