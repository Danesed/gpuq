"""`gq top`: a live view with keys (standard library, no curses).

One screen, top to bottom: the GPUs (each with its jobs as a tree, in the
look of a labstatus dashboard), the jobs (the same table as `gq`), the
timeline, the keys. Colours are those of `gq` and `gq gantt`.
Keys: arrows or j/k select a job; l log; h hold/release; c cancel (asks y/n);
r retry; +/- priority; [ ] move up/down; p pin GPUs; m switch mode; g shared
GPU set; / search; u my jobs only; f finished jobs on/off; t timeline on/off;
? all keys; q quit. Finished jobs are hidden until f (or a search) asks for them.
Without a terminal (or with --once) it prints one frame.
"""
import os
import re
import select
import shutil
import sys
import time

from . import api, gantt, view
from .gantt import GREY, PLAIN, Grid, S
from .ops import UserError
from .store import clean

KEYS = (("↑↓", "select"), ("l", "log"), ("h", "hold"), ("c", "cancel"), ("r", "retry"),
        ("/", "search"), ("f", "finished"), ("?", "all keys"), ("q", "quit"))
HELP = (("↑ ↓  j k", "select a job"), ("l", "the end of its log"),
        ("h", "hold a queued job, or release a held one"), ("c", "cancel (asks first)"),
        ("r", "queue it again"), ("+  -", "raise or lower its priority"),
        ("[  ]", "move it up or down in the queue"), ("p", "pin it to GPUs"),
        ("m", "switch shareable / reserved (GPU alone)"), ("g", "change the shared GPU set"),
        ("/", "search by id, name or user (empty: all)"), ("u", "only my jobs"),
        ("f", "show or hide finished jobs"),
        ("t", "timeline on or off"), ("q  Esc", "quit"))


def chips(g, pairs, mode):
    """A line of keys: the key bright, what it does grey."""
    ln, x = g.line(), 0
    for key, word in pairs:
        if x + len(key) + len(word) + 3 > g.w:
            break
        x = g.text(ln, x, key, S(fg=view.ACCENT if mode else None, bold=True))
        x = g.text(ln, x, " " + word + "   ", S(fg=GREY) if mode else PLAIN)


def gantt_plain(line):
    """The text of a rendered line, without colour codes and spaces."""
    return re.sub("\x1b\\[[0-9;]*m", "", line).strip()


def frame(snap, sel=0, width=120, height=40, query="", mine_only=False, msg="", color=False,
          timeline=True, keys=False, finished=False, hist=None):
    """Return (lines, job ids in list order). Always `height` lines.
    hist: GPU index -> the last utilisation samples."""
    mode = gantt.color_mode(color)
    me, now = snap["me"], snap["now"]
    ended = [j for j in snap["jobs"] if view.state_of(j) not in view.ORDER]
    jobs = view.sort_jobs([j for j in snap["jobs"]
                           if (finished or query or view.state_of(j) in view.ORDER)
                           and (not mine_only or j["uid"] == me["uid"])
                           and (not query or query.lower()
                                in f"{j['id']} {j['name']} {j['user']}".lower())])
    ids = [j["id"] for j in jobs]
    sel = max(0, min(sel, len(ids) - 1))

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
        if timeline and height >= 24 and width >= 80 and lanes:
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
        chart = chart[:max(0, height - head - need - 1)]
        if len(chart) < 6:
            chart = []
        room = max(3, height - head - 5 - len(chart))     # table head, 2 hint lines, gap, keys
        room = min(room, max(3, len(jobs)))
        top = max(0, min(sel - room + 1, len(jobs) - room))
        gantt.header(g, "jobs", view.counts(jobs) if jobs else "", mode)
        if jobs:
            view.job_table(g, jobs[top:top + room], snap["bars"], now, me["user"], mode,
                           sel=ids[sel])
            rest = len(jobs) - top - room
            if top or rest > 0:
                view.hint(g, "  " + " · ".join(t for t in (f"↑ {top} above" if top else "",
                                                           f"↓ {rest} below" if rest > 0 else "")
                                               if t), mode)
        else:
            view.hint(g, "Nothing runs or waits." if not query else
                      "No job matches. Clear the search with / and Enter.", mode)
        if ended and not finished and not query:
            bad = sum(view.state_of(j) == "failed" and j["uid"] == me["uid"]
                      and (j.get("end_ts") or 0) > now - 86400 for j in ended)
            ln = g.line()
            x = g.text(ln, 2, f"{len(ended)} finished jobs hidden", S(fg=GREY) if mode else PLAIN)
            if bad:
                x = g.text(ln, x, f" · {bad} of yours failed today", S(fg=gantt.RED, bold=True)
                           if mode else PLAIN)
            g.text(ln, x, " · f shows them", S(fg=GREY) if mode else PLAIN)
        body = g.render(mode).split("\n")
    lines = (body + chart)[:height - 2]                  # one empty line above the keys
    lines += [""] * (height - 1 - len(lines))
    f = Grid(width - 1)
    if msg:
        f.text(f.line(), 0, " " + clean(msg) + " ", S(fg=gantt.INK, bg=view.YELLOW, bold=True)
               if mode else PLAIN)
    else:
        chips(f, KEYS, mode)
    return lines + [f.render(mode)], ids


def main(once=False, width=None, height=None):
    if once or not sys.stdout.isatty() or not sys.stdin.isatty():
        lines, _ = frame(api.call("snapshot"), width=width or 140, height=height or 40,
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


def _loop(fd, out, cooked):
    import termios
    import tty
    sel, query, mine_only, msg, snap, last = 0, "", False, "", None, 0.0
    timeline, keys, finished = True, False, False
    hist = {}                                             # GPU -> last 12 utilisations

    def prompt(text):
        """Ask on the last line; the terminal edits the line (cooked mode)."""
        h = shutil.get_terminal_size((120, 40)).lines
        out.write(f"\x1b[{h};1H\x1b[K\x1b[1m{text}\x1b[0m \x1b[?25h")
        out.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, cooked)
        try:
            return os.read(fd, 1024).decode(errors="replace").strip()
        finally:
            tty.setcbreak(fd)
            out.write("\x1b[?25l")

    while True:
        if time.time() - last >= 2:
            try:
                snap, last = api.call("snapshot"), time.time()
                for c in snap["gpus"]:
                    hist[c["index"]] = (hist.get(c["index"], []) + [c["util"]])[-gantt.SPARK_W:]
            except UserError as e:
                msg, last = str(e), time.time()
        size = shutil.get_terminal_size((120, 40))
        w, h = size.columns, size.lines
        if snap:
            lines, ids = frame(snap, sel, w, h, query, mine_only, msg, color=None,
                               timeline=timeline, keys=keys, finished=finished, hist=hist)
        else:
            lines, ids = [msg or "waiting for gpuq ..."], []
        draw(out, lines)
        if not ready(fd, 1.0):
            continue
        k = os.read(fd, 16)
        msg = ""
        sel = max(0, min(sel, len(ids) - 1))
        jid = ids[sel] if ids else None
        j = next((x for x in snap["jobs"] if x["id"] == jid), None) if snap else None
        try:
            if keys:                                      # any key closes the key list
                keys = False
            elif k in (b"q", b"\x1b"):
                return
            elif k in (b"\x1b[B", b"\x1bOB", b"j"):
                sel = min(sel + 1, max(0, len(ids) - 1))
            elif k in (b"\x1b[A", b"\x1bOA", b"k"):
                sel = max(0, sel - 1)
            elif k == b"?":
                keys = True
            elif k == b"t":
                timeline = not timeline
            elif k == b"f":
                finished, sel = not finished, 0
            elif k == b"/":
                query, sel = prompt("search (empty: all jobs):"), 0
            elif k == b"u":
                mine_only, sel = not mine_only, 0
            elif k == b"g":
                v = prompt(f"shared GPU set (now {snap['config']['gpus']}), e.g. 1,2,3 or all:")
                if v:
                    api.call("set_config", gpus=v)
            elif j is None:
                continue
            elif k == b"h":
                api.call("hold", id=jid, on=j["state"] == "PENDING")
            elif k == b"c":
                if prompt(f"cancel #{jid} {clean(j['name'])}? [y/N]").lower() == "y":
                    api.call("cancel", id=jid, grace=10)
            elif k == b"r":
                msg = f"queued again as #{api.call('retry', id=jid)['id']}"
            elif k in (b"+", b"-"):
                api.call("set_job", id=jid, prio=j["prio"] + (1 if k == b"+" else -1))
            elif k in (b"[", b"]"):
                same = [x for x in snap["jobs"] if x["state"] in ("PENDING", "HELD")
                        and x["prio"] == j["prio"]]
                same.sort(key=lambda x: x["seq"])
                i = [x["id"] for x in same].index(jid)
                if k == b"[" and i > 0:
                    api.call("move", id=jid, before=same[i - 1]["id"])
                elif k == b"]" and i + 1 < len(same):
                    api.call("move", id=jid, after=same[i + 1]["id"])
            elif k == b"p":
                v = prompt(f"pin #{jid} to GPUs (e.g. 2,3; 'any'):")
                if v:
                    api.call("set_job", id=jid, gpu_ids=v)
            elif k == b"m":
                api.call("set_job", id=jid, mode="reserved" if j["mode"] == "shareable"
                         else "shareable")
            elif k == b"l":
                d = api.call("job_detail", id=jid)
                tail = [clean(ln)[:w - 1] for ln in api.log_tail(d, h - 2).splitlines()[-(h - 2):]]
                tail += [""] * (h - 1 - len(tail))
                draw(out, tail + [f"\x1b[7m log of #{jid} · any key to go back \x1b[0m"])
                ready(fd)
                os.read(fd, 16)
            last = 0.0
        except (UserError, ValueError) as e:
            msg = str(e)
