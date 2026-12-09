"""`gq top`: an htop-like live view (curses, standard library).

Keys: arrows select a job; h hold/release; c cancel (asks y/n); r retry;
+/- priority; [ ] move up/down; p pin GPUs; m switch mode; g shared GPU set;
l log tail; / search; u my jobs only; q quit.
Without a terminal (or with --once) it prints one frame as plain text.
"""
import sys
import time

from . import api, gantt
from .ops import UserError
from .store import clean, fmt_mem

ORDER = {"RUNNING": 0, "STARTING": 0, "ADMITTED": 0, "PENDING": 1, "HELD": 2,
         "DONE": 3, "FAILED": 3, "CANCELLED": 3}
KEYS = ("↑↓ select  h hold/release  c cancel  r retry  +/- prio  [ ] move  p pin GPUs  "
        "m mode  g GPU set  l log  / search  u mine  q quit")


def meter(c, w):
    """Memory bar: # our jobs, = reserved, ! foreign, . free."""
    tot = max(1, c["total"])
    parts = [("#", c["ours_used"]), ("=", c["reserved"]), ("!", c["foreign_used"])]
    s = "".join(ch * int(round(w * v / tot)) for ch, v in parts)[:w]
    return s + "." * (w - len(s))


def frame(snap, sel=0, width=120, height=40, query="", mine_only=False, msg=""):
    """Return (lines, job ids in list order). A line is (text, style)."""
    me = snap["me"]
    lines = [(f" gpuq top · {me['user']} · {me['mode']} mode · "
              f"{time.strftime('%H:%M:%S', time.localtime(snap['now']))} · "
              f"allowed GPUs {snap['config']['gpus']} · cores free "
              f"{snap['cores']['free']}/{snap['cores']['pool']}", "title")]
    for c in snap["gpus"]:
        jobs = " ".join(f"#{j}" for j in c["jobs"]) or "-"
        fr = f" foreign {len(c['foreign'])}p {fmt_mem(c['foreign_used'])}" if c["foreign"] else ""
        lines.append((f" GPU{c['index']} {'  ' if c['allowed'] else 'x '}[{meter(c, 30)}] "
                      f"avail {fmt_mem(c['avail']):>6} of {fmt_mem(c['total'])}  util "
                      f"{c['util']:>3}%  jobs {jobs}{fr}", "gpu" if c["allowed"] else "dim"))
    lines.append(("", None))
    jobs = [j for j in snap["jobs"]
            if (not mine_only or j["uid"] == me["uid"])
            and (not query or query.lower() in f"{j['id']} {j['name']} {j['user']}".lower())]
    jobs.sort(key=lambda j: (ORDER[j["state"]], -j["prio"], j["seq"], -j["id"]))
    lines.append((f"   {'ID':>4} {'USER':<9} {'STATE':<9} {'PRIO':>4} {'MODE':<9} "
                  f"{'MEM':>7} {'GPUS':<6} {'CORES':<10} NAME / NOTE", "head"))
    gantt_h = max(6, min(14, len(snap["gpus"]) * 2 + 4))
    room = max(3, height - len(lines) - gantt_h - 3)
    top = max(0, min(sel - room + 1, len(jobs) - room))
    for k, j in enumerate(jobs[top:top + room], top):
        mem = ("learn" if j["learning"] else "whole" if j["mode"] == "reserved"
               and not j["mem_mb"] else fmt_mem(j["mem_mb"]))
        cores = f"{len(j['cpus'].split(','))} given" if j["cpus"] else str(j["cores"])
        mark = ">" if k == sel else " "
        style = "sel" if k == sel else ("mine" if j["uid"] == me["uid"] else None)
        lines.append((f" {mark} {j['id']:>4} {j['user'][:9]:<9} {j['state']:<9} {j['prio']:>4} "
                      f"{j['mode']:<9} {mem:>7} {(j['gpus'] or '-')[:6]:<6} "
                      f"{cores:<10} {j['name']}"
                      + (f"  ({j['reason']})" if j["reason"] else ""), style))
    lines.append(("", None))
    foreign = {c["index"]: [(f["pid"], f["mem"]) for f in c["foreign"]] for c in snap["gpus"]}
    lanes = [c["index"] for c in snap["gpus"] if c["allowed"]]
    g = gantt.render_text(snap["bars"], foreign, lanes, snap["now"],
                          snap["now"] - 3 * 3600, snap["now"] + 9 * 3600,
                          color=False, width=width - 1, table=False)
    lines += [(" " + ln, "gantt") for ln in g.splitlines()]
    lines = lines[:height - 1]
    lines += [("", None)] * (height - 1 - len(lines))
    lines.append((msg or KEYS, "foot"))
    return [(clean(t)[:width - 1], s) for t, s in lines], [j["id"] for j in jobs]


def main(once=False, width=None, height=None):
    if once or not sys.stdout.isatty():
        lines, _ = frame(api.call("snapshot"), width=width or 140, height=height or 40)
        print("\n".join(t for t, _ in lines))
        return
    import curses
    curses.wrapper(_loop)


def _loop(scr):
    import curses
    curses.curs_set(0)
    curses.use_default_colors()
    pairs = {"title": (curses.COLOR_BLACK, curses.COLOR_CYAN), "gpu": (curses.COLOR_CYAN, -1),
             "dim": (8 if curses.COLORS > 8 else curses.COLOR_WHITE, -1),
             "head": (curses.COLOR_YELLOW, -1), "sel": (curses.COLOR_BLACK, curses.COLOR_WHITE),
             "mine": (curses.COLOR_GREEN, -1), "gantt": (curses.COLOR_BLUE, -1),
             "foot": (curses.COLOR_BLACK, curses.COLOR_YELLOW)}
    attr = {}
    for i, (k, (fg, bg)) in enumerate(pairs.items(), 1):
        curses.init_pair(i, fg, bg)
        attr[k] = curses.color_pair(i)
    scr.timeout(1000)
    sel, query, mine_only, msg, snap, last = 0, "", False, "", None, 0.0

    def prompt(text):
        h, w = scr.getmaxyx()
        curses.echo()
        curses.curs_set(1)
        scr.timeout(-1)
        scr.addstr(h - 1, 0, (text + " ").ljust(w - 1)[:w - 1], attr["foot"])
        scr.move(h - 1, min(len(text) + 1, w - 2))
        s = scr.getstr().decode(errors="replace").strip()
        curses.noecho()
        curses.curs_set(0)
        scr.timeout(1000)
        return s

    while True:
        if time.time() - last >= 2:
            try:
                snap, last = api.call("snapshot"), time.time()
            except UserError as e:
                msg = str(e)
        h, w = scr.getmaxyx()
        lines, ids = frame(snap, sel, w, h, query, mine_only, msg) if snap else ([], [])
        scr.erase()
        for y, (t, s) in enumerate(lines[:h]):
            try:
                scr.addstr(y, 0, t, attr.get(s, 0))
            except curses.error:
                pass
        scr.refresh()
        k = scr.getch()
        if k == -1:
            continue
        msg = ""
        jid = ids[sel] if ids and sel < len(ids) else None
        j = next((x for x in snap["jobs"] if x["id"] == jid), None) if snap else None
        try:
            if k in (ord("q"), 27):
                return
            elif k == curses.KEY_DOWN:
                sel = min(sel + 1, max(0, len(ids) - 1))
            elif k == curses.KEY_UP:
                sel = max(0, sel - 1)
            elif k == ord("/"):
                query = prompt("search:")
                sel = 0
            elif k == ord("u"):
                mine_only = not mine_only
                sel = 0
            elif k == ord("g"):
                v = prompt(f"shared GPU set (now {snap['config']['gpus']}), e.g. 1,2,3 or all:")
                if v:
                    api.call("set_config", gpus=v)
            elif j is None:
                continue
            elif k == ord("h"):
                api.call("hold", id=jid, on=j["state"] == "PENDING")
            elif k == ord("c"):
                if prompt(f"cancel #{jid} {j['name']}? [y/N]").lower() == "y":
                    api.call("cancel", id=jid, grace=10)
            elif k == ord("r"):
                msg = f"queued again as #{api.call('retry', id=jid)['id']}"
            elif k in (ord("+"), ord("-")):
                api.call("set_job", id=jid, prio=j["prio"] + (1 if k == ord("+") else -1))
            elif k in (ord("["), ord("]")):
                same = [x for x in snap["jobs"] if x["state"] in ("PENDING", "HELD")
                        and x["prio"] == j["prio"]]
                same.sort(key=lambda x: x["seq"])
                i = [x["id"] for x in same].index(jid)
                if k == ord("[") and i > 0:
                    api.call("move", id=jid, before=same[i - 1]["id"])
                elif k == ord("]") and i + 1 < len(same):
                    api.call("move", id=jid, after=same[i + 1]["id"])
            elif k == ord("p"):
                v = prompt(f"pin #{jid} to GPUs (e.g. 2,3; 'any'):")
                if v:
                    api.call("set_job", id=jid, gpu_ids=v)
            elif k == ord("m"):
                api.call("set_job", id=jid, mode="reserved" if j["mode"] == "shareable"
                         else "shareable")
            elif k == ord("l"):
                d = api.call("job_detail", id=jid)
                scr.erase()
                for y, ln in enumerate(api.log_tail(d, h - 2).splitlines()[-(h - 2):]):
                    scr.addstr(y, 0, ln[:w - 1])
                scr.addstr(h - 1, 0, f"log of #{jid} · any key to go back"[:w - 1], attr["foot"])
                scr.timeout(-1)
                scr.getch()
                scr.timeout(1000)
            last = 0.0
        except (UserError, ValueError) as e:
            msg = str(e)
