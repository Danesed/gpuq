"""`gq gantt`: past and running jobs with real times, queued jobs by forecast.

The forecast replays the daemon's own policy (sched.choose and sched.Pool)
on the current state, with each job's declared or estimated duration.
"""
import shutil
import sys
import time

from . import sched, store
from .store import ints

WAIT_LANE = "WAIT"


def forecast(db, gpus, now=None, topo=None):
    """Return (bars, foreign). A bar is a dict; times are epoch seconds.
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
                        "'CANCELLED') AND start_ts IS NOT NULL ORDER BY end_ts DESC LIMIT 1000",
                        (now - 7 * 86400,)):
        j = dict(r)
        bar(j, j["state"].lower(), j["start_ts"], j["end_ts"] or now, ints(j["gpus"]),
            j["cpus"], False, False)
    for j in running:
        d, est = sched.duration(db, j)
        end = j["start_ts"] + d if j["start_ts"] else now + d
        over = end <= now
        end = max(end, now + 60)
        b = bar(j, "running" if j["state"] == "RUNNING" else "starting",
                j["start_ts"] or now, end, ints(j["gpus"]), j["cpus"],
                est or over, True, "over estimate" if over else None)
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
    cap = int(sched.env_float("GPUQ_FORECAST_MAX", 200))
    queue, later = queue[:cap], queue[cap:]
    reasons = {}
    barriers = sched.load_barriers(db)  # a copy: the forecast never stores one
    for _ in range(100000):
        picks, reasons = sched.choose(queue, pool, allowed, dep, t, None, barriers)
        for j, g, c in picks:
            d, est = sched.duration(db, j)
            bar(j, "queued", t, t + d, g, ",".join(map(str, sorted(c))), est, True)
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

CHARS = {"done": "█", "failed": "█", "cancelled": "█", "running": "▓", "starting": "▓",
         "queued": "▒"}
COLORS = {"done": "32", "failed": "31", "cancelled": "90", "running": "34", "starting": "34",
          "queued": "36", "held": "33", "trigger": "35", "blocked": "90"}


def render_text(bars, foreign, gpu_list, now, since=None, until=None, color=None,
                width=None, table=True):
    color = sys.stdout.isatty() if color is None else color
    width = width or shutil.get_terminal_size((120, 40)).columns
    paint = (lambda s, c: f"\x1b[{c}m{s}\x1b[0m") if color else (lambda s, c: s)
    lab_w, t0, t1 = 12, *window(bars, now, since, until)
    w = max(20, width - lab_w - 1)
    col = lambda t: int((min(max(t, t0), t1) - t0) / (t1 - t0) * (w - 1))  # noqa
    ncol = col(now)
    fmt = lambda t: time.strftime("%H:%M" if t1 - t0 < 20 * 3600 else "%a %H:%M",  # noqa
                                  time.localtime(t))
    out = [f"gpuq gantt   now {time.strftime('%Y-%m-%d %H:%M')}   "
           f"{time.strftime('%m-%d %H:%M', time.localtime(t0))} -> "
           f"{time.strftime('%m-%d %H:%M', time.localtime(t1))}",
           "legend: █ done (red=failed)  ▓ running  ▒ queued (forecast)  ░ estimated duration"
           "  ▚ reserved GPU  ┃ now   WAIT lane: H=held T=trigger B=blocked"]
    axis = [" "] * w
    for k in range(0, w - 5, 14):
        for i, ch in enumerate(fmt(t0 + k / (w - 1) * (t1 - t0))):
            axis[k + i] = ch
    out.append(" " * lab_w + " " + "".join(axis))
    for lane, rows in layout(bars, gpu_list + [WAIT_LANE]):
        if lane == WAIT_LANE:
            label = "WAIT"
        else:
            fm = sum(m for _, m in foreign.get(lane, []))
            label = f"GPU {lane}" + (f" f{fm // 1024}G" if fm else "")
        for i, row in enumerate(rows):
            cells = [(" ", None)] * w
            for b in row:
                if b["start"] is None:
                    tag = {"held": "H", "trigger": "T"}.get(b["state"], "B")
                    text = store.clean(f"{tag} #{b['id']} {b['name']}  ({b['reason'] or ''})")
                    for k, ch in enumerate(text[:w]):
                        cells[k] = (ch, COLORS[b["state"]])
                    continue
                a, z = col(b["start"]), max(col(b["end"]), col(b["start"]) + 1)
                ch = "▚" if b["mode"] == "reserved" else CHARS[b["state"]]
                if b["est"] and b["state"] in ("queued", "running"):
                    ch = "░"
                for k in range(a, min(z, w)):
                    cells[k] = (ch, COLORS[b["state"]])
                text = store.clean(f"#{b['id']} {b['name']}"
                                   + (" (service)" if b.get("service") else ""))[: max(0, z - a - 1)]
                for k, c in enumerate(text):
                    cells[a + 1 + k] = (c, COLORS[b["state"]])
            if 0 <= ncol < w and cells[ncol][0] == " ":
                cells[ncol] = ("┃", "1;97")
            line = "".join(paint(c, k) if k else c for c, k in cells)
            out.append(f"{label if i == 0 else '':<{lab_w}} {line}")
    rows = [info(b) for b in sorted(bars, key=lambda b: b["id"])]
    if not table:
        return "\n".join(out[2:])
    if rows:
        heads = [k for k, _ in rows[0]]
        cells = [[store.clean(v) for _, v in r] for r in rows]
        wid = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(heads)]
        wid[-1] = min(wid[-1], 40)
        out.append("")
        out.append("  ".join(h.upper().ljust(wid[i]) for i, h in enumerate(heads)))
        for c in cells:
            out.append("  ".join(v[:wid[i]].ljust(wid[i]) for i, v in enumerate(c)))
        out.append("* = forecast   ~ = estimated duration (no --est given)")
    else:
        out.append("(no jobs)")
    return "\n".join(out)


FILL = {"done": "#4caf50", "failed": "#e53935", "cancelled": "#9e9e9e",
        "running": "#1e88e5", "starting": "#1e88e5", "queued": "#80deea", "held": "#ffca28",
        "trigger": "#ce93d8", "blocked": "#bdbdbd"}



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
    fig, ax = plt.subplots(figsize=(12, 1.2 + 0.42 * nrows))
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
                        edgecolor="#333", linestyle="--" if b["forecast"] else "-",
                        linewidth=0.8)
                ax.text(D(a), y + i, store.clean(f" #{b['id']} {b['name']}") +
                        (" (service)" if b.get("service") else ""), va="center", fontsize=7,
                        clip_on=True)
                pos.setdefault(b["id"], (D(a), D(z), y + i))
        y += h
        ax.axhline(y - 0.5, color="#ddd", linewidth=0.8)
    for b in bars:
        for d in b["deps"]:
            if d in pos and b["id"] in pos:
                ax.annotate("", xy=(pos[b["id"]][0], pos[b["id"]][2]),
                            xytext=(pos[d][1], pos[d][2]),
                            arrowprops=dict(arrowstyle="->", color="#555", lw=0.8))
    ax.axvline(D(now), color="#d50000", linewidth=1.5)
    ax.set_xlim(D(t0), D(t1))
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_yticks(ticks, labels)
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
    ax.set_title("gpuq gantt (dashed edge = forecast, pale = estimated duration, "
                 "hatched = reserved, red = now)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
