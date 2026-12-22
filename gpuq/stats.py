"""`gq stats`: what your finished jobs say about the next ones: GPU hours,
waits and failures, and for each kind of job the memory and the time it asked
for and what it really took, with the option to use next time."""
import re
import statistics

from . import gantt, view
from .gantt import GREY, PLAIN, RED, YELLOW, Grid, S, dur
from .store import clean, fmt_mem

FEW = 3        # runs needed for an advice
LONG = 60.0    # seconds: shorter runs may miss the GPU memory samples


def kind(r):
    """Jobs of one kind: the same script (the key that learning uses), memory
    and number of GPUs; for inline code also the first word of the name."""
    key = r.get("key") or ""
    if " -c" in key or not key:
        key += " " + (re.match(r"[A-Za-z]*\d*", r["name"].strip()) or [""])[0]
    return key, r["mem_mb"], r["ngpus"], r["mode"]


def better_mem(peak):
    """The --mem for a measured peak, as learning rounds it (ops.learn), in whole GB."""
    return f"{-int(-(peak * 1.10 + 512) // 1024)}G"


def advice(k, gpu_mb):
    """What to change next time ([] if nothing). gpu_mb: the largest GPU."""
    out = []
    if k["runs"] < FEW:
        return out
    if not k["used_mb"]:
        return ["no GPU memory seen"] if k["took_s"] >= LONG else out
    if k["asked_mb"]:
        mem = better_mem(k["used_mb"])
        if k["used_mb"] > k["asked_mb"]:
            what = f"--mem {mem}" if int(mem[:-1]) * 1024 <= gpu_mb else "--mode reserved"
            out.append(f"{what}: it used more than it asked")
        elif int(mem[:-1]) * 1024 <= 0.8 * k["asked_mb"]:
            out.append(f"--mem {mem} is enough")
    if k["est_s"] and k["took_s"] >= LONG and not 0.5 <= k["took_s"] / k["est_s"] <= 2:
        out.append(f"takes {dur(k['took_s'])}, not {dur(k['est_s'])}")
    return out


def compute(rows, now, days, gpu_mb):
    """The numbers, from the rows of `gq ls -a` (yours, ended in the last days)."""
    ended = [r for r in rows if r["mine"] and r["end_ts"] and r["end_ts"] > now - days * 86400]
    ran = [r for r in ended if r["start_ts"]]

    def hours(rs):
        return sum((r["end_ts"] - r["start_ts"]) * r["ngpus"] for r in rs) / 3600
    kinds = {}
    for r in ran:
        kinds.setdefault(kind(r), []).append(r)
    out = []
    for (key, mem, ngpus, _), rs in kinds.items():
        good = [r for r in rs if r["state"] == "DONE"] or rs
        name, start = view.pattern([r["name"].strip() for r in rs])
        inline = " -c" in key or not key.strip()
        k = dict(name=name if inline and start >= 3 else key.strip(), runs=len(rs), gpu_hours=hours(rs),
                 failed=sum(r["state"] == "FAILED" and not r.get("killed") for r in rs), asked_mb=mem, gpus=ngpus,
                 used_mb=max(r["peak_mb"] or 0 for r in rs),
                 took_s=statistics.median(r["end_ts"] - r["start_ts"] for r in good),
                 est_s=statistics.median([r["est_s"] for r in good if r["est_s"]] or [0]))
        out.append(dict(k, advice=advice(k, gpu_mb)))
    # Only jobs that waited for a GPU, not for another job, a file or a release.
    waits = sorted(r["start_ts"] - r["submit_ts"] for r in ran if not (
        r["after_ok"] or r["after_any"] or r.get("when_file") or r.get("when_log")))
    states = {st: [r for r in ended if r["state"] == st] for st in ("DONE", "FAILED", "CANCELLED")}
    return dict(days=days, first=min((r["end_ts"] for r in ended), default=None),
                jobs={st.lower(): len(rs) for st, rs in states.items()}, gpu_hours=hours(ran),
                failed_gpu_hours=hours(r for r in states["FAILED"] if r["start_ts"]),
                wait_s={"median": waits[len(waits) // 2], "p90": waits[len(waits) * 9 // 10],
                        "max": waits[-1]} if waits else None,
                over_asked=sum((r["peak_mb"] or 0) > r["mem_mb"] > 0 for r in ran),
                kinds=sorted(out, key=lambda k: -k["gpu_hours"]))


def render(s, color=None, w=None, top=15):
    mode, g = gantt.color_mode(color), Grid(w or view.width())
    grey = S(fg=GREY) if mode else PLAIN
    n = sum(s["jobs"].values())
    ln = g.line()
    x = g.text(ln, 0, "gpuq stats", S(bold=True))
    g.text(ln, x, f" · your jobs that ended in the last {s['days']:g} days", grey)
    if not n:
        g.text(g.line(), 0, "No job ended in this time. Longer: gq stats --days 90")
        return g.render(mode)
    g.line()

    def row(label, text):
        ln = g.line()
        g.text(ln, 2, label, grey)
        g.text(ln, 14, text)
    row("jobs", f"{n}: " + " · ".join(f"{v} {k}" for k, v in s["jobs"].items() if v))
    row("GPU hours", f"{s['gpu_hours']:.0f}"
        + (f", {s['failed_gpu_hours']:.0f} of them in jobs that failed" if s["jobs"]["failed"] else ""))
    if s["wait_s"]:
        t = {k: dur(max(60, v)) for k, v in s["wait_s"].items()}
        row("waits", f"half under {t['median']} · 9 of 10 under {t['p90']} · longest {t['max']}")
    if s["over_asked"]:
        row("memory", f"{s['over_asked']} jobs used more than they asked for")
    g.line()
    heads = ("RUNS", "FAILED", "GPU HOURS", "ASKED", "USED", "TIME", "NAME")
    # what an advice changes comes first, then what costs most
    kinds = sorted(s["kinds"], key=lambda k: not k["advice"])[:top]
    data = [(str(k["runs"]), str(k["failed"] or "-"), f"{k['gpu_hours']:.1f}",
             (fmt_mem(k["asked_mb"]) if k["asked_mb"] else "GPU") + (f" x{k['gpus']}" if k["gpus"] > 1
                                                                    else ""),
             fmt_mem(k["used_mb"]) if k["used_mb"] else "-", dur(k["took_s"]),
             view.mid_cut(clean(k["name"]), 34)) for k in kinds]
    wid = [max(len(heads[i]), *(len(d[i]) for d in data)) for i in range(len(heads))]
    ln, x = g.line(), 0
    for i, t in enumerate(heads):
        x = g.text(ln, x, (t.ljust if i == 6 else t.rjust)(wid[i]) + "  ",
                   S(fg=GREY if mode else None, bold=True))
    g.text(ln, x, "NEXT TIME", S(fg=GREY if mode else None, bold=True))
    for k, d in zip(kinds, data):
        ln, x = g.line(), 0
        for i, t in enumerate(d):
            x = g.text(ln, x, (t.ljust if i == 6 else t.rjust)(wid[i]) + "  ", S(bold=i == 6))
        over = k["asked_mb"] and k["used_mb"] > k["asked_mb"]
        g.text(ln, x, " · ".join(k["advice"]), S(fg=RED if over else YELLOW) if mode else PLAIN)
    g.line()
    more = len(s["kinds"]) - len(kinds)
    view.hint(g, "USED: the highest peak · TIME: the median"
              + (f" · {more} more kinds of job: gq stats --json" if more > 0 else ""), mode)
    view.hint(g, "without --mem and --est gpuq learns them from your last 5 runs", mode)
    return g.render(mode)
