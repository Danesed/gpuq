"""Command line: `gq <command>` (or `gpuq <command>`), and prefix mode:
`gpuq CMD ...` queues CMD and behaves like CMD (see proxy.py).
Run `gq -h` or `gq <command> -h` for help."""
import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time

from . import api, gantt, gpu, sched, store, upgrade, view
from .ops import UserError
from .store import clean, fmt_dur, fmt_mem

EPILOG = """the easiest way: put gpuq in front of your usual command
  gpuq nohup python train.py --lr 1e-4 > train.log 2>&1 &
  (it waits in the queue, runs on a free GPU, and behaves like the command)

the 3 commands to remember:
  gq run python train.py --lr 1e-4    queue a job and return at once
  gq top                              live view in the terminal (or: gq ui)
  gq ls                               your queue; gq logs ID shows a log

plain gq shows the GPUs and your jobs.  all commands: gq help
"""


def run_kw(a):
    """Options of gq run (or of the gpuq prefix) as api.submit arguments."""
    return dict(mem=a.mem, gpus=a.gpus, gpu_ids=a.gpu_ids,
                mode="reserved" if a.exclusive else a.mode, require_idle=a.require_idle,
                cores=a.cores, cores_flex=a.cores_flex, prio=a.prio,
                after=idlist(a.after), after_any=idlist(a.after_any),
                when_file=a.when_file, when_log=a.when_log, expect=a.expect, est=a.est,
                name=a.name, cwd=a.cwd, hold=a.hold, threads=a.threads,
                keep_argv=a.keep_argv, retry_oom=a.retry_oom or None,
                env_set=dict(kv.split("=", 1) for kv in a.env or []) or None)


def idlist(values):
    return [int(x) for v in values or [] for x in str(v).split(",") if x]


def cmd_run(a, db=None):
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if a.shell:
        if cmd:
            raise UserError("use either --shell 'STRING' or a command, not both")
        cmd = ["/bin/sh", "-c", a.shell]
    if not cmd:
        raise UserError("no command given. Example: gq run python train.py --lr 1e-4")
    for kv in a.env or []:
        if "=" not in kv:
            raise UserError(f"--env {kv!r}: use NAME=VALUE")
    res = api.submit(cmd, log=a.log, infer=not a.shell, **run_kw(a))
    print(res["id"])
    if not a.quiet:
        print("\n  ".join([f"gq: job {res['id']} '{res['name']}' queued. Log: {res['log']}"]
                          + res["notes"]), file=sys.stderr)
    api.ensure_agent()


def cmd_plan(a):
    for jid, name in api.submit_plan(a.file, chain=a.chain):
        print(f"{jid}\t{name}")
    api.ensure_agent()


def runtime(r):
    return fmt_dur((r["end_ts"] or time.time()) - r["start_ts"]) if r["start_ts"] else "-"


def mem_col(r):
    if r.get("learning"):
        return "learn"
    if r["mode"] == "reserved" and not r["mem_mb"]:
        return "whole GPU"
    m = fmt_mem(r["mem_mb"])
    return m + (f"/{fmt_mem(r['peak_mb'])}" if r["peak_mb"] else "")


def emit_json(obj):
    """--json: the data as the daemon gave it (for scripts and agents)."""
    print(json.dumps(obj, indent=1, sort_keys=True, default=str))


def cmd_ls(a):
    rows = api.call("jobs", all=a.all)
    me = os.getuid()
    if a.mine:
        rows = [r for r in rows if r["uid"] == me]
    if a.json:
        return emit_json(rows)
    if not rows:
        print("no jobs. Start one with: gpuq python train.py   (or: gq run python train.py)")
        return
    print(view.listing(rows, api.call("snapshot"), a.all))


def cmd_show(a):
    r = api.call("job_detail", id=a.id)
    if a.json:
        return emit_json(r)
    evs = r.pop("events")
    if not a.verbose:
        print(view.detail(r, evs, time.time()))
        return
    r["cmd"] = " ".join(r["cmd"]) if not r.get("hidden") else "(hidden: not your job)"
    for k in ("submit_ts", "admit_ts", "start_ts", "end_ts"):
        if r[k]:
            r[k] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r[k]))
    r["mem"] = mem_col(r)
    for k in ("est_s", "cpu_s"):
        if r[k]:
            r[k] = fmt_dur(r[k])
    for k, v in r.items():
        if k not in ("mem_mb", "learning", "mine", "hidden") and (
                v not in (None, "", [], 0) or k in ("prio", "attempt")):
            print(clean(f"{k:>12}: {v}"))
    print("     history:")
    for e in evs:
        print("              " + clean(e))


def cmd_logs(a):
    r = api.call("job_detail", id=a.id)
    if r.get("out"):  # a job started with the gpuq prefix: stdout and stderr apart
        for k in ("log", "out", "err"):
            print(f"==> {r[k]} <==")
            print(api.log_tail(dict(r, log=r[k]), a.n))
        return
    print(api.log_tail(r, a.n))


def each(op, ids, **kw):
    for jid in idlist(ids):
        print(jid, api.call(op, id=jid, **kw).get("state", "ok"))


def cmd_cancel(a):
    each("cancel", a.ids, grace=a.grace)


def cmd_hold(a):
    each("hold", a.ids, on=True)


def cmd_release(a):
    each("hold", a.ids, on=False)


def cmd_retry(a):
    for jid in idlist(a.ids):
        print(api.call("retry", id=jid)["id"])
    api.ensure_agent()


def cmd_set(a):
    api.call("set_job", id=a.id, prio=a.prio, gpu_ids=a.gpu_ids, mode=a.mode, est=a.est)


def cmd_move(a):
    api.call("move", id=a.id, before=a.before, after=a.after)


def cmd_gpus(a):
    c = api.call("set_config", gpus=a.list) if a.list else api.call("config")
    print("allowed GPUs:", c["gpus"])


def cmd_headroom(a):
    c = api.call("set_config", headroom=a.spec) if a.spec is not None else api.call("config")
    print("headroom:", c["headroom"] or "none")


def cmd_cores(a):
    c = (api.call("set_config", cores=a.pool, reserve=a.reserve)
         if a.pool or a.reserve is not None else api.call("config"))
    print(f"core pool: {c['cores']}   kept for the system: {c['reserve'] or 'none'}   "
          f"daemon core: {c['daemon_core']}   usable by jobs: {c['usable_cores']}")


def cmd_notify(a):
    p = store.save_prefs(notify_cmd=a.cmd, notify_url=a.url)
    print(f"notify command: {p.get('notify_cmd') or 'none'}\n"
          f"webhook: {p.get('notify_url') or 'none'}")


def foreign_of(snap):
    return {c["index"]: [(f["pid"], f["mem"]) for f in c["foreign"]] for c in snap["gpus"]}


def cmd_details(a):
    c = api.call("set_config", details=a.who) if a.who else api.call("config")
    print("job details (command, folder, log) visible to:",
          "everyone" if c["details"] == "all" else "the owner and operators")


def cmd_caps(a):
    want = {k: v for k, v in (("max_queued", a.max_queued), ("max_spec_mb", a.max_spec_mb),
                              ("max_user_prio", a.max_user_prio), ("max_rows", a.max_rows),
                              ("max_events", a.max_events))
            if v is not None}
    c = api.call("set_config", caps=want) if want else api.call("config")
    for k, v in c["caps"].items():
        print(f"{k:<14} {v}")


def cmd_status(a):
    s = api.call("snapshot")
    if a.json:
        return emit_json({k: s[k] for k in ("now", "me", "config", "gpus", "cores", "jobs")})
    if not a.verbose:
        print(view.home(s))
        return
    print(f"mode: {s['me']['mode']}   allowed GPUs: {s['config']['gpus']}")
    print(f"{'GPU':>3} {'USE':<4} {'TOTAL':>7} {'FREE':>7} {'RESERVED':>8} {'HEADROOM':>8} "
          f"{'AVAIL':>7} {'UTIL':>4}  JOBS / FOREIGN")
    for c in s["gpus"]:
        jobs = [f"#{j}{'(R)' if j in c['reserved_by'] else ''}" for j in c["jobs"]]
        foreign = [f"pid {f['pid']} {f['user']} {fmt_mem(f['mem'])}" for f in c["foreign"]]
        print(f"{c['index']:>3} {'yes' if c['allowed'] else 'no':<4} {fmt_mem(c['total']):>7} "
              f"{fmt_mem(c['free']):>7} {fmt_mem(c['reserved']):>8} "
              f"{fmt_mem(c['headroom']):>8} {fmt_mem(c['avail']):>7} {c['util']:>3}%  "
              f"{' '.join(jobs) or '-'}" + (f"  | foreign: {', '.join(foreign)}"
                                            if foreign else ""))
    k = s["cores"]
    print(f"cores: pool {k['pool']}, given to jobs {k['used']}, free {k['free']}")


def when(text, now, future):
    if not text:
        return None
    try:
        d = store.parse_dur(text)
        return now + d if future else now - d
    except ValueError:
        try:
            return dt.datetime.fromisoformat(text).timestamp()
        except ValueError:
            raise UserError(f"bad time {text!r}: use 6h, 30m or 2026-12-08T10:00")


def gantt_window(a, s):
    """(t0, t1) of the terminal timeline: --since/--until, else --window
    (default 24h: 6 h back, 18 h ahead), --all: every bar."""
    now = s["now"]
    if a.all:
        ts = [t for b in s["bars"] if b["start"] is not None for t in (b["start"], b["end"])]
        return (min(ts + [now - 3600]), max(ts + [now + 3600]))
    back, ahead = gantt.WINDOWS[a.window]
    since, until = when(a.since, now, False), when(a.until, now, True)
    return (since if since is not None else now - back,
            until if until is not None else now + ahead)


def gantt_frame(a, height=None):
    s = api.call("snapshot")  # one call per frame: the only load on the daemon
    lanes = idlist(a.gpus) or [c["index"] for c in s["gpus"] if c["allowed"]]
    t0, t1 = gantt_window(a, s)
    sel = gantt.select(s["bars"], idlist(a.gpus), a.state.split(",") if a.state else None)
    color = {"always": True, "never": False}.get("never" if a.no_color else a.color)
    width = a.width or shutil.get_terminal_size((120, 40)).columns
    return gantt.render_text(sel, foreign_of(s), lanes, s["now"], t0, t1, color=color,
                             width=width, cards=s["gpus"], cores=s.get("cores"),
                             me=(s.get("me") or {}).get("user"), all_rows=a.all, height=height)


def cmd_gantt(a):
    from . import web
    if not (a.html or a.png or a.pdf):
        if not a.watch:
            print(gantt_frame(a), flush=True)
            return
        out, tty = sys.stdout, sys.stdout.isatty()
        if tty:
            out.write("\x1b[?1049h\x1b[?25l")  # alternate screen, no cursor (like top)
        try:
            while True:
                rows = shutil.get_terminal_size((120, 40)).lines
                text = gantt_frame(a, height=rows - 1 if tty else None)
                if tty:
                    out.write("\x1b[H" + text.replace("\n", "\x1b[K\n") + "\x1b[K\x1b[J")
                else:
                    out.write(text + "\n\n")
                out.flush()
                time.sleep(max(1.0, a.watch))
        except KeyboardInterrupt:
            pass
        finally:
            if tty:
                out.write("\x1b[?25h\x1b[?1049l")
                out.flush()
        return
    while True:
        s = api.call("snapshot")
        now = s["now"]
        since, until = when(a.since, now, False), when(a.until, now, True)
        lanes = idlist(a.gpus) or [c["index"] for c in s["gpus"] if c["allowed"]]
        sel = gantt.select(s["bars"], idlist(a.gpus),
                           a.state.split(",") if a.state else None, since, until)
        if a.html:
            page = web.static_page(dict(s, bars=sel), a.watch)
            with open(a.html + ".tmp", "w") as f:
                f.write(page)
            os.replace(a.html + ".tmp", a.html)
        for path in (a.png, a.pdf):
            if path:
                gantt.render_image(sel, foreign_of(s), lanes, now, path, since, until)
        if not a.watch:
            return
        time.sleep(max(1.0, a.watch))


def cmd_events(a):
    print("\n".join(clean(e) for e in api.call("events", n=a.n)))


def cmd_serve(a):
    """Run the scheduler loop. System mode: the one root daemon with the socket.
    Private mode: this user's scheduler (gq starts it by itself)."""
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    system = store.system_mode()
    path = os.path.join(store.home(), "daemon.lock") if system else api.agent_lock_path()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    lock = os.fdopen(fd, "r+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise UserError("the scheduler is already running" if system else
                        f"your scheduler is already running (pid {api.agent_pid()})")
    lock.truncate(0)
    lock.write(str(os.getpid()))
    lock.flush()
    s = sched.Scheduler(system=system)
    if system:
        api.start_socket(api.socket_path(), s.wake_w)
    print(f"[gpuq] {'system daemon' if system else 'private scheduler'} pid {os.getpid()} "
          f"state {store.home()}", flush=True)
    s.serve(a.tick)


def cmd_ui(a):
    from . import web
    web.serve_ui(a.port, a.open, a.tcp)


def cmd_top(a):
    from . import tui
    tui.main(once=a.once, width=a.width, height=a.height)


def cmd_examples(a):
    from . import onboard
    print(onboard.EXAMPLES)


def cmd_init(a):
    from . import onboard
    onboard.wizard(a)


def cmd_version(a):
    upgrade.cmd_version(a)


def cmd_upgrade(a):
    upgrade.cmd_upgrade(a)


def cmd_doctor(a):
    ok = True

    def say(level, msg, fix=""):
        nonlocal ok
        ok &= level != "FAIL"
        print(f"[{level:<4}] {msg}" + (f"\n       -> {fix}" if fix else ""))

    try:
        m = api.mode()
    except UserError as e:
        say("FAIL", str(e), "the admin checks: systemctl status gpuq; journalctl -u gpuq")
        return
    if m == "system":
        try:
            me = api.call("whoami")
            say("OK", f"system mode: daemon at {api.socket_path()} knows you as "
                f"{me['user']} (uid {me['uid']}){', operator' if me['admin'] else ''}")
        except UserError as e:
            say("FAIL", f"system mode socket found but not answering: {e}",
                "ask the admin: systemctl status gpuq; journalctl -u gpuq")
    else:
        try:
            home = store.home()
            say("OK", f"private mode (only you): state in {home}")
        except store.StateError as e:
            say("FAIL", str(e))
            return
        say("WARN", "no system daemon: other users' jobs are not coordinated with yours",
            store.MULTI_USER_HELP)
        pid = api.agent_pid()
        say("OK" if pid else "WARN", f"your scheduler is running (pid {pid})" if pid else
            "your scheduler is not running", "" if pid else "it starts by itself on the "
            "next gq run or gpuq command; or run gq serve")
    try:
        why = sched.proc_mount_problem(sched.read_mountinfo(),
                                       set(os.getgroups()) | {os.getegid()})
    except OSError as e:
        why = f"cannot read /proc/self/mountinfo ({e})"
    if why and m == "system":
        say("FAIL", why)
    else:
        say("OK" if not why else "WARN", "/proc shows all processes" if not why else
            "/proc hides other users' processes (hidepid): fine for your private queue; a "
            "system daemon needs hidepid=2,gid=GROUP (docs/SECURITY.md)")
    try:
        exe = gpu.nvsmi()
    except ValueError as e:
        exe = None
        say("FAIL", str(e))
    import importlib.util
    if importlib.util.find_spec("pynvml"):
        say("OK", "NVML found (nvidia-ml-py): GPU reads do not start nvidia-smi")
    elif exe:
        found = os.access(exe, os.X_OK)
        say("OK" if found else "FAIL", f"GPU reads use {exe}",
            "optional: pip install nvidia-ml-py for cheaper reads" if found
            else "install the NVIDIA driver tools, or set GPUQ_NVSMI to its absolute path")
    try:
        gpus = gpu.read_gpus()
        say("OK", f"{len(gpus)} GPUs: " + ", ".join(
            f"GPU{g} {fmt_mem(d['free'])} free" for g, d in gpus.items()))
        numa = sched.numa_of_gpus()
        say("OK" if numa else "WARN", f"GPU NUMA nodes {numa}" if numa else "no NUMA info",
            "" if numa else "cores are still split, only without NUMA preference")
    except (subprocess.SubprocessError, OSError, ValueError) as e:
        say("FAIL", f"cannot read GPUs: {e}", "run nvidia-smi by hand to see the error")
    p = store.load_prefs()
    say("OK", f"your preferences: {store.prefs_path()} "
        + (", ".join(f"{k}={v}" for k, v in p.items()) or "(defaults; run gq init)"))
    print("all good" if ok else "some checks failed: see the -> lines")


def add_run_options(s, prefix=False):
    s.add_argument("--mem", help="peak GPU memory per GPU, e.g. 40G (default: learned)")
    s.add_argument("--gpus", type=int,
                   help="number of GPUs (default: from the launcher's options, else 1)")
    s.add_argument("--gpu-ids", help="only these GPUs, e.g. 2,3 (default: your prefs)")
    s.add_argument("--mode", choices=("shareable", "reserved"),
                   help="shareable (default): share a GPU by memory; reserved: GPU alone")
    s.add_argument("--exclusive", action="store_true", help="same as --mode reserved")
    s.add_argument("--require-idle", action="store_true",
                   help="reserved: also wait until no foreign process is on the GPU")
    s.add_argument("--cores", type=int, help="CPU cores (default: learned, else 4; 0 = no pin)")
    s.add_argument("--cores-flex", action="store_true",
                   help="start with fewer cores if not enough are free")
    s.add_argument("--prio", type=int, default=0, help="higher runs first (default 0)")
    s.add_argument("--after", action="append", help="start after these jobs succeed")
    s.add_argument("--after-any", action="append", help="start after these jobs end")
    s.add_argument("--when-file", help="start when this path exists")
    s.add_argument("--when-log", help="start when PATH has a line matching REGEX")
    s.add_argument("--expect", help="output file; exit 0 without it is a failure")
    s.add_argument("--est", help="expected duration, e.g. 3h (default: learned)")
    s.add_argument("--name", help="default: script name and arguments")
    s.add_argument("--cwd")
    s.add_argument("--env", action="append", help="K=V, repeatable")
    if not prefix:  # the prefix runs the argv as typed; the shell already parsed it
        s.add_argument("--shell", help="run this string with /bin/sh -c (otherwise no shell)")
    s.add_argument("--threads", action="store_true",
                   help="set OMP_NUM_THREADS and MKL_NUM_THREADS to the number of cores "
                   "(only those you did not set)")
    s.add_argument("--keep-argv", action="store_true",
                   help="never add a free port to a launcher's command")
    s.add_argument("--retry-oom", action="store_true",
                   help="after a CUDA out-of-memory error, run the job once more (on another "
                   "GPU, or with 25%% more memory); off by default: a re-run repeats side effects")
    s.add_argument("--hold", action="store_true", help="queue it held (release later)")
    s.add_argument("-q", "--quiet", action="store_true", help="print only the job id")
    s.add_argument("cmd", nargs=argparse.REMAINDER, help="the command to run")


def prefix_parser():
    p = argparse.ArgumentParser(
        prog="gpuq", description="Queue a command and behave like it: same output, same "
        "exit code, signals reach the job. Example: gpuq nohup python train.py > log 2>&1 &. "
        "Every word after the gpuq options is your command, also one named like a gq "
        "command (gpuq ls -l runs ls); `gpuq -- CMD` ends the gpuq options explicitly. "
        "Manage jobs with gq.")
    add_run_options(p, prefix=True)
    return p


def parser():
    p = argparse.ArgumentParser(prog="gq", description="A small GPU job queue for one server.",
                                epilog=EPILOG, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True, metavar="command")
    for name in ("run", "submit"):
        s = sub.add_parser(name, help="queue a command and return (prints the job id)"
                           if name == "run" else "same as run")
        add_run_options(s)
        s.add_argument("--log", help="log file (default ~/.gpuq/<id>/logs/ID-NAME.log)")
    s = sub.add_parser("plan", help="queue all jobs of a plan file (.toml, .yaml, .txt)")
    s.add_argument("file")
    s.add_argument("--chain", action="store_true", help="each job runs after the one before")
    s = sub.add_parser("ls", aliases=["list"], help="list jobs (active + last hour)")
    s.add_argument("-a", "--all", action="store_true", help="all jobs")
    s.add_argument("-m", "--mine", action="store_true", help="only my jobs")
    s.add_argument("--json", action="store_true", help="JSON, for scripts and agents")
    s = sub.add_parser("show", help="one job: command, GPU, times, log files")
    s.add_argument("id", type=int)
    s.add_argument("-v", "--verbose", action="store_true", help="every field, as stored")
    s.add_argument("--json", action="store_true", help="JSON, for scripts and agents")
    s = sub.add_parser("logs", help="the log of one job")
    s.add_argument("id", type=int)
    s.add_argument("-n", type=int, default=0, help="last N lines")
    s = sub.add_parser("cancel", help="cancel your jobs (kills only their process group)")
    s.add_argument("ids", nargs="+")
    s.add_argument("--grace", type=float, default=10.0, help="seconds before SIGKILL")
    for name, h in (("hold", "keep queued jobs from starting"), ("release", "undo hold"),
                    ("retry", "queue a copy of finished jobs")):
        sub.add_parser(name, help=h).add_argument("ids", nargs="+")
    s = sub.add_parser("set", help="change a queued job")
    s.add_argument("id", type=int)
    s.add_argument("--prio", type=int)
    s.add_argument("--gpu-ids", help="pin to GPUs, or 'any'")
    s.add_argument("--mode", choices=("shareable", "reserved"))
    s.add_argument("--est", help="expected duration (also for running jobs)")
    s = sub.add_parser("move", help="reorder a queued job within its priority")
    s.add_argument("id", type=int)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--before", type=int)
    g.add_argument("--after", type=int)
    sub.add_parser("gpus", help="show or set the shared GPU set (e.g. 1,2,3 or all)"
                   ).add_argument("list", nargs="?")
    sub.add_parser("headroom", help="GPU memory kept free: 2G or 1=4G,2=1G"
                   ).add_argument("spec", nargs="?")
    s = sub.add_parser("cores", help="show or set the shared CPU core pool (e.g. 48-191)")
    s.add_argument("pool", nargs="?")
    s.add_argument("--reserve", help="cores kept for the system, e.g. 48-55 ('' = none)")
    s = sub.add_parser("notify", help="your hook when one of your jobs ends or fails")
    s.add_argument("--cmd", help="shell command; gets GPUQ_JOB_ID, _NAME, _STATE, _REASON")
    s.add_argument("--url", help="webhook URL; gets a JSON POST")
    sub.add_parser("details", help="who sees other users' job details: owner (default) "
                   "or all").add_argument("who", nargs="?", choices=("owner", "all"))
    s = sub.add_parser("caps", help="per-user caps that protect the daemon (operators set)")
    s.add_argument("--max-queued", type=int, help="jobs per user not started yet: queued, held, waiting, starting (100)")
    s.add_argument("--max-spec-mb", type=int, help="MiB of job files per user (64)")
    s.add_argument("--max-user-prio", type=int, help="highest priority without an "
                   "operator (100)")
    s.add_argument("--max-rows", type=int, help="jobs kept per user, in all states; the "
                   "oldest finished ones give way (5000)")
    s.add_argument("--max-events", type=int, help="events kept per user; a user's events "
                   "never push out another user's (10000)")
    s = sub.add_parser("status", help="GPUs and jobs at a glance (the same as plain gq)")
    s.add_argument("-v", "--verbose", action="store_true",
                   help="the full GPU memory table: free, reserved, headroom, available")
    s.add_argument("--json", action="store_true", help="JSON, for scripts and agents")
    s = sub.add_parser("gantt", help="Gantt chart of past, running and queued jobs")
    s.add_argument("--gpus", action="append", help="only these GPUs")
    s.add_argument("--state", help="e.g. running,queued")
    s.add_argument("--window", choices=tuple(gantt.WINDOWS), default="24h",
                   help="around now: 1h, 6h, 24h (default: 6 h back, 18 h ahead) or 3d")
    s.add_argument("--since", help="start: 6h (ago) or ISO time (overrides --window)")
    s.add_argument("--until", help="end: 12h (ahead) or ISO time (overrides --window)")
    s.add_argument("--all", action="store_true",
                   help="all of the history: every bar, and every job in the table")
    s.add_argument("--html", help="write a self-contained HTML page")
    s.add_argument("--png")
    s.add_argument("--pdf")
    s.add_argument("--watch", type=float, nargs="?", const=5.0, metavar="SEC",
                   help="redraw in place every SEC seconds (default 5), like top; Ctrl-C ends")
    s.add_argument("--color", choices=("auto", "always", "never"), default="auto",
                   help="auto: colour on a terminal, unless NO_COLOR is set")
    s.add_argument("--no-color", action="store_true", help="same as --color never")
    s.add_argument("--width", type=int, help="columns (default: the terminal's)")
    s = sub.add_parser("ui", help="web dashboard on a private socket (prints the ssh -L line)")
    s.add_argument("--port", type=int, default=int(os.environ.get("GPUQ_UI_PORT", 0)),
                   help="the laptop's port in the ssh line (default 8765); with --tcp, the "
                        "port to listen on (default: a free port)")
    s.add_argument("--tcp", action="store_true",
                   help="listen on TCP 127.0.0.1 instead (other local users can connect; "
                        "the token keeps them out)")
    s.add_argument("--open", action="store_true",
                   help="open a browser on this machine (implies --tcp)")
    s = sub.add_parser("top", help="live terminal view with keyboard actions")
    s.add_argument("--once", action="store_true", help="print one frame and exit")
    s.add_argument("--width", type=int)
    s.add_argument("--height", type=int)
    sub.add_parser("events", help="last events").add_argument("-n", type=int, default=30)
    sub.add_parser("examples", help="copy-paste recipes")
    s = sub.add_parser("init", help="first-time setup for you (wizard)")
    s.add_argument("--yes", action="store_true", help="no questions: accept suggestions")
    s.add_argument("--gpus", help="your default GPUs (and, if allowed, the shared set)")
    s.add_argument("--cores", help="shared core pool (operators, or you in private mode)")
    s.add_argument("--mode", choices=("shareable", "reserved"), help="your default mode")
    s.add_argument("--notify-cmd")
    s.add_argument("--notify-url")
    s.add_argument("--theme", choices=("auto", "light", "dark"))
    s.add_argument("--no-demo", action="store_true", help="skip the 20 s demo job")
    s.add_argument("--shell-setup", choices=("ask", "yes", "no"), default="ask",
                   help="add the gpuq shortcuts to ~/.bashrc (asks first; shows the change)")
    sub.add_parser("doctor", help="check the mode, GPUs, permissions and the scheduler")
    s = sub.add_parser("serve", help="run the scheduler loop in the foreground")
    s.add_argument("--tick", type=float, default=(float(os.environ["GPUQ_TICK"])
                                                  if os.environ.get("GPUQ_TICK") else None),
                   help="fixed tick in seconds (default: adaptive)")
    upgrade.add_parsers(sub)
    sub.add_parser("help", help="this guide (gq help COMMAND, gq help all, gq help agents)"
                   ).add_argument("topic", nargs="?")
    return p


# The guide of `gq help`: what people type, by task. Every gq command must be
# in it (tests/test_help.py); the rare server settings are one line.
GUIDE = (
    ("Start a job", (
        ("gpuq CMD ...", "put gpuq in front of your command: it waits for a GPU, then behaves like CMD"),
        ("gq run CMD ...", "queue CMD and return at once (prints the job id)"),
        ("gq plan FILE", "queue many jobs from a file (.toml, .yaml, .txt)"))),
    ("Look", (
        ("gq", "GPUs and jobs at a glance (also: gq status)"),
        ("gq ls", "the job list (-a: all, -m: only mine)"),
        ("gq show ID", "one job: command, GPU, times, log files"),
        ("gq logs ID", "the log of a job (-n 50: the last 50 lines)"),
        ("gq gantt", "timeline: past, running and planned jobs (--watch: live)"),
        ("gq top", "live view with keys (gq ui: the same in the browser)"))),
    ("Change a job", (
        ("gq cancel ID ...", "stop your jobs"),
        ("gq hold ID ...", "keep queued jobs from starting (undo: gq release ID)"),
        ("gq retry ID ...", "queue a copy of finished jobs"),
        ("gq set ID --prio N", "change a queued job (also --gpu-ids, --mode, --est)"),
        ("gq move ID --before ID", "reorder the queue (or --after ID)"))),
    ("Set up and learn", (
        ("gq init", "first-time setup, 1 minute"),
        ("gq examples", "copy-paste recipes: chains, sweeps, timing runs"),
        ("gq notify --cmd CMD", "run CMD when one of your jobs ends (or --url)"),
        ("gq doctor", "check that everything works"),
        ("gq version", "installed version, and the newest on GitHub"))),
)
ADMIN = ("gpus", "headroom", "cores", "details", "caps", "events", "serve", "upgrade")
MORE = ("gq help COMMAND   the options of one command (gq help gpuq: the options of the prefix)",
        "gq help all       every command, one per line",
        "gq help agents    the short guide for AI agents and scripts")


def guide_text(color=None):
    """`gq help`: the commands by task, with what to type."""
    mode = gantt.color_mode(color)
    bold = (lambda t: f"\x1b[1m{t}\x1b[0m") if mode else (lambda t: t)
    grey = (lambda t: f"\x1b[38;5;245m{t}\x1b[0m") if mode else (lambda t: t)
    wid = max(len(u) for _, rows in GUIDE for u, _ in rows) + 3
    out = [bold("gpuq") + grey(" · a small GPU job queue: you think about experiments, not queues"), ""]
    for title, rows in GUIDE:
        out.append(bold(title))
        out += [f"  {u:<{wid}}" + grey(h) for u, h in rows]
        out.append("")
    out += [bold("Server settings") + grey(" (operators)"),
            "  gq " + " · gq ".join(ADMIN), "", bold("More help")]
    out += ["  " + m[:18] + grey(m[18:]) for m in MORE]
    return "\n".join(out)


def help_text():
    """Every command with one line each: gq help all."""
    choices = parser()._subparsers._group_actions[0]._choices_actions
    width = max(len(c.dest) for c in choices) + 2
    lines = ["gpuq: put it in front of your usual command (the job behaves like it)",
             "  gpuq [options] CMD ...      e.g. gpuq --mem 20G python train.py",
             "  gpuq --help                 the options of the prefix (--mem, --gpus, --est, ...)",
             "", "gq: manage the queue",
             *(f"  gq {c.dest:<{width}}{c.help}" for c in choices),
             "", "gq help COMMAND shows the options of one command; gq examples shows recipes."]
    return "\n".join(lines)


def cmd_help(a):
    if a.topic:
        choices = parser()._subparsers._group_actions[0].choices
        if a.topic in ("gpuq", "prefix"):
            return prefix_parser().print_help()
        if a.topic == "all":
            return print(help_text())
        if a.topic in ("agents", "agent"):
            from . import onboard
            return print(onboard.AGENTS)
        if a.topic not in choices:
            raise UserError(f"no command {a.topic!r}. All commands: gq help")
        return choices[a.topic].print_help()
    print(guide_text())


def home():
    """Plain `gq`: the queue at a glance; the guide when no queue answers."""
    try:
        snap = api.call("snapshot")
    except (UserError, store.StateError, OSError) as e:
        print(guide_text() + f"\n\ngq: {e}")
        return 1
    print(view.home(snap))
    return 0


def is_prefix(argv, prog="gq"):
    """Run as `gpuq`, every command line is a job (R8-D2): `gpuq ls -l` runs
    ls, exactly as the shell would; gq has the management commands. Run as
    `gq`, a first word that is no gq command is a job too (gq python x.py)."""
    if prog == "gpuq":
        return True  # also gpuq --help: the prefix's own help
    if not argv or argv[0] in ("-h", "--help"):
        return False
    choices = parser()._subparsers._group_actions[0].choices
    if argv[0] in choices:
        return False
    if not argv[0].startswith("-") and "/" not in argv[0] and not shutil.which(argv[0]):
        # A typo or a missing gq command must not become a queued job (gq list, gq help
        # were queued and failed with exit 127).
        raise UserError(f"{argv[0]!r} is no gq command and no program on your PATH. "
                        "All commands: gq help")
    return True


def main(argv=None, name=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    name = name or os.path.basename(sys.argv[0] or "")
    prog = "gq"
    try:
        if argv in (["help"], ["-h"], ["--help"]) or (not argv and name == "gpuq"):
            print(guide_text())
            return 0
        if not argv:
            return home()
        if is_prefix(argv, "gpuq" if name == "gpuq" else "gq"):
            prog = "gpuq"
            from . import proxy
            a = prefix_parser().parse_args(argv)
            cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
            if not cmd:
                raise UserError("no command. Example: gpuq nohup python train.py > log 2>&1 &")
            return proxy.run(cmd, run_kw(a), quiet=a.quiet or None)
        a = parser().parse_args(argv)
        if a.command == "submit":
            a.command = "run"
        if a.command == "list":
            a.command = "ls"
        return globals()["cmd_" + a.command](a)
    except (UserError, store.StateError) as e:
        raise SystemExit(f"{prog}: {e}")
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        if "nvidia-smi" in str(e) or (os.environ.get("GPUQ_NVSMI") or "nvidia-smi") in str(e):
            raise SystemExit(f"gq: cannot read the GPUs with nvidia-smi ({e}). "
                             "Run gq doctor for details.")
        raise
    except ValueError as e:
        raise SystemExit(f"gq: {e}")


if __name__ == "__main__":
    main()
