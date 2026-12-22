#!/usr/bin/env python3
"""Measure the footprint of the gpuq daemon with fake GPUs and fake jobs.

It never touches a real GPU: a fake nvidia-smi (tests/fake_nvidia_smi.py)
reports 4 empty 94 GB GPUs, and the jobs are `sleep`.

Phases:
  idle  - daemon running, no jobs
  load  - 8 running jobs + 50 queued jobs that do not fit (so the daemon
          keeps checking them every few seconds)
  after - every job was cancelled, the running ones too: idle again
With --system the daemon runs in system mode (its socket, one unit per job),
as this user and with a fake service manager (tests/fake_systemd.py): the
cost of the real one is not in the numbers.
Then the daemon is stopped and the time of one tick with the same state is
measured in this process.

Usage: python scripts/footprint.py [--system] [--seconds 60] [--json out.json]

It always stops its daemon (by its explicit PID) and the daemon's jobs, and
removes its temporary folder: on success, on an error, on Ctrl-C and on
SIGTERM or SIGHUP. GPUQ_FOOTPRINT_FAIL=1 forces an error just after the
daemon starts (for the test of this cleanup).
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(ROOT, "tests", "fake_nvidia_smi.py")
FAKE_SD = os.path.join(ROOT, "tests", "fake_systemd.py")
sys.path.insert(0, ROOT)


def proc_cpu(pid, children=False):
    """CPU seconds (all threads; with children=True also its finished child
    processes, e.g. nvidia-smi) and RSS in MB of a process."""
    with open(f"/proc/{pid}/stat") as f:
        rest = f.read().rsplit(")", 1)[1].split()
    n = 15 if children else 13
    cpu = sum(int(x) for x in rest[11:n]) / os.sysconf("SC_CLK_TCK")
    with open(f"/proc/{pid}/status") as f:
        rss = next(int(ln.split()[1]) for ln in f if ln.startswith("VmRSS")) / 1024
    return cpu, rss


def measure(pid, seconds):
    c0, _ = proc_cpu(pid)
    k0, _ = proc_cpu(pid, True)
    t0 = time.time()
    peak = 0.0
    while time.time() - t0 < seconds:
        time.sleep(0.5)
        peak = max(peak, proc_cpu(pid)[1])
    c1, rss = proc_cpu(pid)
    k1, _ = proc_cpu(pid, True)
    dt = time.time() - t0
    return {"cpu_pct": round(100 * (c1 - c0) / dt, 3),
            "cpu_pct_with_children": round(100 * (k1 - k0) / dt, 3),
            "rss_mb": round(rss, 1), "rss_peak_mb": round(peak, 1)}


class Stopped(Exception):
    pass


def stop_on_signal(signum, frame):
    raise Stopped(f"signal {signum}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--json")
    ap.add_argument("--system", action="store_true", help="system mode, without root")
    a = ap.parse_args(argv)
    # SIGTERM and SIGHUP (e.g. `timeout`, a closed terminal) unwind through
    # the finally below, as Ctrl-C does
    old = {s: signal.signal(s, stop_on_signal) for s in (signal.SIGTERM, signal.SIGHUP)}
    tmp = tempfile.mkdtemp(prefix="gpuq-footprint-")
    print(f"[footprint] temp folder {tmp}", file=sys.stderr, flush=True)
    try:
        return run(a, tmp)
    finally:
        cleanup(tmp)
        for s, h in old.items():
            signal.signal(s, h)


DAEMON = {}  # the daemon started by run(): {"p": Popen, "db": connection}


def cleanup(tmp):
    """Stop the daemon by its explicit PID, then the jobs it started, then
    remove the temporary folder. Signals are ignored meanwhile, so a second
    Ctrl-C cannot cut the cleanup short."""
    saved = {s: signal.signal(s, signal.SIG_IGN)
             for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        d, db = DAEMON.pop("p", None), DAEMON.pop("db", None)
        if d is not None and d.poll() is None:
            try:
                os.kill(d.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            d.wait(10)
        if db is not None:
            db.close()
        # The jobs: each command runs in its own process group, which outlives
        # a killed wrapper. Every process this run started has GPUQ_HOME in
        # this folder in its environment: stop each by its explicit PID.
        for _ in range(3):
            pids = own_processes(tmp)
            if not pids:
                break
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(0.2)
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        for s, h in saved.items():
            signal.signal(s, h)


def own_processes(tmp):
    """PIDs of this user's live processes (not this one) whose environment
    has GPUQ_HOME inside tmp."""
    mark, out = f"GPUQ_HOME={os.path.join(tmp, 'state')}".encode() + b"\0", []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            if os.stat(f"/proc/{name}").st_uid != os.getuid():
                continue
            with open(f"/proc/{name}/environ", "rb") as f:
                if b"\0" + mark in b"\0" + f.read() + b"\0":
                    out.append(int(name))
        except OSError:
            pass
    return out


def tick_ms(sched):
    """The time of one scheduling pass over the same jobs, in this process.
    The daemon is stopped meanwhile (SIGSTOP), so that only one pass runs."""
    os.kill(DAEMON["p"].pid, signal.SIGSTOP)
    try:
        s = sched.Scheduler(system=False)
        s.tick()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            s.tick()
            ts.append(time.perf_counter() - t0)
    finally:
        os.kill(DAEMON["p"].pid, signal.SIGCONT)
    ts.sort()
    return {"median": round(1000 * ts[len(ts) // 2], 1), "max": round(1000 * ts[-1], 1)}


def run(a, tmp):
    os.chmod(tmp, 0o700)
    state = os.path.join(tmp, "smi.json")
    with open(state, "w") as f:
        json.dump({"gpus": [{"total": 95830, "base": 0} for _ in range(4)], "apps": []}, f)
    os.makedirs(os.path.join(tmp, "home"))
    env = dict(os.environ, GPUQ_HOME=os.path.join(tmp, "state"), HOME=os.path.join(tmp, "home"),
               GPUQ_NVSMI=FAKE, GPUQ_FAKE_STATE=state, GPUQ_NO_AUTOSTART="1",
               GPUQ_SOCKET=os.path.join(tmp, "none.sock"), PYTHONPATH=ROOT,
               GPUQ_SYSTEM_MARKER=os.path.join(tmp, "no_marker"))  # private mode, also on a host with gpuq installed
    for k in ("GPUQ_SHARED", "GPUQ_SYSTEM", "GPUQ_TICK"):
        env.pop(k, None)
    if a.system:
        for name in ("systemd-run", "systemctl"):
            os.symlink(FAKE_SD, os.path.join(tmp, name))
        env.update(GPUQ_SYSTEMD_RUN=os.path.join(tmp, "systemd-run"),
                   GPUQ_SYSTEMCTL=os.path.join(tmp, "systemctl"))
    os.environ.update(env)
    from gpuq import api, sched, store
    db = store.connect()
    store.set_config(db, "daemon_core", "none")
    DAEMON["db"] = db
    d = DAEMON["p"] = subprocess.Popen([sys.executable, "-m", "gpuq", "serve"],
                                       env=dict(env, GPUQ_SYSTEM="1") if a.system else env,
                                       cwd="/", stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, start_new_session=True)
    print(f"[footprint] daemon pid {d.pid}", file=sys.stderr, flush=True)
    out = {"mode": "system" if a.system else "private", "python": sys.version.split()[0],
           "seconds_per_phase": a.seconds}
    if os.environ.get("GPUQ_FOOTPRINT_FAIL") == "1":
        raise RuntimeError("forced failure (GPUQ_FOOTPRINT_FAIL=1)")
    time.sleep(3)  # start-up
    out["idle"] = measure(d.pid, a.seconds)
    for _ in range(8):
        api.submit(["sleep", "3600"], mem="10G", cores=1, cwd=tmp, gpu_ids="0")
    for _ in range(50):
        api.submit(["sleep", "3600"], mem="90G", cores=1, cwd=tmp, gpu_ids="0")
    end = time.time() + 30
    while time.time() < end and db.execute(
            "SELECT COUNT(*) FROM jobs WHERE state='RUNNING'").fetchone()[0] < 8:
        time.sleep(0.2)
    out["running"] = db.execute("SELECT COUNT(*) FROM jobs WHERE state='RUNNING'"
                                ).fetchone()[0]
    out["queued"] = db.execute("SELECT COUNT(*) FROM jobs WHERE state='PENDING'"
                               ).fetchone()[0]
    out["load"] = measure(d.pid, a.seconds)
    if not a.system:
        out["tick_ms"] = tick_ms(sched)
    ids = [r[0] for r in db.execute("SELECT id FROM jobs ORDER BY state='RUNNING'")]
    for jid in ids:  # the queued ones first: none of them starts meanwhile
        api.call("cancel", id=jid, grace=2)
    time.sleep(3)
    out["after"] = measure(d.pid, a.seconds)
    out["targets_met"] = all(out[k]["rss_mb"] < 50 and out[k]["cpu_pct"] < 0.5
                             for k in ("idle", "after"))
    os.kill(d.pid, signal.SIGTERM)
    d.wait(10)
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, Stopped) as e:
        print(f"[footprint] stopped ({e or 'Ctrl-C'}); daemon and temp folder removed",
              file=sys.stderr)
        sys.exit(130)
