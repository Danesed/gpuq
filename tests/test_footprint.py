"""Adaptive polling, early wake-up, daemon priority, and the footprint script."""
import os
import signal
import subprocess
import sys
import time

import pytest

from gpuq import api

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_poll_interval_adapts(env):
    s = env.sched()
    assert s.next_wait() == 30                          # idle
    j = env.submit("--mem", "1G", "--hold", "--", "sleep", "30")
    assert s.next_wait() == 30                          # held jobs do not need polling
    env.gq("release", j)
    assert s.next_wait() == 3                           # a job waits
    s.tick()
    assert env.job(j)["state"] == "RUNNING" and s.next_wait() == 10


def thread_nice(pid):
    with open(f"/proc/{pid}/stat") as f:
        return int(f.read().rsplit(")", 1)[1].split()[16])


def test_wakes_on_submit_and_exit_and_keeps_jobs_at_normal_priority(env):
    d = subprocess.Popen([sys.executable, "-m", "gpuq", "serve"], env=dict(
        os.environ, PYTHONPATH=ROOT), cwd="/", stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        end = time.time() + 10
        while not api.agent_pid() and time.time() < end:
            time.sleep(0.05)
        time.sleep(1)                                   # now asleep for up to 30 s
        t0 = time.time()
        j = env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "2")
        while env.job(j)["state"] != "RUNNING":
            assert time.time() - t0 < 3, "submit did not wake the daemon"
            time.sleep(0.05)
        r = env.job(j)
        # the daemon loop runs at normal priority (R4-9: a niced, pinned loop
        # was starved by one busy process on its core)
        assert thread_nice(d.pid) == os.getpriority(os.PRIO_PROCESS, 0)
        assert thread_nice(r["pid"]) == os.getpriority(os.PRIO_PROCESS, 0)  # the job
        while env.job(j)["state"] != "DONE":            # exit wakes it (pidfd), not the
            assert time.time() - t0 < 2 + 3, "exit did not wake the daemon"  # 10 s tick
            time.sleep(0.05)
    finally:
        os.kill(d.pid, signal.SIGTERM)
        d.wait(10)


@pytest.mark.parametrize("mode", ("private", "system"))
def test_footprint_script(tmp_path, mode):
    out = tmp_path / "fp.json"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "footprint.py"),
                        "--seconds", "3", "--json", str(out)] + ["--system"] * (mode == "system"),
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    import json
    d = json.loads(out.read_text())
    assert d["mode"] == mode and d["running"] == 8 and d["queued"] == 50
    for phase in ("idle", "load", "after"):
        assert d[phase]["rss_mb"] > 5 and d[phase]["cpu_pct"] >= 0
    assert d["after"]["cpu_pct"] < 5     # a loop that spins on an ended job takes a whole core
    if mode == "private":
        assert d["tick_ms"]["median"] > 0
