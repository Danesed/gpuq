"""Retry on OOM, silent success, cancel by PGID, daemon restart."""
import os
import signal
import subprocess
import sys
import time

import pytest

from gpuq import gpu, sched

OOM_ONCE = ("if [ ! -e tried ]; then touch tried; echo 'torch.OutOfMemoryError: "
            "CUDA out of memory'; exit 1; fi; exit 0")


def test_oom_retry_on_other_gpu(env):
    env.gq("gpus", "0,1")
    j = env.submit("--mem", "10G", "--cores", "0", "--retry-oom", "--", "sh", "-c", OOM_ONCE)
    s = env.sched()
    s.tick()
    first = env.job(j)["gpus"]
    r = env.wait_state(s, j, "DONE")
    assert r["attempt"] == 1 and r["gpus"] != first and r["mem_mb"] == 10240
    assert "cause=OOM change=avoid_gpus=%s" % first in env.events()


def test_oom_retry_with_more_memory_on_single_gpu(env):
    env.gq("gpus", "0")
    j = env.submit("--mem", "10G", "--cores", "0", "--retry-oom", "--", "sh", "-c", OOM_ONCE)
    r = env.wait_state(env.sched(), j, "DONE")
    assert r["attempt"] == 1 and r["gpus"] == "0" and r["mem_mb"] == 12800


def test_second_oom_fails(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--retry-oom", "--", "sh", "-c",
                   "echo 'CUDA out of memory'; exit 1")
    r = env.wait_state(env.sched(), j, "FAILED")
    assert r["attempt"] == 1 and "OOM after retry" in r["reason"]


def test_other_failure_is_not_retried(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sh", "-c", "exit 3")
    r = env.wait_state(env.sched(), j, "FAILED")
    assert r["attempt"] == 0 and r["exit_code"] == 3 and "RETRY" not in env.events()


def test_silent_success_is_failure(env):
    bad = env.submit("--mem", "1G", "--cores", "0", "--expect", "out.txt", "--", "true")
    good = env.submit("--mem", "1G", "--cores", "0", "--expect", "out2.txt", "--",
                      "touch", "out2.txt")
    s = env.sched()
    assert "expected output missing" in env.wait_state(s, bad, "FAILED")["reason"]
    env.wait_state(s, good, "DONE")


def test_cancel_kills_only_the_job_group(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sh", "-c", "sleep 300 & sleep 300")
    s = env.sched()
    s.tick()
    r = env.job(j)
    # A decoy with the same command line, in its own process group.
    decoy = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        env.run_until(s, lambda: gpu.group_alive(r["pgid"]))
        env.gq("cancel", j, "--grace", "3")
        assert not gpu.group_alive(r["pgid"])
        assert decoy.poll() is None
        assert env.job(j)["state"] == "CANCELLED"
    finally:
        os.kill(decoy.pid, signal.SIGKILL)
        decoy.wait()


def test_kill_group_refuses_own_group():
    with pytest.raises(ValueError):
        sched.kill_group(os.getpgrp())
    with pytest.raises(ValueError):
        sched.kill_group(1)


def test_pid_reuse_is_detected(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    r = env.job(j)
    assert gpu.alive(r["pid"], r["pstart"])
    assert not gpu.alive(r["pid"], "1")  # same PID, other start time = other process


def serve(env):
    return subprocess.Popen([sys.executable, "-m", "gpuq", "serve", "--tick", "0.2"],
                            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def poll(pred, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.1)
    raise AssertionError("timeout")


def test_jobs_survive_daemon_restart_and_chain(env):
    gate = env.tmp / "go"
    train = env.submit("--mem", "1G", "--cores", "1", "--name", "train", "--", "sh", "-c",
                       f"while [ ! -e {gate} ]; do sleep 0.1; done; echo model > model.pt")
    ev = env.submit("--mem", "1G", "--cores", "1", "--name", "eval", "--after", train,
                    "--expect", "metrics.txt", "--", "sh", "-c", "cat model.pt > metrics.txt")
    summ = env.submit("--mem", "1G", "--cores", "0", "--name", "summary", "--after", ev,
                      "--", "sh", "-c", "echo summary > summary.txt")
    d1 = serve(env)
    try:
        poll(lambda: env.job(train)["state"] == "RUNNING")
        cpus = env.job(train)["cpus"]
        os.kill(d1.pid, signal.SIGKILL)   # daemon dies; the job must live on
        d1.wait()
        r = env.job(train)
        assert gpu.alive(r["pid"], r["pstart"])
        d2 = serve(env)
        try:
            poll(lambda: "ADOPT id=%d" % train in env.events())
            assert env.job(train)["cpus"] == cpus
            gate.write_text("")
            poll(lambda: env.job(summ)["state"] == "DONE")
            assert (env.tmp / "summary.txt").exists()
            assert env.job(ev)["state"] == "DONE"
        finally:
            os.kill(d2.pid, signal.SIGTERM)
            d2.wait(10)
    finally:
        if d1.poll() is None:
            os.kill(d1.pid, signal.SIGKILL)
