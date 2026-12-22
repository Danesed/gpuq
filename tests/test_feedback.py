"""requeue, free, jobs killed from outside, pause after fast failures, the
memory warning, and the barrier that keeps only the GPUs of the big job."""
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from gpuq import api, ops, sched, store, view
from test_proxy import GPUQ, daemon, last_job, wait_running  # noqa: F401 (a fixture)
from test_review_r3 import submit
from test_review_r4 import kill_all, procs_with
from test_review_r5 import sd
from test_security_r2 import DAEMON_UID, NOBODY, req


def q(env, *more, mem="1G", cmd=("sleep", "1234.81")):
    return env.submit("--mem", mem, "--cores", "0", *more, "--", *cmd)


def reasons(env, *ids):
    return [env.job(i)["reason"] for i in ids]


# ---------------------------------------------------------------- requeue

def test_requeue_a_running_job_keeps_its_id_and_its_chain(env):
    s = env.sched()
    a = q(env)
    b = q(env, "--after", a, cmd=("true",))
    r = env.wait_state(s, a, "RUNNING")
    assert "queued again" in env.gq("requeue", a)
    env.run_until(s, lambda: env.job(a)["attempt"] == 1)
    assert not sched.gpu.session_alive(r["pid"])          # the first one has ended
    r = env.wait_state(s, a, "RUNNING")
    assert r["attempt"] == 1 and r["pid"] and r["peak_mb"] in (None, 0)
    assert env.job(b)["state"] == "PENDING"
    assert store.connect().execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 2
    env.gq("cancel", a)
    env.run_until(s, lambda: env.job(b)["state"] == "FAILED")
    env.gq("requeue", a)                                    # an ended one: the chain too
    assert [env.job(x)["state"] for x in (a, b)] == ["PENDING", "PENDING"]
    env.wait_state(s, a, "RUNNING")
    env.gq("cancel", a)


def test_requeue_refuses_what_makes_no_sense(env):
    j = q(env, "--hold")
    with pytest.raises(ops.UserError, match="queued already .on hold"):
        api.call("requeue", id=j)
    env.gq("cancel", j)
    store.drop_spec(j)
    with pytest.raises(ops.UserError, match="command file is gone"):
        api.call("requeue", id=j)


def test_gq_wait_goes_on_over_a_requeue(env):
    """A script that waits for the id sees only the real end."""
    s = env.sched()
    gate = env.tmp / "gate"
    j = q(env, cmd=("sh", "-c", f"test -e {gate} || sleep 1234.82"))
    env.wait_state(s, j, "RUNNING")
    env.gq("requeue", j)
    states = set()
    gate.write_text("")
    env.run_until(s, lambda: states.add(env.job(j)["state"]) or "DONE" in states)
    assert not states & {"FAILED", "CANCELLED"}, states


# ---------------------------------------------------------------- killed from outside

def test_one_job_killed_from_outside_says_so_and_stays_down(env, monkeypatch):
    monkeypatch.setattr(sched, "SETTLE_S", 0)
    s = env.sched()
    a, b = q(env), q(env)
    env.wait_state(s, a, "RUNNING")
    r = env.wait_state(s, b, "RUNNING")
    env.run_until(s, lambda: sched.job_leader(r))
    os.kill(sched.job_leader(r), signal.SIGTERM)
    r = env.wait_state(s, b, "FAILED")
    assert r["killed"] == 1 and r["reason"] == "killed from outside (SIGTERM)"
    assert view.state_of(r) == "killed" and "killed" in env.gq("ls", "-a")
    for _ in range(5):
        s.tick()
    assert env.job(b)["state"] == "FAILED"                  # another job of yours lives: your choice
    env.gq("cancel", a)


def test_all_jobs_killed_together_start_again_once(env, monkeypatch):
    monkeypatch.setattr(sched, "SETTLE_S", 0.3)
    s = env.sched()
    ids = [q(env) for _ in range(3)]
    for attempt in (0, 1):
        for i in ids:
            env.wait_state(s, i, "RUNNING")
        assert {env.job(i)["attempt"] for i in ids} == {attempt}
        env.run_until(s, lambda: all(sched.job_leader(env.job(i)) for i in ids))
        for i in ids:
            os.kill(sched.job_leader(env.job(i)), signal.SIGTERM)
        for i in ids:
            env.run_until(s, lambda: env.job(i)["state"] == "FAILED" or env.job(i)["attempt"] > attempt)
    time.sleep(0.4)
    for _ in range(4):
        s.tick()
    assert {env.job(i)["state"] for i in ids} == {"FAILED"}  # the second time it stays down


def test_your_own_signal_is_not_killed_from_outside(env):
    s = env.sched()
    j = q(env)
    r = env.wait_state(s, j, "RUNNING")
    env.run_until(s, lambda: sched.job_leader(r))
    assert api.call("signal", id=j, sig="TERM")["sent"]
    r = env.wait_state(s, j, "FAILED")
    assert r["killed"] == 0 and r["reason"].startswith("exit -15")


# ---------------------------------------------------------------- three fast failures

def test_three_fast_failures_hold_the_rest_of_the_script(env):
    s = env.sched()
    bad = [q(env, cmd=("false",))]
    for _ in range(2):  # one after the other: the third is the last to end
        bad.append(q(env, "--after-any", bad[-1], cmd=("false",)))
    after = env.submit("--mem", "1G", "--cores", "0", "--gpu-ids", "0", "--hold", "--", "false")
    other = q(env, "--hold", cmd=("true",))
    db = store.connect()
    db.execute("UPDATE jobs SET state='PENDING', prio=-5, after_any=? WHERE id=?",
               (f"[{bad[2]}]", after))
    for i in bad:
        env.wait_state(s, i, "FAILED")
    r = env.job(after)
    assert r["state"] == "HELD" and "3 runs of this script failed at once" in r["reason"]
    assert f"gq logs {bad[2]}" in view.when_text(r, None, time.time())
    assert env.job(other)["state"] == "HELD" and env.job(other)["reason"] is None
    env.gq("release", after)
    assert env.job(after)["state"] == "PENDING"


# ---------------------------------------------------------------- memory

def test_a_job_over_its_memory_warns_once(env):
    s = env.sched()
    j = q(env, mem="4G")
    r = env.wait_state(s, j, "RUNNING")
    for mb in (4000, 9000, 9500):
        env.set_app(0, r["pid"], mb)
        s.tick()
    ev = [e for e in env.gq("events", "-n", "50").splitlines() if "OVER_MEMORY" in e]
    assert len(ev) == 1 and "asked=4.0G" in ev[0]
    assert "over the memory it asked" in env.gq("ls")
    env.gq("cancel", j)


# ---------------------------------------------------------------- the barrier

def test_a_starving_job_keeps_only_its_own_gpus(env, monkeypatch):
    s = env.sched()
    for g in (0, 1):
        env.set_base(g, 60000)
    run = q(env, "--gpu-ids", "0", mem="20G")
    env.wait_state(s, run, "RUNNING")
    env.set_app(0, env.job(run)["pid"], 20000)
    env.set_base(0, 1000)
    big = q(env, "--gpu-ids", "0", "--prio", "9", mem="85G")
    store.connect().execute("UPDATE jobs SET submit_ts=submit_ts-3600 WHERE id=?", (big,))
    same, free = q(env, "--gpu-ids", "0", mem="8G"), q(env, "--gpu-ids", "1", mem="8G")
    any_, tiny = q(env, mem="8G"), q(env, "--gpu-ids", "0")
    env.wait_state(s, free, "RUNNING")
    env.wait_state(s, any_, "RUNNING")
    assert env.job(any_)["gpus"] != "0"
    env.wait_state(s, tiny, "RUNNING")     # 1 GB beside the 85 GB: it delays nothing
    assert reasons(env, big, same) == ["wait: GPU memory", f"wait: behind starving job {big}"]
    assert view.waits(env.job(same)["reason"]) == f"behind #{big}, which has waited long"
    for j in (run, free, any_, tiny):
        env.gq("cancel", j)


# ---------------------------------------------------------------- gq free

def test_free_moves_the_queue_and_undo_brings_it_back(env):
    s = env.sched()
    only, both = q(env, "--gpu-ids", "0"), q(env, "--gpu-ids", "0,1")
    env.wait_state(s, only, "RUNNING")
    env.wait_state(s, both, "RUNNING")
    on0 = [i for i in (only, both) if env.job(i)["gpus"] == "0"]
    out = env.gq("free", "0")                               # no terminal: it never stops jobs
    assert "GPU 0 is closed" in out and f"gq requeue {' '.join(map(str, on0))}" in out
    assert env.job(only)["state"] == "RUNNING"
    out = env.gq("free", "0", "--yes")
    env.run_until(s, lambda: all(env.job(i)["attempt"] == 1 for i in on0))
    for i in on0:
        assert env.wait_state(s, i, "RUNNING")["gpus"] != "0"
    assert env.job(only)["gpu_ids"] == "0"                 # what was asked is kept
    new = q(env, "--gpu-ids", "any")
    assert env.wait_state(s, new, "RUNNING")["gpus"] != "0"
    assert "closed to your jobs" in env.gq()
    assert "no GPU is closed" in env.gq("free", "--undo")
    env.gq("requeue", only)
    env.run_until(s, lambda: env.job(only)["attempt"] == 2)
    assert env.wait_state(s, only, "RUNNING")["gpus"] == "0"
    for i in (only, both, new):
        env.gq("cancel", i)


def test_free_refuses_the_last_gpu_and_unknown_ones(env):
    env.gq("gpus", "0,1")
    env.gq("free", "0")
    with pytest.raises(ops.UserError, match="leaves no GPU"):
        api.call("free", gpus="1")
    with pytest.raises(ops.UserError, match="no GPU 7"):
        api.call("free", gpus="7")
    assert api.call("free")["closed"] == [0]


def test_free_is_only_for_its_user(env):
    rows = [dict(uid=u, gpu_ids=None, avoid="", ngpus=1) for u in (1, 2)]
    sched.close_gpus(rows, {1: {0}})
    assert [r["avoid"] for r in rows] == ["0", ""]


# ---------------------------------------------------------------- the review of 0.2.1

def test_a_requeued_first_run_is_measured_again(env):
    """It got all the memory of its GPU: that is not what it needs elsewhere."""
    env.gq("gpus", "0,1")
    s = env.sched()
    a = env.submit("--cores", "0", "--", "sleep", "1234.71")
    r = env.wait_state(s, a, "RUNNING")
    env.set_base(1 - int(r["gpus"]), 1500)      # a foreign process on the other GPU
    env.gq("free", r["gpus"], "--yes")
    env.run_until(s, lambda: env.job(a)["attempt"] == 1)
    r2 = env.wait_state(s, a, "RUNNING")
    assert r2["gpus"] != r["gpus"] and r2["mem_mb"] < r["mem_mb"]
    env.gq("cancel", a)


def test_requeue_waits_for_the_start_of_the_last_attempt(env):
    """Cancelled while systemd-run works, then requeued: never two copies."""
    sd(env, "delay", "1")
    s, most = sched.Scheduler(system=True), 0
    a = submit(env, ["sleep", "1234.74"])
    try:
        env.run_until(s, lambda: env.job(a)["state"] == "STARTING")
        sched.cancel(store.connect(), a, system=True)
        api.call("requeue", id=a)
        end = time.time() + 5
        while time.time() < end:
            s.tick()
            most = max(most, len(procs_with("1234.74")))
            time.sleep(0.05)
        assert most == 1 and env.job(a)["state"] == "RUNNING"
    finally:
        sd(env, "delay")
        kill_all("1234.74")


def test_an_old_exit_file_never_ends_the_next_attempt(env):
    s = env.sched()
    gate = env.tmp / "gate"
    a = q(env, cmd=("sh", "-c", f"test -e {gate} && exec sleep 1234.72; touch {gate}; exit 3"))
    real = s.start_helper

    def slow(key, what, *more):  # a slow home folder
        real(key, what, *more)
        if what == "read-exit":
            os.kill(s.helpers[key]["p"].pid, signal.SIGSTOP)
    s.start_helper = slow
    env.run_until(s, lambda: any(h["what"] == "read-exit" for h in s.helpers.values()))
    s.start_helper, helper = real, next(iter(s.helpers.values()))
    api.call("requeue", id=a) if env.job(a)["state"] == "RUNNING" else None
    s.tick()
    os.kill(helper["p"].pid, signal.SIGCONT)
    env.wait_state(s, a, "RUNNING")
    env.run_until(s, lambda: env.job(a)["attempt"] == 1 and procs_with("1234.72"))
    for _ in range(10):
        s.tick()
        time.sleep(0.05)
    assert env.job(a)["state"] == "RUNNING"
    env.gq("cancel", a)


def test_a_late_cancel_does_not_mark_the_next_attempt(env, monkeypatch):
    s = env.sched()
    a = q(env, cmd=("sh", "-c", "sleep 1234.73"))
    env.wait_state(s, a, "RUNNING")
    time.sleep(0.3)
    real = sched.stop_job

    def late(*x):
        r = real(*x)
        if threading.current_thread().name == "cancel":
            time.sleep(1.5)
        return r
    monkeypatch.setattr(sched, "stop_job", late)
    ts = [threading.Thread(name=op, target=api.call, args=(op,), kwargs={"id": a})
          for op in ("cancel", "requeue")]
    ts[0].start()
    time.sleep(0.02)
    ts[1].start()                                     # the scheduler works meanwhile
    end = time.time() + 4
    while time.time() < end:
        s.tick()
        time.sleep(0.01)
    for t in ts:
        t.join()
    j = env.job(a)
    try:
        assert not (procs_with("1234.73") and j["state"] in store.TERMINAL), j["state"]
    finally:
        kill_all("1234.73")


def test_requeue_of_a_long_chain_does_not_block_the_queue(env):
    db, now, uid = store.connect(), time.time(), os.getuid()
    j = q(env, "--hold")
    env.gq("cancel", j)
    db.execute("BEGIN")
    for i in range(2, 4000):
        d = j if i < 900 else 999999
        db.execute("INSERT INTO jobs(id, uid, user, name, key, cmd, cwd, mem_mb, ngpus, prio, seq,"
                   " state, after_ok, after_any, log, submit_ts, end_ts, reason) VALUES (?,?,'u',"
                   "'n','k','[]','/',1,1,0,?,'FAILED',?,'[]','',?,?,?)",
                   (i, uid, i, f"[{d}]", now, now, f"dependency {d} failed"))
    db.execute("COMMIT")
    t0 = time.time()
    api.call("requeue", id=j)
    assert time.time() - t0 < 2                       # it took 9 s
    assert ops.queued(db, uid) == 899                 # only the jobs of this chain
    db.close()


def test_killing_some_jobs_is_a_choice_also_after_a_restart(env, monkeypatch):
    monkeypatch.setattr(sched, "SETTLE_S", 0)
    s, gate = env.sched(), env.tmp / "gate"
    ids = [q(env), q(env)]
    third = q(env, cmd=("sh", "-c", f"until test -e {gate}; do sleep 0.1; done"))
    env.run_until(s, lambda: all(sched.job_leader(env.job(i)) for i in ids + [third]))
    for i in ids:
        os.kill(sched.job_leader(env.job(i)), signal.SIGTERM)
    for i in ids:
        env.wait_state(s, i, "FAILED")
    gate.write_text("")
    env.wait_state(s, third, "DONE")
    s = env.sched()                                   # an upgrade of the daemon
    for _ in range(5):
        s.tick()
    assert [env.job(i)["state"] for i in ids] == ["FAILED"] * 2


def test_the_client_of_gpuq_cmd_follows_a_requeue(env, daemon):  # noqa: F811
    """Also if a child of the first run ends later than its command."""
    code = ("import os, signal, sys, time\n"
            f"g = {str(env.tmp / 'g')!r}\n"
            "if os.path.exists(g): print('second run'); sys.exit(7)\n"
            "open(g, 'w').close()\n"
            "if os.fork() == 0:\n"
            "    signal.signal(signal.SIGTERM, lambda *a: (time.sleep(1.5), os._exit(0)))\n"
            "    time.sleep(1234)\n"
            "print('first run', flush=True)\n"
            "time.sleep(1234)\n")
    p = subprocess.Popen([*GPUQ, "--mem", "1G", "--cores", "0", sys.executable, "-c", code],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    j = wait_running(env)
    log_ = time.time() + 10
    while not (env.tmp / "g").exists() and time.time() < log_:
        time.sleep(0.05)
    time.sleep(0.3)
    api.call("requeue", id=j["id"])
    out, err = p.communicate(timeout=30)
    assert (p.returncode, out) == (7, "first run\nsecond run\n"), err
    assert last_job(env)["id"] == j["id"]


def test_the_pause_leaves_other_inline_commands_alone(env):
    s = env.sched()

    def sh(line, *more):
        return env.submit("--mem", "1G", "--cores", "0", *more, "--shell", line)
    last = None
    for k in range(3):
        last = sh(f"cd /tmp && false {k}", *(("--after-any", last) if last else ()))
    other = sh("cd /tmp && true", "--after-any", last)
    env.wait_state(s, other, "DONE")
    last = None
    for k in range(3):
        last = sh(f"cd /tmp && sh bad.sh {k}", *(("--after-any", last) if last else ()))
    same = sh("cd /tmp && sh bad.sh 9", "--after-any", last)
    good = sh("cd /tmp && true good.sh", "--after-any", last)
    env.wait_state(s, good, "DONE")
    assert env.job(same)["state"] == "HELD"
    t0 = time.time()
    out = env.gq("wait", same, "--timeout", "20s")    # nobody will release it: do not wait
    assert f"#{same} on hold" in out and f"gq release {same}" in out and time.time() - t0 < 10


def test_every_starving_job_keeps_its_gpus(env, monkeypatch):
    s = env.sched()
    env.gq("gpus", "0,1")
    run = [q(env, "--gpu-ids", g, mem="60G") for g in (0, 1)]
    for r in run:
        env.wait_state(s, r, "RUNNING")
    big = [q(env, "--gpu-ids", g, "--prio", "9", mem="85G") for g in (0, 1)]
    store.connect().execute("UPDATE jobs SET submit_ts=submit_ts-3600 WHERE prio=9")
    late = q(env, "--gpu-ids", "1", mem="20G")
    for _ in range(5):
        s.tick()
    assert reasons(env, *big) == ["wait: GPU memory"] * 2
    assert env.job(late)["reason"].startswith("wait: behind starving job")
    for r in run:
        env.gq("cancel", r)


def test_room_beside_a_waiting_job(env):
    gpus = {0: dict(total=95000, free=10000, apps=[])}
    pool = sched.Pool(gpus, {}, set(), {}, {})
    big = dict(id=9, mem_mb=60000, mode="shareable", learn=0)
    assert pool.room(big, 0) == 0                      # nothing here ends
    pool.held[0] = {1: 55000, 2: 30000}
    assert pool.room(big, 0) == 5000                   # job 1 alone is enough: 65000 free then
    pool.held[0] = {1: 30000, 2: 25000}
    assert pool.room(big, 0) == 5000
    assert pool.room(dict(big, mode="reserved"), 0) == 0


def test_requeue_respects_the_caps(env):
    db = store.connect()
    store.set_config(db, "max_queued", "10")
    s = env.sched()
    a = q(env, "--hold", cmd=("true",))
    kids = [q(env, "--after", a, cmd=("true",)) for _ in range(9)]
    env.gq("cancel", a)
    s.tick()
    for _ in range(5):
        q(env, "--hold", cmd=("true",))
    with pytest.raises(ops.UserError, match="queue full"):
        api.call("requeue", id=a)
    assert env.job(a)["state"] == "CANCELLED" and env.job(kids[0])["state"] == "FAILED"
    j = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, prio=100)["id"]
    req(NOBODY, "cancel", id=j)
    store.set_config(db, "max_user_prio", "0")
    with pytest.raises(ops.UserError, match="prio"):
        req(NOBODY, "requeue", id=j)
    db.close()


def test_a_closed_gpu_is_the_users_business(env):
    req(DAEMON_UID, "free", gpus="0")
    assert any("FREE" in e for e in req(DAEMON_UID, "events", n=30))
    assert not any("FREE" in e for e in req(NOBODY, "events", n=30))
    env.gq("gpus", "0,1")
    s, a = env.sched(), q(env, "--gpus", "2", "--hold")
    env.gq("free", "0")
    env.gq("release", a)
    s.tick()
    assert env.job(a)["reason"] == "wait: GPU 0 closed (gq free --undo)"
