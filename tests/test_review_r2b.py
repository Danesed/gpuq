"""Regression tests for the second round-2 review (M-1 to M-5, L-2, the TGI note).
H-1 is the same issue as round-2 N1 (tests/test_security_r2.py) and L-1 the
same as N8. No real GPU, no root; processes are killed by explicit PID."""
import os
import subprocess
import time

import pytest

from gpuq import adapters, ops, sched, store


def set_row(jid, **kv):
    db = store.connect()
    db.execute(f"UPDATE jobs SET {', '.join(k + '=?' for k in kv)} WHERE id=?",
               (*kv.values(), jid))
    db.close()


# ---------------------------------------------------------------- M-1

def test_m1_admitted_and_dead_starting_rows_are_requeued_at_startup(env):
    a = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    b = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    set_row(a, state="ADMITTED", gpus="0", cpus="")
    set_row(b, state="STARTING", gpus="1", cpus="")      # crash before the process existed
    s = env.sched()                                      # a daemon restart
    assert env.job(a)["state"] == "PENDING" and env.job(a)["gpus"] is None
    # Round 3 (D3-2): a STARTING row is requeued only after its exit file was
    # looked for (by a helper, as the owner): one tick later.
    env.run_until(s, lambda: env.job(b)["state"] != "STARTING")
    assert env.job(b)["attempt"] == 1
    env.wait_state(s, a, "DONE")
    env.wait_state(s, b, "DONE")


def test_m1_a_starting_row_with_a_live_wrapper_is_adopted_not_duplicated(env, tmp_path):
    mark = tmp_path / "runs"
    s = env.sched()
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sh", "-c",
                   f"echo x >> {mark}; sleep 30")
    r = env.wait_state(s, j, "RUNNING")
    # The crash after Popen and before the RUNNING update, as the review models it.
    set_row(j, state="STARTING", pid=None, pgid=None, pstart=None, exitf=None)
    s2 = env.sched()
    row = env.job(j)
    try:
        assert row["state"] == "RUNNING" and row["pid"] == r["pid"]
        for _ in range(5):
            s2.tick()
        assert mark.read_text().count("x") == 1             # no second copy
        assert env.job(j)["state"] == "RUNNING"
    finally:
        sched.kill_session(r["pid"], 2)  # the job is the wrapper's session
    env.wait_state(s2, j, "FAILED", "DONE")


def test_m1_an_error_after_popen_kills_the_child(env, monkeypatch):
    started = []
    real = subprocess.Popen

    def rec(*a, **k):
        p = real(*a, **k)
        started.append(p)
        return p
    s = env.sched()
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "30")
    with monkeypatch.context() as m:
        m.setattr(sched.subprocess, "Popen", rec)
        m.setattr(sched.gpu, "stat_or_none", lambda pid: 1 / 0)
        s.tick()
    wrappers = [p for p in started if "run" in p.args]
    assert wrappers
    for p in wrappers:
        p.wait(10)                                       # killed, not left untracked
    assert env.job(j)["state"] in ("FAILED", "PENDING")


# ---------------------------------------------------------------- M-2, M-4, TGI

def test_m2_sglang_dp_shorthand():
    a = adapters.infer(["python", "-m", "sglang.launch_server", "--model-path", "m",
                        "--dp", "2", "--tp", "2"])
    assert a["gpus"] == 4


@pytest.mark.parametrize("cmd", [
    ["torchrun", "--nproc-per-node", "cpu", "train.py"],
    ["torchrun", "--nproc_per_node=xpu", "train.py"],
    ["accelerate", "launch", "--cpu", "--num_processes", "4", "train.py"],
])
def test_m4_cpu_only_launchers_are_refused(cmd):
    with pytest.raises(adapters.AdapterError, match="CPU"):
        adapters.infer(cmd)


def test_tgi_without_num_shard_says_so():
    a = adapters.infer(["text-generation-launcher", "--model-id", "m"])
    assert a["gpus"] == 1 and any("--num-shard" in n for n in a["notes"])


# ---------------------------------------------------------------- M-3

def test_m3_memory_fraction_uses_the_largest_possible_gpu(monkeypatch):
    monkeypatch.setattr(ops, "read_gpus_cached", lambda *a, **k: {
        0: {"total": 40960}, 1: {"total": 81920}})
    assert ops.frac_mem(0.9, None, 1) == int(0.9 * 81920 + 0.999)
    assert ops.frac_mem(0.9, "0", 1) == int(0.9 * 40960 + 0.999)


# ---------------------------------------------------------------- M-5

def test_m5_system_mode_keeps_unset_and_custom_identity_variables(env, tmp_path, monkeypatch):
    """As another user of the system daemon (where the old code overwrote
    HOME, USER and LOGNAME from passwd)."""
    from test_security_r2 import daemon, wait_until
    from gpuq import api
    monkeypatch.setenv("GPUQ_SOCKET", str(env.tmp / "gpuq.sock"))
    out = tmp_path / "id"
    e = {k: v for k, v in os.environ.items() if k not in ("HOME", "USER")}
    e["LOGNAME"] = "custom"
    with daemon(env, "run_foreign_daemon.py", system=True):
        jid = api.submit(["sh", "-c", f'echo "${{HOME-unset}} ${{USER-unset}} $LOGNAME" > {out}'],
                         env=e, mem="1G", cores=0, infer=False, cwd=str(env.tmp))["id"]
        assert wait_until(lambda: api.call("status", id=jid)["state"] == "DONE", 15)
    assert out.read_text().split() == ["unset", "unset", "custom"]


# ---------------------------------------------------------------- L-2

def test_l2_duration_history_is_per_user(env):
    db = store.connect()
    now = time.time()
    for uid, dur in ((4242, 9999.0), (os.getuid(), 60.0)):
        db.execute("INSERT INTO jobs(uid, user, name, key, cmd, cwd, mem_mb, ngpus, prio, seq,"
                   " state, after_ok, after_any, log, submit_ts, start_ts, end_ts) VALUES"
                   "(?, 'u', 'train', 'train.py', '[]', '/', 1, 1, 0, 0, 'DONE', '[]', '[]',"
                   " '', ?, ?, ?)", (uid, now, now - dur, now))
    j = {"uid": 4242, "key": "train.py", "name": "train", "est_s": None, "cmd": "[]"}
    assert sched.duration(db, j) == (9999.0, True)
    j["uid"] = 777
    assert sched.duration(db, j)[0] == float(os.environ.get("GPUQ_DEFAULT_EST", 3600))
    db.close()
