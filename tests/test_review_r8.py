"""Regression tests for round 8: the round-8 security review (R8-1 to
R8-5) and the maintainer's decisions. Each test fails on the code from before round
8. No real GPU, no root; processes are stopped by explicit PID only."""
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from gpuq import adapters, api, gpu, ops, sched, store, web, wrap
from test_review_r3 import set_row, submit
from test_security_r2 import daemon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BADNAME = b"\xff\xfe"
TRAPPED = ["sh", "-c", "trap '' USR1; sleep 30"]  # USR1 reaches it, and it lives on


def start_bad(name=BADNAME):
    """A process (another user's, outside gpuq) whose name is not UTF-8."""
    code = ("import ctypes, sys, time\n"
            "ctypes.CDLL(None).prctl(15, ctypes.c_char_p(bytes.fromhex(sys.argv[1])), 0, 0, 0)\n"
            "print('ok', flush=True)\n"
            "time.sleep(300)\n")
    p = subprocess.Popen([sys.executable, "-c", code, name.hex()], stdout=subprocess.PIPE)
    assert p.stdout.readline() == b"ok\n"
    with open(f"/proc/{p.pid}/stat", "rb") as f:
        assert b"(" + name + b")" in f.read()
    return p


def stop(p):
    if p.poll() is None:
        p.kill()
    p.wait()


@pytest.fixture
def bad():
    p = start_bad()
    yield p
    stop(p)


def timed(fn, *a, **kw):
    t = time.monotonic()
    r = fn(*a, **kw)
    return r, time.monotonic() - t


# ================================================================ R8-1

def test_r8_1_a_bad_process_name_on_a_gpu_never_stops_admission(env, bad):
    env.set_gpus(1, total=95000)
    env.set_app(0, bad.pid, 1024)
    s = env.sched()
    jid = submit(env, ["sleep", "1"])
    env.wait_state(s, jid, "RUNNING", "DONE", timeout=10)
    db = store.connect()
    try:
        assert sched.owner_map(s.gpus_now(), [], "abcd0123")[bad.pid] is None
        snap = ops.snapshot(db, ops.local_caller())
        assert any(f["pid"] == bad.pid for c in snap["gpus"] for f in c["foreign"])
    finally:
        db.close()


def test_r8_1_proc_reads_take_any_bytes(bad):
    st = gpu.proc_stat(bad.pid)
    assert st["state"] in "SR" and st["start"].isdigit()
    assert gpu.unit_job(bad.pid) is None
    assert gpu.children(os.getpid())  # the scan passes the bad process
    assert gpu.session_procs(os.getsid(0)) is not None
    assert gpu.group_alive(os.getpgid(bad.pid))
    assert sched.proc_uids(bad.pid)[0] == os.getuid()


def test_r8_1_signal_and_cancel_work_while_a_bad_process_lives(env, bad):
    s = env.sched()
    jid = submit(env, TRAPPED)
    env.wait_state(s, jid, "RUNNING", timeout=10)
    db = store.connect()
    try:
        end = time.monotonic() + 5  # the command starts a moment after its wrapper
        while not sched.job_leader(env.job(jid)) and time.monotonic() < end:
            time.sleep(0.05)
        r = ops.signal(db, ops.local_caller(), jid, "USR1")
        assert r["sent"] is True, r
        assert ops.cancel(db, ops.local_caller(), jid, grace=1)["state"] == "CANCELLED"
    finally:
        db.close()


# ================================================================ R8-2

MOUNT_BAD = ("36 35 0:5 / /proc rw,nosuid - proc proc rw\n").encode() + \
    b"999 1 0:99 / /home/u/m_\xff\xfe rw,nosuid - fuse.rclone :memory: ro\n"


def test_r8_2_a_bad_mount_path_never_stops_the_daemon(env, monkeypatch, tmp_path):
    f = tmp_path / "mountinfo"
    f.write_bytes(MOUNT_BAD)
    real = open

    def fake_open(file, mode="r", *a, **kw):
        if file == "/proc/self/mountinfo":
            return real(str(f), mode, *a, **kw)
        return real(file, mode, *a, **kw)
    monkeypatch.setattr("builtins.open", fake_open)
    assert "m_" in sched.read_mountinfo()
    sched.Scheduler(system=True)  # starts


def test_r8_2_startup_warns_on_hidepid_never_refuses(env, monkeypatch, capsys):
    """Decision: startup never fails on mountinfo or an optional check."""
    monkeypatch.setattr(sched, "read_mountinfo",
                        lambda: "36 35 0:5 / /proc rw - proc proc rw,hidepid=2\n")
    sched.Scheduler(system=True)
    assert "hidepid" in capsys.readouterr().err


# ================================================================ chaos

def test_r8_chaos_the_real_daemon_serves_others_within_a_bound(env, bad):
    """The real serve() loop (system mode) with: a GPU process named
    b"\\xff\\xfe", its cgroup path and a mountinfo line with \\xff, and
    garbage nvidia-smi rows. Admission, snapshot, signal and cancel all
    work within a latency bound."""
    env.set_gpus(2, total=95000)
    env.set_app(1, bad.pid, 2048)
    st = env.read()
    st["garbage"] = [b"\xff\xfe, GPU-x, 1, 2".hex(), b"oops".hex(), b"0, \xff, 5".hex()]
    env.write(st)
    with daemon(env, "chaos_daemon.py", system=True, extra={"GPUQ_CHAOS_PID": str(bad.pid)}):
        t0 = time.monotonic()
        jid = api.rpc_once("submit", dict(cmd=TRAPPED, env={}, cwd="/tmp", mem="1G",
                                          cores=0))["id"]
        while api.rpc_once("status", {"id": jid})["state"] != "RUNNING":
            assert time.monotonic() - t0 < 10, ("not admitted", (env.tmp / "daemon.log")
                                                .read_text()[-2000:])
            time.sleep(0.1)
        snap, dt = timed(api.rpc_once, "snapshot", {})
        assert dt < 5 and any(j["id"] == jid for j in snap["jobs"]), dt
        assert any(f["pid"] == bad.pid for c in snap["gpus"] for f in c["foreign"])
        sig, dt = timed(api.rpc_once, "signal", {"id": jid, "sig": "USR1"})
        assert dt < 5 and sig["sent"] is True, sig
        res, dt = timed(api.rpc_once, "cancel", {"id": jid, "grace": 1})
        assert dt < 10 and res["state"] == "CANCELLED", res
    log = (env.tmp / "daemon.log").read_text(errors="replace")
    assert "Traceback" not in log, log[-3000:]


# ================================================================ R8-3

def test_r8_3_the_wrapper_scan_takes_any_process_name(bad):
    assert isinstance(wrap.job_left(None), list)
    assert wrap.state_of(bad.pid) in ("S", "R")


def test_r8_3_a_job_that_exits_0_ends_done_next_to_a_bad_process(env, bad):
    s = env.sched()
    jid = submit(env, ["true"])
    env.wait_state(s, jid, "DONE", "FAILED", timeout=15)
    assert env.job(jid)["state"] == "DONE", env.job(jid)


def test_r8_3_cancel_marks_cancelled_only_after_the_signal(env, monkeypatch):
    """stop_job raising (or not sending) leaves the job RUNNING, with its
    GPUs, never CANCELLED while it runs on."""
    s = env.sched()
    jid = submit(env, ["sleep", "30"])
    env.wait_state(s, jid, "RUNNING", timeout=10)

    def boom(*a, **k):
        raise ValueError("cannot read /proc")
    monkeypatch.setattr(sched, "stop_job", boom)
    db = store.connect()
    try:
        with pytest.raises(ops.UserError):
            ops.cancel(db, ops.local_caller(), jid, grace=0)
        assert env.job(jid)["state"] == "RUNNING"
        assert env.job(jid)["reason"] != sched.__dict__.get("CANCEL_MARK", "x")
        monkeypatch.undo()
        assert ops.cancel(db, ops.local_caller(), jid, grace=1)["state"] == "CANCELLED"
    finally:
        db.close()


def test_r8_3_a_job_killed_by_its_cancel_ends_cancelled_not_failed(env):
    """The reaper may see the job end (by the cancel's own SIGTERM) before
    cancel() records it: the row ends CANCELLED, never FAILED."""
    s = env.sched()
    jid = submit(env, ["sleep", "30"])
    env.wait_state(s, jid, "RUNNING", timeout=10)
    set_row(jid, reason="cancel requested")
    s.finish(dict(env.job(jid)), {"rc": -15})
    assert env.job(jid)["state"] == "CANCELLED", env.job(jid)
    os.killpg(env.job(jid)["pid"], signal.SIGKILL)


# ================================================================ R8-4

def test_r8_4_a_dribbling_client_is_closed_at_the_request_deadline(env, monkeypatch):
    monkeypatch.setattr(web, "REQUEST_DEADLINE", 1.5, raising=False)
    srv, _ = web.make_server(0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        c = socket.create_connection(srv.server_address)
        t0 = time.monotonic()
        closed = False
        while time.monotonic() - t0 < 6:
            try:
                c.sendall(b"G")
            except OSError:
                closed = True
                break
            c.settimeout(0.5)
            try:
                if c.recv(100) == b"":
                    closed = True
                    break
            except socket.timeout:
                pass
        assert closed and time.monotonic() - t0 < 4, "a dribbling client stays open"
        c.close()
    finally:
        srv.shutdown()
        srv.server_close()


# R8-4 per-uid slots: replaced in round 9 by the private Unix socket, where
# the kernel names the peer (test_review_r9.py: test_r9_1_*, test_r9_2_*).


# ================================================================ R8-5

def test_r8_5_torchrun_reads_its_pet_variables():
    """torchrun takes each option from PET_<DEST> when argv lacks it
    (torch/distributed/argparse_util.py: env, check_env)."""
    a = adapters.infer(["torchrun", "train.py"], {"PET_NPROC_PER_NODE": "4"})
    assert a["gpus"] == 4
    assert "free_port" not in adapters.infer(["torchrun", "t.py"], {"PET_MASTER_PORT": "29999"})
    assert "free_port" not in adapters.infer(["torchrun", "t.py"], {"PET_STANDALONE": "1"})
    assert "free_port" not in adapters.infer(["torchrun", "t.py"],
                                             {"PET_RDZV_ENDPOINT": "h:1"})
    assert "free_port" not in adapters.infer(["torchrun", "t.py"], {"PET_NNODES": "2"})
    assert adapters.infer(["torchrun", "t.py"], {"PET_STANDALONE": "0"})["free_port"]
    # argv wins over the environment, as in torchrun
    assert adapters.infer(["torchrun", "--nproc-per-node", "2", "t.py"],
                          {"PET_NPROC_PER_NODE": "4"})["gpus"] == 2
    assert "free_port" not in adapters.infer(["torchrun", "--master_port", "1", "t.py"])


# ================================================================ second review R8
# the second round-8 review. R8-D3 (the stale R7-5 web test) is fixed in
# tests/test_review_r7.py: the full suite is the test.

def test_r8_d1_env_applies_its_options_then_its_assignments_in_order(env, monkeypatch):
    """GNU env: options first (-i, -u), then NAME=VALUE in order; after an
    assignment, "-u" is the command. gpuq applied all assignments, then all
    unsets, so `env -u A A=1 cmd` lost A."""
    from gpuq import proxy
    seen = {}

    def fake_submit(cmd, env=None, **kw):
        seen["cmd"], seen["env"] = cmd, env
        raise ops.UserError("stop here")
    monkeypatch.setattr(api, "submit", fake_submit)
    monkeypatch.setattr(proxy.signal, "signal", lambda *a: None)  # keep pytest's handlers
    monkeypatch.setenv("A", "0")
    cases = [(["env", "-u", "A", "A=1", "printenv"], "1", ["printenv"]),
             (["env", "A=1", "env", "-u", "A", "printenv"], None, ["printenv"]),
             (["env", "-i", "A=2", "A=3", "printenv"], "3", ["printenv"]),
             (["env", "A=1", "-u", "A", "printenv"], "1", ["-u", "A", "printenv"])]
    for argv, want, cmd in cases:
        with pytest.raises(ops.UserError):
            proxy.main(argv, {}, quiet=True)
        assert seen["cmd"] == cmd and seen["env"].get("A") == want, (argv, seen)
    # the shell's own answer, for the record
    out = subprocess.run(["/usr/bin/env", "-u", "A", "A=1", "/usr/bin/printenv", "A"],
                         capture_output=True, env=dict(os.environ, A="0")).stdout
    assert out == b"1\n"


def test_r8_d2_gpuq_neither_runs_nor_queues_a_gq_command_unless_told_to(env, monkeypatch):
    """gpuq ls is ambiguous (gq's job list, or the program): it is refused with
    both spellings. `--` always means the program."""
    from gpuq import cli, proxy
    seen = []
    monkeypatch.setattr(proxy, "run", lambda cmd, kw, quiet=None: seen.append((cmd, kw["mem"]))
                        or 0)
    for argv in (["ls", "-l"], ["--mem", "8G", "ls", "-l"]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv, name="gpuq")
        assert "gq ls -l" in str(e.value) and "gpuq -- ls -l" in str(e.value)
    assert not seen
    cli.main(["--", "ls", "-l"], name="gpuq")
    cli.main(["--mem", "8G", "--", "ls", "-l"], name="gpuq")
    cli.main(["ls-files", "ls"], name="gpuq")  # only the first word counts
    assert seen == [(["ls", "-l"], None), (["ls", "-l"], "8G"), (["ls-files", "ls"], None)]
    assert not cli.is_prefix(["ls"], "gq")  # gq keeps its management commands
