"""Regression tests for round 9: the round-9 security review (R9-1 to
R9-5, note N-2) and the maintainer's decisions. Each test fails on the code from
before round 9. No real GPU, no root; processes are stopped by explicit PID
only."""
import json
import os
import socket
import subprocess
import sys
import threading
import time

import pytest

from gpuq import adapters, api, ops, sched, schema, store, web
from test_review_r3 import set_row, submit
from test_security_r2 import daemon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LATIN1 = "caf\udce9"  # b"caf\xe9": a Latin-1 name, as Python gives it (PEP 383)


# ================================================================ R9-1, R9-2

def http_unix(path, target="/", token=None, timeout=5):
    c = socket.socket(socket.AF_UNIX)
    c.settimeout(timeout)
    try:
        c.connect(path)
        extra = f"X-Gq-Token: {token}\r\n" if token else ""
        c.sendall(f"GET {target} HTTP/1.0\r\nHost: localhost:8765\r\n{extra}\r\n".encode())
        data = b""
        while True:
            chunk = c.recv(65536)
            if not chunk:
                return data
            data += chunk
    finally:
        c.close()


@pytest.fixture
def unix_ui(env):
    srv, ui = web.make_server()
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv, ui
    srv.shutdown()
    srv.server_close()
    os.unlink(srv.server_address)
    os.rmdir(os.path.dirname(srv.server_address))


def test_r9_1_gq_ui_listens_on_a_private_unix_socket(unix_ui):
    srv, ui = unix_ui
    path = srv.server_address
    assert isinstance(path, str) and os.stat(os.path.dirname(path)).st_mode & 0o777 == 0o700
    assert os.stat(path).st_mode & 0o077 == 0
    assert http_unix(path).startswith(b"HTTP/1.0 200")
    assert http_unix(path, "/api/state", ui.token).startswith(b"HTTP/1.0 200")
    assert http_unix(path, "/api/state", "wrong").startswith(b"HTTP/1.0 403")


def test_r9_1_another_users_flood_never_locks_the_owner_out(unix_ui, monkeypatch, tmp_path):
    """300 held connections of another uid (named by the kernel; here the
    test binds them to evil-* paths and maps those to uid+1): the owner's 30
    page loads are all served."""
    srv, _ = unix_ui
    real = api.peer_uid
    monkeypatch.setattr(api, "peer_uid", lambda c: os.getuid() + 1 if "evil" in
                        (c.getpeername() or "") else real(c))
    flood = []
    try:
        for i in range(300):
            c = socket.socket(socket.AF_UNIX)
            c.bind(str(tmp_path / f"evil-{i}"))
            c.settimeout(5)
            try:
                c.connect(srv.server_address)
            except OSError:
                pass
            flood.append(c)
        served = sum(http_unix(srv.server_address).startswith(b"HTTP/1.0 200")
                     for _ in range(30))
        assert served == 30, served
        c = flood[-1]
        assert c.recv(10) == b""  # closed at accept, nothing read
    finally:
        for c in flood:
            c.close()


def test_r9_2_the_peer_uid_comes_from_the_kernel(unix_ui):
    srv, _ = unix_ui
    c = socket.socket(socket.AF_UNIX)
    c.connect(srv.server_address)
    assert api.peer_uid(c) == os.getuid()  # SO_PEERCRED, on either end
    c.close()
    with open(web.__file__, "rb") as f:
        assert b"/proc/net/tcp" not in f.read()


def test_r9_1_gq_ui_prints_the_exact_ssh_command(env, monkeypatch, capsys):
    monkeypatch.setattr(web.UnixServer, "serve_forever", lambda self: None)
    web.serve_ui(9000)
    out = capsys.readouterr().out
    import re
    m = re.search(r"ssh -N -L 9000:(/\S+/ui\.sock) \S+@\S+", out)
    assert m, out
    assert "http://localhost:9000/?t=" in out
    assert not os.path.exists(os.path.dirname(m.group(1)))  # removed at the end


# ================================================================ R9-3

def test_r9_3_a_stale_cancel_mark_is_cleared_at_start_up(env):
    """The process that cancelled died after the mark and before the stop: a
    restart clears the mark, and the job's later exit 0 is DONE."""
    s = env.sched()
    jid = submit(env, ["sleep", "2"])
    env.wait_state(s, jid, "RUNNING", timeout=10)
    set_row(jid, reason=sched.CANCEL_MARK)  # cancel's first step, then it dies
    s2 = env.sched()  # the restart
    assert env.job(jid)["reason"] != sched.CANCEL_MARK
    env.wait_state(s2, jid, "DONE", "CANCELLED", "FAILED", timeout=15)
    assert env.job(jid)["state"] == "DONE", env.job(jid)


def test_r9_3_ctrl_c_during_cancel_restores_the_row(env, monkeypatch):
    """Ctrl-C (KeyboardInterrupt) inside stop_job leaves no mark behind."""
    s = env.sched()
    jid = submit(env, ["sleep", "30"])
    env.wait_state(s, jid, "RUNNING", timeout=10)

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(sched, "stop_job", interrupted)
    db = store.connect()
    try:
        with pytest.raises(KeyboardInterrupt):
            ops.cancel(db, ops.local_caller(), jid, grace=0)
        assert env.job(jid)["reason"] != sched.CANCEL_MARK
        monkeypatch.undo()
        assert ops.cancel(db, ops.local_caller(), jid, grace=1)["state"] == "CANCELLED"
    finally:
        db.close()


# ================================================================ R9-4

def test_r9_4_schema_takes_file_system_bytes():
    job = schema.JOB
    assert job["cmd"](["ls", LATIN1], "cmd") == ["ls", LATIN1]
    assert job["cwd"]("/tmp/" + LATIN1, "cwd")
    assert schema.Env({"OLDNAME": LATIN1}, "env") == {"OLDNAME": LATIN1}
    with pytest.raises(schema.Bad):
        job["cmd"](["\ud800"], "cmd")  # no byte gives this surrogate
    with pytest.raises(schema.Bad):
        job["cmd"](["a\0b"], "cmd")
    with pytest.raises(schema.Bad):  # the bound is on bytes
        job["cmd"](["\udce9" * (schema.MAX_ARG + 1)], "cmd")


def test_r9_4_non_utf8_argv_env_and_folder_reach_the_job_exactly(env, tmp_path):
    """Through the real system daemon and its socket: a Latin-1 argument,
    variable and folder arrive in the job as the same bytes."""
    folder = os.fsencode(str(tmp_path)) + b"/d\xe9p\xf4t"
    os.mkdir(folder)
    out = os.path.join(str(tmp_path), "out")
    code = 'printf "%s|%s|%s" "$1" "$OLDNAME" "$(pwd)" > "$2"'
    with daemon(env, system=True):
        jid = api.rpc_once("submit", dict(
            cmd=["sh", "-c", code, "sh", LATIN1, out], env={"OLDNAME": "x\udcff"},
            cwd=os.fsdecode(folder), mem="1G", cores=0))["id"]
        t0 = time.monotonic()
        while api.rpc_once("status", {"id": jid})["state"] not in ("DONE", "FAILED"):
            assert time.monotonic() - t0 < 15, (env.tmp / "daemon.log").read_text()[-2000:]
            time.sleep(0.1)
        row = api.rpc_once("status", {"id": jid})
    assert row["state"] == "DONE", row
    with open(out, "rb") as f:
        assert f.read() == b"caf\xe9|x\xff|" + folder
    shown = env.job(jid)  # the row: valid UTF-8, U+FFFD for the bytes
    assert "caf\ufffd" in json.loads(shown["cmd"]) and "\ufffd" in shown["cwd"]
    assert store.valid_text(shown["cmd"], 1 << 20) and store.valid_text(shown["cwd"], 4096)


def test_r9_4_gpuq_prefix_runs_with_a_latin1_variable_exported(env, tmp_path):
    """`gpuq true` in a shell that exports one Latin-1 variable."""
    e = dict(os.environ, PYTHONPATH=ROOT)
    e = {os.fsencode(k): os.fsencode(v) for k, v in e.items()}
    e[b"OLDNAME"] = b"/archive/caf\xe9"
    with daemon(env, system=True):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "bin", "gpuq"), "true"],
                           env=e, cwd=str(tmp_path), capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-2000:]


# ================================================================ R9-5

def test_r9_5_the_lint_catches_the_eight_forms(tmp_path):
    import test_osread_lint as lint
    forms = ["os.fdopen(os.open('/proc/1/stat', 0)).read()",
             "io.open('/proc/1/stat').read()",
             "pathlib.Path('/proc/1/stat').read_text()",
             "open('/proc/1/stat', 'rb').read().decode()",
             "json.loads(open('/proc/1/stat', 'rb').read())",
             "subprocess.check_output(['x']).decode('utf-8')",
             "str(b'', 'utf-8')",
             "sys.stdin.read()"]
    for i, form in enumerate(forms):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "x.py").write_text(f"def f():\n    {form}\n")
        assert lint.violations(str(d)), form


# ================================================================ N-2

def test_r9_n2_only_the_system_prefix_programs_are_peeled(tmp_path):
    own = tmp_path / "env"
    own.write_text("#!/bin/sh\n")
    own.chmod(0o755)
    assert adapters.peel(["./env", "A=1", "python", "t.py"])[0] == \
        ["./env", "A=1", "python", "t.py"]
    assert adapters.peel([str(own), "A=1", "x"])[0] == [str(own), "A=1", "x"]
    assert adapters.peel(["/opt/tools/nohup", "x"])[0] == ["/opt/tools/nohup", "x"]
    assert adapters.peel(["env", "A=1", "nohup", "x"])[0] == ["x"]
    assert adapters.peel(["/usr/bin/env", "A=1", "x"])[0] == ["x"]
    # a PATH where `env` is the user's own program: it is the command
    assert adapters.peel(["env", "A=1", "x"], {"PATH": str(tmp_path)})[0] == ["env", "A=1", "x"]


# ================================================================ second review R9 (D9-1 to D9-4)

def run_wrapper(tmp_path, patch):
    """wrap.run() of one job in a child process, with `patch` (Python code)
    applied to the wrapper first. Return (exit record, log text)."""
    spec = dict(uid=os.getuid(), cmd=["true"], env=None, exitf=str(tmp_path / "exit.json"),
                log=str(tmp_path / "job.log"), cwd=str(tmp_path), umask=0o022)
    code = ("import json, sys\n"
            "from gpuq import wrap\n" + patch +
            "\nwrap.run(json.loads(sys.argv[1]))\n")
    subprocess.run([sys.executable, "-c", code, json.dumps(spec)], cwd=ROOT,
                   env=dict(os.environ, PYTHONPATH=ROOT), timeout=60,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from gpuq import wrap
    with open(spec["exitf"]) as f:
        rec = wrap.parse_exit(f.read())
    with open(spec["log"], errors="replace") as f:
        return rec, f.read()


def test_d9_1_any_wrapper_exception_leaves_an_exit_record_and_a_log(tmp_path):
    """A TypeError in start() (process_group on Python 3.10) left no exit
    record and no hint: now the record says why and the log has the trace."""
    rec, log = run_wrapper(tmp_path, "def boom(*a, **k):\n    raise TypeError('process_group')\n"
                                     "wrap.start = boom")
    assert rec["rc"] is None and "TypeError" in rec["error"], rec
    assert "Traceback" in log and "process_group" in log, log


def test_d9_1_the_job_leads_its_group_without_process_group(monkeypatch):
    """Python 3.9/3.10 have no Popen(process_group=): the fallback makes the
    command the leader of its own group too."""
    from gpuq import wrap
    monkeypatch.setattr(sys, "version_info", (3, 9, 0))
    assert "process_group" not in wrap.group_kw()
    p = wrap.start(["sleep", "5"], None)
    try:
        assert os.getpgid(p.pid) == p.pid
    finally:
        p.kill()
        p.wait()


def test_d9_1_the_ui_server_class_is_spelled_out():
    import socketserver
    assert issubclass(web.UnixServer, socketserver.ThreadingMixIn)
    assert issubclass(web.UnixServer, socketserver.UnixStreamServer)
    with open(web.__file__, "rb") as f:
        assert b"ThreadingUnixStreamServer" not in f.read().replace(
            b"socketserver.ThreadingUnixStreamServer is documented", b"")


def test_d9_1_toml_plans_say_which_python_they_need(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def no_toml(name, *a, **k):
        if name in ("tomllib", "tomli"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_toml)
    p = tmp_path / "plan.toml"
    p.write_text("[[job]]\ncmd = 'true'\n")
    with pytest.raises(ops.UserError, match="Python 3.11"):
        api.load_plan(str(p))


def test_d9_2_the_copier_never_waits_on_a_stalled_reader(tmp_path, monkeypatch):
    """poll() says there is room, but the write cannot take the chunk (a
    reader that drained a little and stopped). The copier returns to the
    signal loop at once (no block, no EAGAIN spin), and leaves the caller's
    fd blocking as it was."""
    from gpuq import proxy
    monkeypatch.setattr(proxy, "writable", lambda fd: True)
    src = tmp_path / "out"
    src.write_bytes(b"x" * 300000)
    r, w = os.pipe()
    try:
        os.set_blocking(w, True)
        p = proxy.Proxy(quiet=True)
        p.pos[w] = 0  # the proxy keys its offsets by fd (1 and 2)
        done = []
        th = threading.Thread(target=lambda: done.append(p.copy(str(src), w)), daemon=True)
        th.start()
        th.join(3)
        assert done == [True] and p.stalled, "the copier blocked on a full pipe"
        assert os.get_blocking(w)
        assert 0 < p.pos[w] < 300000
    finally:
        os.close(r)  # also frees a copier that is still blocked (old code)
        th.join(3)
        os.close(w)


class Paced:
    """A database connection that runs hooks around chosen statements."""

    def __init__(self, db, before_mark=None, after_read=None):
        self.db, self.before_mark, self.after_read = db, before_mark, after_read

    def execute(self, sql, args=()):
        if self.before_mark and sql.startswith("UPDATE jobs SET reason=?") and \
                args and args[0] == sched.CANCEL_MARK:
            self.before_mark()
        cur = self.db.execute(sql, args)
        if self.after_read and sql.startswith("SELECT * FROM jobs WHERE id"):
            self.after_read()
        return cur

    def __getattr__(self, name):
        return getattr(self.db, name)


def test_d9_3_a_second_cancel_never_strands_the_mark(env, monkeypatch):
    """Cancel A marks the row; cancel B reads it (marked); A fails to send
    and restores; then B marks, fails and restores what it read: the mark.
    The row must not keep the mark, and a later exit 0 is DONE."""
    s = env.sched()
    jid = submit(env, ["sleep", "3"])
    env.wait_state(s, jid, "RUNNING", timeout=10)
    b_read, a_done = threading.Event(), threading.Event()

    def stop(*a, **k):
        if threading.current_thread().name == "A":
            b_read.wait(5)
        return False
    answers = {}

    def run(name):
        db = store.connect()
        try:
            conn = db if name == "A" else Paced(db, before_mark=lambda: a_done.wait(5),
                                                after_read=b_read.set)
            answers[name] = sched.cancel(conn, jid, 0)
        finally:
            db.close()
            if name == "A":
                a_done.set()
    with monkeypatch.context() as m:
        m.setattr(sched, "stop_job", stop)
        ta = threading.Thread(target=run, args=("A",), name="A")
        ta.start()
        t0 = time.monotonic()
        while env.job(jid)["reason"] != sched.CANCEL_MARK and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        tb = threading.Thread(target=run, args=("B",), name="B")
        tb.start()
        ta.join(10)
        tb.join(10)
    assert answers == {"A": "NOT_SENT", "B": "NOT_SENT"}, answers
    assert env.job(jid)["reason"] != sched.CANCEL_MARK, env.job(jid)
    env.wait_state(s, jid, "DONE", "CANCELLED", "FAILED", timeout=15)
    assert env.job(jid)["state"] == "DONE", env.job(jid)


def test_d9_4_an_odd_topo_header_never_stops_the_daemon(env, monkeypatch):
    from gpuq import osread
    out = "\tGPU0\tCPU Affinity NUMA Affinity\nGPU0\t X \t0-1 0\n"
    monkeypatch.setattr(osread, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert sched.numa_of_gpus() == {}


def test_d9_1_jobs_run_on_a_python_without_pidfd_open_or_memfd(env, monkeypatch):
    """uv and conda builds of Python 3.9 have no os.pidfd_open and no
    os.memfd_create, and their 3.11 has no fcntl.F_ADD_SEALS: every job
    failed with "launch error: AttributeError"."""
    import fcntl
    for mod, name in ((os, "pidfd_open"), (os, "memfd_create"), (os, "MFD_CLOEXEC"),
                      (os, "MFD_ALLOW_SEALING"), (fcntl, "F_ADD_SEALS")):
        monkeypatch.delattr(mod, name, raising=False)
    s = env.sched()
    jid = submit(env, ["true"])
    env.wait_state(s, jid, "DONE", "FAILED", timeout=20)
    assert env.job(jid)["state"] == "DONE", env.job(jid)
    jid = submit(env, ["sleep", "30"])
    env.wait_state(s, jid, "RUNNING", timeout=20)
    db = store.connect()
    try:
        assert ops.cancel(db, ops.local_caller(), jid, grace=1)["state"] == "CANCELLED"
    finally:
        db.close()


def test_d10_1_memfd_fallback_needs_no_glibc_wrapper(monkeypatch):
    """A Python without os.memfd_create on a glibc older than 2.27 (no
    memfd_create symbol): the fallback uses the raw syscall, never the
    symbol, so it never raises AttributeError."""
    import ctypes
    real = ctypes.CDLL

    class OldLibc:
        def __init__(self, *a, **k):
            self._lib = real(*a, **k)

        def __getattr__(self, name):
            if name == "memfd_create":
                raise AttributeError(name)
            return getattr(self._lib, name)
    monkeypatch.setattr(ctypes, "CDLL", OldLibc)
    monkeypatch.delattr(os, "memfd_create", raising=False)
    fd = sched.sealed_memfd(b"hello")
    try:
        assert os.read(fd, 5) == b"hello"
        with pytest.raises(OSError):
            os.write(fd, b"x")  # sealed
    finally:
        os.close(fd)
