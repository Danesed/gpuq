"""System mode: one daemon, a Unix socket, identity from SO_PEERCRED.

The daemon here runs as the test user (no root on this machine). So a real
switch to ANOTHER uid cannot be tested; the tests check the identity path, the
refusals and the privilege-drop arguments, and that a non-root daemon cannot
start another user's job.
"""
import json
import os
import pwd
import signal
import socket
import subprocess
import sys
import time

import pytest

from gpuq import api, ops, sched, store, wrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def system(env, monkeypatch):
    sock = env.tmp / "gpuq.sock"
    monkeypatch.setenv("GPUQ_SOCKET", str(sock))
    e = dict(os.environ, GPUQ_SYSTEM="1", PYTHONPATH=ROOT)
    d = subprocess.Popen([sys.executable, "-m", "gpuq", "serve", "--tick", "0.2"], env=e,
                         cwd="/", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    end = time.time() + 10
    while not sock.exists() and time.time() < end:
        time.sleep(0.05)
    assert api.mode() == "system"
    yield sock
    os.kill(d.pid, signal.SIGTERM)
    d.wait(10)


def raw(sock, data):
    s = socket.socket(socket.AF_UNIX)
    s.connect(str(sock))
    s.sendall(data)
    out = b""
    while not out.endswith(b"\n"):
        chunk = s.recv(65536)
        if not chunk:
            break
        out += chunk
    s.close()
    return json.loads(out)


def test_identity_comes_from_peercred(system):
    me = api.call("whoami")
    assert me["uid"] == os.getuid() and me["mode"] == "system"
    assert me["user"] == pwd.getpwuid(os.getuid()).pw_name


def test_spoofed_identity_is_refused(system):
    r = raw(system, b'{"op": "whoami", "args": {"uid": 0, "user": "root"}}\n')
    assert not r["ok"] and "unknown arguments" in r["error"]
    r = raw(system, b'{"op": "whoami", "uid": 0}\n')
    assert not r["ok"] and r["error"] == "bad request"
    r = raw(system, json.dumps({"op": "submit", "args": {
        "cmd": ["true"], "env": {}, "cwd": "/", "user": "root"}}).encode() + b"\n")
    assert not r["ok"]
    r = raw(system, b'{"op": "os.system", "args": {}}\n')
    assert not r["ok"] and "unknown operation" in r["error"]
    r = raw(system, b"not json\n")
    assert not r["ok"]


def test_request_size_limit(system):
    big = json.dumps({"op": "whoami", "args": {"x": "a" * (api.MAX_REQ + 10)}}).encode()
    r = raw(system, big + b"\n")
    assert not r["ok"] and "too large" in r["error"]


def test_job_runs_through_the_daemon(system, env):
    res = api.submit(["sh", "-c", "id -u > uid.txt"], mem="1G", cores=0,
                     cwd=str(env.tmp))
    end = time.time() + 15
    while api.call("job_detail", id=res["id"])["state"] != "DONE" and time.time() < end:
        time.sleep(0.1)
    assert (env.tmp / "uid.txt").read_text().strip() == str(os.getuid())
    assert api.call("job_detail", id=res["id"])["user"] == pwd.getpwuid(os.getuid()).pw_name
    with pytest.raises(ops.UserError, match="only root or members"):
        api.call("set_config", gpus="1")   # not root, not in the operators group


def test_other_uid_job_never_runs_without_root(env):
    """A job owned by another uid needs a privilege drop. Without root it fails
    to start, and nothing runs as us instead."""
    nobody = pwd.getpwnam("nobody").pw_uid
    ctx = api.caller_for(nobody)
    assert ctx.user == "nobody" and not ctx.admin
    db = store.connect()
    os.environ["GPUQ_SYSTEM"] = "1"
    try:
        jid = ops.submit(db, ctx, ["touch", str(env.tmp / "pwned")], {}, str(env.tmp),
                         mem="1G", cores=0)["id"]
        s = sched.Scheduler(system=True)
        r = env.wait_state(s, jid, "FAILED")
    finally:
        del os.environ["GPUQ_SYSTEM"]
        db.close()
    # The wrapper refuses the drop to "nobody" (no root) and runs nothing; so
    # does the exit-file helper, so the job fails without an exit record.
    assert "cannot read the exit file" in r["reason"] or "launch error" in r["reason"]
    assert not (env.tmp / "pwned").exists()


def test_root_jobs_refused(env):
    db = store.connect()
    with pytest.raises(ops.UserError, match="root are refused"):
        ops.submit(db, ops.Caller(0, "root", True), ["true"], {}, "/", mem="1G")
    db.close()


def test_drop_arguments():
    nobody = pwd.getpwnam("nobody")
    d = sched.drop_info(nobody.pw_uid, with_limits=True)
    assert d["uid"] == nobody.pw_uid and d["gid"] == nobody.pw_gid
    assert nobody.pw_gid in d["groups"] and d["user"] == "nobody"
    assert isinstance(d["limits"], dict)
    with pytest.raises(PermissionError):
        sched.drop_info(0)


def test_privilege_drop_hook_runs_child_as_target(tmp_path):
    """The real helper path with our own uid (allowed without root): fixed
    environment, input in a sealed memfd, answer in a memfd."""
    flag = tmp_path / "flag"
    flag.write_text("")
    inp = sched.sealed_memfd(json.dumps({"drop": sched.drop_info(os.getuid()),
                                         "data": [{"file": str(flag), "log": None}]}).encode())
    out = subprocess.run([sys.executable, "-I", sched.WRAP, "check"], stdin=inp,
                         capture_output=True, text=True, env=sched.FIXED_ENV, cwd="/")
    os.close(inp)
    assert json.loads(out.stdout) == [True], out.stderr
    bad = dict(sched.drop_info(os.getuid()), uid=os.getuid() + 1)
    inp = sched.sealed_memfd(json.dumps({"drop": bad, "data": []}).encode())
    out = subprocess.run([sys.executable, "-I", sched.WRAP, "check"], stdin=inp,
                         capture_output=True, text=True, env=sched.FIXED_ENV, cwd="/")
    os.close(inp)
    assert out.returncode != 0 and "PermissionError" in out.stderr


def test_the_environment_is_kept_and_stays_out_of_the_db(env):
    # Round 3 (the job runs exactly as typed): the job gets the caller's
    # environment unchanged. Root never uses it: only the job's command,
    # after the drop to the caller (tests/test_security_r2.py, N1).
    db = store.connect()
    res = ops.submit(db, ops.local_caller(), ["true"], {"LD_PRELOAD": "/x.so", "PATH": "/bin",
                     "GPUQ_TEST_UID": "0"}, str(env.tmp), mem="1G")
    spec = store.load_spec(res["id"], store.my_uid())
    assert spec["env"] == {"LD_PRELOAD": "/x.so", "PATH": "/bin", "GPUQ_TEST_UID": "0"}
    row = db.execute("SELECT * FROM jobs WHERE id=?", (res["id"],)).fetchone()
    assert "env" not in row.keys()      # the environment never enters the shared DB
    db.close()


def test_exit_file_trap_is_not_followed(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(OSError):
        wrap.open_regular(str(fifo))               # would block a naive reader
    link = tmp_path / "link"
    link.symlink_to("/etc/passwd")
    with pytest.raises(OSError):
        wrap.open_regular(str(link))
    assert wrap.read_exit({"path": str(link)})["rc"] is None
    assert os.path.exists("/etc/passwd")           # never removed through the link
