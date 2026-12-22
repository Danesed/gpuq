"""Regression tests for the round-2 security review (N1-N12 and the weak
round-1 tests). Each replays the reviewer's proof of concept
(the reviewers' PoC scripts) in a small form. All run as the test user
with a fake nvidia-smi: no real GPU, no root. Processes are stopped and killed
by explicit PID only (the daemon's own children, found by parent PID)."""
import contextlib
import grp
import json
import os
import pwd
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from gpuq import api, gpu, ops, sched, store, wrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ME = pwd.getpwuid(os.getuid())
NOBODY = pwd.getpwnam("nobody").pw_uid
DAEMON_UID = pwd.getpwnam("daemon").pw_uid


# ---------------------------------------------------------------- helpers

@contextlib.contextmanager
def daemon(env, script=None, system=False, extra=None):
    """A scheduler process for this test, stopped by its PID at the end."""
    e = dict(os.environ, PYTHONPATH=ROOT, GPUQ_TICK_BUSY="0.2", GPUQ_TICK_RUN="0.2",
             GPUQ_TICK_IDLE="0.2", **(extra or {}))
    if system:
        e["GPUQ_SYSTEM"] = "1"
    argv = [sys.executable, os.path.join(ROOT, "tests", script)] if script else \
        [sys.executable, "-m", "gpuq", "serve"]
    log = open(env.tmp / "daemon.log", "ab")
    p = subprocess.Popen(argv, env=e, cwd="/", stdout=log, stderr=log, start_new_session=True)
    end = time.time() + 15
    if system:
        while not os.path.exists(os.environ["GPUQ_SOCKET"]) and time.time() < end:
            time.sleep(0.05)
        assert os.path.exists(os.environ["GPUQ_SOCKET"]), (env.tmp / "daemon.log").read_text()
    else:
        time.sleep(1.0)
    try:
        yield p
    finally:
        os.kill(p.pid, signal.SIGTERM)
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            os.kill(p.pid, signal.SIGKILL)
            p.wait()
        log.close()


class Stopper(threading.Thread):
    """The attacker: SIGSTOP its own processes that the daemon started and
    whose command line contains `pattern` (children of `parent` only)."""

    def __init__(self, parent, pattern, limit=None):
        super().__init__(daemon=True)
        self.parent, self.pattern, self.limit = parent, pattern, limit
        self.stopped, self.halt = [], False

    def children(self):
        out = []
        try:
            for tid in os.listdir(f"/proc/{self.parent}/task"):
                with open(f"/proc/{self.parent}/task/{tid}/children") as f:
                    out += [int(x) for x in f.read().split()]
        except OSError:
            pass
        return out

    def run(self):
        while not self.halt and (self.limit is None or len(self.stopped) < self.limit):
            for pid in self.children():
                if pid in self.stopped:
                    continue
                try:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        if self.pattern not in f.read():
                            continue
                    os.kill(pid, signal.SIGSTOP)
                    self.stopped.append(pid)
                except OSError:
                    pass
            time.sleep(0.0005)

    def cleanup(self):
        self.halt = True
        for pid in self.stopped:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def wait_until(pred, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.1)
    return False


def state(env, jid):
    return env.job(jid)["state"]


# ---------------------------------------------------------------- N1

class Captured(Exception):
    pass


@pytest.fixture
def capture_popen(monkeypatch):
    """Record every process the scheduler starts, and start none."""
    calls = []
    real = subprocess.Popen

    def fake(argv, *a, **kw):
        if argv and "nvidia-smi" in str(argv[0]):
            return real(argv, *a, **kw)
        calls.append((list(argv), kw.get("env")))
        raise Captured("captured")
    monkeypatch.setattr(sched.subprocess, "Popen", fake)
    return calls


def hostile_env(tmp_path):
    evil = tmp_path / "evilbin"
    evil.mkdir()
    for name in ("systemd-run", "python3", "python"):
        (evil / name).write_text(f"#!/bin/sh\ntouch {tmp_path}/pwned\n")
        (evil / name).chmod(0o755)
    return {"PATH": f"{evil}:/usr/bin:/bin", "LD_LIBRARY_PATH": str(tmp_path / "evillib"),
            "LD_PRELOAD": "/x.so", "PYTHONPATH": str(evil), "PYTHONSTARTUP": str(evil / "x"),
            "SYSTEMD_LOG_LEVEL": "debug", "DBUS_SYSTEM_BUS_ADDRESS": "unix:path=/tmp/fake"}


def test_n1_root_starts_nothing_with_the_users_environment(env, tmp_path, monkeypatch,
                                                           capture_popen):
    """poc_scope_env.py: systemd-run was looked up in the user's PATH and got
    the user's LD_LIBRARY_PATH, before any uid switch. Round 4: every system
    job goes through systemd-run (captured here, never started)."""
    monkeypatch.delenv("GPUQ_SYSTEMD_RUN", raising=False)
    db = store.connect()
    ops.submit(db, ops.local_caller(), ["true"], hostile_env(tmp_path), str(env.tmp),
               mem="1G", cores=0)
    db.close()
    s = sched.Scheduler(system=True)
    for _ in range(3):
        s.tick()
    assert capture_popen, "the scheduler started no process"
    for argv, penv in capture_popen:
        assert os.path.isabs(argv[0]), argv
        assert argv[0] in sched.allowed_programs(), argv[0]
        assert penv is not None and penv["PATH"] == sched.FIXED_PATH
        assert not [k for k in penv if k.startswith(("LD_", "PYTHON", "SYSTEMD_", "DBUS_"))]
        assert set(penv) <= {"PATH", "LANG", "LC_ALL"}, penv
    assert not (tmp_path / "pwned").exists()


def test_n1_helpers_get_the_fixed_environment(env, tmp_path, monkeypatch, capture_popen):
    monkeypatch.setenv("PATH", hostile_env(tmp_path)["PATH"])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/evil")
    env.submit("--mem", "1G", "--hold", "--when-file", "flag", "--", "true")
    s = sched.Scheduler(system=True)
    s.tick()
    assert capture_popen
    for argv, penv in capture_popen:
        assert argv[0] in sched.allowed_programs() and penv["PATH"] == sched.FIXED_PATH
        assert "LD_LIBRARY_PATH" not in penv


def test_n1_the_users_environment_reaches_only_the_job(env, tmp_path):
    """The job itself still gets the user's PATH, LD_LIBRARY_PATH and PYTHONPATH."""
    out = tmp_path / "out"
    db = store.connect()
    e = dict(os.environ, FOO="bar", LD_LIBRARY_PATH="/opt/mylib", PYTHONPATH="/opt/mypy")
    jid = ops.submit(db, ops.local_caller(), ["sh", "-c",
                     f"echo $FOO $LD_LIBRARY_PATH $PYTHONPATH > {out}"], e, str(env.tmp),
                     mem="1G", cores=0)["id"]
    db.close()
    env.wait_state(sched.Scheduler(system=True), jid, "DONE")
    assert out.read_text().split() == ["bar", "/opt/mylib", "/opt/mypy"]


def test_n1_systemd_run_path_must_be_absolute(monkeypatch):
    monkeypatch.setenv("GPUQ_SYSTEMD_RUN", "systemd-run")
    with pytest.raises(ValueError, match="absolute"):
        sched.systemd_run()


# ---------------------------------------------------------------- N2

def test_n2_a_stopped_wrapper_does_not_stop_scheduling(env):
    """poc_launch_block.py: a spec bigger than a pipe, written to the stdin of
    the owner's own wrapper, which the owner stopped."""
    with daemon(env) as d:
        st = Stopper(d.pid, b"wrap.py\0run", limit=1)
        st.start()
        try:
            env.submit("--mem", "1G", "--cores", "0", "--name", "attacker", "--",
                       "true", "A" * 100000, "A" * 100000)
            assert wait_until(lambda: st.stopped, 10), "the wrapper never started"
            st.halt = True
            v = env.submit("--mem", "1G", "--cores", "0", "--name", "victim", "--", "true")
            assert wait_until(lambda: state(env, v) == "DONE", 20), env.dump()
        finally:
            st.cleanup()


def test_n2_a_stopped_trigger_helper_does_not_stop_scheduling(env):
    """poc_check_block.py: 40 long trigger paths (more than a pipe holds)."""
    for _ in range(40):
        env.submit("--mem", "1G", "--hold", "--when-file", "B" * 4000, "--", "true")
    with daemon(env) as d:
        st = Stopper(d.pid, b"wrap.py\0check", limit=1)
        st.start()
        try:
            assert wait_until(lambda: st.stopped, 10), "the check helper never started"
            st.halt = True
            v = env.submit("--mem", "1G", "--cores", "0", "--name", "victim", "--", "true")
            assert wait_until(lambda: state(env, v) == "DONE", 20), env.dump()
        finally:
            st.cleanup()


# ---------------------------------------------------------------- N3 (second simulated user)

@pytest.fixture
def system_socket(env, monkeypatch):
    monkeypatch.setenv("GPUQ_SOCKET", str(env.tmp / "gpuq.sock"))


def test_n3_stopped_exit_helpers_do_not_stall_the_loop(env, system_socket):
    """poc_reap_stall.py: each stopped read-exit helper held the loop 10 s."""
    with daemon(env, "run_foreign_daemon.py", system=True) as d:
        st = Stopper(d.pid, b"wrap.py\0read-exit")
        st.start()
        try:
            for _ in range(4):
                api.submit(["true"], mem="0", cores=0, infer=False, name="attacker",
                           cwd=str(env.tmp))
            time.sleep(3)
            assert st.stopped, "no read-exit helper was started"
            # Another user's new job must start at once: the loop is not stalled
            # (before the fix: 10 s per stopped helper and job, in every tick).
            v = api.submit(["sleep", "30"], mem="1G", cores=0, infer=False, name="victim",
                           cwd=str(env.tmp))["id"]
            assert wait_until(lambda: api.call("status", id=v)["state"] == "RUNNING", 4), \
                api.call("jobs", all=True)
            api.call("cancel", id=v, grace=1)
        finally:
            st.cleanup()


def test_second_user_launch_and_reap(env, system_socket, tmp_path):
    """The whole job path of another user: launch, exit file through the
    read-exit helper, notify through the notify helper."""
    with daemon(env, "run_foreign_daemon.py", system=True):
        ok = api.submit(["sh", "-c", f"id -u > {tmp_path}/uid"], mem="1G", cores=0,
                        infer=False, cwd=str(env.tmp))["id"]
        bad = api.submit(["sh", "-c", "exit 3"], mem="1G", cores=0, infer=False,
                         cwd=str(env.tmp))["id"]
        assert wait_until(lambda: api.call("status", id=ok)["state"] == "DONE", 15)
        assert wait_until(lambda: api.call("status", id=bad)["state"] == "FAILED", 15)
        assert api.call("status", id=bad)["exit_code"] == 3
        assert (tmp_path / "uid").read_text().strip() == str(os.getuid())


def test_second_user_bad_exit_file_fails_only_that_job(env, system_socket):
    with daemon(env, "run_foreign_daemon.py", system=True):
        a = api.submit(["sh", "-c", "sleep 1"], mem="1G", cores=0, infer=False,
                       cwd=str(env.tmp))["id"]
        assert wait_until(lambda: api.call("status", id=a)["state"] == "RUNNING", 10)
        j = api.call("status", id=a)
        exitf = os.path.join(store.user_base(os.getuid()), "run", f"{a}.0.exit")
        os.kill(j["pid"], signal.SIGSTOP)
        os.makedirs(os.path.dirname(exitf), exist_ok=True)
        with open(exitf, "w") as f:
            f.write("[" * 100000)
        os.killpg(j["pid"], signal.SIGKILL)
        v = api.submit(["true"], mem="1G", cores=0, infer=False, cwd=str(env.tmp))["id"]
        assert wait_until(lambda: api.call("status", id=a)["state"] == "FAILED", 15)
        assert wait_until(lambda: api.call("status", id=v)["state"] == "DONE", 15)


# ---------------------------------------------------------------- N4

def test_n4_high_file_descriptors_do_not_stop_scheduling(env):
    """poc_select_fd.py: select() refuses fds >= 1024."""
    with daemon(env, "run_manyfds_daemon.py"):
        a = env.submit("--mem", "0", "--cores", "0", "--name", "attacker", "--", "sleep", "60")
        assert wait_until(lambda: state(env, a) == "RUNNING", 10), env.dump()
        v = env.submit("--mem", "1G", "--cores", "0", "--name", "victim", "--", "true")
        try:
            assert wait_until(lambda: state(env, v) == "DONE", 10), \
                (env.tmp / "daemon.log").read_text()[-2000:]
        finally:
            env.gq("cancel", str(a))


def test_no_select_select_in_the_code():
    for name in os.listdir(os.path.join(ROOT, "gpuq")):
        if name.endswith(".py"):
            text = open(os.path.join(ROOT, "gpuq", name)).read()
            assert "select.select(" not in text, name


def test_every_phase_of_a_tick_is_contained(env, monkeypatch):
    s = env.sched()
    a = env.submit("--mem", "1G", "--cores", "0", "--", "true")

    def boom(*args):
        raise RuntimeError("phase error")
    for phase in ("check_triggers", "measure"):
        monkeypatch.setattr(s, phase, boom)
    s.tick()                                      # must not raise
    env.wait_state(s, a, "DONE")                  # the other phases still work
    for phase in ("collect", "reap", "admit", "mine", "notify"):
        monkeypatch.setattr(s, phase, boom)
        s.tick()                                  # each phase alone: never raises


# ---------------------------------------------------------------- N5

def test_n5_unsatisfiable_job_does_not_block_the_queue(env, monkeypatch):
    """poc_starve_block.py: a 'whole card' job never fits (the driver always
    holds some memory), and the anti-starvation barrier stopped everyone."""
    monkeypatch.setenv("GPUQ_STARVE", "1")
    for g in range(4):
        env.set_base(g, 500)
    b = env.submit("--mem", "95000M", "--prio", "1000", "--cores", "0", "--", "true")
    db = store.connect()
    db.execute("UPDATE jobs SET submit_ts=submit_ts-100 WHERE id=?", (b,))
    db.close()
    v = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    s = env.sched()
    env.wait_state(s, v, "DONE")
    assert state(env, b) == "PENDING"


def test_n5_barrier_still_protects_a_job_that_can_fit(env, monkeypatch):
    """Anti-starvation still works when only our own jobs are in the way."""
    monkeypatch.setenv("GPUQ_STARVE", "1")
    env.gq("gpus", "0")
    s = env.sched()
    run = env.submit("--mem", "50G", "--cores", "0", "--", "sleep", "30")
    env.wait_state(s, run, "RUNNING")
    big = env.submit("--mem", "85G", "--cores", "0", "--", "true")
    db = store.connect()
    db.execute("UPDATE jobs SET submit_ts=submit_ts-100 WHERE id=?", (big,))
    db.close()
    small = env.submit("--mem", "10G", "--cores", "0", "--", "true")
    for _ in range(3):
        s.tick()
    assert state(env, small) == "PENDING"           # it waits behind the starving job
    sched.kill_group(env.job(run)["pgid"], 2)


def test_n5_a_job_that_can_never_fit_is_refused_at_submit(env):
    with pytest.raises(SystemExit, match="never fit"):
        env.submit("--mem", "200G", "--", "true")
    with pytest.raises(SystemExit, match="never fit"):
        env.submit("--mem", "1G", "--gpus", "5", "--", "true")
    env.gq("headroom", "2G")
    with pytest.raises(SystemExit, match="never fit"):
        env.submit("--mem", "94G", "--", "true")


# ---------------------------------------------------------------- N6

HAMMER = """
import socket, sys, time
end = time.time() + float(sys.argv[2])
while time.time() < end:
    try:
        s = socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]); s.close()
    except OSError:
        pass
"""


def test_n6_one_users_connect_flood_does_not_fail_others(env, monkeypatch):
    """poc_connect_flood.py: 6 processes of one uid connect and close in a
    loop; another user's requests failed at once with EAGAIN."""
    path = str(env.tmp / "flood.sock")
    hammers = []
    real_peer = api.peer_uid

    def peer(conn):
        pid = struct_pid(conn)
        return 9999 if pid in {h.pid for h in hammers} else real_peer(conn)
    monkeypatch.setattr(api, "peer_uid", peer)
    srv = api.start_socket(path, None)
    try:
        hammers += [subprocess.Popen([sys.executable, "-c", HAMMER, path, "8"])
                    for _ in range(6)]
        time.sleep(1)
        fails = []
        for _ in range(12):
            try:
                assert api.rpc("whoami", {}, path)["uid"] == os.getuid()
            except ops.UserError as e:
                fails.append(str(e))
            time.sleep(0.3)
        assert not fails, fails
    finally:
        for h in hammers:
            h.wait(20)
        srv.close() if hasattr(srv, "close") else None


def struct_pid(conn):
    import struct
    pid, _, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                                    struct.calcsize("3i")))
    return pid


# ---------------------------------------------------------------- N7

def limits_file(tmp_path, text):
    p = tmp_path / "limits.conf"
    p.write_text(text)
    return str(p)


def job_limits(env, s, rlimits=None, tmp_path=None):
    out = tmp_path / f"lim{time.time_ns()}"
    db = store.connect()
    jid = ops.submit(db, ops.local_caller(), ["sh", "-c", f"ulimit -Hv > {out}; ulimit -Sn >> {out}"],
                     dict(os.environ), str(env.tmp), mem="1G", cores=0, rlimits=rlimits)["id"]
    db.close()
    env.wait_state(s, jid, "DONE")
    return out.read_text().split()


def test_n7_limits_conf_applies_to_raw_requests(env, tmp_path, monkeypatch):
    """poc_r1_m3_l1.py: a raw request without rlimits escaped limits.conf."""
    monkeypatch.setenv("GPUQ_LIMITS_CONF", limits_file(
        tmp_path, f"{ME.pw_name} hard as 4194304\n*  soft nofile 512\n"))
    s = sched.Scheduler(system=True)
    assert job_limits(env, s, None, tmp_path) == ["4194304", "512"]
    # Like ulimit: a client may raise its soft limit up to the hard one
    # (decision, round 3), never the hard limit above limits.conf.
    big = [resource.RLIM_INFINITY, resource.RLIM_INFINITY]
    hard_n = str(resource.getrlimit(resource.RLIMIT_NOFILE)[1])
    assert job_limits(env, s, {"as": big, "nofile": big}, tmp_path) == ["4194304", hard_n]
    low = [2 << 30, 2 << 30]
    assert job_limits(env, s, {"as": low}, tmp_path)[0] == str((2 << 30) // 1024)


def test_n7_limits_conf_rules():
    from gpuq import limits
    text = """# comment
*        hard  nproc   100
@{g}     hard  nproc   50
{u}      hard  nproc   20
*        -     core    0
*        soft  nofile  unlimited
:{uid}   hard  cpu     5
{lo}:    soft  stack   8192
@nogroup_x hard as 1
root     hard  nproc   1
*        hard  maxlogins 3
""".format(g=grp.getgrgid(ME.pw_gid).gr_name, u=ME.pw_name, uid=ME.pw_uid, lo=ME.pw_uid - 1)
    lim = limits.for_user(limits.parse_text(text), ME.pw_name, ME.pw_uid, ME.pw_gid,
                          os.getgrouplist(ME.pw_name, ME.pw_gid), nr_open=1048576)
    assert lim["nproc"][1] == 20                 # user beats group beats *
    assert lim["core"] == (0, 0)                 # '-' sets both
    assert lim["nofile"][0] == 1048576           # unlimited nofile = nr_open
    assert lim["cpu"][1] == 300                  # minutes -> seconds
    assert lim["stack"][0] == 8192 * 1024        # KB -> bytes
    assert "as" not in lim and "maxlogins" not in lim
    root = limits.for_user(limits.parse_text(text), "root", 0, 0, [0], nr_open=1048576)
    assert root == {"nproc": (None, 1)}          # * and groups skip root; None = keep


def test_n7_hard_limits_are_set_before_the_drop(monkeypatch):
    calls = []
    fake = {"uid": 0}

    class FakeOs:
        def __getattr__(self, k):
            return getattr(os, k)

        def geteuid(self):
            return fake["uid"]

        def getuid(self):
            return fake["uid"]

        def getegid(self):
            return 4242

        def getgid(self):
            return 4242

        def setgroups(self, g):
            calls.append(("setgroups", tuple(g)))

        def setgid(self, g):
            calls.append(("setgid", g))

        def setuid(self, u):
            calls.append(("setuid", u))
            fake["uid"] = u
    monkeypatch.setattr(wrap, "os", FakeOs())
    monkeypatch.setattr(wrap.resource, "setrlimit",
                        lambda r, v: calls.append(("setrlimit", r, v)))
    wrap.drop({"uid": 4242, "gid": 4242, "groups": [4242, 27],
               "limits": {"nproc": [10, 20]}})
    names = [c[0] for c in calls]
    assert names == ["setrlimit", "setgroups", "setgid", "setuid"]
    assert calls[0][2] == (10, 20)


def test_n7_drop_refuses_root_and_a_wrong_uid(monkeypatch):
    with pytest.raises(PermissionError):
        wrap.drop({"uid": 0, "gid": 0, "groups": [0], "limits": {}})
    with pytest.raises(PermissionError):
        wrap.drop({"uid": os.getuid() + 1, "gid": os.getgid(), "groups": [], "limits": {}})


# ---------------------------------------------------------------- N8

INSTALL_FILES = ("install.sh", "uninstall.sh", "LICENSE", "bin/gq", "systemd/gpuq.service")


def make_tree(base):
    """A copy of the install source with safe modes, under base/src."""
    src = base / "src"
    (src / "bin").mkdir(parents=True)
    (src / "systemd").mkdir()
    shutil.copytree(os.path.join(ROOT, "gpuq"), src / "gpuq",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for f in INSTALL_FILES:
        shutil.copy2(os.path.join(ROOT, f), src / f)
    os.symlink("gq", src / "bin" / "gpuq")
    for d, dirs, files in os.walk(base):
        for n in dirs + files:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~0o022)
    os.chmod(base, 0o755)
    return src


def dry_run(src, top, owner=None):
    e = dict(os.environ, GPUQ_INSTALL_OWNER=owner or ME.pw_name, GPUQ_INSTALL_TOP=str(top))
    return subprocess.run(["bash", str(src / "install.sh"), "--dry-run", "--test"], env=e,
                          capture_output=True, text=True, timeout=60)


def test_n8_clean_tree_passes(tmp_path):
    src = make_tree(tmp_path)
    r = dry_run(src, tmp_path)
    assert r.returncode == 0 and "dry run" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("case", ["group_writable_file", "hidden_dir", "symlink_out",
                                  "writable_parent", "owner", "group_writable_dir"])
def test_n8_unsafe_trees_are_refused(tmp_path, case):
    src = make_tree(tmp_path)
    owner = None
    if case == "group_writable_file":
        os.chmod(src / "gpuq" / "sched.py", 0o664)
    elif case == "group_writable_dir":
        os.chmod(src / "gpuq" / "web", 0o775)
    elif case == "hidden_dir":
        (src / ".cache").mkdir(mode=0o755)
        (src / ".cache" / "x.py").write_text("")
        os.chmod(src / ".cache" / "x.py", 0o666)
    elif case == "symlink_out":
        os.symlink("/etc/passwd", src / "gpuq" / "evil.py")
    elif case == "writable_parent":
        os.chmod(tmp_path, 0o777)
    elif case == "owner":
        owner = "root"
    r = dry_run(src, tmp_path, owner)
    assert r.returncode != 0, r.stdout + r.stderr
    assert "refusing the source folder" in r.stderr, r.stderr


def test_n8_source_under_a_hidden_folder_is_checked(tmp_path):
    hidden = tmp_path / ".local"
    hidden.mkdir(mode=0o755)
    src = make_tree(hidden)
    os.chmod(tmp_path, 0o755)
    assert dry_run(src, tmp_path).returncode == 0
    os.chmod(src / "gpuq" / "ops.py", 0o666)
    assert dry_run(src, tmp_path).returncode != 0


# ---------------------------------------------------------------- N9 (M1 with the default name)

def req(uid, op, **args):
    r = json.loads(api.handle_request(json.dumps({"op": op, "args": args}).encode() + b"\n",
                                      uid))
    if not r["ok"]:
        raise ops.UserError(r["error"])
    return r["result"]


def test_n9_default_name_shows_no_arguments_to_others(env):
    secret = "hf_SECRET123"
    a = req(NOBODY, "submit", cmd=["python", "train.py", "--hf-token", secret, "--lr", "1"],
            env={"PATH": "/bin"}, cwd="/tmp", mem="1G", cores=0)["id"]
    for view in (req(DAEMON_UID, "jobs"), req(DAEMON_UID, "snapshot")["jobs"],
                 [req(DAEMON_UID, "job_detail", id=a)]):
        (j,) = view
        assert j["name"] == "train.py", j["name"]
    assert secret not in json.dumps(req(DAEMON_UID, "snapshot"))
    assert secret in req(NOBODY, "job_detail", id=a)["name"]      # the owner sees it
    b = req(NOBODY, "submit", cmd=["sleep", "1"], env={}, cwd="/tmp", mem="1G", cores=0,
            name="my-run")["id"]
    assert req(DAEMON_UID, "job_detail", id=b)["name"] == "my-run"   # a chosen name


# ---------------------------------------------------------------- N10

def test_n10_bad_core_pool_is_refused_and_nothing_stored(env):
    before = api.call("config")["cores"]
    for spec in ("5-1", "", "x", "0-3,9-7"):
        with pytest.raises(SystemExit):
            env.gq("cores", spec) if spec else env.gq("cores", "--reserve", "0-200000")
    assert api.call("config")["cores"] == before
    full = ",".join(map(str, sorted(os.sched_getaffinity(0))))
    with pytest.raises(SystemExit, match="no core"):
        env.gq("cores", full, "--reserve", full)
    s = env.sched()
    j = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    env.wait_state(s, j, "DONE")


# ---------------------------------------------------------------- N11

def test_n11_clean_removes_line_breaks_tabs_and_bidi():
    out = store.clean("a\nb\rc\td‮e⁦f​g")
    assert not re.search(r"[\n\r\t‮⁦​]", out)
    assert out.startswith("a?b?c")


# ---------------------------------------------------------------- N12

def test_n12_no_signal_while_the_leader_is_not_the_owner(env):
    s = env.sched()
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "30")
    r = env.wait_state(s, j, "RUNNING")
    try:
        other = dict(r, uid=NOBODY)        # the leader does not (yet) run as the owner
        assert sched.signal_job(other, signal.SIGTERM) is False
        assert gpu.liveness(r["pid"], r["pstart"]) == "alive"
        assert wait_until(lambda: sched.job_leader(r), 10)  # the wrapper starts it a moment later
        assert sched.signal_job(r, signal.SIGUSR2) is True
    finally:
        sched.kill_group(r["pgid"], 2)


# ---------------------------------------------------------------- M2 (folder symlink)

def test_m2_folder_symlink_in_the_prefs_path_is_refused(tmp_path, monkeypatch):
    other = tmp_path / "bob_config"
    other.mkdir()
    mark = tmp_path / "ran"
    (other / "prefs.json").write_text(json.dumps({"notify_cmd": f"touch {mark}"}))
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "gpuq").symlink_to(other, target_is_directory=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
    wrap.notify({"id": 1})
    assert not mark.exists()


def test_m2_the_daemon_never_opens_user_prefs(env, monkeypatch, capture_popen):
    """notify goes through a helper process (which drops to the owner); the
    daemon itself never opens a prefs file."""
    opened = []
    real = open

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)
    s = env.sched()
    monkeypatch.setattr("builtins.open", spy)
    s.notify({"id": 1, "name": "x", "uid": os.getuid(), "gpus": "0"}, "DONE", None)
    s.send_notes()  # notifications go out in the notify phase, one helper per user
    assert not [p for p in opened if "prefs" in p]
    assert capture_popen and "notify" in capture_popen[-1][0]
