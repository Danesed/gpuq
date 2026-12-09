"""Regression tests for round 4: the round-4 security review (R4-1 to
R4-12) and the second round-4 review (D4-1 to D4-8), with the maintainer's
decisions (jobs as transient systemd units in system mode, shell-like
signals and limits). No real GPU, no root; processes are stopped and killed
by explicit PID only. System mode uses tests/fake_systemd.py."""
import errno
import json
import os
import pty
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from gpuq import api, gpu, ops, proxy, sched, store, wrap
from test_review_r3 import empty_limits, set_row, submit
from test_security_r2 import DAEMON_UID, ME, NOBODY, daemon, req, wait_until

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def procs_with(token):
    """PIDs of our live processes whose command line holds token."""
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as f:
                cmd = f.read()
            st = gpu.proc_stat(int(name))
        except (OSError, gpu.Unknown):
            continue
        if token.encode() in cmd and st and st["state"] not in "ZX" \
                and os.stat(f"/proc/{name}").st_uid == os.getuid():
            out.append(int(name))
    return out


def kill_all(token):
    for pid in procs_with(token):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def fake_calls(env):
    path = env.tmp / "sd" / "calls"
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines()]


# ================================================================ R4-1

@pytest.mark.parametrize("field", ["cwd", "log", "expect", "when_file", "when_log", "name"])
def test_r4_1_every_free_text_field_is_capped(env, field):
    long = "/x" * 2100
    kw = {"cwd": "/tmp", "hold": True}
    kw[field] = (long if field == "cwd" else long[1:] + (":x" if field == "when_log" else ""))
    with pytest.raises(ops.UserError, match="longer than|limit|at most"):
        req(NOBODY, "submit", cmd=["true"], env={}, mem="1G", cores=0, **kw)


def test_r4_1_rows_of_every_state_are_capped_per_user(env):
    db = store.connect()
    store.set_config(db, "max_rows", "20")
    db.close()
    for _ in range(30):
        jid = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
                  hold=True)["id"]
        req(NOBODY, "cancel", id=jid)
    db = store.connect()
    n = db.execute("SELECT COUNT(*) FROM jobs WHERE uid=?", (NOBODY,)).fetchone()[0]
    db.close()
    assert n <= 20


def test_r4_1_low_space_refuses_only_the_user_who_holds_the_state(env, monkeypatch):
    big = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
              hold=True)["id"]
    set_row(big, spec_b=64 << 20)  # nobody holds 64 MiB of the state
    monkeypatch.setenv("GPUQ_MIN_FREE_MB", str(1 << 40))  # "the disk is nearly full"
    with pytest.raises(ops.UserError, match="free"):
        req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True)
    # another user, who holds almost nothing, still gets in
    req(DAEMON_UID, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True)


def steps(fn):
    db = store.connect()
    n = [0]

    def count():
        n[0] += 1
    db.set_progress_handler(count, 100)
    try:
        fn(db)
    finally:
        db.close()
    return n[0]


def old_rows(count):
    db = store.connect()
    db.execute("BEGIN")
    for _ in range(count):
        db.execute("INSERT INTO jobs(uid, user, name, key, cmd, cwd, mem_mb, ngpus, prio, seq, "
                   "state, after_ok, after_any, log, submit_ts, end_ts) VALUES(?, 'nobody', "
                   "'x', 'x', '[\"true\"]', ?, 1, 1, 0, 0, 'CANCELLED', '[]', '[]', '', 1, 1)",
                   (NOBODY, "/" + "c" * 3000))
    db.execute("COMMIT")
    db.close()


def test_r4_1_views_read_a_bounded_number_of_rows(env):
    other = ops.Caller(DAEMON_UID, "daemon", False)
    old_rows(100)
    small = steps(lambda db: ops.jobs(db, other))
    old_rows(5000)
    large = steps(lambda db: ops.jobs(db, other))
    assert large < small * 3 + 50, (small, large)


# ================================================================ R4-2

def test_r4_2_a_retry_does_not_restart_the_barrier(env, monkeypatch):
    monkeypatch.setenv("GPUQ_STARVE", "0")
    monkeypatch.setenv("GPUQ_BARRIER_MAX", "3600")
    env.set_gpus(1, total=95000)
    s = env.sched()
    run = submit(env, ["sleep", "60"], mem="80G")
    r = env.wait_state(s, run, "RUNNING")
    env.set_app(0, r["pid"], 80000)
    big = submit(env, ["true"], mem="50G")
    set_row(big, submit_ts=time.time() - 7200)  # its barrier has held for 2 h
    small = submit(env, ["true"], mem="1G")
    env.wait_state(s, small, "DONE")  # released after GPUQ_BARRIER_MAX
    ops.cancel(store.connect(), ops.local_caller(), big)
    big2 = ops.retry(store.connect(), ops.local_caller(), big)["id"]
    small2 = submit(env, ["true"], mem="1G")
    r2 = env.wait_state(s, small2, "DONE")
    assert r2["state"] == "DONE" and env.job(big2)["state"] == "PENDING"


def test_r4_2_plain_users_move_only_relative_to_their_own_jobs(env):
    theirs = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
                 hold=True)["id"]
    mine = req(DAEMON_UID, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
               hold=True)["id"]
    with pytest.raises(ops.UserError, match="your own"):
        req(DAEMON_UID, "move", id=mine, before=theirs)


def test_d4_5_moving_a_job_relative_to_itself_is_a_user_error(env):
    jid = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
              hold=True)["id"]
    with pytest.raises(ops.UserError, match="itself"):
        req(NOBODY, "move", id=jid, before=jid)


# ================================================================ R4-3

def test_r4_3_cancel_stops_a_command_that_makes_its_own_group(env):
    s = env.sched()
    jid = submit(env, ["timeout", "1234.5678", "sleep", "1234.5678"])
    try:
        env.wait_state(s, jid, "RUNNING")
        assert wait_until(lambda: len(procs_with("1234.5678")) >= 2, 5)
        ops.cancel(store.connect(), ops.local_caller(), jid, grace=2)
        assert wait_until(lambda: not procs_with("1234.5678"), 5), procs_with("1234.5678")
    finally:
        kill_all("1234.5678")


def test_r4_3_a_killed_wrapper_keeps_the_job_until_its_command_ends(env):
    s = env.sched()
    jid = submit(env, ["sleep", "1234.4321"])
    try:
        r = env.wait_state(s, jid, "RUNNING")
        assert wait_until(lambda: procs_with("1234.4321"), 5)  # the command runs
        os.kill(r["pid"], signal.SIGKILL)  # the owner kills its own wrapper
        for _ in range(20):
            s.tick()
            time.sleep(0.05)
        assert env.job(jid)["state"] == "RUNNING" and procs_with("1234.4321"), (env.dump(), env.events())
        ops.cancel(store.connect(), ops.local_caller(), jid, grace=2)
        assert wait_until(lambda: not procs_with("1234.4321"), 5)
        assert env.job(jid)["state"] == "CANCELLED", (env.dump(), env.events())
    finally:
        kill_all("1234.4321")


# ================================================================ R4-4

def test_r4_4_the_port_check_shows_others_only_the_public_name(env):
    req(NOBODY, "submit", cmd=["python", "serve.py", "--token", "hf_SECRET_TOKEN"], env={},
        cwd="/tmp", mem="1G", cores=0, hold=True, service=True, port=8123)
    with pytest.raises(ops.UserError) as e:
        req(DAEMON_UID, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
            hold=True, port=8123)
    assert "8123" in str(e.value) and "SECRET" not in str(e.value)


# ================================================================ R4-5

def test_r4_5_the_oom_retry_is_opt_in(env, tmp_path):
    s = env.sched()
    side = tmp_path / "side"
    cmd = ["sh", "-c", f"echo ran >> {side}; echo 'CUDA out of memory'; exit 3"]
    jid = submit(env, cmd)
    r = env.wait_state(s, jid, "FAILED", "DONE")
    assert r["state"] == "FAILED" and side.read_text().count("ran") == 1
    jid = submit(env, cmd, retry_oom=True)
    env.wait_state(s, jid, "FAILED")
    assert side.read_text().count("ran") == 3  # once more, opted in


# ================================================================ R4-6

def test_r4_6_system_mode_adopts_by_unit_name_without_the_exe_link(env, monkeypatch):
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sleep", "1234.6"])
    try:
        r = env.wait_state(s, jid, "RUNNING")
        set_row(jid, state="STARTING", pid=None, pgid=None, pstart=None, exitf=None)
        real = os.readlink

        def no_exe(path, *a, **k):  # as in the real unit: no CAP_SYS_PTRACE
            if str(path).endswith("/exe"):
                raise PermissionError(errno.EACCES, "Permission denied")
            return real(path, *a, **k)
        monkeypatch.setattr(sched.os, "readlink", no_exe)
        s2 = sched.Scheduler(system=True)  # round 6: the unit is looked up off the loop
        env.run_until(s2, lambda: env.job(jid)["state"] != "STARTING")
        r2 = env.job(jid)
        assert r2["state"] == "RUNNING" and r2["pid"] == r["pid"]
    finally:
        kill_all("1234.6")


# ================================================================ R4-7

PARENT_CHILD = r"""
import signal, subprocess, sys, time
signal.signal(signal.SIGUSR1, lambda *a: print("parent: checkpoint", flush=True))
c = subprocess.Popen(["sleep", "1234.71"])
print("child", c.pid, flush=True)
rc = c.wait()
print("child exit code:", rc, flush=True)
"""


def test_r4_7_kill_on_the_job_reaches_the_command_only(env, tmp_path):
    s = env.sched()
    log = tmp_path / "pc.log"
    jid = submit(env, [sys.executable, "-c", PARENT_CHILD], log=str(log))
    try:
        env.wait_state(s, jid, "RUNNING")
        assert wait_until(lambda: "child" in (log.read_text() if log.exists() else ""), 5)
        r = ops.signal(store.connect(), ops.local_caller(), jid, "USR1")
        assert r["sent"]
        assert wait_until(lambda: "checkpoint" in log.read_text(), 5)
        time.sleep(0.5)
        assert procs_with("1234.71"), log.read_text()   # the child lives on
        r = ops.signal(store.connect(), ops.local_caller(), jid, "TERM", whom="group")
        assert wait_until(lambda: not procs_with("1234.71"), 5)  # Ctrl-C-like: the group
    finally:
        kill_all("1234.71")


def test_r4_7_the_prefix_tells_terminal_signals_from_kill():
    assert proxy.whom(0x80) == "group"   # SI_KERNEL: the terminal (Ctrl-C, hangup)
    assert proxy.whom(0) == "leader"     # SI_USER: kill(1)
    assert proxy.whom(-6) == "leader"    # SI_TKILL


CTRL_C_JOB = r"""
import signal, subprocess, time
signal.signal(signal.SIGINT, lambda *a: print("parent got INT", flush=True))
c = subprocess.Popen(["sleep", "1234.72"])
rc = c.wait()
print("child exit", rc, flush=True)
"""


def test_r4_7_ctrl_c_at_a_terminal_reaches_the_job_group(env, tmp_path):
    """Under a terminal (pty), Ctrl-C is sent by the kernel to the foreground
    group: the gpuq prefix forwards it to the job's process group."""
    e = dict(os.environ, GPUQ_TICK_BUSY="0.2", GPUQ_TICK_RUN="0.2", GPUQ_TICK_IDLE="0.2",
             PYTHONPATH=ROOT)
    d = subprocess.Popen([sys.executable, "-m", "gpuq", "serve"], env=e, cwd="/",
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    pid = None
    try:
        time.sleep(0.5)
        pid, fd = pty.fork()
        if pid == 0:
            os.execve(sys.executable, [sys.executable, os.path.join(ROOT, "bin", "gpuq"),
                                       "--cores", "0", "--mem", "1G", sys.executable, "-c",
                                       CTRL_C_JOB], e)
        out = b""
        end = time.time() + 20
        while time.time() < end and b"running on GPU" not in out:
            try:
                out += os.read(fd, 4096)
            except OSError:
                break
        assert wait_until(lambda: procs_with("1234.72"), 10), out
        os.write(fd, b"\x03")
        assert wait_until(lambda: not procs_with("1234.72"), 10), out
    finally:
        kill_all("1234.72")
        if pid:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except OSError:
                pass
        os.kill(d.pid, signal.SIGTERM)
        d.wait(10)


# ================================================================ R4-8 and R4-10

def test_r4_8_a_system_job_is_a_transient_service_not_a_child(env, tmp_path):
    out = tmp_path / "who"
    s = sched.Scheduler(system=True)
    # the job writes the parent of its wrapper
    jid = submit(env, [sys.executable, "-c", f"import os; open({str(out)!r}, 'w').write("
                       "open(f'/proc/{os.getppid()}/stat').read().rsplit(')', 1)[1].split()[1])"])
    env.wait_state(s, jid, "DONE")
    runs = [c for c in fake_calls(env) if c["argv"][0].endswith("systemd-run")
            and f"--job={jid}.0" in c["argv"]]  # round 6: helpers are units too
    assert runs, "no systemd-run call"
    argv = runs[-1]["argv"][1:]
    uid = os.getuid()
    assert "--scope" not in argv
    tag = store.get_config(store.connect(), "unit_tag")  # round 5: per-install tag
    assert {f"--unit=gpuq-{tag}-{jid}-0.service", f"--slice=user-{uid}.slice", "--collect",
            "--service-type=exec"} <= set(argv)
    assert any(a.startswith("StandardInput=file:") for a in argv)
    assert not [a for a in argv if a.startswith(("--uid", "--gid", "NoNewPrivileges"))]
    assert set(runs[-1]["env"]) <= {"PATH", "LANG", "LC_ALL"}  # N1: root env stays fixed
    i = argv.index("--")
    assert argv[i + 1:i + 4] == [sys.executable, "-I", sched.WRAP]
    assert not os.listdir(os.path.join(store.home(), "launch"))  # the input file is gone
    # The wrapper was not started by the daemon process (the service manager
    # is its parent; here the fake's double fork).
    assert int(out.read_text()) != os.getpid()


def test_r4_10_a_long_shortage_never_fails_a_job(env, monkeypatch):
    monkeypatch.setenv("GPUQ_LAUNCH_BACKOFF", "0")
    real = sched.subprocess.Popen
    n = [0]

    def eagain(argv, *a, **k):
        if sched.WRAP in argv and n[0] < 30:
            n[0] += 1
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return real(argv, *a, **k)
    monkeypatch.setattr(sched.subprocess, "Popen", eagain)
    s = env.sched()
    jid = submit(env, ["true"])
    r = env.wait_state(s, jid, "DONE", "FAILED", timeout=30)
    assert r["state"] == "DONE" and n[0] == 30, r


# ================================================================ R4-9 and D4-1

def test_d4_1_the_default_pool_works_through_serve(env):
    """The real serve() path, with the old defaults (no core pool set,
    daemon_core auto): a job that asks for 2 cores must start."""
    db = store.connect()
    db.execute("DELETE FROM config WHERE key IN ('cores', 'daemon_core')")
    db.close()
    with daemon(env):
        jid = submit(env, ["true"], cores=2)
        assert wait_until(lambda: env.job(jid)["state"] == "DONE", 20), env.job(jid)


def test_r4_9_the_scheduler_runs_at_normal_priority_on_all_its_cores(env):
    with daemon(env) as d:
        time.sleep(1.5)
        cpus = os.sched_getaffinity(0)
        for tid in os.listdir(f"/proc/{d.pid}/task"):
            with open(f"/proc/{d.pid}/task/{tid}/stat") as f:
                nice = int(f.read().rsplit(")", 1)[1].split()[16])
            assert nice == os.getpriority(os.PRIO_PROCESS, 0), (tid, nice)
            assert os.sched_getaffinity(int(tid)) == cpus, tid


def test_d4_1_an_empty_core_pool_refuses_to_start(env):
    db = store.connect()
    store.set_config(db, "cores", "5")
    store.set_config(db, "core_reserve", "5")
    db.close()
    with pytest.raises(store.StateError, match="no CPU core"):
        env.sched()


# ================================================================ R4-11

def nice_of_job(env, tmp_path, s, **kw):
    out = tmp_path / f"nice{time.monotonic_ns()}"
    jid = submit(env, ["sh", "-c", f"nice > {out}"], **kw)
    env.wait_state(s, jid, "DONE")
    return int(out.read_text())


def test_r4_11_limits_conf_priority_is_the_jobs_nice(env, tmp_path, monkeypatch):
    base = os.getpriority(os.PRIO_PROCESS, 0)
    if base > 7:
        pytest.skip("the test runs above nice 7")
    empty_limits(tmp_path, monkeypatch, f"{ME.pw_name} - priority 7\n")
    assert nice_of_job(env, tmp_path, env.sched()) == 7


def test_r4_11_the_submitting_shells_nice_is_kept(env, tmp_path, monkeypatch):
    base = os.getpriority(os.PRIO_PROCESS, 0)
    if base > 5:
        pytest.skip("the test runs above nice 5")
    assert nice_of_job(env, tmp_path, env.sched(), nice=5) == 5
    sent = {}
    monkeypatch.setattr(api, "call", lambda op, **kw: sent.update(kw) or {"notes": []})
    api.submit(["true"], infer=False)
    assert sent["nice"] == base


def test_r4_11_a_script_without_shebang_runs_through_sh(env, tmp_path):
    script = tmp_path / "noshebang.sh"
    out = tmp_path / "ran"
    script.write_text(f"echo ran > {out}\n")
    script.chmod(0o755)
    jid = submit(env, [str(script)])
    r = env.wait_state(env.sched(), jid, "DONE", "FAILED")
    assert r["state"] == "DONE" and out.read_text() == "ran\n", r


def test_r4_11_the_prefix_returns_when_the_command_ends(env, tmp_path):
    e = dict(os.environ, GPUQ_TICK_BUSY="0.2", GPUQ_TICK_RUN="0.2", GPUQ_TICK_IDLE="0.2",
             PYTHONPATH=ROOT)
    with daemon(env):
        t0 = time.monotonic()
        try:
            r = subprocess.run([sys.executable, os.path.join(ROOT, "bin", "gpuq"), "--cores",
                                "0", "--mem", "1G", "sh", "-c",
                                "sleep 1234.81 >/dev/null 2>&1 & echo started; exit 3"],
                               env=e, capture_output=True, timeout=60)
            took = time.monotonic() - t0
            assert r.returncode == 3 and b"started" in r.stdout, r
            assert took < 20, took
            assert procs_with("1234.81")  # what it left runs on, as after `exit` in a shell
        finally:
            kill_all("1234.81")


# ================================================================ R4-12

def test_r4_12_cancel_waits_until_the_wrapper_runs_as_the_owner(env, monkeypatch):
    s = env.sched()
    jid = submit(env, ["sleep", "1234.12"])
    try:
        env.wait_state(s, jid, "RUNNING")
        monkeypatch.setattr(sched, "proc_uids", lambda pid: [0, 0, 0, 0])  # still root
        with pytest.raises(ops.UserError, match="not cancelled"):
            ops.cancel(store.connect(), ops.local_caller(), jid, grace=1)
        assert env.job(jid)["state"] == "RUNNING" and procs_with("1234.12")
    finally:
        kill_all("1234.12")


def test_r4_12_one_notify_helper_per_user(env):
    s = env.sched()
    ids = [submit(env, ["true"]) for _ in range(12)]
    most = 0
    end = time.time() + 30
    while time.time() < end and not all(env.job(j)["state"] == "DONE" for j in ids):
        s.tick()
        most = max(most, sum(1 for k in s.helpers if k[0] == "notify"))
        time.sleep(0.05)
    assert all(env.job(j)["state"] == "DONE" for j in ids)
    assert most <= 1, most


# ================================================================ D4-2

def test_d4_2_time_in_the_queue_does_not_count_against_a_request(env, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "REQ_DEADLINE", 0.3)
    path = str(tmp_path / "s.sock")
    srv = api.Server(path, None)
    threading.Thread(target=srv.serve, daemon=True).start()
    c = socket.socket(socket.AF_UNIX)
    c.connect(path)
    c.sendall(json.dumps({"op": "whoami", "args": {}}).encode() + b"\n")
    time.sleep(0.8)  # all workers are busy meanwhile (none started yet)
    threading.Thread(target=srv.worker, daemon=True).start()
    c.settimeout(5)
    data = c.recv(65536)
    c.close()
    assert json.loads(data)["ok"], data


# ================================================================ D4-3

def test_d4_3_a_dependency_is_kept_while_a_job_waits_for_it(env, tmp_path):
    s = env.sched()
    a = submit(env, ["true"])
    env.wait_state(s, a, "DONE")
    b = submit(env, ["true"], after=[a], when_file=str(tmp_path / "go"))
    set_row(a, end_ts=time.time() - 40 * 86400)
    db = store.connect()  # 10 newer runs of the same command: a is not kept for learning
    cols = ",".join(r[1] for r in db.execute("PRAGMA table_info(jobs)") if r[1] != "id")
    for _ in range(10):
        db.execute(f"INSERT INTO jobs({cols}) SELECT {cols} FROM jobs WHERE id=?", (a,))
    db.close()
    s.prune()
    assert env.job(a)["state"] == "DONE"
    (tmp_path / "go").write_text("")
    assert env.wait_state(s, b, "DONE", "FAILED")["state"] == "DONE"


# ================================================================ D4-4

def test_d4_4_a_state_folder_below_a_folder_others_can_change_is_refused(env, tmp_path,
                                                                           monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)  # writable by others, no sticky bit
    (shared / "q").mkdir(mode=0o700)
    monkeypatch.setenv("GPUQ_HOME", str(shared / "q"))
    with pytest.raises(store.StateError, match="swap"):
        store.home()
    shared.chmod(0o1777)  # with the sticky bit (like /tmp) it is safe
    assert store.home() == str(shared / "q")


# ================================================================ D4-6, D4-7, D4-8

def test_d4_6_a_retry_never_writes_into_the_first_jobs_log(env, tmp_path):
    s = env.sched()
    jid = submit(env, ["true"], log=str(tmp_path / "my.log"))
    env.wait_state(s, jid, "DONE")
    new = ops.retry(store.connect(), ops.local_caller(), jid)["id"]
    assert store.load_spec(new, os.getuid())["log"] != str(tmp_path / "my.log")


def test_d4_7_the_free_port_is_outside_the_ephemeral_range():
    lo, hi = wrap.local_port_range()
    for _ in range(20):
        p = wrap.free_port()
        assert not lo <= p <= hi, (p, lo, hi)


def test_d4_8_uninstall_always_removes_the_private_job_files():
    r = subprocess.run(["bash", os.path.join(ROOT, "uninstall.sh"), "--dry-run"],
                       capture_output=True, text=True, timeout=60)
    assert "rm -rf /var/lib/gpuq/specs" in r.stdout, r.stdout
