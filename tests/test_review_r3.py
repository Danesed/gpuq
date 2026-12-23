"""Regression tests for round 3: the round-3 security review (R3-1 to R3-10),
the second round-3 review (called D3-1 to D3-10 here), the maintainer's
shell-like limits and the job-transparency rule ("gpuq only decides when and
where; your command runs exactly as you typed it"). No real GPU, no root;
processes are stopped and killed by explicit PID only."""
import errno
import json
import os
import pty
import shutil
import signal
import subprocess
import sys
import time

import pytest

import test_security_r2 as r2
from gpuq import adapters, api, cli, gantt, gpu, limits, ops, sched, store, wrap
from test_security_r2 import DAEMON_UID, ME, NOBODY, ROOT, daemon, make_tree, req, wait_until

capture_popen = r2.capture_popen  # the fixture


def set_row(jid, **kv):
    db = store.connect()
    db.execute(f"UPDATE jobs SET {', '.join(k + '=?' for k in kv)} WHERE id=?",
               (*kv.values(), jid))
    db.close()


def submit(env, cmd, **kw):
    db = store.connect()
    try:
        kw.setdefault("mem", "1G")
        kw.setdefault("cores", 0)
        return ops.submit(db, ops.local_caller(), cmd, dict(os.environ), str(env.tmp), **kw)["id"]
    finally:
        db.close()


def empty_limits(tmp_path, monkeypatch, text=""):
    p = tmp_path / "limits.conf"
    p.write_text(text)
    monkeypatch.setenv("GPUQ_LIMITS_CONF", str(p))
    limits.CACHE.clear()
    return p


def alive(pid):
    try:
        st = gpu.proc_stat(pid)
    except gpu.Unknown:
        return True
    return st is not None and st["state"] not in "ZX"


# ================================================================ rule: shell-like limits

def test_limits_soft_may_rise_to_the_limits_conf_hard_like_ulimit(env, tmp_path, monkeypatch):
    """Rule: soft 1024 / hard 65536 in limits.conf. A client asking for 65536
    gets 65536; a client asking for 100000 gets the hard limit, 65536."""
    empty_limits(tmp_path, monkeypatch, f"{ME.pw_name} soft nofile 1024\n"
                                        f"{ME.pw_name} hard nofile 65536\n")
    s = sched.Scheduler(system=True)
    for ask, want in ((65536, ["65536", "65536"]), (100000, ["65536", "65536"]),
                      (2048, ["2048", "2048"])):
        out = tmp_path / f"n{ask}"
        jid = submit(env, ["sh", "-c", f"ulimit -Sn > {out}; ulimit -Hn >> {out}"],
                     rlimits={"nofile": [ask, ask]})
        env.wait_state(s, jid, "DONE")
        assert out.read_text().split() == want, ask
    # No client value (a raw request): the limits.conf values, as at a login.
    out = tmp_path / "none"
    jid = submit(env, ["sh", "-c", f"ulimit -Sn > {out}; ulimit -Hn >> {out}"])
    env.wait_state(s, jid, "DONE")
    assert out.read_text().split() == ["1024", "65536"]


# ================================================================ rule: transparency

PROBE = r"""
import json, os, resource, sys
m = os.umask(0); os.umask(m)
lim = {n: list(resource.getrlimit(getattr(resource, n))) for n in dir(resource)
       if n.startswith("RLIMIT_")}
json.dump({"env": dict(os.environ), "argv": sys.argv, "cwd": os.getcwd(), "umask": m,
           "limits": lim, "nice": os.getpriority(os.PRIO_PROCESS, 0),
           "stdin": os.readlink("/proc/self/fd/0"), "uid": os.getuid(), "gid": os.getgid(),
           "groups": sorted(os.getgroups()), "exe": os.readlink("/proc/self/exe")},
          open("probe.json", "w"))
"""
ALLOWED = {"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"}


def test_the_job_runs_exactly_like_a_shell_run(env, tmp_path, monkeypatch):
    """The job's environment, limits, cwd, umask, argv, stdin, ids and nice
    value equal a direct run with `&` (stdin /dev/null). Allowed: GPU and
    CPU placement (CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER, the affinity)
    and the informational GPUQ_* variables."""
    empty_limits(tmp_path, monkeypatch)
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE)
    work = tmp_path / "work dir"
    work.mkdir()
    cmd = [sys.executable, str(probe), "a b", "--x=1", "ü", ""]
    e = dict(os.environ, MALLOC_TRACE="/dev/null", LD_LIBRARY_PATH="/nonexistent/lib",
             GPUQ_USER_VAR="mine", PYTHONDONTWRITEBYTECODE="1")
    old = os.umask(0o027)
    try:
        subprocess.run(cmd, env=e, cwd=work, stdin=subprocess.DEVNULL, check=True, timeout=60)
        direct = json.loads((work / "probe.json").read_text())
        (work / "probe.json").unlink()
        res = api.submit(cmd, env=e, cwd=str(work), mem="1G", cores=2)
    finally:
        os.umask(old)
    env.wait_state(env.sched(), res["id"], "DONE")
    job = json.loads((work / "probe.json").read_text())
    assert job["env"].pop("GPUQ_JOB_ID") == str(res["id"])
    for k in ALLOWED:
        job["env"].pop(k, None)
        direct["env"].pop(k, None)
    assert job == direct


def test_thread_variables_are_opt_in_and_never_override(env, tmp_path):
    out = tmp_path / "t"
    line = ["sh", "-c", f"echo ${{OMP_NUM_THREADS:-unset}} ${{MKL_NUM_THREADS:-unset}} >> {out}"]
    s = env.sched()
    env.wait_state(s, api.submit(line, mem="1G", cores=2)["id"], "DONE")
    env.wait_state(s, api.submit(line, mem="1G", cores=2, threads=True)["id"], "DONE")
    e = dict(os.environ, OMP_NUM_THREADS="7")
    env.wait_state(s, api.submit(line, env=e, mem="1G", cores=2, threads=True)["id"], "DONE")
    assert out.read_text().split("\n")[:3] == ["unset unset", "2 2", "7 2"]
    assert "--threads" in cli.parser().format_help() or any(
        "--threads" in a.option_strings for a in cli.prefix_parser()._actions)


def test_cuda_device_order_of_the_user_is_kept_and_mapped_by_uuid(env, tmp_path):
    out = tmp_path / "cuda"
    line = ["sh", "-c", f'echo "$CUDA_DEVICE_ORDER $CUDA_VISIBLE_DEVICES" >> {out}']
    s = env.sched()
    db = store.connect()
    a = ops.submit(db, ops.local_caller(), line, dict(os.environ), str(env.tmp), mem="1G",
                   cores=0, gpu_ids="2")["id"]
    b = ops.submit(db, ops.local_caller(), line, dict(os.environ, CUDA_DEVICE_ORDER="FASTEST_FIRST"),
                   str(env.tmp), mem="1G", cores=0, gpu_ids="3")["id"]
    db.close()
    env.wait_state(s, a, "DONE")
    env.wait_state(s, b, "DONE")
    # the two jobs may run at the same time: compare without order
    assert sorted(out.read_text().split("\n")[:2]) == ["FASTEST_FIRST GPU-fake-3",
                                                      "PCI_BUS_ID 2"]


def test_unknown_uuid_with_a_user_device_order_fails_before_the_start(env, tmp_path, monkeypatch):
    mark = tmp_path / "ran"
    s = env.sched()
    real = gpu.read_gpus

    def no_uuid():
        g = real()
        for d in g.values():
            d["uuid"] = ""
        return g
    monkeypatch.setattr(gpu, "read_gpus", no_uuid)
    db = store.connect()
    jid = ops.submit(db, ops.local_caller(), ["touch", str(mark)],
                     dict(os.environ, CUDA_DEVICE_ORDER="FASTEST_FIRST"), str(env.tmp),
                     mem="1G", cores=0)["id"]
    db.close()
    r = env.wait_state(s, jid, "FAILED")
    assert "CUDA_DEVICE_ORDER" in r["reason"] and not mark.exists()


def test_cuda_visible_devices_with_uuids_is_a_pin(env):
    assert api.visible_pin({"CUDA_VISIBLE_DEVICES": "GPU-fake-2,GPU-fake-0"}) == [2, 0]
    with pytest.raises(ops.UserError, match="CUDA_DEVICE_ORDER"):
        api.visible_pin({"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "FASTEST_FIRST"})


def test_port_injection_is_noted_and_can_be_skipped(env):
    cmd = ["torchrun", "--nproc-per-node", "1", "train.py"]
    env.program("torchrun")
    a = api.submit(cmd, hold=True)
    assert any("--master_port" in n and "--keep-argv" in n for n in a["notes"])
    assert store.load_spec(a["id"], os.getuid())["free_port"]
    b = api.submit(cmd, hold=True, keep_argv=True)
    assert not store.load_spec(b["id"], os.getuid())["free_port"]
    assert not any("--master_port" in n for n in b["notes"])


# ================================================================ R3-1

def test_r3_1_a_request_above_256_kib_is_refused(env):
    with pytest.raises(ops.UserError, match="256 KiB"):
        req(NOBODY, "submit", cmd=["echo", "x" * 300_000], env={"PATH": "/bin"}, cwd="/tmp",
            mem="1G", cores=0, hold=True)
    with pytest.raises(ops.UserError, match="256 KiB"):
        req(NOBODY, "submit", cmd=["echo"], env={"BIG": "y" * 300_000}, cwd="/tmp",
            mem="1G", cores=0, hold=True)


def test_r3_1_queued_jobs_per_user_are_capped(env):
    db = store.connect()
    store.set_config(db, "max_queued", "5")
    db.close()
    for _ in range(5):
        req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True)
    with pytest.raises(ops.UserError, match="queue full"):  # round 5 wording
        req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True)
    req(DAEMON_UID, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True)


def test_r3_1_spec_bytes_per_user_are_capped_and_freed(env):
    db = store.connect()
    store.set_config(db, "max_spec_mb", "1")
    db.close()
    big = {"BIG": "z" * 125_000, "BIG2": "z" * 125_000}  # round 5: 128 KiB per value
    ids = [req(NOBODY, "submit", cmd=["true"], env=big, cwd="/tmp", mem="1G", cores=0,
               hold=True)["id"] for _ in range(4)]
    with pytest.raises(ops.UserError, match="max_spec_mb"):
        req(NOBODY, "submit", cmd=["true"], env=big, cwd="/tmp", mem="1G", cores=0, hold=True)
    # A cancelled job that never started gives its room at once (its file
    # stays for gq retry until the room is needed).
    req(NOBODY, "cancel", id=ids[0])
    ids.append(req(NOBODY, "submit", cmd=["true"], env=big, cwd="/tmp", mem="1G", cores=0,
                   hold=True)["id"])
    assert not os.path.exists(store.spec_path(ids[0]))
    # Finished jobs keep their file for `gq retry`, but the oldest ones give way.
    set_row(ids[1], state="DONE", end_ts=time.time())
    req(NOBODY, "submit", cmd=["true"], env=big, cwd="/tmp", mem="1G", cores=0, hold=True)
    assert not os.path.exists(store.spec_path(ids[1]))


def test_r3_1_caps_are_set_by_operators_only(env):
    assert "max_queued" in env.gq("caps", "--max-queued", "7")
    db = store.connect()
    assert ops.limit(db, "max_queued", 0) == 7
    db.close()
    with pytest.raises(ops.UserError, match="operators"):
        req(NOBODY, "set_config", caps={"max_queued": 99999})
    with pytest.raises(ops.UserError, match="unknown cap|must be a mapping of"):
        req(0, "set_config", caps={"nope": 1})


def test_r3_1_low_free_space_refuses_new_jobs(env, monkeypatch):
    monkeypatch.setenv("GPUQ_MIN_FREE_MB", str(1 << 40))
    monkeypatch.setenv("GPUQ_LOW_SPACE_USER_MB", "0")  # round 4: per user (see R4-1)
    with pytest.raises(ops.UserError, match="free"):
        req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True)


def test_r3_1_the_db_keeps_no_large_argv(env):
    jid = req(NOBODY, "submit", cmd=["echo", "x" * 100_000, "y" * 100_000], env={}, cwd="/tmp",
              mem="1G", cores=0, hold=True)["id"]
    db = store.connect()
    size = db.execute("SELECT LENGTH(cmd) FROM jobs WHERE id=?", (jid,)).fetchone()[0]
    db.close()
    assert size <= 8192
    assert store.load_spec(jid, NOBODY)["cmd"][1] == "x" * 100_000


def test_r3_1_tick_stays_fast_with_5000_held_and_blocked_jobs(env):
    """5000 held jobs and 1000 jobs that wait for a held one: a tick stays
    short and a new job of another user starts at once."""
    s = env.sched()
    db = store.connect()
    store.set_config(db, "max_queued", "100000")
    store.set_config(db, "max_rows", "100000")
    first = submit(env, ["echo", "x" * 4000], hold=True)
    blocked = submit(env, ["echo", "y" * 4000], after=[first])
    cols = [r[1] for r in db.execute("PRAGMA table_info(jobs)") if r[1] != "id"]
    c = ",".join(cols)
    db.execute("BEGIN")
    for _ in range(4999):
        db.execute(f"INSERT INTO jobs({c}) SELECT {c} FROM jobs WHERE id=?", (first,))
    for _ in range(999):
        db.execute(f"INSERT INTO jobs({c}) SELECT {c} FROM jobs WHERE id=?", (blocked,))
    db.execute("COMMIT")
    db.close()
    s.tick()
    t = []
    for _ in range(5):
        t0 = time.monotonic()
        s.tick()
        t.append(time.monotonic() - t0)
    assert sorted(t)[2] < 0.25, t
    v = submit(env, ["true"])
    t0 = time.monotonic()
    env.wait_state(s, v, "DONE")
    assert time.monotonic() - t0 < 5


def test_r3_1_large_waiting_jobs_do_not_slow_the_tick(env):
    """poc_tick_cost.py: jobs with a large argv that wait for ever (after a
    held job). The tick no longer reads their command."""
    s = env.sched()
    db = store.connect()
    store.set_config(db, "max_spec_mb", "100000")
    store.set_config(db, "max_queued", "1000")
    db.close()
    first = submit(env, ["true"], hold=True)
    for _ in range(300):
        submit(env, ["echo", "x" * 100_000, "x" * 100_000], after=[first])
    s.tick()
    t = []
    for _ in range(5):
        t0 = time.monotonic()
        s.tick()
        t.append(time.monotonic() - t0)
    assert sorted(t)[2] < 0.15, t


# ================================================================ R3-2

def one_gpu_with_a_running_job(env, service):
    env.set_gpus(1, total=95000)
    s = env.sched()
    run = submit(env, ["sleep", "60"], mem="80G", service=service)
    r = env.wait_state(s, run, "RUNNING")
    env.set_app(0, r["pid"], 80000)
    return s, run


def test_r3_2_a_service_never_counts_as_ending_for_the_barrier(env, monkeypatch):
    monkeypatch.setenv("GPUQ_STARVE", "0")
    s, run = one_gpu_with_a_running_job(env, service=True)
    big = submit(env, ["true"], mem="50G")
    small = submit(env, ["true"], mem="1G")
    env.wait_state(s, small, "DONE")
    assert env.job(big)["state"] == "PENDING"


def test_r3_2_barrier_gives_a_reason_and_has_a_maximum_hold(env, monkeypatch):
    monkeypatch.setenv("GPUQ_STARVE", "0")
    monkeypatch.setenv("GPUQ_BARRIER_MAX", "3600")
    s, run = one_gpu_with_a_running_job(env, service=False)
    big = submit(env, ["true"], mem="90G")
    small = submit(env, ["true"], mem="5G")
    for _ in range(3):
        s.tick()
    assert env.job(small)["state"] == "PENDING"
    assert env.job(small)["reason"] == f"wait: behind starving job {big}"
    assert ops.SAFE_REASON.match(env.job(small)["reason"])
    monkeypatch.setenv("GPUQ_BARRIER_MAX", "0")
    env.wait_state(s, small, "DONE")
    assert any("BARRIER_RELEASED" in ln and str(big) in ln for ln in env.events().splitlines())


def test_the_end_of_a_barrier_is_logged_once_also_after_a_restart(env, monkeypatch):
    monkeypatch.setenv("GPUQ_STARVE", "0")
    monkeypatch.setenv("GPUQ_BARRIER_MAX", "0")
    s, run = one_gpu_with_a_running_job(env, service=False)
    first = submit(env, ["true"], mem="90G")
    s.tick()
    again = env.sched()  # the daemon starts again, e.g. after gq upgrade
    second = submit(env, ["true"], mem="90G")
    again.tick()
    noted = [ln.split("id=")[1].split()[0] for ln in env.events().splitlines() if "BARRIER_RELEASED" in ln]
    assert noted == [str(first), str(second)]  # a job that was not noted yet still is


def test_r3_2_high_priority_needs_an_operator(env):
    with pytest.raises(ops.UserError, match="operator"):
        req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, prio=101,
            hold=True)
    jid = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, prio=100,
              hold=True)["id"]
    with pytest.raises(ops.UserError, match="operator"):
        req(NOBODY, "set_job", id=jid, prio=500)
    db = store.connect()
    ops.set_job(db, ops.Caller(NOBODY, "nobody", True), jid, prio=500)  # an operator may
    db.close()


# ================================================================ R3-3

def test_r3_3_fork_failure_at_launch_requeues_with_backoff(env, monkeypatch):
    real, fails = subprocess.Popen, []

    def flaky(argv, *a, **kw):
        if sched.WRAP in argv and "run" in argv and len(fails) < 3:
            fails.append(1)
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return real(argv, *a, **kw)
    monkeypatch.setattr(sched.subprocess, "Popen", flaky)
    s = env.sched()
    jid = submit(env, ["true"])
    env.wait_state(s, jid, "DONE", timeout=30)
    assert len(fails) == 3 and env.events().count("LAUNCH_RETRY") == 3


def test_r3_3_a_job_that_exited_0_never_fails_on_helper_start_errors(env, monkeypatch):
    real, fails = sched.Scheduler.start_helper, []

    def flaky(self, key, what, *a):
        if what == "read-exit" and len(fails) < 6:
            fails.append(1)
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return real(self, key, what, *a)
    monkeypatch.setattr(sched.Scheduler, "start_helper", flaky)
    s = env.sched()
    jid = submit(env, ["true"])
    env.wait_state(s, jid, "DONE", "FAILED", timeout=30)
    assert env.job(jid)["state"] == "DONE" and len(fails) == 6


# ================================================================ R3-4

MOUNT = "26 31 0:24 / /proc rw,nosuid,nodev,noexec,relatime shared:13 - proc proc {}\n"


def test_r3_4_hidepid_is_detected():
    assert sched.proc_mount_problem(MOUNT.format("rw"), {0}) is None
    assert sched.proc_mount_problem(MOUNT.format("rw,hidepid=0"), {0}) is None
    for opt in ("rw,hidepid=2", "rw,hidepid=invisible", "rw,hidepid=1,gid=1234",
                "rw,hidepid=noaccess"):
        assert "hidepid" in sched.proc_mount_problem(MOUNT.format(opt), {0, 5}), opt
    assert sched.proc_mount_problem(MOUNT.format("rw,hidepid=2,gid=1234"), {0, 1234}) is None


def test_r3_4_the_system_daemon_warns_when_it_starts_blind(env, monkeypatch, capsys):
    # round 8: start-up never fails on mountinfo or an optional check; it warns
    monkeypatch.setattr(sched, "read_mountinfo", lambda: MOUNT.format("rw,hidepid=2"))
    sched.Scheduler(system=True)
    assert "hidepid" in capsys.readouterr().err
    sched.Scheduler(system=False)  # a private daemon sees its own processes


def test_r3_4_cancel_never_marks_cancelled_without_a_signal(env, monkeypatch):
    s = env.sched()
    jid = submit(env, ["sleep", "60"])
    r = env.wait_state(s, jid, "RUNNING")
    with monkeypatch.context() as m:
        m.setattr(gpu, "proc_stat", lambda pid: None)  # what hidepid=2 shows
        db = store.connect()
        with pytest.raises(ops.UserError, match="not cancelled"):
            ops.cancel(db, ops.local_caller(), jid, grace=1)
        db.close()
    assert env.job(jid)["state"] == "RUNNING" and alive(r["pid"])
    db = store.connect()
    assert ops.cancel(db, ops.local_caller(), jid, grace=1)["state"] == "CANCELLED"
    db.close()
    assert wait_until(lambda: not gpu.group_alive(r["pgid"]), 10)


# ================================================================ R3-5

@pytest.mark.parametrize("cmd,want", [
    (["bash", "-c", "HF_TOKEN=hf_SECRET2 python train.py"], "bash -c python"),
    (["sh", "-c", "export WANDB_API_KEY=wb_SECRET3 && torchrun run.py"], "sh -c export"),
    (["/bin/bash", "-lc", "echo hf_SECRET4.py"], "bash -c echo"),
    (["python", "a b=hf_SECRET5.py", "x"], "python"),
])
def test_r3_5_public_name_of_inline_shell_code(env, cmd, want):
    jid = req(NOBODY, "submit", cmd=cmd, env={}, cwd="/tmp", mem="1G", cores=0, hold=True)["id"]
    for view in (req(DAEMON_UID, "jobs"), req(DAEMON_UID, "snapshot")["jobs"],
                 req(DAEMON_UID, "snapshot")["bars"]):
        names = [v["name"] for v in view if v["id"] == jid]
        assert names == [want], (view, names)
        assert "SECRET" not in json.dumps(view)


# ================================================================ R3-6

def test_r3_6_bad_bytes_bad_lines_and_unreadable_files(tmp_path, monkeypatch, capsys):
    d = tmp_path / "limits.d"
    d.mkdir()
    (tmp_path / "limits.conf").write_bytes(b"# caf\xe9 \xff\n* hard nproc 100\n"
                                           b"* soft nofile lots\n* hard bogus 5\n")
    (d / "x.conf").mkdir()  # a folder named *.conf: unreadable as a file
    monkeypatch.setattr(limits, "files", lambda: [str(tmp_path / "limits.conf"),
                                                  str(d / "x.conf")])
    limits.CACHE.clear()
    rules = limits.read_rules()
    assert ("*", "hard", "nproc", "100") in rules
    err = capsys.readouterr().err
    assert "x.conf" in err and "lots" in err


def test_r3_6_a_bad_limits_file_never_fails_launches(env, tmp_path, monkeypatch):
    p = tmp_path / "limits.conf"
    p.write_bytes(b"# \xe9\xff\n" + f"{ME.pw_name} hard nofile 4096\n".encode())
    monkeypatch.setenv("GPUQ_LIMITS_CONF", str(p))
    out = tmp_path / "o"
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sh", "-c", f"ulimit -Hn > {out}"])
    env.wait_state(s, jid, "DONE")
    assert out.read_text().strip() == "4096"


def test_r3_6_rules_and_groups_are_cached_by_mtime(tmp_path, monkeypatch):
    p = tmp_path / "limits.conf"
    p.write_text("@root hard nproc 7\n")
    monkeypatch.setenv("GPUQ_LIMITS_CONF", str(p))
    calls = []
    import grp
    real = grp.getgrnam
    monkeypatch.setattr(grp, "getgrnam", lambda n: calls.append(n) or real(n))
    for _ in range(3):
        limits.for_user(limits.read_rules(), "x", 1000, 0, [0])
    assert len(calls) == 1
    st = os.stat(p)
    p.write_text("@root hard nproc 8\n")
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert limits.read_rules() == [("@root", "hard", "nproc", "7")]  # same mtime: cached
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert limits.read_rules() == [("@root", "hard", "nproc", "8")]


# ================================================================ R3-7

def test_r3_7_install_copies_from_the_checked_real_path(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    src = make_tree(real)
    att = tmp_path / "attacker"
    att.mkdir()
    os.symlink(src, att / "gpuq-src")
    os.chmod(tmp_path, 0o755)
    e = dict(os.environ, GPUQ_INSTALL_OWNER=ME.pw_name, GPUQ_INSTALL_TOP=str(tmp_path))
    r = subprocess.run(["bash", str(att / "gpuq-src" / "install.sh"), "--dry-run", "--test"],
                       env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    copies = [ln for ln in r.stdout.splitlines() if ln.startswith("+ install -m")]
    assert copies and all("attacker" not in ln for ln in copies), copies
    assert any(str(src) in ln for ln in copies)


def test_r3_7_test_hooks_need_the_test_flag(tmp_path):
    src = make_tree(tmp_path)
    e = dict(os.environ, GPUQ_INSTALL_OWNER=ME.pw_name, GPUQ_INSTALL_TOP=str(tmp_path))
    r = subprocess.run(["bash", str(src / "install.sh"), "--dry-run"], env=e,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "refusing the source folder" in r.stderr, r.stdout + r.stderr


# ================================================================ R3-8 and D3-2

def exit_path(jid, attempt, uid=None):
    return os.path.join(store.user_base(uid if uid is not None else os.getuid()), "run",
                        f"{jid}.{attempt}.exit")


def test_r3_8_a_requeue_bumps_the_attempt(env):
    jid = submit(env, ["true"], hold=True)
    set_row(jid, state="STARTING", gpus="0", cpus="")
    s = env.sched()
    env.run_until(s, lambda: env.job(jid)["state"] != "STARTING")
    assert env.job(jid)["attempt"] == 1, env.events()
    env.wait_state(s, jid, "DONE")


def test_r3_8_a_stale_exit_file_is_not_taken_as_the_result(env, tmp_path):
    jid = submit(env, ["sh", "-c", "kill -KILL $PPID; sleep 1"])
    os.makedirs(os.path.dirname(exit_path(jid, 0)), exist_ok=True)
    with open(exit_path(jid, 0), "w") as f:
        json.dump({"rc": 0, "oom": False, "expect_ok": True}, f)
    r = env.wait_state(env.sched(), jid, "DONE", "FAILED")
    assert r["state"] == "FAILED", r


def forged_wrapper(tmp_path, jid, attempt=0, exe=None):
    """A process with the exact command line of a job wrapper, in its own
    session. It blocks reading a pipe that never gets data."""
    p = subprocess.Popen([exe or sys.executable, "-I", sched.WRAP, "run",
                          f"--job={jid}.{attempt}"], stdin=subprocess.PIPE,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    wait_until(lambda: os.path.exists(f"/proc/{p.pid}/cmdline") and
               sched.WRAP.encode() in open(f"/proc/{p.pid}/cmdline", "rb").read(), 5)
    return p


def stop(p):
    os.kill(p.pid, signal.SIGKILL)
    p.wait()


def test_r3_8_a_wrapper_with_another_executable_is_not_adopted(env, tmp_path):
    copy = tmp_path / "py"
    shutil.copy(os.path.realpath(sys.executable), copy)
    if subprocess.run([str(copy), "-I", "-c", "pass"], stderr=subprocess.DEVNULL).returncode:
        pytest.skip("this Python build cannot run from a copy (it finds its stdlib by path)")
    jid = submit(env, ["true"], hold=True)
    set_row(jid, state="STARTING", gpus="0", cpus="")
    p = forged_wrapper(tmp_path, jid, exe=str(copy))
    try:
        s = env.sched()
        assert env.job(jid)["pid"] != p.pid
        env.run_until(s, lambda: env.job(jid)["state"] in ("PENDING", "DONE"))
        assert env.job(jid)["pid"] != p.pid and alive(p.pid)
    finally:
        stop(p)


def test_r3_8_a_forged_wrapper_of_another_uid_is_not_adopted(env, tmp_path):
    """The row belongs to nobody; the 'wrapper' runs as the test user."""
    jid = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
              hold=True)["id"]
    set_row(jid, state="STARTING", gpus="0", cpus="")
    p = forged_wrapper(tmp_path, jid)
    try:
        sched.Scheduler(system=True)
        r = env.job(jid)
        assert r["pid"] != p.pid and r["state"] != "RUNNING"
        assert alive(p.pid)  # and the daemon did not kill it
    finally:
        stop(p)


def test_d3_2a_a_finished_starting_job_is_not_run_again(env, tmp_path):
    mark = tmp_path / "runs"
    mark.write_text("x\n")  # it ran once, then the daemon died before RUNNING
    jid = submit(env, ["sh", "-c", f"echo x >> {mark}"], hold=True)
    set_row(jid, state="STARTING", gpus="0", cpus="")
    os.makedirs(os.path.dirname(exit_path(jid, 0)), exist_ok=True)
    with open(exit_path(jid, 0), "w") as f:
        json.dump({"rc": 0, "oom": False, "expect_ok": True}, f)
    s = env.sched()
    env.wait_state(s, jid, "DONE", "FAILED", "PENDING", "RUNNING")
    for _ in range(10):
        s.tick()
        time.sleep(0.05)
    assert env.job(jid)["state"] == "DONE" and mark.read_text() == "x\n"


def test_d3_2b_system_mode_wrapper_is_adopted(env, tmp_path, monkeypatch):
    """Round 4: system mode starts each job as a transient service; after a
    crash in the STARTING window the daemon finds it by its unit name
    (tests/fake_systemd.py stands in for systemd)."""
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sleep", "30"])
    r = env.wait_state(s, jid, "RUNNING")
    try:
        set_row(jid, state="STARTING", pid=None, pgid=None, pstart=None, exitf=None)
        s2 = sched.Scheduler(system=True)  # round 6: the unit is looked up off the loop
        env.run_until(s2, lambda: env.job(jid)["state"] != "STARTING")
        assert env.job(jid)["state"] == "RUNNING" and env.job(jid)["pid"] == r["pid"]
    finally:
        sched.kill_session(r["pid"], 2)


# ================================================================ R3-9

def test_r3_9_views_do_not_run_nvidia_smi_topo(env, monkeypatch):
    calls = []
    real = sched.numa_of_gpus
    monkeypatch.setattr(sched, "numa_of_gpus", lambda: calls.append(1) or real())
    sched.TOPO.clear()
    for _ in range(5):
        req(NOBODY, "snapshot")
    assert len(calls) <= 1


# ================================================================ R3-10 and the -I flag

def test_r3_10_wrapper_records_a_fork_error(tmp_path, monkeypatch):
    def no_fork(*a, **k):
        raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
    monkeypatch.setattr(wrap.subprocess, "Popen", no_fork)
    spec = {"exitf": str(tmp_path / "e.exit"), "cwd": str(tmp_path), "log": str(tmp_path / "l")}
    monkeypatch.setattr(wrap.signal, "signal", lambda *a: None)
    wrap.execute(spec, ["true"], {})
    res = json.loads((tmp_path / "e.exit").read_text())
    assert res["rc"] is None and "temporarily unavailable" in res["error"]


def test_wrapper_and_helpers_keep_python_isolated_mode(env, capture_popen):
    s = env.sched()
    submit(env, ["true"])
    s.tick()
    with pytest.raises(Exception, match="captured"):
        s.start_helper(("check", 1), "check", os.getuid(), [], [])
    argvs = [a for a, _ in capture_popen]
    assert argvs and all(a[:3] == [sys.executable, "-I", sched.WRAP] for a in argvs), argvs


# ================================================================ D3-1

def test_d3_1_a_job_lasts_while_its_process_group_lives(env, tmp_path):
    s = env.sched()
    jid = submit(env, ["sh", "-c", "sleep 3 & exit 0"])
    env.wait_state(s, jid, "RUNNING")
    t0 = time.time()
    for _ in range(15):
        s.tick()
        time.sleep(0.1)
    assert env.job(jid)["state"] == "RUNNING"
    env.wait_state(s, jid, "DONE", timeout=15)
    assert time.time() - t0 > 1.0


def test_d3_1_cancel_reaches_the_children_left_behind(env, tmp_path):
    s = env.sched()
    pidf = tmp_path / "child"
    jid = submit(env, ["sh", "-c", f"sleep 60 & echo $! > {pidf}; exit 0"])
    r = env.wait_state(s, jid, "RUNNING")
    assert wait_until(pidf.exists, 5)
    time.sleep(0.5)
    for _ in range(5):
        s.tick()
    child = int(pidf.read_text())
    assert env.job(jid)["state"] == "RUNNING" and alive(child)
    db = store.connect()
    assert ops.cancel(db, ops.local_caller(), jid, grace=2)["state"] == "CANCELLED"
    db.close()
    assert wait_until(lambda: not alive(child), 10)
    assert not gpu.group_alive(r["pgid"])


# ================================================================ D3-3 and D3-10 (adapters)

def test_d3_3_vllm_context_parallel_and_local_data_parallel():
    assert adapters.infer(["vllm", "serve", "m", "-tp", "2", "-pcp", "2"])["gpus"] == 4
    assert adapters.infer(["vllm", "serve", "m", "--prefill-context-parallel-size=2"])["gpus"] == 2
    assert adapters.infer(["vllm", "serve", "m", "-tp", "2", "-dcp", "2"])["gpus"] == 2
    assert adapters.infer(["vllm", "serve", "m", "-tp", "2", "-dp", "4", "-dpl", "2"])["gpus"] == 4


def test_d3_3_vllm_device_ids_are_refused():
    with pytest.raises(adapters.AdapterError, match="--gpu-ids"):
        adapters.infer(["vllm", "serve", "m", "--device-ids", "2,3", "-tp", "2"])


@pytest.mark.parametrize("flag", [["--base-gpu-id", "1"], ["--gpu-id-step", "2"],
                                  ["--nnodes", "2"]])
def test_d3_10_sglang_flags_that_move_or_add_gpus_are_refused(flag):
    with pytest.raises(adapters.AdapterError, match="gpuq"):
        adapters.infer(["python", "-m", "sglang.launch_server", "--model-path", "m", *flag])


def test_d3_10_torchrun_xpu_is_refused():
    with pytest.raises(adapters.AdapterError, match="XPU"):
        adapters.infer(["torchrun", "--nproc-per-node", "xpu", "t.py"])


# ================================================================ D3-4

def test_d3_4_forecast_of_a_long_serial_queue_is_bounded(env):
    env.set_gpus(1, total=95000)
    first = submit(env, ["true"], mem="60G", est="1h")
    db = store.connect()
    store.set_config(db, "max_queued", "100000")
    cols = [r[1] for r in db.execute("PRAGMA table_info(jobs)") if r[1] != "id"]
    c = ",".join(cols)
    db.execute("BEGIN")
    for _ in range(2999):
        db.execute(f"INSERT INTO jobs({c}) SELECT {c} FROM jobs WHERE id=?", (first,))
    db.execute("COMMIT")
    t0 = time.monotonic()
    bars, _ = gantt.forecast(db, gpu.read_gpus(), topo=({}, {}))
    took = time.monotonic() - t0
    db.close()
    assert took < 3.0, took
    assert len([b for b in bars if b["state"] in ("queued", "blocked")]) == 3000
    assert any("not in the forecast" in (b["reason"] or "") for b in bars)


# ================================================================ D3-5

def test_d3_5_prefs_have_one_place_for_client_and_helper(env, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "custom"))
    store.save_prefs(notify_cmd="echo hi")
    canon = os.path.join(os.environ["HOME"], ".config", "gpuq", "prefs.json")
    assert os.path.exists(canon)
    assert wrap.read_prefs()["notify_cmd"] == "echo hi"  # the helper, also with XDG set
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert wrap.read_prefs()["notify_cmd"] == "echo hi"


# ================================================================ D3-6

def test_d3_6_the_prefix_has_no_shell_option():
    assert not any("--shell" in a.option_strings for a in cli.prefix_parser()._actions)
    with pytest.raises(SystemExit):
        cli.prefix_parser().parse_args(["--shell", "echo x"])


# ================================================================ D3-7 (nohup like GNU nohup)

NOHUP_PROBE = ("import os, sys; sys.path.insert(0, {root!r}); from gpuq import proxy; "
               "proxy.nohup_streams(); os.write(1, b'OUT\\n'); os.write(2, b'ERR\\n')")
GNU_PROBE = "import os; os.write(1, b'OUT\\n'); os.write(2, b'ERR\\n')"


def run_nohup(argv, tmp_path, tag, ins, outs, errs, cwd_ok, home_ok):
    base = tmp_path / tag
    cwd, home = base / "cwd", base / "home"
    for d in (cwd, home):
        d.mkdir(parents=True)
    fds, masters, close = {}, {}, []
    for k, kind in ((0, ins), (1, outs), (2, errs)):
        if kind == "tty":
            m, sl = pty.openpty()
            masters[k], fds[k] = m, sl
            close.append(sl)
        elif k == 0:
            fds[k] = open(os.devnull, "rb").fileno()
        else:
            r, w = os.pipe()
            masters[k], fds[k] = r, w
            close.append(w)
    os.chmod(cwd, 0o755 if cwd_ok else 0o555)
    os.chmod(home, 0o755 if home_ok else 0o555)
    e = dict(os.environ, HOME=str(home), LC_ALL="C")
    e.pop("POSIXLY_CORRECT", None)
    p = subprocess.Popen(argv, cwd=cwd, env=e, stdin=fds[0], stdout=fds[1], stderr=fds[2])
    for fd in close:
        os.close(fd)
    rc = p.wait(30)
    got = {}
    for k, m in masters.items():
        data = b""
        while True:
            try:
                chunk = os.read(m, 4096)
            except OSError:
                break
            if not chunk:
                break
            data += chunk
        os.close(m)
        got[k] = data.replace(b"\r\n", b"\n").decode()
    files = {}
    for where, d in (("cwd", cwd), ("home", home)):
        f = d / "nohup.out"
        files[where] = (f.read_text(), oct(f.stat().st_mode & 0o777)) if f.exists() else None
    for d in (cwd, home):
        os.chmod(d, 0o755)
    return rc, got, files


@pytest.mark.parametrize("ins", ["tty", "null"])
@pytest.mark.parametrize("outs", ["tty", "pipe"])
@pytest.mark.parametrize("errs", ["tty", "pipe"])
@pytest.mark.parametrize("where", ["cwd", "home", "none"])
def test_d3_7_nohup_matches_gnu_nohup(tmp_path, ins, outs, errs, where):
    if where != "cwd" and outs != "tty":
        pytest.skip("the fallback matters only when stdout is a terminal")
    ok = dict(cwd=(True, True), home=(False, True), none=(False, False))[where]
    gnu = run_nohup(["nohup", sys.executable, "-c", GNU_PROBE], tmp_path, "gnu", ins, outs,
                    errs, *ok)
    ours = run_nohup([sys.executable, "-c", NOHUP_PROBE.format(root=ROOT)], tmp_path, "gpuq",
                     ins, outs, errs, *ok)
    g = json.loads(json.dumps(gnu).replace(str(tmp_path / "gnu"), "T"))
    o = json.loads(json.dumps(ours).replace(str(tmp_path / "gpuq"), "T"))
    assert o == g


# ================================================================ D3-8

def test_d3_8_a_stalled_output_pipe_does_not_stop_signal_forwarding(env, tmp_path):
    with daemon(env):
        r, w = os.pipe()
        e = dict(os.environ, PYTHONPATH=ROOT, GPUQ_QUIET="1")
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "bin", "gpuq"), "--mem", "1G",
                              "--cores", "0", "sh", "-c",
                              "head -c 3000000 /dev/zero; sleep 60"],
                             stdout=w, stderr=subprocess.DEVNULL, env=e, cwd=str(tmp_path),
                             start_new_session=True)
        os.close(w)
        try:
            assert wait_until(lambda: env.dump() and env.dump()[-1][2] == "RUNNING", 15)
            jid = env.dump()[-1][0]
            time.sleep(3)  # the proxy has filled the pipe by now
            os.kill(p.pid, signal.SIGTERM)
            # forwarded to the command (round 4: `kill $!` reaches the command's
            # process only, as in a shell; its `sleep` may live on)
            assert wait_until(lambda: f"SIGNAL id={jid}" in env.events(), 8), env.events()
        finally:
            if env.job(jid)["pid"]:
                sched.kill_session(env.job(jid)["pid"], 2)
            try:
                os.kill(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(10)
            os.close(r)


# ================================================================ D3-9

def test_d3_9_nvidia_smi_is_never_found_through_path(tmp_path, monkeypatch):
    fake = tmp_path / "nvidia-smi"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.delenv("GPUQ_NVSMI", raising=False)
    assert gpu.nvsmi() != str(fake) and os.path.isabs(gpu.nvsmi())
    monkeypatch.setenv("GPUQ_NVSMI", "nvidia-smi")
    with pytest.raises(ValueError, match="absolute"):
        gpu.nvsmi()
    monkeypatch.setenv("GPUQ_NVSMI", str(fake))
    assert gpu.nvsmi() == str(fake)


# ================================================================ N6 latency

def test_n6_latency_of_another_user_during_a_flood(env, monkeypatch):
    from test_security_r2 import HAMMER, struct_pid
    path = str(env.tmp / "flood.sock")
    hammers = []
    real_peer = api.peer_uid
    monkeypatch.setattr(api, "peer_uid", lambda c: 9999 if struct_pid(c) in
                        {h.pid for h in hammers} else real_peer(c))
    srv = api.start_socket(path, None)
    try:
        hammers += [subprocess.Popen([sys.executable, "-c", HAMMER, path, "6"])
                    for _ in range(6)]
        time.sleep(1)
        lat = []
        for _ in range(10):
            t0 = time.monotonic()
            api.rpc("whoami", {}, path)
            lat.append(time.monotonic() - t0)
            time.sleep(0.2)
        assert max(lat) < 2.0 and sorted(lat)[5] < 0.5, lat
    finally:
        for h in hammers:
            h.wait(20)
        srv.close() if hasattr(srv, "close") else None
