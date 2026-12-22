"""Regression tests for round 5: the round-5 security review (R5-1 to
R5-8) and the maintainer's decisions (a queue cap, now 1000 waiting jobs per user, one
request schema for every operation). No real GPU, no root; system mode uses
tests/fake_systemd.py; processes are killed by explicit PID only."""
import json
import os
import subprocess
import sys
import time

import pytest

from gpuq import api, gpu, ops, sched, store

try:  # round 5 (the tests also run against the code from before it)
    from gpuq import schema
except ImportError:
    schema = None
from test_review_r3 import set_row, submit
from test_review_r4 import fake_calls, kill_all, procs_with
from test_security_r2 import DAEMON_UID, NOBODY, req, wait_until

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def held(uid, n, **kw):
    return [req(uid, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True,
                **kw)["id"] for _ in range(n)]


def raw(uid, op, args):
    """One request through the daemon's own parser; return the answer."""
    line = json.dumps({"op": op, "args": args}).encode() + b"\n"
    return json.loads(api.handle_request(line, uid))


# ================================================================ rule: queue cap

def test_queue_cap_is_1000_waiting_jobs_per_user(env):
    held(NOBODY, 1)
    db = store.connect()
    cols = ",".join(r[1] for r in db.execute("PRAGMA table_info(jobs)") if r[1] != "id")
    for _ in range(999):
        db.execute(f"INSERT INTO jobs({cols}) SELECT {cols} FROM jobs WHERE id=1")
    with pytest.raises(ops.UserError) as e:
        held(NOBODY, 1)
    assert str(e.value) == ("queue full: you have 1000 jobs waiting (limit 1000); cancel some "
                            "or wait")
    held(DAEMON_UID, 1)  # another user is not affected


def test_queue_cap_counts_trigger_waits_and_not_running_jobs(env, tmp_path):
    db = store.connect()
    store.set_config(db, "max_queued", "3")
    db.close()
    s = env.sched()
    run = submit(env, ["sleep", "1234.51"])
    try:
        env.wait_state(s, run, "RUNNING")
        submit(env, ["true"], when_file=str(tmp_path / "never"))  # waits for a trigger
        submit(env, ["true"], hold=True)
        submit(env, ["true"], hold=True)  # 3 waiting; the running one is not counted
        with pytest.raises(ops.UserError, match="queue full: you have 3 jobs waiting"):
            submit(env, ["true"], hold=True)
    finally:
        kill_all("1234.51")


def test_queue_cap_is_set_by_operators_only(env):
    with pytest.raises(ops.UserError, match="operator"):
        req(NOBODY, "set_config", caps={"max_queued": 500})


def test_a_plan_is_checked_against_the_cap_as_a_whole(env, tmp_path):
    db = store.connect()
    store.set_config(db, "max_queued", "10")
    db.close()
    for _ in range(8):
        submit(env, ["true"], hold=True)
    plan = tmp_path / "p.toml"
    plan.write_text("".join(f'[[job]]\ncmd = "true"\nname = "j{k}"\nhold = true\n'
                            for k in range(3)))
    before = len(env.dump())
    with pytest.raises(ops.UserError, match="queue full: you have 8 jobs waiting and this "
                                            "plan adds 3"):
        api.submit_plan(str(plan))
    assert len(env.dump()) == before  # all or nothing
    plan.write_text('[[job]]\ncmd = "true"\nname = "a"\nhold = true\n'
                    '[[job]]\ncmd = "true"\nafter = ["a"]\nhold = true\n')
    out = api.submit_plan(str(plan))
    assert len(out) == 2
    assert json.loads(env.job(out[1][0])["after_ok"]) == [out[0][0]]


def test_a_plan_that_fails_halfway_leaves_nothing(env, tmp_path):
    plan = tmp_path / "p.toml"
    plan.write_text('[[job]]\ncmd = "true"\nhold = true\n'
                    '[[job]]\ncmd = "true"\nmode = "bogus"\n')
    with pytest.raises(ops.UserError, match="mode"):
        api.submit_plan(str(plan))
    assert env.dump() == []
    assert not os.listdir(os.path.join(store.user_base(os.getuid()), "specs")) \
        if os.path.isdir(os.path.join(store.user_base(os.getuid()), "specs")) else True


# ================================================================ rule: one request schema

def test_unknown_fields_are_refused_in_every_op():
    for op in schema.OPS:
        a = raw(NOBODY, op, {"no_such_field": 1})
        assert not a["ok"] and "unknown argument" in a["error"], (op, a)


def test_dependency_lists_are_capped_and_deduplicated(env):
    a = held(NOBODY, 1)[0]
    jid = req(NOBODY, "submit", cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
              hold=True, after_any=[a] * 64)["id"]
    assert json.loads(env.job(jid)["after_any"]) == [a]
    r = raw(NOBODY, "submit", dict(cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
                                   hold=True, after_any=list(range(1, 66))))
    assert not r["ok"] and "at most 64" in r["error"]


def test_r5_1_a_huge_dependency_list_is_refused_fast(env):
    """PoC: after_any = [C] * 300000 + [H] (900 KB) was stored whole."""
    h = held(NOBODY, 1)[0]
    t0 = time.monotonic()
    r = raw(NOBODY, "submit", dict(cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0,
                                   hold=True, after_any=[h] * 300000))
    assert not r["ok"] and time.monotonic() - t0 < 2, r
    assert len(env.dump()) == 1


def test_other_ops_take_at_most_64_kib():
    r = raw(NOBODY, "set_config", {"cores": "1" * 70000})
    assert not r["ok"] and ("64 KiB" in r["error"] or "at most" in r["error"]), r
    r = raw(NOBODY, "submit", {"cmd": ["true"], "env": {"X": "y" * 300000}, "cwd": "/tmp"})
    assert not r["ok"] and "256 KiB" in r["error"], r


def test_per_user_bytes_count_every_stored_byte(env):
    jid = held(NOBODY, 1)[0]
    db = store.connect()
    before = ops.user_bytes(db, NOBODY)
    # within the column bounds of round 6 (store.BOUNDS)
    db.execute("UPDATE jobs SET after_any=?, pubname=? WHERE id=?",
               (json.dumps([jid] * 500), "p" * 500, jid))
    after = ops.user_bytes(db, NOBODY)
    db.close()
    assert after - before >= len(json.dumps([jid] * 500)) + 500 - 10


BIG = {
    "str": "x" * (300 << 10), "list": list(range(100000)), "int": 1 << 70, "neg": -(1 << 70),
    "float": 1e308, "dict": {f"k{i}": "v" for i in range(5000)}, "nested": [[[[]]]] * 1000,
    "bool": True, "none": None,
}


def test_fuzz_every_op_with_oversized_values_of_every_field(env):
    """Every field of every op, given each oversized value: the daemon answers
    with a plain error (never an internal error), stores nothing outside its
    caps, and stays fast."""
    jid = held(NOBODY, 1)[0]
    base = {"submit": dict(cmd=["true"], env={}, cwd="/tmp", mem="1G", cores=0, hold=True),
            "submit_many": dict(jobs=[dict(cmd=["true"], cwd="/tmp", hold=True)], env={})}
    n0 = len(env.dump())
    for op, (spec, _) in schema.OPS.items():
        for field in spec:
            for kind, value in BIG.items():
                args = dict(base.get(op, {"id": jid} if "id" in spec else {}))
                args[field] = value
                t0 = time.monotonic()
                a = raw(NOBODY, op, args)
                took = time.monotonic() - t0
                assert a.get("error") != "internal error", (op, field, kind)
                assert took < 2, (op, field, kind, took)
                if a["ok"] and op in ("submit", "submit_many"):
                    # accepted: then it is within every cap
                    for row in env.dump()[n0:]:
                        j = env.job(row[0])
                        assert sum(len(str(v)) for v in j.values() if v) < 300 << 10
    # the jobs view of another user stays small
    db = store.connect()
    view = ops.jobs(db, ops.Caller(DAEMON_UID, "daemon", False), all=True)
    db.close()
    assert len(json.dumps(view)) < 2 << 20


# ================================================================ R5-2

CG = "0::/user.slice/user-{uid}.slice/{mid}gpuq-{tag}-{jid}-{att}.service{tail}\n"


def fake_cgroup(monkeypatch, text):
    # round 8: every /proc read goes through gpuq/osread.py (bytes)
    from gpuq import osread
    real = osread.read_bytes

    def fake(path, *a, **k):
        if str(path).endswith("/cgroup") and str(path).startswith("/proc/"):
            return text.encode()
        return real(path, *a, **k)
    monkeypatch.setattr(osread, "read_bytes", fake)


@pytest.mark.parametrize("mid,tail,ok", [
    ("", "", True), ("", "/payload", True),
    ("user@1001.service/app.slice/", "", False),     # systemd-run --user (PoC)
    ("user@1001.service/", "", False), ("x/", "", False)])
def test_r5_2_only_the_exact_unit_path_counts(monkeypatch, mid, tail, ok):
    fake_cgroup(monkeypatch, CG.format(uid=1001, mid=mid, tag="0123abcd", jid=1, att=0,
                                       tail=tail))
    got = gpu.unit_job(12345)
    assert (got == (1001, "0123abcd", 1, 0)) if ok else (got is None or got[2] != 1), got


def test_r5_2_the_poc_path_is_not_a_job(monkeypatch):
    """The cgroup of `systemd-run --user --unit=gpuq-job-1-0.service`, as the
    PoC printed it (round-4 unit names)."""
    fake_cgroup(monkeypatch, "0::/user.slice/user-1001.slice/user@1001.service/app.slice/"
                             "gpuq-job-1-0.service\n")
    assert gpu.unit_job(12345) in (None,)


def test_r5_2_owner_uid_attempt_and_tag_must_match_the_row(monkeypatch):
    job = {"id": 1, "uid": 1001, "attempt": 0, "pid": 999999}
    gpus = {0: {"apps": [(12345, 60000)]}}
    for uid, tag, att, want in ((1001, "0123abcd", 0, 1), (1002, "0123abcd", 0, None),
                                (1001, "0123abcd", 1, None), (1001, "ffffffff", 0, None)):
        fake_cgroup(monkeypatch, CG.format(uid=uid, mid="", tag=tag, jid=1, att=att, tail=""))
        monkeypatch.setattr(gpu, "stat_or_none", lambda pid: None)
        assert sched.owner_map(gpus, [job], "0123abcd").get(12345) == want, (uid, tag, att)
    # private mode: no unit match at all
    fake_cgroup(monkeypatch, CG.format(uid=1001, mid="", tag="0123abcd", jid=1, att=0, tail=""))
    assert sched.owner_map(gpus, [job], None).get(12345) is None


# ================================================================ R5-3 and R5-8

def sd(env, name, text=None):
    p = env.tmp / "sd" / name
    p.parent.mkdir(exist_ok=True)
    if text is None:
        p.unlink(missing_ok=True)
    else:
        p.write_text(text)


def test_r5_3_a_late_unit_start_never_runs_the_job_twice(env, tmp_path, monkeypatch):
    """PoC: systemd-run times out, PID 1 starts the unit later; the old
    daemon requeued the job and both copies ran."""
    monkeypatch.setattr(sched, "LAUNCH_TIMEOUT", 1.0)
    sd(env, "delay", "3")
    side = tmp_path / "side"
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sh", "-c", f"echo ran >> {side}; sleep 2"])
    try:
        end = time.time() + 6
        while time.time() < end:  # the timeout passes, the late start comes
            s.tick()
            time.sleep(0.1)
        sd(env, "delay")
        env.wait_state(s, jid, "DONE", "FAILED", timeout=30)
        time.sleep(1)
        lines = side.read_text().count("ran") if side.exists() else 0
        assert lines == 1, (lines, env.events())
        assert not os.listdir(os.path.join(store.home(), "launch"))
    finally:
        kill_all("echo ran >>")


def test_r5_3_no_requeue_while_the_service_manager_does_not_answer(env, tmp_path):
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sleep", "1234.53"])
    try:
        r = env.wait_state(s, jid, "RUNNING")
        set_row(jid, state="STARTING", pid=None, pgid=None, pstart=None, exitf=None)
        sd(env, "show_fail", "1")  # systemctl show fails (a D-Bus timeout)
        s2 = sched.Scheduler(system=True)
        for _ in range(30):
            s2.tick()
            time.sleep(0.05)
        j = env.job(jid)
        assert j["state"] == "STARTING" and j["attempt"] == 0, (j["state"], env.events())
        sd(env, "show_fail")
        env.run_until(s2, lambda: env.job(jid)["state"] == "RUNNING")
        assert env.job(jid)["pid"] == r["pid"] and len(procs_with("1234.53")) == 1
    finally:
        sd(env, "show_fail")
        kill_all("1234.53")


def test_r5_3_orphan_units_and_launch_files_are_swept(env, tmp_path):
    s = sched.Scheduler(system=True)
    tag = store.unit_tag(store.connect())
    folder = os.path.join(store.home(), "launch")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "77.0.json"), "w") as f:
        f.write("{}")
    run = str(env.tmp / "bin" / "systemd-run")
    subprocess.run([run, f"--unit=gpuq-{tag}-77-0.service", f"--slice=user-{os.getuid()}.slice",
                    "--", "/bin/sleep", "1234.54"], check=True, timeout=10)
    try:
        assert wait_until(lambda: procs_with("1234.54"), 5)
        s.last_sweep = 0.0
        env.run_until(s, lambda: "ORPHAN_UNIT" in env.events())
        assert wait_until(lambda: not procs_with("1234.54"), 5)
        assert not os.listdir(folder)
        assert "ORPHAN_UNIT" in env.events()
    finally:
        kill_all("1234.54")


def test_r5_8_systemd_run_does_not_hold_the_loop(env, monkeypatch):
    sd(env, "delay", "3")
    s = sched.Scheduler(system=True)
    jid = submit(env, ["true"])
    try:
        slowest = 0.0
        for _ in range(10):
            t0 = time.monotonic()
            s.tick()
            slowest = max(slowest, time.monotonic() - t0)
            time.sleep(0.05)
        assert slowest < 1.5, slowest
    finally:
        sd(env, "delay")
    env.wait_state(s, jid, "DONE", timeout=30)


IGNORE_TERM = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(1234.58)"


def test_r5_8_stopping_a_unit_does_not_poll_systemctl(env):
    """A unit whose main process ignores SIGTERM: kill_unit waits out the
    grace time on a pidfd, not with a systemctl call every 0.1 s."""
    sched.Scheduler(system=True)
    unit = f"gpuq-{store.get_config(store.connect(), 'unit_tag') or 'x'}-88-0.service"
    run = str(env.tmp / "bin" / "systemd-run")
    subprocess.run([run, f"--unit={unit}", f"--slice=user-{os.getuid()}.slice", "--",
                    sys.executable, "-c", IGNORE_TERM], check=True, timeout=10)
    try:
        assert wait_until(lambda: procs_with("1234.58"), 5)
        n0 = len(fake_calls(env))
        assert sched.kill_unit(unit, 2, os.getuid())
        shows = [c for c in fake_calls(env)[n0:] if "show" in c["argv"]]
        assert len(shows) <= 2, len(shows)
        assert wait_until(lambda: not procs_with("1234.58"), 5)  # SIGKILL after the grace
    finally:
        kill_all("1234.58")


# ================================================================ L-D5-1 and L-D5-3

def test_l_d5_1_a_systemd_fault_fails_the_job_with_its_message(env, monkeypatch):
    monkeypatch.setenv("GPUQ_LAUNCH_BACKOFF", "0")
    sd(env, "run_fail", "Unknown assignment: KeyringMode=bogus")
    s = sched.Scheduler(system=True)
    jid = submit(env, ["true"])
    try:
        r = env.wait_state(s, jid, "FAILED", timeout=20)
    finally:
        sd(env, "run_fail")
    assert "Unknown assignment" in r["reason"], r["reason"]


def test_l_d5_1_a_shortage_still_waits_without_limit(env, monkeypatch):
    monkeypatch.setenv("GPUQ_LAUNCH_BACKOFF", "0")
    sd(env, "run_fail", "Failed to fork: Resource temporarily unavailable")
    s = sched.Scheduler(system=True)
    jid = submit(env, ["true"])
    try:
        env.run_until(s, lambda: env.events().count("LAUNCH_RETRY") >= 6, timeout=20)
        assert env.job(jid)["state"] in ("PENDING", "ADMITTED", "STARTING")
    finally:
        sd(env, "run_fail")
    assert env.wait_state(s, jid, "DONE", timeout=20)["state"] == "DONE"


def test_l_d5_3_a_slow_service_manager_does_not_hold_the_loop(env):
    s = sched.Scheduler(system=True)
    tag = s.tag
    run = str(env.tmp / "bin" / "systemd-run")
    subprocess.run([run, f"--unit=gpuq-{tag}-79-0.service", f"--slice=user-{os.getuid()}.slice",
                    "--", "/bin/sleep", "1234.59"], check=True, timeout=10)
    sd(env, "list_delay", "2")
    try:
        s.last_sweep = 0.0
        slowest, end = 0.0, time.time() + 15
        while time.time() < end and "ORPHAN_UNIT" not in env.events():
            t0 = time.monotonic()
            s.tick()
            slowest = max(slowest, time.monotonic() - t0)
            time.sleep(0.05)
        assert "ORPHAN_UNIT" in env.events()  # the sweep ran
        assert slowest < 1.0, slowest         # without holding a tick
    finally:
        sd(env, "list_delay")
        kill_all("1234.59")


# ================================================================ R5-4

def test_r5_4_a_new_command_name_does_not_restart_the_barrier(env, monkeypatch):
    monkeypatch.setenv("GPUQ_STARVE", "0")
    monkeypatch.setenv("GPUQ_BARRIER_MAX", "3600")
    env.set_gpus(1, total=95000)
    s = env.sched()
    run = submit(env, ["sleep", "1234.55"], mem="80G")
    try:
        r = env.wait_state(s, run, "RUNNING")
        env.set_app(0, r["pid"], 80000)
        big = submit(env, ["python3", "hog_a.py"], mem="50G")
        set_row(big, submit_ts=time.time() - 7200)
        small = submit(env, ["true"], mem="1G")
        env.wait_state(s, small, "DONE")  # released after GPUQ_BARRIER_MAX
        ops.cancel(store.connect(), ops.local_caller(), big)
        submit(env, ["python3", "hog_b.py"], mem="50G")  # the same work, renamed
        small2 = submit(env, ["true"], mem="1G")
        assert env.wait_state(s, small2, "DONE")["state"] == "DONE"
    finally:
        kill_all("1234.55")


# ================================================================ R5-5

def test_r5_5_after_only_on_your_own_jobs(env):
    theirs = held(DAEMON_UID, 1)[0]
    with pytest.raises(ops.UserError, match="not yours"):
        held(NOBODY, 1, after_any=[theirs])
    with pytest.raises(ops.UserError, match="not yours"):
        held(NOBODY, 1, after=[theirs])
    mine = held(NOBODY, 1)[0]
    held(NOBODY, 1, after=[mine])
    db = store.connect()  # an operator may
    ops.submit(db, ops.Caller(NOBODY, "nobody", True), ["true"], {}, "/tmp", mem="1G",
               cores=0, hold=True, after=[theirs])
    db.close()


# ================================================================ R5-6

def test_r5_6_a_unit_in_another_slice_is_neither_adopted_nor_killed(env):
    jid = submit(env, ["true"], hold=True)
    set_row(jid, state="STARTING", gpus="0", cpus="")
    s = sched.Scheduler(system=True)
    tag = s.tag
    unit = f"gpuq-{tag}-{jid}-0.service"
    run = str(env.tmp / "bin" / "systemd-run")
    other = os.getuid() + 1
    subprocess.run([run, f"--unit={unit}", f"--slice=user-{other}.slice", "--", "/bin/sleep",
                    "1234.56"], check=True, timeout=10)
    try:
        assert wait_until(lambda: procs_with("1234.56"), 5)
        s2 = sched.Scheduler(system=True)
        assert env.job(jid)["state"] != "RUNNING"
        assert not sched.kill_unit(unit, 1, os.getuid())
        assert procs_with("1234.56")
        assert s2.unit({"id": jid, "attempt": 0}) == unit
    finally:
        kill_all("1234.56")


def test_r5_6_unit_names_carry_a_per_install_tag(env):
    s = sched.Scheduler(system=True)
    assert len(s.tag) == 8 and int(s.tag, 16) >= 0
    assert sched.unit_name(5, 1, s.tag) == f"gpuq-{s.tag}-5-1.service"


# ================================================================ R5-7

def test_r5_7_the_unit_keeps_the_private_session_keyring(env):
    """KeyringMode=shared would link the user keyring of User= into the job's
    session keyring; with no User= that is root's (systemd.exec(5)). The
    default for system services (private) is kept on purpose. Guard."""
    s = sched.Scheduler(system=True)
    jid = submit(env, ["true"])
    env.wait_state(s, jid, "DONE")
    runs = [c["argv"] for c in fake_calls(env) if c["argv"][0].endswith("systemd-run")]
    assert runs and not [a for a in runs[-1] if a.startswith("KeyringMode")]
