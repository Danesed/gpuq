"""Regression tests for round 6: the round-6 security review (R6-1 to
R6-8) and the second round-6 review (its IDs are called D6-1 to D6-6
here: D6-1 = its R6-2, D6-2 = R6-3, D6-3 = R6-4, D6-4 = R6-5, D6-5 = R6-6,
D6-6 = R6-7; its R6-1 and R6-8 are the first review's R6-1 and R6-3). Each test fails on
the code from before round 6. No real GPU, no root; system mode uses
tests/fake_systemd.py; processes are killed by explicit PID only."""
import json
import os
import sqlite3
import stat
import subprocess
import time

import pytest

from gpuq import adapters, api, gpu, ops, sched, store
from test_review_r3 import set_row, submit
from test_review_r4 import fake_calls, kill_all, procs_with
from test_review_r5 import CG, fake_cgroup, held, raw, sd
from test_security_r2 import NOBODY, req, wait_until

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ME = os.getuid()


def admin_caps(**caps):
    db = store.connect()
    try:
        ops.set_config(db, ops.Caller(0, "root", True), caps=caps)
    finally:
        db.close()


# ================================================================ R6-1

def write_prefs(env, **prefs):
    d = env.tmp / "home" / ".config" / "gpuq"
    d.mkdir(parents=True, exist_ok=True)
    (d / "prefs.json").write_text(json.dumps(prefs))


HOOK = ("p=$$; while [ \"$p\" -gt 1 ]; do echo $p; "
        "p=$(awk '/^PPid/{{print $2}}' /proc/$p/status); done > {anc}; "
        "sleep 1234.61 & echo started > {flag}")


def test_r6_1_the_notify_hook_runs_in_a_user_unit_and_dies_with_it(env, tmp_path):
    """Both reviews' reproductions (`sleep ... &` in the hook): the hook
    ran in gpuq.service (a child of the daemon) and its background process
    outlived the helper. Now it runs in a transient unit in the user's slice
    (the fake emulates the unit's cgroup by its session) and dies with it."""
    anc, flag = tmp_path / "ancestry", tmp_path / "hook_ran"
    write_prefs(env, notify_cmd=HOOK.format(anc=anc, flag=flag))
    s = sched.Scheduler(system=True)
    jid = submit(env, ["true"])
    try:
        env.wait_state(s, jid, "DONE", timeout=30)
        env.run_until(s, lambda: flag.exists() and not s.helpers and not s.notes, timeout=30)
        assert os.getpid() not in [int(x) for x in anc.read_text().split()], \
            "the hook is a descendant of the daemon (it runs in gpuq.service)"
        assert wait_until(lambda: not procs_with("1234.61"), 5), \
            "the hook's background process outlived the helper"
        runs = [c["argv"] for c in fake_calls(env) if c["argv"][0].endswith("systemd-run")
                and any(a.endswith(f"-notify-{ME}.service") for a in c["argv"])]
        assert runs, "the notify helper did not run as a transient unit"
        argv = runs[0]
        assert f"--slice=user-{ME}.slice" in argv and "RuntimeMaxSec=90" in argv
        assert f"--unit=gpuq-{s.tag}-notify-{ME}.service" in argv  # one per user
    finally:
        kill_all("1234.61")


def test_r6_1_every_helper_is_a_user_unit_with_limits_conf(env, monkeypatch):
    """read-exit, check and notify: none runs in gpuq.service; each gets the
    owner's limits.conf (drop_info with_limits)."""
    seen = []
    real = sched.drop_info

    def spy(uid, with_limits=False):
        seen.append(with_limits)
        return real(uid, with_limits)
    monkeypatch.setattr(sched, "drop_info", spy)
    s = sched.Scheduler(system=True)
    seen.clear()
    jid = submit(env, ["true"])
    trig = submit(env, ["true"], when_file=str(env.tmp / "never"))
    env.wait_state(s, jid, "DONE", timeout=30)
    end = time.time() + 3
    while time.time() < end:  # the trigger check and the notification
        s.tick()
        time.sleep(0.05)
    names = [a for c in fake_calls(env) if c["argv"][0].endswith("systemd-run")
             for a in c["argv"] if a.startswith("--unit=")]
    assert any(n.endswith((f"-read-exit-{ME}.service", f"-recover-{ME}.service"))
               for n in names), names  # the exit file (a quick job may end before adoption)
    assert any(n.endswith(f"-check-{ME}.service") for n in names), names
    assert seen and all(seen), seen  # launch and every helper: with_limits=True
    assert env.job(trig)["state"] == "PENDING"


def test_r6_1_the_daemon_unit_leaves_no_user_process_behind():
    """KillMode=process let a hook's processes outlive the daemon; and the
    daemon no longer needs to become a user itself."""
    text = open(os.path.join(ROOT, "systemd", "gpuq.service")).read()
    kv = dict(ln.split("=", 1) for ln in text.splitlines()
              if "=" in ln and not ln.startswith("#"))
    assert kv.get("KillMode", "control-group") in ("control-group", "mixed"), kv.get("KillMode")
    caps = kv["CapabilityBoundingSet"].split()
    assert "CAP_SETUID" not in caps and "CAP_SETGID" not in caps, caps


# ================================================================ R6-2

def bad_value(table, col, decl):
    n = store.BOUNDS[table].get(col) if hasattr(store, "BOUNDS") else None
    if decl.upper() in ("TEXT", "BLOB", ""):
        assert n is not None, f"{table}.{col} has no bound"
        return "é" * (n // 2 + 1)  # n + 2 bytes, n // 2 + 1 characters
    return "x" * 100  # a text in a number column


def test_r6_2_every_stored_column_has_a_bound_enforced_at_write_time(env):
    """Walk the database schema: every column of every table refuses, by
    itself (an INSERT or an UPDATE of any code path), a value over its
    bound."""
    jid = held(ME, 1)[0]
    db = store.connect()
    db.execute("INSERT OR REPLACE INTO barriers(uid, key, start) VALUES(?, '', 1)", (ME,))
    store.set_config(db, "keep_days", "30")
    store.event(db, "CONFIG", 0, by="root", uid=0, x=1)
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                       "AND name NOT LIKE 'sqlite_%'")]
    assert set(tables) == {"jobs", "config", "events", "barriers"}, tables
    checked = 0
    for t in tables:
        cols = list(db.execute(f"PRAGMA table_info({t})"))
        row = dict(db.execute(f"SELECT rowid AS _r, * FROM {t} LIMIT 1").fetchone())
        for _, col, decl, *_ in cols:
            if col in ("id", "n") or (t == "config" and col == "key") or \
                    (t == "barriers" and col in ("uid", "key")):
                pass  # keys: checked by the INSERT below only
            else:
                with pytest.raises(sqlite3.IntegrityError):
                    db.execute(f"UPDATE {t} SET {col}=? WHERE rowid=?",
                               (bad_value(t, col, decl), row["_r"]))
            vals = {c: row[c] for _, c, *_ in cols}
            vals[col] = bad_value(t, col, decl)
            for k in ("id", "n"):
                if k in vals and col != k:
                    vals[k] = None
            if t == "config" and col != "key":
                vals["key"] = "other"
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(f"INSERT INTO {t}({','.join(vals)}) VALUES({','.join('?' * len(vals))})",
                           list(vals.values()))
            checked += 1
    assert checked >= 50, checked
    db.close()
    assert env.job(jid)["state"] == "HELD"


def test_r6_2_the_command_key_is_capped(env):
    long = "a" * 100000 + ".sh"
    jid = req(NOBODY, "submit", cmd=["true", long], env={}, cwd="/tmp", mem="1G", cores=0,
              hold=True)["id"]
    r = env.job(jid)
    assert len(r["key"].encode()) <= 255, len(r["key"])
    assert len(r["pubname"].encode()) <= 512 and len(r["name"].encode()) <= 512


def test_r6_2_derived_values_are_bounded(env):
    """The stored command (non-ASCII arguments take 6 bytes a character in
    JSON) and the paths joined to the folder."""
    jid = req(NOBODY, "submit", cmd=["true"] + ["é" * 300] * 40, env={}, cwd="/tmp",
              mem="1G", cores=0, hold=True)["id"]
    assert len(env.job(jid)["cmd"].encode()) <= 8192, len(env.job(jid)["cmd"])
    cwd = "/" + "d" * 4000
    for field in ("log", "when_file"):
        with pytest.raises(ops.UserError):
            req(NOBODY, "submit", cmd=["true"], env={}, cwd=cwd, mem="1G", cores=0, hold=True,
                **{field: "f" * 200})


def test_r6_2_learning_runs_before_the_write_lock(env, monkeypatch):
    """PoC: learn() ran inside submit_many's BEGIN IMMEDIATE, so one plan
    held the write lock for 45 s."""
    inside = []
    real = ops.learn

    def spy(db, key, uid):
        inside.append(db.in_transaction)
        return real(db, key, uid)
    monkeypatch.setattr(ops, "learn", spy)
    req(NOBODY, "submit_many", jobs=[dict(cmd=["true"], cwd="/tmp", mem="1G", cores=0,
                                          hold=True)] * 3, env={})
    assert inside and not any(inside), inside


def test_r6_2_learning_uses_an_index_on_uid_key_state(env):
    db = store.connect()
    plan = " ".join(r[3] for r in db.execute(
        "EXPLAIN QUERY PLAN SELECT peak_mb FROM jobs WHERE state='DONE' AND key=? AND uid=? "
        "AND start_ts IS NOT NULL ORDER BY id DESC LIMIT 5", ("k", 1)))
    db.close()
    assert "jobs_learn" in plan, plan


def test_r6_2_a_refused_plan_cannot_be_sent_again_for_free(env, monkeypatch):
    monkeypatch.setattr(ops, "PLAN_BURST", 250.0, raising=False)
    monkeypatch.setattr(ops, "PLAN_RATE", 0.0, raising=False)
    monkeypatch.setattr(ops, "_plan_budget", {}, raising=False)
    plan = [dict(cmd=["true"], cwd="/tmp", mem="1G", cores=0, hold=True)] * 99 + \
        [dict(cmd=["true"], cwd="relative", mem="1G", cores=0, hold=True)]
    errors = []
    for _ in range(4):
        a = raw(NOBODY, "submit_many", {"jobs": plan, "env": {}})
        assert not a["ok"]
        errors.append(a["error"])
    assert "absolute" in errors[0]
    assert "too many of your plans were refused" in errors[-1], errors
    # another user is not affected
    assert "absolute" in raw(ME, "submit_many", {"jobs": plan, "env": {}})["error"]


# ================================================================ R6-3

def test_r6_3_one_users_events_never_push_out_another_users(env):
    """PoC: 101 000 set_job calls erased every other user's history and
    the operators' CONFIG events. Now each uid keeps its own last
    max_events events; CONFIG events are never trimmed."""
    db = store.connect()
    store.set_config(db, "max_events", "100")
    db.close()
    admin_caps(max_rows=5000)                      # a CONFIG event by an operator
    victim = held(ME, 1)[0]
    req(ME, "cancel", id=victim)
    victim_events = [e for e in env.events().splitlines() if f"id={victim} " in e + " "]
    attacker = held(NOBODY, 1)[0]
    db = store.connect()
    for _ in range(1500):
        ops.set_job(db, ops.Caller(NOBODY, "nobody", False), attacker, mode="reserved")
    n_att = db.execute("SELECT COUNT(*) FROM events WHERE job=?", (attacker,)).fetchone()[0]
    db.close()
    sched.Scheduler(system=False).prune()
    text = env.events()
    for e in victim_events:
        assert e in text, e
    assert "CONFIG" in text
    assert n_att <= 100 + 64, n_att
    db = store.connect()
    n_after = db.execute("SELECT COUNT(*) FROM events WHERE job=?", (attacker,)).fetchone()[0]
    db.close()
    assert n_after <= 100, n_after


def test_r6_3_a_set_job_that_changes_nothing_writes_no_event_and_events_are_counted(env):
    jid = held(NOBODY, 1)[0]
    db = store.connect()
    before = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    b0 = ops.user_bytes(db, NOBODY)
    db.close()
    req(NOBODY, "set_job", id=jid)
    req(NOBODY, "set_job", id=jid, mode="reserved")
    db = store.connect()
    after = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    b1 = ops.user_bytes(db, NOBODY)
    db.close()
    assert after == before + 1
    assert b1 > b0  # the event counts in the user's share


# ================================================================ R6-4

def test_r6_4_a_cancel_names_who_asked(env):
    jid = held(NOBODY, 1)[0]
    req(0, "cancel", id=jid)  # root: an operator
    line = [e for e in env.events().splitlines() if " CANCEL " in e][-1]
    assert "by=root" in line, line


# ================================================================ R6-5

def test_r6_5_an_oom_retry_does_not_go_over_the_queue_cap(env):
    admin_caps(max_queued=2)
    jid = submit(env, ["true"], retry_oom=True, hold=True)
    set_row(jid, state="RUNNING", pid=999999, pstart="1", gpus="0", attempt=0)
    held(ME, 2)  # the user is at the cap; the running job does not count
    s = sched.Scheduler(system=False)
    s.finish(env.job(jid), {"rc": 1, "oom": True, "expect_ok": True})
    r = env.job(jid)
    db = store.connect()
    waiting = db.execute("SELECT COUNT(*) FROM jobs WHERE uid=? AND state IN "
                         "('PENDING','HELD','ADMITTED','STARTING')", (ME,)).fetchone()[0]
    db.close()
    assert waiting <= 2, (waiting, r["state"], r["reason"])
    assert r["state"] == "FAILED" and "queue is full" in r["reason"], r["reason"]


# ================================================================ R6-6 = D6-2

def test_r6_6_measurement_uses_the_exact_unit_and_its_cgroup(env, monkeypatch, tmp_path):
    """A GPU process that left the job's session (setsid) but is in the job's
    exact unit counts for peak_mb; the CPU time is the unit's cgroup's."""
    s = sched.Scheduler(system=True)
    jid = held(ME, 1)[0]
    set_row(jid, state="RUNNING", pid=999999, pstart="1", gpus="0", attempt=0)
    row = env.job(jid)
    fake_cgroup(monkeypatch, CG.format(uid=ME, mid="", tag=s.tag, jid=jid, att=0, tail=""))
    monkeypatch.setattr(gpu, "stat_or_none", lambda pid: None)
    monkeypatch.setattr(s, "gpus_now", lambda: {0: {"index": 0, "apps": [(12345, 7000)]}})
    cg = tmp_path / "cg" / "user.slice" / f"user-{ME}.slice" / s.unit(row) \
        if hasattr(s, "unit") else tmp_path / "cg"
    cg.mkdir(parents=True)
    (cg / "cpu.stat").write_text("usage_usec 5000000\nuser_usec 4000000\n")
    monkeypatch.setattr(gpu, "CGROUP_ROOT", str(tmp_path / "cg"), raising=False)
    s.measure([row])
    r = env.job(jid)
    assert r["peak_mb"] == 7000, r["peak_mb"]
    assert r["cpu_s"] == 5.0, r["cpu_s"]


# ================================================================ R6-7

def test_r6_7_the_free_port_position_must_be_a_number(env):
    a = raw(NOBODY, "submit", {"cmd": ["torchrun", "t.py"], "env": {}, "cwd": "/tmp",
                               "mem": "1G", "cores": 0, "hold": True,
                               "free_port": ["1", "--master-port"]})
    assert not a["ok"], a


# ================================================================ R6-8

def test_r6_8_the_readme_names_removeipc_and_dev_shm():
    text = open(os.path.join(ROOT, "README.md")).read()
    assert "RemoveIPC" in text and "/dev/shm" in text


# ================================================================ D6-1

def test_d6_1_a_slow_systemctl_show_does_not_hold_the_loop(env):
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sleep", "1234.62"])
    sd(env, "ctl_delay", "2")
    try:
        slowest, end = 0.0, time.time() + 20
        while time.time() < end and env.job(jid)["state"] != "RUNNING":
            t0 = time.monotonic()
            s.tick()
            slowest = max(slowest, time.monotonic() - t0)
            time.sleep(0.05)
        assert env.job(jid)["state"] == "RUNNING", env.events()
        assert slowest < 1.0, slowest
    finally:
        sd(env, "ctl_delay")
        kill_all("1234.62")


def test_d6_1_stopping_orphans_does_not_hold_the_loop(env):
    s = sched.Scheduler(system=True)
    run = str(env.tmp / "bin" / "systemd-run")
    for k in (91, 92):
        subprocess.run([run, f"--unit=gpuq-{s.tag}-{k}-0.service", f"--slice=user-{ME}.slice",
                        "--", "/bin/sleep", "1234.63"], check=True, timeout=10)
    sd(env, "ctl_delay", "2")
    try:
        s.last_sweep = 0.0
        slowest, end = 0.0, time.time() + 15
        while time.time() < end and env.events().count("ORPHAN_UNIT") < 2:
            t0 = time.monotonic()
            s.tick()
            slowest = max(slowest, time.monotonic() - t0)
            time.sleep(0.05)
        assert env.events().count("ORPHAN_UNIT") == 2
        assert slowest < 1.0, slowest
        assert wait_until(lambda: not procs_with("1234.63"), 10)  # the stop still happens
    finally:
        sd(env, "ctl_delay")
        kill_all("1234.63")


# ================================================================ D6-3

def test_d6_3_retry_keeps_a_chosen_log_path_short(env):
    jid = submit(env, ["true"], log="custom.log", hold=True)
    db = store.connect()
    me = ops.local_caller()
    try:
        for _ in range(5):
            ops.cancel(db, me, jid)
            jid = ops.retry(db, me, jid)["id"]
        log = env.job(jid)["log"]
    finally:
        db.close()
    assert log == os.path.join(str(env.tmp), f"custom.log.{jid}"), log


def test_d6_3_a_retried_spec_goes_through_the_schema(env):
    jid = submit(env, ["true"], hold=True)
    db = store.connect()
    me = ops.local_caller()
    try:
        ops.cancel(db, me, jid)
        spec = store.load_spec(jid, ME)
        spec["log"] = "/" + "l" * 5000
        spec.pop("uid")
        store.save_spec(jid, ME, spec)
        with pytest.raises(ops.UserError):
            ops.retry(db, me, jid)
    finally:
        db.close()


# ================================================================ D6-4

def test_d6_4_user_bytes_counts_bytes_not_characters(env):
    jid = held(NOBODY, 1)[0]
    db = store.connect()
    b0 = ops.user_bytes(db, NOBODY)
    db.execute("UPDATE jobs SET pubname=? WHERE id=?", ("\U0001F600" * 100, jid))
    b1 = ops.user_bytes(db, NOBODY)
    db.close()
    assert b1 - b0 >= 400 - len(env.job(jid)["pubname"]) - 20, b1 - b0


# ================================================================ D6-5

def test_d6_5_a_starting_job_counts_as_waiting(env):
    admin_caps(max_queued=2)
    a, _ = held(NOBODY, 2)
    set_row(a, state="STARTING")
    with pytest.raises(ops.UserError, match="queue full"):
        held(NOBODY, 1)


# ================================================================ D6-6

def test_d6_6_tgi_gets_its_own_prometheus_port_and_socket_path():
    # round 7 (R7-3): through the launcher's environment variables
    a = adapters.infer(["text-generation-launcher", "--model-id", "m", "--num-shard", "2"])
    assert {"MASTER_PORT", "PROMETHEUS_PORT", "SHARD_UDS_PATH"} <= set(a["free_env"]), a
    b = adapters.infer(["text-generation-launcher", "--prometheus-port", "9100",
                        "--shard-uds-path", "/tmp/x", "--num-shard", "1"])
    assert not b.get("free_port") and not b.get("free_env"), b


def test_d6_6_the_wrapper_adds_each_endpoint(env, tmp_path):
    prog = tmp_path / "bin" / "text-generation-launcher"
    out = tmp_path / "argv"
    prog.write_text(f"#!/bin/sh\necho \"$@\" PROMETHEUS_PORT=$PROMETHEUS_PORT "
                    f"SHARD_UDS_PATH=$SHARD_UDS_PATH MASTER_PORT=$MASTER_PORT > {out}\n")
    prog.chmod(prog.stat().st_mode | stat.S_IXUSR)
    kw, _ = api.prepare([str(prog), "--model-id", "m", "--port", "39871", "--num-shard", "2"],
                        dict(os.environ))
    kw.update(mem="1G", cores=0, mode="shareable")
    kw.pop("mem_frac", None)
    db = store.connect()
    try:
        jid = ops.submit(db, ops.local_caller(), kw.pop("cmd"), dict(os.environ), kw.pop("cwd"),
                         **kw)["id"]
    finally:
        db.close()
    s = env.sched()
    env.wait_state(s, jid, "DONE", "FAILED", timeout=30)
    argv = out.read_text().split()  # round 7 (R7-3): the values come through the env
    assert any(a.startswith("PROMETHEUS_PORT=") and a[16:].isdigit() for a in argv), argv
    assert any(a.startswith("SHARD_UDS_PATH=/tmp/gpuq-") for a in argv), argv
    assert any(a.startswith("MASTER_PORT=") and a[12:].isdigit() for a in argv), argv
