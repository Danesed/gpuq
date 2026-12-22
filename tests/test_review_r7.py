"""Regression tests for round 7: the round-7 security review (R7-1 to
R7-5). Each test fails on the code from before round 7. No real GPU, no
root; system mode uses tests/fake_systemd.py; processes are killed by
explicit PID only."""
import json
import os
import random
import socket
import subprocess
import threading
import time

import pytest

from gpuq import adapters, api, ops, sched, schema, store, web, wrap
from test_review_r3 import set_row, submit
from test_review_r6 import admin_caps

ME = os.getuid()
ROOT_CALLER = ops.Caller(0, "root", True)

# Payloads a user can put where the daemon reads them back (exit files,
# helper answers, requests): bad JSON, bad UTF-8, lone surrogates, NUL,
# oversized, deep, wrong types.
_rng = random.Random(7)
PAYLOADS = [
    b'{"rc": null, "error": "\\ud800"}',
    b'{"rc": null, "error": "\\udfff tail"}',
    b'{"rc": 1, "error": "a\\u0000b"}',
    b'{"rc": null, "error": "\xff\xfe bad utf-8"}',
    b'\xff\xfe\xfd',
    b'{"rc": null, "error": "' + b"x" * (2 << 20) + b'"}',
    b"[" * 5000 + b"]" * 5000,
    b'{"rc": "0"}', b'{"rc": 1e309}', b'{"rc": true}', b'{"rc": 99999}',
    b'{"rc": null, "error": ["\\ud800"]}', b'{"rc": null, "error": {"a": 1}}',
    b'[1, 2, 3]', b'"\\ud800"', b'null', b'', b'{"\\ud800": 1, "rc": 0}',
    b'{"rc": 0, "expect_ok": true, "oom": "\\ud800"}',
] + [bytes(_rng.randrange(256) for _ in range(_rng.randrange(1, 200))) for _ in range(12)]


def dead_pid():
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def running_rows(env):
    db = store.connect()
    try:
        return [dict(r) for r in db.execute("SELECT * FROM jobs WHERE state='RUNNING'")]
    finally:
        db.close()


def exit_path(row):
    return os.path.join(store.user_base(row["uid"]), "run", f"{row['id']}.{row['attempt']}.exit")


class Rewriter:
    """The attacker's own process outside gpuq: rewrites exit files."""

    def __init__(self, files):
        self.files, self.stop = files, False
        self.th = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop:
            for path, data in self.files.items():
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path + ".x", "wb") as f:
                        f.write(data)
                    os.replace(path + ".x", path)
                except OSError:
                    pass
            time.sleep(0.01)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *a):
        self.stop = True
        self.th.join()


# ================================================================ R7-1

def test_r7_1_a_poisoned_exit_record_ends_the_job_failed(env):
    """The reviewer's reproduction: a lone surrogate in the exit record,
    rewritten all the time. The row stayed RUNNING with its GPU memory, and
    the next job waited on "GPU memory". Now it is FAILED "bad exit record"
    and the GPU is free."""
    env.set_gpus(1, total=95000)
    j = env.submit("--mem", "90G", "--cores", "0", "--", "sleep", "0.3")
    s = env.sched()
    env.wait_state(s, j, "RUNNING")
    with Rewriter({exit_path(env.job(j)): PAYLOADS[0]}):
        env.wait_state(s, j, "FAILED", timeout=15)
        assert env.job(j)["reason"] == "bad exit record"
        v = env.submit("--mem", "20G", "--cores", "0", "--", "true")
        env.wait_state(s, v, "DONE", timeout=15)


def test_r7_1_fuzz_exit_records_never_leave_a_job_running(env):
    """Every payload as a job's exit file, rewritten all the time: each job
    ends (never stays RUNNING without a process) and the loop stays live."""
    env.set_gpus(1, total=95000)
    payloads = PAYLOADS[:18]
    jids = [env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "0.3") for _ in payloads]
    s = env.sched()
    env.run_until(s, lambda: all(env.job(j)["state"] == "RUNNING" for j in jids), timeout=20)
    files = {exit_path(env.job(j)): p for j, p in zip(jids, payloads)}
    with Rewriter(files):
        env.run_until(s, lambda: all(env.job(j)["state"] not in ("RUNNING", "STARTING")
                                     for j in jids), timeout=30)
    for j in jids:
        r = env.job(j)
        assert r["state"] in ("FAILED", "DONE"), r
        assert r["reason"] is None or store.valid_text(r["reason"], 1024), r
    s.tick()  # still live


def test_r7_1_fuzz_helper_answers(env):
    """Every payload as the raw answer of every helper (read-exit, recover,
    check): no exception, and a RUNNING job with no process ends."""
    s = env.sched()
    for raw in PAYLOADS:
        ans = sched.decode_answer(raw)
        jid = submit(env, ["true"], hold=True)
        set_row(jid, state="RUNNING", pid=dead_pid(), pstart="1", gpus="0", start_ts=time.time())
        for _ in range(6):  # a missing answer is asked again, at most 5 times
            s.got_exits([jid], ans)
            if env.job(jid)["state"] != "RUNNING":
                break
        assert env.job(jid)["state"] != "RUNNING", (raw[:60], env.job(jid))
        s.got_checks([jid], ans)
        sid = submit(env, ["true"], hold=True)
        set_row(sid, state="STARTING", pid=None)
        s.recovering.add(sid)
        s.got_recovered([sid], ans)
        s.tick()
    for raw in (PAYLOADS[0], PAYLOADS[2], PAYLOADS[3], PAYLOADS[4], b'{"\\ud800": 1}'):
        assert sched.decode_answer(raw) is sched.BAD, raw


def test_r7_1_a_job_whose_finish_raises_still_ends(env, monkeypatch):
    """Any failure while ending a job whose wrapper is dead (here: finish
    raises) ends the row FAILED "bad exit record"; it never stays RUNNING."""
    def boom(self, j, res):
        raise RuntimeError("finish failed")
    monkeypatch.setattr(sched.Scheduler, "finish", boom)
    s = env.sched()
    jid = submit(env, ["true"])
    env.wait_state(s, jid, "FAILED", timeout=15)
    assert env.job(jid)["reason"] == "bad exit record"


@pytest.mark.parametrize("who", ["owner", "root"])
def test_r7_1_a_running_row_with_no_process_can_be_cancelled(env, who):
    """cancel answered NOT_SENT (no process to signal) to the owner, the
    operators and root. Now a row with no process left is CANCELLED, also
    after a restart."""
    jid = submit(env, ["true"], hold=True)
    set_row(jid, state="RUNNING", pid=dead_pid(), pstart="1", gpus="0", start_ts=time.time())
    env.sched()  # a restart: the row is watched again
    db = store.connect()
    try:
        caller = ROOT_CALLER if who == "root" else ops.local_caller()
        ops.cancel(db, caller, jid, grace=0)
    finally:
        db.close()
    assert env.job(jid)["state"] == "CANCELLED"


def test_r7_1_system_mode_cancel_of_a_row_whose_unit_is_gone(env):
    jid = submit(env, ["true"], hold=True)
    set_row(jid, state="RUNNING", pid=dead_pid(), pstart="1", gpus="0", start_ts=time.time())
    db = store.connect()
    try:
        store.set_config(db, "unit_tag", "r7t")  # as the system install sets it
        assert sched.cancel(db, jid, 0, system=True) == "CANCELLED"
    finally:
        db.close()


def test_r7_1_cancel_still_refuses_a_live_job_it_cannot_signal(env, monkeypatch):
    """No regression: with a live process (or a doubt), nothing changes."""
    p = subprocess.Popen(["sleep", "30"])
    try:
        jid = submit(env, ["true"], hold=True)
        from gpuq import gpu
        set_row(jid, state="RUNNING", pid=p.pid, pstart=gpu.proc_stat(p.pid)["start"],
                gpus="0", start_ts=time.time())
        monkeypatch.setattr(sched, "as_owner", lambda j: False)
        db = store.connect()
        try:
            assert sched.cancel(db, jid, 0, system=False) == "NOT_SENT"
        finally:
            db.close()
        assert env.job(jid)["state"] == "RUNNING"
    finally:
        p.kill()
        p.wait()


def request(op, args):
    return (json.dumps({"op": op, "args": args}) + "\n").encode()


def test_r7_1_fuzz_every_request_op(env):
    """Random, invalid, oversized and surrogate payloads to every op: each
    answer is one strict UTF-8 JSON line, never "internal error"; a lone
    surrogate or NUL in any string is refused at the border (the schema),
    before any op runs; no job stays RUNNING without a process."""
    bad_strings = ["\ud800", "a\udfffb", "x\0y"]
    for op, (spec, _) in schema.OPS.items():
        lines = [b"\xff\xfe\n", bytes(_rng.randrange(256) for _ in range(300)) + b"\n",
                 b"{" * 3000 + b"\n", b"x" * (api.MAX_REQ + 10) + b"\n",
                 request(op, {"\ud800": 1}), (json.dumps({"op": op}) + "\n").encode()]
        for field in spec:
            for b in bad_strings:
                args = {field: b}
                if field == "jobs":
                    args = {"jobs": [{"cmd": ["sh", "-c", "true " + b], "cwd": "/"}]}
                elif field in ("cmd", "after", "after_any"):
                    args = {field: [b]}
                elif field in ("env", "env_set", "rlimits", "caps"):
                    args = {field: {b: "1"}}
                lines.append(request(op, args))
        for line in lines:
            out = api.handle_request(line, ME)
            ans = json.loads(out.decode("utf-8"))
            assert out.endswith(b"\n") and out.count(b"\n") == 1
            assert ans.get("error") != "internal error", (op, line[:80])
        for b in bad_strings:
            if op in ("submit", "submit_many"):
                args = ({"cmd": ["true"], "cwd": "/", "name": b} if op == "submit" else
                        {"jobs": [{"cmd": ["sh", "-c", "true " + b], "cwd": "/"}]})
                ans = json.loads(api.handle_request(request(op, args), ME))
                # round 9 (R9-4): cmd takes file-system bytes, but no byte gives
                # these surrogates or NUL, so they are still refused
                assert not ans["ok"] and ("valid UTF-8" in ans["error"]
                                          or "file-system bytes" in ans["error"]), (op, ans)
    ops._plan_budget.clear()
    s = env.sched()
    s.tick()
    assert not running_rows(env)


# ================================================================ R7-2

def test_r7_2_the_schema_refuses_lone_surrogates_and_nul_everywhere():
    for bad in ("\ud800", "ok\udc00", "a\0b"):
        with pytest.raises(ops.UserError):
            schema.validate("submit", {"cmd": ["true", bad], "cwd": "/"})
        with pytest.raises(ops.UserError):
            schema.validate("submit", {"cmd": ["true"], "cwd": "/", "env": {"A": bad}})
        with pytest.raises(ops.UserError):
            schema.validate("submit", {"cmd": ["true"], "cwd": "/", "env": {bad: "1"}})
        with pytest.raises(ops.UserError):
            schema.validate("submit_many", {"jobs": [{"cmd": ["true"], "cwd": bad}]})
    assert schema.validate("submit", {"cmd": ["true", "é\U0001f600"], "cwd": "/"})


def poisoned_plan(n=20):
    jobs = [{"cmd": ["sleep", "1"], "cwd": "/", "hold": True} for _ in range(n - 1)]
    return jobs + [{"cmd": ["sh", "-c", "true \ud800"], "cwd": "/", "hold": True}]


def test_r7_2_a_poisoned_plan_is_refused_before_the_lock_and_costs_its_budget(env):
    """The reviewer's plan: its last job had a lone surrogate. It was checked,
    then inserted under BEGIN IMMEDIATE until the bind failed, and the
    refused-plan budget was never charged. Now the whole plan is checked
    before the lock, and the refusal costs its jobs."""
    ops._plan_budget.clear()
    db = store.connect()
    sql = []
    db.set_trace_callback(sql.append)
    try:
        with pytest.raises(Exception):
            ops.submit_many(db, ops.local_caller(), poisoned_plan(20), env=dict(os.environ))
    finally:
        db.close()
    assert not any("BEGIN IMMEDIATE" in q for q in sql), "the plan took the write lock"
    left = ops.plan_budget(ME)
    assert left <= ops.PLAN_BURST - 20 + 1, left
    assert not os.listdir(os.path.join(store.user_base(ME), "jobs")) if os.path.isdir(
        os.path.join(store.user_base(ME), "jobs")) else True
    ops._plan_budget.clear()


def test_r7_2_any_error_in_a_plan_costs_its_budget(env, monkeypatch):
    ops._plan_budget.clear()

    def boom(*a, **k):
        raise RuntimeError("insert failed")
    monkeypatch.setattr(ops, "insert_job", boom)
    db = store.connect()
    try:
        with pytest.raises(RuntimeError):
            ops.submit_many(db, ops.local_caller(),
                            [{"cmd": ["true"], "cwd": "/", "hold": True}] * 10,
                            env=dict(os.environ))
    finally:
        db.close()
    assert ops.plan_budget(ME) <= ops.PLAN_BURST - 10 + 1
    ops._plan_budget.clear()


def test_r7_2_a_plan_refused_by_the_schema_costs_its_budget(env):
    ops._plan_budget.clear()
    out = json.loads(api.handle_request(request("submit_many",
                                                {"jobs": poisoned_plan(30)}), ME))
    assert not out["ok"]
    assert ops.plan_budget(ME) <= ops.PLAN_BURST - 30 + 1
    ops._plan_budget.clear()


# ================================================================ R7-3

def test_r7_3_tgi_endpoints_go_through_the_environment_not_argv(env):
    """--prometheus-port exists only since TGI v3.3.0; an older launcher
    refused the injected argument. Now argv stays as typed and the values go
    through the launcher's env variables (clap `env`)."""
    cmd = ["text-generation-launcher", "--model-id", "m", "--num-shard", "2"]
    a = adapters.infer(cmd)
    assert not a.get("free_port"), a
    assert a["free_env"] == ["MASTER_PORT", "PROMETHEUS_PORT", "SHARD_UDS_PATH"]
    env.program(cmd[0])
    kw, notes = api.prepare(cmd, {"PATH": os.environ["PATH"]})
    assert kw["cmd"] == cmd and kw["free_env"] == a["free_env"]
    # the user's own value wins: nothing is set for it
    b = adapters.infer(cmd, {"PROMETHEUS_PORT": "9100", "SHARD_UDS_PATH": "/tmp/x",
                             "MASTER_PORT": "1"})
    assert not b.get("free_env")


def test_r7_3_every_injected_option_exists_in_every_supported_version():
    """Only spellings present in the oldest and newest launcher sources
    (docs/ADAPTERS.md): torchrun --master_port (--master-port came later),
    accelerate --main_process_port, deepspeed --master_port."""
    assert adapters.infer(["torchrun", "--nproc-per-node", "2", "t.py"])["free_port"][1] == \
        "--master_port"
    assert adapters.infer(["accelerate", "launch", "t.py"])["free_port"][1] == \
        "--main_process_port"
    assert adapters.infer(["deepspeed", "t.py"])["free_port"][1] == "--master_port"


def test_r7_3_the_wrapper_sets_free_env_only_where_the_user_did_not(env, tmp_path):
    out = tmp_path / "seen"
    jid = submit(env, ["sh", "-c", f"echo $PROMETHEUS_PORT $SHARD_UDS_PATH > {out}"],
                 free_env=["PROMETHEUS_PORT", "SHARD_UDS_PATH"],
                 env_set={"SHARD_UDS_PATH": "/tmp/mine"})
    s = env.sched()
    env.wait_state(s, jid, "DONE", timeout=15)
    port, path = out.read_text().split()
    assert port.isdigit() and path == "/tmp/mine"


# ================================================================ R7-4

def test_r7_4_the_oom_retry_checks_the_cap_and_requeues_in_one_transaction(env, monkeypatch):
    """A submit between the cap check and the requeue gave cap + 1 waiting
    jobs. Now the check and the requeue hold the write lock together: the
    concurrent submit waits, then sees the full queue."""
    admin_caps(max_queued=3)
    for _ in range(2):
        submit(env, ["true"], hold=True)
    jid = submit(env, ["true"], hold=True, retry_oom=True)
    set_row(jid, state="RUNNING", pid=dead_pid(), pstart="1", gpus="0", start_ts=time.time())
    s = env.sched()
    real, box = ops.queued, {}

    def racing_submit():
        try:
            box["id"] = submit(env, ["true"], hold=True)
        except ops.UserError as e:
            box["err"] = str(e)

    def queued(db, uid):
        n = real(db, uid)
        if "th" not in box:
            box["th"] = threading.Thread(target=racing_submit)
            box["th"].start()
            box["th"].join(0.5)  # the old code let it commit here
        return n
    monkeypatch.setattr(ops, "queued", queued)
    s.finish(dict(env.job(jid)), {"rc": 137, "oom": True})
    box["th"].join(10)
    db = store.connect()
    try:
        assert real(db, ME) <= 3, (box, env.job(jid))
    finally:
        db.close()


# ================================================================ R7-5

def test_r7_5_gq_ui_caps_its_connections_and_times_them_out(env, monkeypatch):
    """2000 idle connections gave 2000 threads in the victim's UI, held
    forever. Now at most MAX_CONNS are served, each closed after
    CONN_TIMEOUT s without bytes."""
    monkeypatch.setattr(web, "CONN_TIMEOUT", 1, raising=False)
    # round 8 (R8-4, R8-D3): one deadline for the whole request
    monkeypatch.setattr(web, "REQUEST_DEADLINE", 1, raising=False)
    srv, _ = web.make_server(0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = threading.active_count()
    socks = []
    try:
        for _ in range(120):
            c = socket.create_connection(srv.server_address)
            socks.append(c)
        time.sleep(0.5)
        assert threading.active_count() - base <= 40, threading.active_count() - base
        c = socket.create_connection(srv.server_address)
        socks.append(c)
        c.settimeout(5)
        t0 = time.monotonic()
        try:
            data = c.recv(10)
        except socket.timeout:
            data = None
        assert data == b"" and time.monotonic() - t0 < 4.5, "an idle connection stays open"
        # a real request is still served once the idle ones are gone
        assert wait_threads(base, 5)
        c = socket.create_connection(srv.server_address)
        socks.append(c)
        c.sendall(f"GET / HTTP/1.0\r\nHost: localhost:{srv.server_address[1]}\r\n\r\n".encode())
        c.settimeout(5)
        assert c.recv(12).startswith(b"HTTP/1.0 200")
    finally:
        for c in socks:
            c.close()
        srv.shutdown()
        srv.server_close()


def wait_threads(base, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if threading.active_count() - base <= 2:
            return True
        time.sleep(0.1)
    return False


# ================================================================ second review R7
# the second round-7 review. R7-D1, D3, D5 and D6 are R7-2, R7-3, R7-4
# and R7-5 (tests above).

def test_r7_d2_two_concurrent_submits_cannot_both_take_a_service_port(env, monkeypatch):
    """Both requests passed the port check before either committed, so two
    active jobs had the same port. Now the port is checked again under the
    write lock."""
    real, gate = ops.check_job, threading.Barrier(2, timeout=10)

    def check_job(*a, **k):
        p = real(*a, **k)
        gate.wait()  # both checks done before either insert
        return p
    monkeypatch.setattr(ops, "check_job", check_job)
    out = []

    def one():
        try:
            out.append(submit(env, ["true"], hold=True, service=True, port=40123))
        except ops.UserError as e:
            out.append(str(e))
    ths = [threading.Thread(target=one) for _ in range(2)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(20)
    db = store.connect()
    try:
        n = db.execute("SELECT COUNT(*) FROM jobs WHERE port=40123").fetchone()[0]
    finally:
        db.close()
    assert n == 1, out
    assert any(isinstance(x, str) and "already taken" in x for x in out), out


def test_r7_d4_a_boolean_before_a_short_flag_is_not_its_value():
    a = adapters.infer(["vllm", "serve", "m", "--disable-log-requests", "-tp", "2"])
    assert a["gpus"] == 2, a
    a = adapters.infer(["vllm", "serve", "m", "--enforce-eager", "-tp", "2", "-pp", "2"])
    assert a["gpus"] == 4, a
    # a negative number is still a value
    o, _ = adapters.options(["--num_gpus", "-1", "t.py"])
    assert o["--num_gpus"] == "-1"


def test_r7_d7_each_helper_start_has_its_own_input_file(env):
    """A fixed input name let an older, late-starting unit of the same name
    read the next batch. Now each start has fresh input and answer names,
    and the older files are removed before a new start."""
    s = sched.Scheduler(system=True)
    key = ("check", ME)
    seen = []
    for _ in range(2):
        s.start_helper(key, "check", ME, [{"file": "/", "log": None}], [0])
        h = s.helpers[key]
        seen.append((h["inp"], h["outp"]))
        h["p"].wait(20)
        s.collect()
    assert seen[0][0] != seen[1][0] and seen[0][1] != seen[1][1], seen
    assert not os.path.exists(seen[0][0]) and not os.path.exists(seen[1][0])
    left = os.listdir(os.path.dirname(seen[0][0]))
    assert not [n for n in left if n.startswith(f"check-{ME}")], left


def test_r7_d8_nohup_stdin_is_dev_null_for_writing_as_gnu_nohup():
    """The review proposes O_RDONLY. GNU nohup (coreutils src/nohup.c) opens
    /dev/null O_WRONLY on purpose, "to ensure any read evokes an error": the
    emulation already matches, so this pins it (no change)."""
    import inspect
    from gpuq import proxy
    src = inspect.getsource(proxy.nohup_streams)
    assert "os.open(os.devnull, os.O_WRONLY)" in src
