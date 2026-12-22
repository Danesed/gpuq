"""Several users. Multi-user needs system mode: identity is the kernel uid of
each socket request (SO_PEERCRED). Here requests go through api.handle_request
with a given uid (real accounts: us, nobody, daemon), so no root is needed.
Private mode (no root) is single-user only, and the tests check that it refuses
any shared setup.
"""
import grp
import json
import os
import pwd
import time

import pytest

from gpuq import api, ops, past, store

NOBODY = pwd.getpwnam("nobody").pw_uid
DAEMON = pwd.getpwnam("daemon").pw_uid
ME = os.getuid()


def req(uid, op, **args):
    r = json.loads(api.handle_request(json.dumps({"op": op, "args": args}).encode() + b"\n",
                                      uid))
    if not r["ok"]:
        raise ops.UserError(r["error"])
    return r["result"]


def submit_as(uid, cmd, **kw):
    return req(uid, "submit", cmd=cmd, env={"PATH": "/usr/bin:/bin"}, cwd="/tmp",
               **dict({"mem": "1G", "cores": 0, "hold": True}, **kw))["id"]


@pytest.fixture
def operator(monkeypatch):
    """Make our own primary group the gpuq operators group."""
    monkeypatch.setenv("GPUQ_OPERATORS", grp.getgrgid(os.getgid()).gr_name)


# ---------------------------------------------------------------- private = single user

def test_private_mode_refuses_a_shared_folder(env, monkeypatch, tmp_path):
    with monkeypatch.context() as m:
        m.setenv("GPUQ_SHARED", str(tmp_path / "shared"))
        with pytest.raises(store.StateError, match="system mode"):
            store.home()


def test_private_mode_refuses_an_open_state_folder(env, monkeypatch, tmp_path):
    open_dir = tmp_path / "open"
    open_dir.mkdir()
    os.chmod(open_dir, 0o2770)  # group-writable, like a shared folder
    with monkeypatch.context() as m:
        m.setenv("GPUQ_HOME", str(open_dir))
        with pytest.raises(store.StateError, match="chmod 700"):
            store.home()
        with pytest.raises(SystemExit, match="chmod 700"):
            env.gq("ls")


def test_private_scheduler_never_starts_another_users_job(env):
    other = submit_as(NOBODY, ["touch", str(env.tmp / "pwned")], hold=False)
    s = env.sched()
    for _ in range(5):
        s.tick()
    assert env.job(other)["state"] in ("PENDING", "ADMITTED")
    assert not (env.tmp / "pwned").exists()


def test_injected_row_without_private_spec_is_refused(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--", "touch", "ok.txt")
    db = store.connect()
    db.execute("UPDATE jobs SET cmd=? WHERE id=?", (json.dumps(["touch", "evil.txt"]), j))
    db.execute("INSERT INTO jobs(uid,user,name,cmd,cwd,mem_mb,ngpus,prio,seq,state,after_ok,"
               "after_any,log,submit_ts,cores) VALUES(?,'x','evil','[\"touch\",\"evil2.txt\"]',"
               "?,1,1,0,999,'PENDING','[]','[]','',?,0)", (ME, str(env.tmp), time.time()))
    evil = db.execute("SELECT MAX(id) FROM jobs").fetchone()[0]
    db.close()
    s = env.sched()
    env.wait_state(s, j, "DONE")
    assert (env.tmp / "ok.txt").exists() and not (env.tmp / "evil.txt").exists()
    r = env.wait_state(s, evil, "FAILED")
    assert "refused" in r["reason"] and not (env.tmp / "evil2.txt").exists()


# ---------------------------------------------------------------- system mode, many users

def test_users_change_only_their_own_jobs(env):
    a = submit_as(NOBODY, ["true"])
    for op, kw in (("cancel", {}), ("hold", {"on": False}), ("set_job", {"prio": 3}),
                   ("retry", {}), ("signal", {"sig": "TERM"})):
        with pytest.raises(ops.UserError, match="only change your own"):
            req(DAEMON, op, id=a, **kw)
    assert [j["id"] for j in req(DAEMON, "snapshot")["jobs"]] == [a]  # but it is visible


def test_operators_can_cancel_and_hold_any_job(env, operator):
    a = submit_as(NOBODY, ["true"], when_file="/nonexistent/flag", hold=False)
    assert req(ME, "whoami")["admin"] is True
    req(ME, "hold", id=a, on=True)
    with pytest.raises(ops.UserError, match="only change your own"):
        req(ME, "set_job", id=a, prio=3)   # changing the job itself stays the owner's
    req(ME, "cancel", id=a)
    assert env.job(a)["state"] == "CANCELLED"


def test_other_users_see_no_command_folder_or_log(env, operator):
    secret, token = "/data/secret_project/train.py", "hf_SECRET123"
    a = submit_as(NOBODY, ["python", secret, "--token", token])   # the default name
    for view in (req(DAEMON, "jobs"), req(DAEMON, "snapshot")["jobs"],
                 [req(DAEMON, "job_detail", id=a)]):
        (j,) = view
        assert j["hidden"] and j["cmd"] == [] and j["user"] == "nobody"
        assert j["name"] == "train.py" and j["state"] == "HELD"
        assert "cwd" not in j and "log" not in j and "pid" not in j and "out" not in j
        assert secret not in json.dumps(j) and token not in json.dumps(j)
    assert req(DAEMON, "job_detail", id=a)["events"] == []
    assert secret not in json.dumps(req(DAEMON, "snapshot"))
    assert token not in json.dumps(req(DAEMON, "snapshot"))
    assert token in req(NOBODY, "job_detail", id=a)["name"]     # the owner sees it
    assert not any(secret in e for e in req(DAEMON, "events", n=100))
    own = req(NOBODY, "job_detail", id=a)       # the owner sees everything
    assert own["cmd"][1] == secret and own["cwd"] == "/tmp" and own["log"]
    assert req(ME, "job_detail", id=a)["cmd"][1] == secret   # an operator too
    with pytest.raises(ops.UserError, match="only root or members"):
        req(DAEMON, "set_config", details="all")
    req(ME, "set_config", details="all")        # operator-only option: show more
    assert req(DAEMON, "job_detail", id=a)["cmd"][1] == secret


def test_free_text_reasons_of_others_are_hidden(env):
    a = submit_as(NOBODY, ["true"])
    db = store.connect()
    db.execute("UPDATE jobs SET state='FAILED', reason=? WHERE id=?",
               ("launch error: /home/nobody/secret: Permission denied", a))
    db.close()
    (j,) = req(DAEMON, "jobs", all=True)
    assert j["reason"] == "failed"
    assert "secret" in req(NOBODY, "jobs", all=True)[0]["reason"]


def test_shared_setting_change_is_logged_with_user(env, operator):
    req(ME, "set_config", gpus="1,2")
    assert f"CONFIG id=0 by={pwd.getpwuid(ME).pw_name} gpus=1,2" in env.events()


def test_history_is_per_user(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    env.wait_state(env.sched(), j, "DONE")
    db = store.connect()
    db.execute("UPDATE jobs SET peak_mb=30000 WHERE id=?", (j,))
    assert past.learn(db, ME, "true", ["true"])["mem_mb"] > 30000
    assert past.learn(db, NOBODY, "true", ["true"]) == {}
    db.close()


def test_prefs_and_tour_flag_are_per_user(env, monkeypatch, tmp_path):
    # One prefs file per user: ~/.config/gpuq/prefs.json (round 3, D3-5: no
    # XDG_CONFIG_HOME, so the client and the notify helper read the same file).
    for u in ("u1", "u2"):
        (tmp_path / u).mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "u1"))
    store.save_prefs(tour_seen=True, theme="dark", default_gpus="2")
    monkeypatch.setenv("HOME", str(tmp_path / "u2"))
    assert store.load_prefs() == {}
    store.save_prefs(default_mode="reserved")
    j = env.submit("--mem", "1G", "--hold", "--", "true")
    assert env.job(j)["mode"] == "reserved"          # default from u2's prefs
    monkeypatch.setenv("HOME", str(tmp_path / "u1"))
    assert store.load_prefs()["tour_seen"] is True
    k = env.submit("--mem", "1G", "--hold", "--", "true")
    assert env.job(k)["gpu_ids"] == "2" and env.job(k)["mode"] == "shareable"
