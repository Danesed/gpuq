"""Memory and time learned from the runs with a similar command."""
import json
import time

import pytest

from gpuq import api, ops, past, sched, store
from test_ux import cli_out


def run(db, cmd, peak=None, took=60.0, key="train.py", uid=1, ago=1000.0):
    end = time.time() - ago
    db.execute("INSERT INTO jobs(uid, user, name, key, cmd, cwd, mem_mb, ngpus, prio, seq, state,"
               " after_ok, after_any, log, submit_ts, start_ts, end_ts, peak_mb) VALUES (?,'u','n',"
               "?,?,'/',1,1,0,1,'DONE','[]','[]','',1,?,?,?)",
               (uid, key, json.dumps(cmd), end - took, end, peak))


def cmd(model, *more, script="train.py"):
    return ["python", script, "--model", model, *more]


@pytest.fixture
def db(env):
    db = store.connect()
    for seed in range(6):
        run(db, cmd("small", "--seed", str(seed)), peak=4000, took=60 + seed)
    for seed in range(6):
        run(db, cmd("big", "--seed", str(seed)), peak=50000, took=7200 + seed)
    yield db
    db.close()


def test_the_model_decides_not_the_last_runs(db):
    small, big = (past.learn(db, 1, "train.py", cmd(m, "--seed", "99")) for m in ("small", "big"))
    assert small["mem_mb"] == 5120 and big["mem_mb"] == 55552     # peak x 1.1 + 512, 256 MiB steps
    s, sure = past.time_of(db, 1, "train.py", json.dumps(cmd("small", "--seed", "99")))
    assert sure and s < 70
    assert past.time_of(db, 1, "train.py", json.dumps(cmd("big", "--seed", "99")))[0] > 7000


def test_a_model_known_only_from_another_script(db):
    run(db, cmd("huge", script="other.py"), peak=80000, key="other.py")
    h = past.learn(db, 1, "train.py", cmd("huge", "--seed", "1"))
    assert h["new"] == ["--model huge"] and h["mem_mb"] > 80000
    assert past.time_of(db, 1, "train.py", json.dumps(cmd("huge")))[1] is False  # time: not known
    # an option nobody ever used (a run id) is no reason for a doubt
    assert past.learn(db, 1, "train.py", cmd("small", "--tag", "abc"))["new"] == []
    # and another user's runs are never read
    run(db, cmd("secret", script="x.py"), peak=90000, key="x.py", uid=2)
    assert past.learn(db, 1, "train.py", cmd("secret"))["new"] == []


def test_runs_that_disagree_say_nothing(db):
    for took in (10, 10000, 20, 9000, 15):
        run(db, ["python", "mixed.py"], took=took, key="mixed.py")
    assert past.time_of(db, 1, "mixed.py", '["python", "mixed.py"]')[1] is False
    j = {"uid": 1, "key": "mixed.py", "cmd": '["python", "mixed.py"]', "est_s": None}
    assert sched.duration(db, j, src=True) == (20, True, "default")
    j["est_s"] = 500.0
    assert sched.duration(db, j, src=True) == (500.0, False, "given")


def test_history_comes_before_est_until_the_job_takes_longer(db):
    """A job asked for 3 days and took 5 minutes: the runs before it knew."""
    j = {"uid": 1, "key": "train.py", "cmd": json.dumps(cmd("small")), "est_s": 3 * 86400.0}
    assert sched.duration(db, j, src=True)[2] == "history"
    j["start_ts"] = time.time() - 30
    assert sched.duration(db, j, src=True)[2] == "history"
    j["start_ts"] = time.time() - 600
    assert sched.duration(db, j, src=True) == (3 * 86400.0, False, "given")


def test_the_answer_follows_new_runs(db):
    a = json.dumps(["python", "new.py"])
    assert past.time_of(db, 1, "new.py", a) is None
    run(db, ["python", "new.py"], took=100, key="new.py", ago=50)
    past._stamps.clear()                                        # it looks again after a second
    assert past.time_of(db, 1, "new.py", a) == (100, False)      # one run: not sure
    run(db, ["python", "new.py"], took=110, key="new.py", ago=10)
    past._stamps.clear()
    s, sure = past.time_of(db, 1, "new.py", a)
    assert sure and round(s) == 105


def test_mem_auto_for_a_new_and_for_a_queued_job(env):
    j = env.submit("--mem", "40G", "--cores", "0", "--hold", "--", "true")
    with pytest.raises(ops.UserError, match="no earlier run"):
        api.call("set_job", id=j, mem="auto")
    db = store.connect()
    run(db, ["true"], peak=10000, key="true", uid=env.job(j)["uid"])
    env.gq("set", j, "--mem", "auto")
    assert env.job(j)["mem_mb"] == 11520
    k, note = cli_out(env, "run", "--mem", "auto", "--hold", "--", "true")
    assert env.job(int(k))["mem_mb"] == 11520 and "the most similar" in note
    # a peak that fits is never refused for its margin
    run(db, ["true"], peak=93000, key="true", uid=env.job(j)["uid"])
    db.close()
    api.call("set_job", id=j, mem="auto")
    assert 93000 <= env.job(j)["mem_mb"] <= 95000


def test_a_queued_job_with_no_known_time_shows_no_time(env):
    j = env.submit("--mem", "1G", "--", "true")
    row = next(ln for ln in env.gq("gantt", "--width", "140").splitlines()
               if ln.startswith(f"{j} "))
    assert " ? " in row and "1h" not in row, row


def test_a_view_reads_each_script_once(env, monkeypatch):
    """Every view asks for the time of every queued job: the earlier commands
    are parsed only when a run of the script ended."""
    db = store.connect()
    for k in range(300):
        run(db, cmd("small", "--seed", str(k)), peak=4000)
    queue = [json.dumps(cmd("small", "--seed", str(1000 + k))) for k in range(200)]
    real, calls = past.words, []
    monkeypatch.setattr(past, "words", lambda c: calls.append(1) or real(c))

    def view():
        calls.clear()
        past._stamps.clear()
        for c in queue:
            assert past.time_of(db, 1, "train.py", c)[1]
        return len(calls)
    assert view() == past.RUNS + 200     # it was RUNS for each job of the queue
    assert view() == 0
    run(db, cmd("small", "--seed", "300"), peak=4000)
    assert view() == past.RUNS + 200
    db.close()


def test_a_long_command_is_compared_by_its_start(db):
    long = cmd("small", *(f"--o{k}=v{k}" for k in range(2000)))
    assert len(past.words(long)) < past.CHARS
    assert past.learn(db, 1, "train.py", long)["mem_mb"]
