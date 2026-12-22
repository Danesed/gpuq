"""Managing queued jobs: gq set, move, cancel, hold, release and retry on one or
many jobs, and what they print."""
import pytest

from gpuq import api, ops, sched, store
from test_security_r2 import DAEMON_UID, NOBODY, req


def queue(env):
    db = store.connect()
    try:
        return [j["id"] for j in sched.order_pending(db, ("PENDING", "HELD"))]
    finally:
        db.close()


def held(env, *names, **kw):
    opts = [x for k, v in kw.items() for x in ("--" + k, v)]
    return [env.submit("--mem", "1G", "--cores", "0", "--hold", "--name", n, *opts, "--", "true")
            for n in names]


def test_set_changes_gpu_priority_memory_and_cores_of_many_jobs_at_once(env):
    a, b, c = held(env, "train_1", "train_2", "eval")
    out = env.gq("set", "train_*", "--gpu", "2", "--prio", "5", "--mem", "20G", "--cores", "3")
    for j in (a, b):
        r = env.job(j)
        assert (r["gpu_ids"], r["prio"], r["mem_mb"], r["cores"]) == ("2", 5, 20480, 3)
    assert env.job(c)["prio"] == 0
    assert out.count("priority 0 → 5 · GPU any → [2] · memory 1.0G → 20.0G · cores 0 → 3") == 2
    assert "#1 train_1" in out and "eval" not in out
    assert "GPU [2] → any" in env.gq("set", a, "--gpu", "any") and not env.job(a)["gpu_ids"]


def test_set_says_when_the_job_is_now_planned_to_start(env):
    env.gq("gpus", "0")
    a = env.submit("--mem", "90G", "--est", "1h", "--cores", "0", "--", "true")
    b = env.submit("--mem", "90G", "--est", "1h", "--cores", "0", "--name", "b", "--", "true")
    out = env.gq("set", b, "--prio", "1")
    assert out == "#2 b  priority 0 → 1 · place 2 → 1 · starts now\n"
    assert "place 2 → 1 · starts now" in env.gq("move", a, "--first")
    assert "(in 1h)" in env.gq("move", a, "--last")
    assert "no change" in env.gq("set", a, "--prio", env.job(a)["prio"])


def test_a_refused_change_changes_nothing_and_does_not_stop_the_others(env):
    a, b = held(env, "a", "b")
    with pytest.raises(SystemExit, match="never fit"):
        env.gq("set", a, "--prio", "7", "--mem", "500G")
    with pytest.raises(SystemExit, match="only 0 are allowed among --gpu-ids 9"):
        env.gq("set", a, "--prio", "7", "--gpu", "9")
    assert env.job(a)["prio"] == 0
    with pytest.raises(SystemExit, match="no job 99"):
        env.gq("set", "99", b, "--prio", "7")
    assert env.job(b)["prio"] == 7
    with pytest.raises(SystemExit, match="say what to change"):
        env.gq("set", a)


def test_a_first_run_with_a_given_memory_is_no_longer_learning(env):
    j = env.submit("--hold", "--", "true")
    assert env.job(j)["learn"] == 1
    env.gq("set", j, "--mem", "8G")
    assert env.job(j)["learn"] == 0 and env.job(j)["mem_mb"] == 8192


def test_a_job_that_starts_meanwhile_is_not_changed(env, monkeypatch):
    j, = held(env, "a")
    db = store.connect()
    old = dict(ops.get(db, j))
    db.execute("UPDATE jobs SET state='ADMITTED' WHERE id=?", (j,))
    monkeypatch.setattr(ops, "own", lambda *a, **k: old)  # read just before the start
    for act in (lambda: ops.set_job(db, ops.local_caller(), j, prio=3),
                lambda: ops.change_queued(db, j, {"prio": 3})):
        with pytest.raises(ops.UserError, match="only queued jobs can change"):
            act()
    db.close()
    assert env.job(j)["prio"] == 0


def test_move_first_last_and_many_jobs_keep_their_order(env):
    a, b, c, d, e = held(env, "a", "b", "c", "d", "e")
    env.gq("move", d, e, "--first")
    assert queue(env) == [d, e, a, b, c]
    env.gq("move", d, e, "--last")
    assert queue(env) == [a, b, c, d, e]
    env.gq("move", f"{c}-{e}", "--before", b)
    assert queue(env) == [a, c, d, e, b]
    env.gq("move", c, d, "--after", b)
    assert queue(env) == [a, e, b, c, d]


def test_a_moved_job_takes_the_priority_of_its_new_place(env):
    a, b = held(env, "a", "b")
    c, = held(env, "c", prio="2")
    assert "priority 0 → 2" in env.gq("move", b, "--before", c)
    assert queue(env) == [b, c, a] and env.job(b)["prio"] == 2
    env.gq("move", b, "--first")  # it is first already: it keeps its priority
    assert env.job(b)["prio"] == 2
    env.gq("move", b, "--last")
    assert queue(env) == [c, a, b] and env.job(b)["prio"] == 0
    assert "MOVE id=2" in env.events() and "prio=2" in env.events()


def test_many_moves_to_one_place_keep_the_order(env):
    """Each move halves a gap between two numbers: after about 45 none is left."""
    ids = held(env, *"abcdefg")
    db = store.connect()
    db.execute("UPDATE jobs SET seq=seq+2000")
    for _ in range(12):  # 72 moves into the gap before the last job
        api.move_jobs(ids[:6], before=ids[6])
        assert queue(env) == ids
    db.execute("UPDATE jobs SET seq=5")  # equal numbers, left by an older version
    api.move_jobs([ids[6]], before=ids[2])
    assert queue(env) == [ids[0], ids[1], ids[6], *ids[2:6]]
    assert env.job(held(env, "new")[0])["seq"] > max(env.job(i)["seq"] for i in ids)


def test_a_change_during_the_schedulers_choice_is_not_lost(env, monkeypatch):
    j = env.submit("--mem", "10G", "--cores", "0", "--", "sleep", "30")
    s, choose = env.sched(), sched.choose

    def slow(*a):
        monkeypatch.setattr(sched, "choose", choose)
        out = choose(*a)
        api.call("set_job", id=j, gpu_ids="3", mem="40G")
        return out
    monkeypatch.setattr(sched, "choose", slow)
    s.admit()
    assert env.job(j)["state"] == "PENDING"
    s.admit()
    r = env.job(j)
    assert (r["state"], r["gpus"], r["mem_mb"]) == ("ADMITTED", "3", 40960)


def test_first_is_first_among_your_own_jobs_only(env):
    sub = lambda uid, **kw: req(uid, "submit", cmd=["true"], env={"PATH": "/bin"}, cwd="/tmp",  # noqa: E731
                                mem="1G", cores=0, hold=True, **kw)["id"]
    theirs, a, b = sub(NOBODY, prio=9), sub(DAEMON_UID), sub(DAEMON_UID)
    req(DAEMON_UID, "move", id=b, first=True)
    assert queue(env) == [theirs, b, a] and env.job(b)["prio"] == 0


def test_names_and_ranges_pick_only_your_jobs_in_a_fitting_state(env):
    a, b, c = held(env, "g_1", "g_2", "other")
    env.gq("release", a)
    assert env.gq("hold", "g_*") == f"{a} HELD\n"          # b is held already
    assert env.gq("release", f"{a}-{c}") == f"{a} PENDING\n{b} PENDING\n{c} PENDING\n"
    theirs = req(NOBODY, "submit", cmd=["true"], env={"PATH": "/bin"}, cwd="/tmp", mem="1G",
                 cores=0, hold=True, name="g_3")["id"]
    with pytest.raises(SystemExit, match="none of your pending/held jobs is named 'zz'"):
        env.gq("set", "zz", "--prio", "1")
    with pytest.raises(SystemExit, match="is in 50-60"):
        env.gq("cancel", "50-60")
    env.gq("cancel", "--yes", "g_*")
    assert env.job(theirs)["state"] == "HELD" and env.job(c)["state"] == "PENDING"
    assert env.job(a)["state"] == env.job(b)["state"] == "CANCELLED"
    assert len(env.gq("retry", "g_*").split()) == 2


def test_cancel_by_name_asks_first(env, monkeypatch, capsys):
    a, b = held(env, "g_1", "g_2")
    with pytest.raises(SystemExit, match="add --yes"):  # no terminal: a script or an agent
        env.gq("cancel", "g_*")
    monkeypatch.setattr("sys.stdin", type("Tty", (), {"isatty": lambda s: True})())
    monkeypatch.setattr("builtins.input", lambda text: "n")
    env.gq("cancel", "g_*")
    assert env.job(a)["state"] == "HELD"
    assert "#1 g_1 (held)" in capsys.readouterr().err
    monkeypatch.setattr("builtins.input", lambda text: "y")
    env.gq("cancel", "g_*")
    assert env.job(a)["state"] == env.job(b)["state"] == "CANCELLED"
