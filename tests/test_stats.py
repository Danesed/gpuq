"""gq stats: the numbers, and what it advises for the next run."""
import json

import pytest

from gpuq import past, stats

H = 3600.0
NOW = 1000 * H


def job(**kw):
    r = dict(mine=True, uid=1, name="train_1", key="train.py", mem_mb=40960, ngpus=1, mode="shareable",
             state="DONE", submit_ts=NOW - 10 * H, start_ts=NOW - 9 * H, end_ts=NOW - 7 * H,
             est_s=2 * H, peak_mb=20480, after_ok=[], after_any=[])
    r.update(kw)
    return r


def one(*rows):
    kind, = stats.compute(rows, NOW, 30, 95000)["kinds"]
    return kind


def test_totals():
    s = stats.compute([job(), job(ngpus=2), job(state="FAILED"), job(state="CANCELLED", start_ts=None),
                       job(mine=False), job(end_ts=NOW - 31 * 24 * H), job(state="RUNNING", end_ts=None),
                       job(after_ok=[3], submit_ts=NOW - 900 * H)], NOW, 30, 95000)
    assert s["jobs"] == {"done": 3, "failed": 1, "cancelled": 1}
    assert (s["gpu_hours"], s["failed_gpu_hours"]) == (10, 2)
    assert s["wait_s"] == {"median": H, "p90": H, "max": H}  # not the wait for another job


@pytest.mark.parametrize("kw, text", [
    ({}, ["--mem 23G is enough"]),                               # 20 G + 10 % + 512 MiB
    ({"peak_mb": 36000}, []),
    ({"peak_mb": 51200}, ["--mem 56G: it used more than it asked"]),
    ({"peak_mb": 90000}, ["--mode reserved: it used more than it asked"]),
    ({"peak_mb": None}, ["no GPU memory seen"]),
    ({"peak_mb": None, "start_ts": NOW - 7 * H - 5}, []),        # too short to be measured
    ({"peak_mb": 36000, "est_s": 9 * H}, ["takes 2h, not 9h"]),
    ({"peak_mb": 36000, "est_s": None}, []),
    ({"mem_mb": 0, "mode": "reserved"}, [])])
def test_advice(kw, text):
    assert one(*[job(**kw)] * 3)["advice"] == text
    assert one(*[job(**kw)] * 2)["advice"] == []  # too few runs


def test_the_advice_is_what_learning_would_ask(env):
    from gpuq import store
    db = store.connect()
    db.execute("INSERT INTO jobs(uid, user, name, key, cmd, cwd, mem_mb, ngpus, prio, seq, state, after_ok,"
               " after_any, log, submit_ts, start_ts, end_ts, peak_mb) VALUES (1,'u','n','k','[]','/',"
               "1,1,0,1,'DONE','[]','[]','',1,1,2,20480)")
    learned = past.learn(db, 1, "k", [])["mem_mb"]
    db.close()
    advised = int(stats.better_mem(20480)[:-1]) * 1024
    assert learned <= advised < learned + 1024


def test_kinds():
    s = stats.compute([job(name="ev_s0of2", key="sh -c cd"), job(name="ev_s1of2", key="sh -c cd"),
                       job(name="tr_a", key="sh -c cd"), job(), job(mem_mb=1024)], NOW, 30, 95000)
    assert sorted((k["name"], k["runs"], k["asked_mb"]) for k in s["kinds"]) == [
        ("ev_s*of2", 2, 40960), ("tr_a", 1, 40960), ("train.py", 1, 1024), ("train.py", 1, 40960)]


def test_the_command(env):
    assert "No job ended" in env.gq("stats")
    jid = env.submit("--name", "short", "true")
    env.wait_state(env.sched(), jid, "DONE")
    text = env.gq("stats", "--days", "1")
    assert "1: 1 done" in text and "RUNS" in text
    assert json.loads(env.gq("stats", "--json"))["jobs"]["done"] == 1
    with pytest.raises(SystemExit, match="number of days"):
        env.gq("stats", "--days", "0")
