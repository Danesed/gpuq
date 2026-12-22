"""gq wait, gq run --array and ranges of ids."""
import json
import threading
import time

import pytest

from gpuq import api, cli, ops, store


def wait(env, *args):
    """(exit code, output) of gq wait, with a scheduler that runs meanwhile."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(["wait", *map(str, args)])
    return rc, buf.getvalue()


@pytest.fixture
def live(env):
    """env with a scheduler that ticks in a thread."""
    stop = threading.Event()

    def loop():
        s = env.sched()
        while not stop.is_set():
            s.tick()
            time.sleep(0.05)
    t = threading.Thread(target=loop)
    t.start()
    yield env
    stop.set()
    t.join()


def test_the_exit_code_says_if_all_succeeded(live, capsys):
    good, bad = live.submit("--name", "good", "true"), live.submit("--name", "bad", "false")
    rc, out = wait(live, good)
    assert rc == 0 and out.startswith(f"#{good} good: done after ")
    rc, out = wait(live, good, bad)
    assert rc == 1 and f"#{bad} bad: failed after " in out and f"exit 1 (gq logs {bad})" in out
    assert wait(live, f"{good}-{bad}")[0] == 1  # a range names also the jobs that ended
    assert len(wait(live, f"{good}-{bad}")[1].splitlines()) == 2


def test_any_returns_at_the_first_end(live):
    slow, fast = live.submit("sleep", "30"), live.submit("true")
    rc, out = wait(live, slow, fast, "--any")
    assert rc == 0 and out.startswith(f"#{fast} ") and len(out.splitlines()) == 1


def test_timeout(env, capsys):
    jid = env.submit("--hold", "true")
    t = time.time()
    assert wait(env, jid, "--timeout", "1s") == (124, "")
    assert 1 <= time.time() - t < 3
    assert f"had not ended: {jid}" in capsys.readouterr().err


def test_a_name_means_the_jobs_not_ended_yet(live):
    old = live.submit("--name", "ab_1", "false")
    assert wait(live, old)[0] == 1
    new = live.submit("--name", "ab_2", "sleep", "0.3")
    rc, out = wait(live, "ab_*")
    assert rc == 0 and out.startswith(f"#{new} ab_2: done")
    with pytest.raises(SystemExit, match="named 'ab_"):
        wait(live, "ab_*")


def test_unknown_job(env):
    with pytest.raises(SystemExit, match="no job 99"):
        wait(env, 99)


def test_a_restart_of_the_scheduler_does_not_end_the_wait(env, monkeypatch):
    jid = env.submit("--hold", "true")
    calls, real = [], api.call

    def call(op, **kw):
        calls.append(op)
        if len(calls) in (2, 3):
            raise ops.UserError("cannot reach the gpuq daemon")
        if len(calls) == 4:
            env.gq("cancel", jid)
        return real(op, **kw)
    monkeypatch.setattr(cli.api, "call", call)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    rc, out = wait(env, jid)
    assert rc == 1 and out.endswith("cancelled\n") and calls[:4] == ["jobs"] * 4


def test_array(env, capsys):
    env.gq("run", "-q", "--hold", "true")
    out = env.gq("run", "--array", "0-3", "--hold", "--prio", "2", "--env", "SHARD={i}", "--name",
                 "ev", "python3", "x.py", "--shard", "{i}", "--nshards", "{n}").strip()
    assert out == "2-5"
    assert "4 jobs queued" in capsys.readouterr().err
    for k, jid in enumerate(range(2, 6)):
        r = env.job(jid)
        assert json.loads(r["cmd"]) == ["python3", "x.py", "--shard", str(k), "--nshards", "4"]
        assert (r["name"], r["prio"], r["state"]) == (f"ev-{k}", 2, "HELD")
        assert store.load_spec(jid, r["uid"])["env"]["SHARD"] == str(k)


def test_an_array_of_values_and_a_job_after_all_of_it(env):
    ids = env.gq("run", "-q", "--array", "1e-4,3e-4", "--name", "lr_{i}", "python3", "x.py",
                 "--lr={i}").strip()
    assert ids == "1-2"
    assert [env.job(i)["name"] for i in (1, 2)] == ["lr_1e-4", "lr_3e-4"]
    last = env.submit("--after", ids, "python3", "merge.py")
    assert store.jlist(env.job(last)["after_ok"]) == [1, 2]


def test_array_is_all_or_nothing(env):
    env.gq("caps", "--max-queued", 3)
    for args, why in ((("--array", "0-3", "true", "{i}"), "3"),
                      (("--array", "0-3", "true"), "put {i} where"),
                      (("--array", "", "true", "{i}"), "give a range"),
                      (("--array", "3-0", "true", "{i}"), "bad range"),
                      (("--array", "0-9999", "true", "{i}"), "bad range"),
                      (("--array", "0-1", "--log", "one.log", "true", "{i}"), "--log")):
        with pytest.raises(SystemExit, match=why):
            env.gq("run", *args)
    assert env.dump() == []
