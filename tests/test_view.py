"""The plain views: gq (home), gq ls, gq show, and their --json forms."""
import json

from gpuq import cli, view


def test_home_ls_show(env, capsys):
    env.gq("gpus", "0")
    a = env.submit("--mem", "10G", "--cores", "0", "--name", "train_a", "--", "sleep", "30")
    b = env.submit("--mem", "90G", "--cores", "0", "--name", "train_b", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert env.job(a)["state"] == "RUNNING" and env.job(b)["state"] == "PENDING"
    env.gq("set", b, "--prio", "3")
    capsys.readouterr()
    assert cli.main([], name="gq") == 0          # plain gq: the home view
    home = capsys.readouterr().out
    assert "GPU 0" in home and f"#{a}" in home and "free of" in home
    assert "● running" in home and "◌ queued" in home and "gq help" in home
    assert "\x1b" not in home                    # no colour in a pipe
    assert home == env.gq("status")
    ls = env.gq("ls")
    assert "train_a" in ls and "waits for GPU memory" in ls and "prio 3" in ls
    assert "1 running · 1 queued" in ls
    assert "USER" not in ls                      # every job is mine: no USER column
    show = env.gq("show", a)
    assert f"#{a} train_a" in show and "sleep 30" in show and f"gq cancel {a}" in show
    assert "pgid" in env.gq("show", a, "-v")     # every field, as before
    rows = json.loads(env.gq("ls", "--json"))
    assert {r["id"]: r["state"] for r in rows} == {a: "RUNNING", b: "PENDING"}
    assert json.loads(env.gq("show", a, "--json"))["cmd"] == ["sleep", "30"]
    st = json.loads(env.gq("status", "--json"))
    assert st["gpus"][0]["jobs"] == [a] and "avail" in st["gpus"][0]
    env.gq("cancel", a, "--grace", "2")
    env.gq("cancel", b)


def test_home_without_jobs(env):
    out = env.gq("status")
    assert "No jobs yet" in out and "gpuq python train.py" in out


def test_colour_only_when_asked(env):
    env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "30")
    from gpuq import api
    snap = api.call("snapshot")
    assert "\x1b[" in view.home(snap, color=True, w=100)
    assert "\x1b" not in view.home(snap, color=False, w=100)
    assert all(len(ln) <= 60 for ln in view.home(snap, color=False, w=60).splitlines())
