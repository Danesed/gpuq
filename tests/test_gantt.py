"""Forecast (the daemon's policy replayed), terminal Gantt, set and move."""
import time

from gpuq import gantt, gpu, store


def fc(env):
    db = store.connect()
    try:
        bars, foreign = gantt.forecast(db, gpu.read_gpus(), time.time(), topo=({}, {}))
    finally:
        db.close()
    return {b["id"]: b for b in bars}, foreign


def test_forecast_packing_and_order(env):
    env.gq("gpus", "0")
    a = env.submit("--mem", "60G", "--est", "1h", "--cores", "0", "--hold", "--", "true")
    b = env.submit("--mem", "60G", "--est", "2h", "--cores", "0", "--hold", "--", "true")
    c = env.submit("--mem", "20G", "--est", "30m", "--cores", "0", "--hold", "--", "true")
    for j in (a, b, c):
        env.gq("release", j)
    bars, _ = fc(env)
    now = time.time()
    assert abs(bars[a]["start"] - now) < 5 and abs(bars[c]["start"] - now) < 5  # packed
    assert abs(bars[b]["start"] - bars[a]["end"]) < 1          # b waits for a's memory
    assert bars[b]["state"] == "queued" and bars[b]["forecast"]


def test_forecast_dependencies_pins_and_reserved(env):
    a = env.submit("--mem", "10G", "--est", "1h", "--cores", "0", "--", "true")
    b = env.submit("--mem", "10G", "--est", "1h", "--cores", "0", "--after", a, "--", "true")
    p = env.submit("--mem", "10G", "--est", "1h", "--cores", "0", "--gpu-ids", "3", "--",
                   "true")
    r = env.submit("--mode", "reserved", "--est", "1h", "--cores", "0", "--gpu-ids", "3",
                   "--", "true")
    h = env.submit("--mem", "1G", "--hold", "--", "true")
    t = env.submit("--mem", "1G", "--when-file", "never.flag", "--", "true")
    bars, _ = fc(env)
    assert abs(bars[b]["start"] - bars[a]["end"]) < 1
    assert bars[p]["gpus"] == [3]
    assert bars[r]["gpus"] == [3] and bars[r]["start"] >= bars[p]["end"] - 1  # waits for p
    assert bars[h]["state"] == "held" and bars[h]["start"] is None
    assert bars[t]["state"] == "trigger"


def test_estimate_from_history_and_default(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--name", "prep", "--", "true")
    assert fc(env)[0][j]["est"] is True                       # default, marked estimate
    env.wait_state(env.sched(), j, "DONE")
    k = env.submit("--mem", "1G", "--cores", "0", "--hold", "--name", "prep", "--", "true")
    env.gq("release", k)
    b = fc(env)[0][k]
    assert b["est"] is True and b["end"] - b["start"] < 60    # median of past runs


def test_set_and_move_change_the_forecast(env):
    env.gq("gpus", "0")
    a = env.submit("--mem", "90G", "--est", "1h", "--cores", "0", "--", "true")
    b = env.submit("--mem", "90G", "--est", "1h", "--cores", "0", "--", "true")
    bars, _ = fc(env)
    assert bars[a]["start"] < bars[b]["start"]
    env.gq("move", b, "--before", a)
    bars, _ = fc(env)
    assert bars[b]["start"] < bars[a]["start"]
    env.gq("set", a, "--prio", "9")
    bars, _ = fc(env)
    assert bars[a]["start"] < bars[b]["start"]
    env.gq("set", a, "--est", "3h")
    bars, _ = fc(env)
    assert abs(bars[a]["end"] - bars[a]["start"] - 3 * 3600) < 1
    env.gq("gpus", "0,1")
    env.gq("set", b, "--gpu-ids", "1")
    assert fc(env)[0][b]["gpus"] == [1]


def test_move_across_priorities_is_refused(env):
    a = env.submit("--mem", "1G", "--hold", "--", "true")
    b = env.submit("--mem", "1G", "--hold", "--prio", "2", "--", "true")
    try:
        env.gq("move", a, "--before", b)
    except SystemExit as e:
        assert "different priority" in str(e)
    else:
        raise AssertionError("expected a refusal")


def test_terminal_render_empty_and_long(env):
    out = env.gq("gantt", "--color", "never", "--width", "100")
    assert "no jobs" in out and "GPU 0" in out
    env.gq("caps", "--max-queued", "1000")  # 150 waiting jobs: above the default 100
    for i in range(150):
        env.submit("--mem", f"{(i % 7) + 1}G", "--est", f"{i % 5 + 1}h", "--cores", "0",
                   "--name", f"job-{i}-with-a-long-name", "--", "true")
    out = env.gq("gantt", "--color", "always", "--width", "70")
    assert "\x1b[" in out and "job-148-with" in out
    out = env.gq("gantt", "--color", "never", "--state", "queued", "--gpus", "2",
                 "--since", "1h", "--until", "48h", "--width", "200")
    assert "GPU 2" in out and "GPU 1" not in out


def test_png_render(env, tmp_path):
    import pytest
    pytest.importorskip("matplotlib")
    env.submit("--mem", "1G", "--est", "1h", "--", "true")
    env.gq("gantt", "--png", str(tmp_path / "g.png"))
    assert (tmp_path / "g.png").stat().st_size > 5000
