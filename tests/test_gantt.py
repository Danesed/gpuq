"""Forecast (the daemon's policy replayed), terminal Gantt, set and move."""
import time

import pytest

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
    assert "\x1b[" in out and "more queued" in out      # the table shows the next 8
    out = env.gq("gantt", "--color", "always", "--width", "70", "--all")
    assert "job-148-w" in out                            # the name is cut in the middle
    out = env.gq("gantt", "--color", "never", "--state", "queued", "--gpus", "2",
                 "--since", "1h", "--until", "48h", "--width", "200")
    assert "GPU 2" in out and "GPU 1" not in out


def test_png_render(env, tmp_path):
    import pytest
    pytest.importorskip("matplotlib")
    env.submit("--mem", "1G", "--est", "1h", "--", "true")
    env.gq("gantt", "--png", str(tmp_path / "g.png"))
    assert (tmp_path / "g.png").stat().st_size > 5000


# ---------------------------------------------------------------- terminal view (v2)

def mkbar(i, state, start, end, gpu=0, user="alice", **kw):
    b = dict(id=i, user=user, uid=1000, name=f"job_{i}_with_a_long_name_cfg{i}", prio=0,
             pubname=None, gpus=[gpu], mem_mb=8192, used=None, cpus="1,2", start=start,
             end=end, state=state, est=False, forecast=state != "done", deps=[],
             mode="shareable", ngpus=1, reason=None, trigger=None, service=False)
    b.update(kw)
    return b


CARD = [dict(index=0, total=95000, free=60000, util=50, allowed=True, ours_used=30000,
             foreign_used=0, foreign=[])]


def term(bars, width=120, **kw):
    from gpuq import gantt
    now = kw.pop("now", 1_800_000_000.0)
    return gantt.render_text(bars, {0: []}, [0], now, color=kw.pop("color", False),
                             width=width, cards=CARD, cores=dict(pool=32, used=4, free=28),
                             me="alice", **kw)


def test_term_plain_without_colour(env, monkeypatch):
    import sys
    from gpuq import gantt
    now = 1_800_000_000.0
    bars = [mkbar(1, "running", now - 3600, now + 3600)]
    assert "\x1b[" in term(bars, color=True)
    assert "\x1b[" not in term(bars, color=False)
    out = term(bars, color=False)                                  # the labstatus look
    assert out.startswith("━━━ gpuq gantt ━━━") and "\n━━━ jobs ━━━" in out
    assert "GPU 0  util █████░░░░░  50%   mem ███░░░░░░░ 34/93G" in out
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    assert gantt.color_mode(None) is None                       # NO_COLOR wins in auto mode
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert gantt.color_mode(None) == "true"
    monkeypatch.setenv("COLORTERM", "")
    assert gantt.color_mode(None) == "256"
    env.submit("--mem", "1G", "--est", "1h", "--", "true")
    assert "\x1b[" not in env.gq("gantt", "--no-color", "--width", "100")
    assert "\x1b[" not in env.gq("gantt", "--width", "100")    # a pipe: plain


@pytest.mark.parametrize("width", [60, 100, 160])
def test_term_fits_the_width(width):
    now = 1_800_000_000.0
    bars = [mkbar(i, "queued", now + i * 600, now + i * 600 + 5400) for i in range(1, 30)]
    bars += [mkbar(40, "running", now - 7200, now + 60, end_src="over", est=True,
                   reason="over estimate"), mkbar(41, "held", None, None, gpus=[])]
    out = term(bars, width=width)
    assert max(len(ln) for ln in out.splitlines()) <= width
    assert "#40" in out and "#41" in out


def test_term_labels_never_overlap():
    """Many short finished jobs close together on one GPU (the live case that
    printed "█#15 usw_w1_eval_█#░#20"): every id stays whole and once per bar."""
    import re
    now = 1_800_000_000.0
    bars = [mkbar(i, "done", now - 5 * 3600 + i * 300, now - 5 * 3600 + i * 300 + 240)
            for i in range(10, 40)]
    out = term(bars, width=120, table=False)
    ids = re.findall(r"#(\d+)", out)
    assert sorted(map(int, ids)) == list(range(10, 40))          # each id once, intact
    for ln in out.splitlines():
        for m in re.finditer(r"#\d+", ln):                        # nothing glued before an id
            assert m.start() == 0 or ln[m.start() - 1] in " ─╌█✕▣"


def test_term_unknown_end_is_never_a_time():
    """A running job past its estimate (or with no estimate): its end is "?",
    not now + 1 min; also for a snapshot of an older daemon (no end_src)."""
    import time
    now = 1_800_000_000.0
    fake = now + 60
    for b in (mkbar(5, "running", now - 3600, fake, end_src="over", est=True),
              mkbar(5, "running", now - 3600, fake, est=True, reason="over estimate"),
              mkbar(5, "running", now - 3600, now + 7200, end_src="default", est=True)):
        out = term([b], width=140)
        assert "ends ?" in out
        assert time.strftime("%H:%M", time.localtime(b["end"])) not in out.split("ID ")[1]
        row = [ln for ln in out.splitlines() if ln.startswith("5 ")][0]
        assert " ? " in row + " "
    out = term([mkbar(6, "running", now - 3600, now + 7200, end_src="given")], width=140)
    assert "ends " + time.strftime("%H:%M", time.localtime(now + 7200)) in out
    out = term([mkbar(7, "running", now - 3600, now + 7200, end_src="history", est=True)])
    assert "ends ~" in out


def test_term_window_is_centred_on_now_and_table_is_short(env):
    import time
    now = 1_800_000_000.0
    bars = [mkbar(i, "queued", now + 600 * i, now + 600 * i + 3600) for i in range(1, 21)]
    bars += [mkbar(100 + i, "done", now - 86400 * 3 - i * 600, now - 86400 * 3 - i * 600 + 60)
             for i in range(10)]
    out = term(bars, width=150)
    assert "now " + time.strftime("%H:%M", time.localtime(now)) in out
    assert time.strftime("%H:%M", time.localtime(now + 18 * 3600)) in out.splitlines()[0]
    assert "12 more queued" in out and "#105" not in out          # old history left out
    out = term(bars, width=150, all_rows=True, since=now - 4 * 86400, until=now + 86400)
    assert "more queued" not in out and "\n105 " in out


def test_term_watch_redraws_and_ends_on_ctrl_c(env, monkeypatch, capsys):
    import time as _time
    from gpuq import cli
    env.submit("--mem", "1G", "--est", "1h", "--", "true")
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) == 2:
            raise KeyboardInterrupt
    monkeypatch.setattr(_time, "sleep", sleep)
    cli.main(["gantt", "--watch", "--width", "100", "--window", "6h"])
    out = capsys.readouterr().out
    assert out.count("gpuq gantt") == 2 and calls == [5.0, 5.0]


def test_text_on_bars_has_max_contrast_and_spark_is_fixed_width():
    from gpuq import gantt as gt
    bgs = [c for c in gt.PALETTE] + [gt.shade(c, f) for c in gt.PALETTE for f in (.16, .24, .42)]
    for bg in bgs:
        for fg in (gt.INK, gt.GREY, (245, 245, 250), (200, 200, 205), None) + tuple(gt.PALETTE):
            assert gt.contrast(gt.ink_on(bg, fg), bg) >= 4.5, (fg, bg)
        seq = gt._sgr(gt.S(fg=gt.GREY, bg=bg, dim=True), "256")
        assert ";2;" not in seq.split("m")[0].split("[")[1][:4] and "[0;2" not in seq   # never dim on a bar
        assert "44" not in seq.split(";")                                           # no theme colour as bg
    assert len(gt.spark([50], width=gt.SPARK_W)) == gt.SPARK_W


def test_x256_keeps_dark_text_dark():
    from gpuq import gantt as gt
    assert gt._x256(gt.INK) in (16, 233, 234, 235)
    assert gt._x256((0, 0, 0)) == 16 and gt._x256((255, 255, 255)) == 231
