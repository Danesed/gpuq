"""gq top in a real pseudo-terminal: keys, marks and the card of a job."""
import fcntl
import os
import pty
import re
import select
import struct
import sys
import termios
import time

import pytest

from gpuq import gantt, tui
from gpuq.looks import Look
from test_queue import held, queue

UP, DOWN, LEFT, RIGHT = "\x1b[A", "\x1b[B", "\x1b[D", "\x1b[C"


class Top:
    def __init__(self, rows=40, cols=120):
        self.pid, self.fd = pty.fork()
        if not self.pid:
            os.execve(sys.executable, [sys.executable, "-m", "gpuq.cli", "top"], dict(
                os.environ, TERM="xterm-256color", PYTHONPATH=os.path.dirname(
                    os.path.dirname(os.path.abspath(tui.__file__)))))
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        self.screen = ""
        self.wait("q quit")

    def wait(self, *texts, timeout=10):
        """Read until the last whole frame shows every text."""
        end, raw = time.time() + timeout, ""
        while time.time() < end:
            if select.select([self.fd], [], [], 0.1)[0]:
                try:
                    raw += os.read(self.fd, 65536).decode(errors="replace")
                except OSError:
                    break
                frames = raw.split("\x1b[H")
                self.screen = re.sub("\x1b\\[[0-9;?]*[A-Za-z]", "", frames[-1])
                if all(" ".join(t.split()) in " ".join(self.screen.split()) for t in texts):
                    return self.screen
        raise AssertionError(f"not on the screen: {texts}\n{self.screen}")

    def keys(self, *keys):
        for k in keys:
            os.write(self.fd, k.encode())
        return self

    def close(self):
        try:
            os.write(self.fd, b"qqq")
        except OSError:
            pass
        end = time.time() + 5
        while time.time() < end and os.waitpid(self.pid, os.WNOHANG)[0] == 0:
            if select.select([self.fd], [], [], 0.05)[0]:
                try:
                    os.read(self.fd, 65536)
                except OSError:
                    pass
        os.close(self.fd)


@pytest.fixture
def top(env):
    tops = []

    def start(**kw):
        tops.append(Top(**kw))
        return tops[-1]
    yield start
    for t in tops:
        t.close()


def test_the_card_changes_gpu_priority_and_memory(env, top):
    a, b = held(env, "a", "b")
    t = top()
    t.wait("Enter change", "h release")
    t.keys(DOWN, "\n").wait("CHANGE #2 b", "‹ any ›", "Enter save", "Esc close")
    t.keys(RIGHT, RIGHT).wait("‹ 1 ›", "was any")          # any -> 0 -> 1
    t.keys(DOWN, RIGHT, RIGHT, RIGHT).wait("‹ 3 ›")
    t.keys(DOWN, "2", "0", "g").wait("‹ 20G ›", "was 1.0G")
    t.keys("\n").wait("#2 b  priority 0 → 3 · GPU any → [1] · memory 1.0G → 20.0G")
    r = env.job(b)
    assert (r["gpu_ids"], r["prio"], r["mem_mb"], r["mode"]) == ("1", 3, 20480, "shareable")
    assert env.job(a)["prio"] == 0
    t.wait("▸ ‖ #2 b")                                      # b is first now; the cursor followed it


def test_escape_closes_the_card_and_changes_nothing(env, top):
    a, = held(env, "a")
    t = top()
    t.keys("\n").wait("CHANGE #1 a")
    t.keys(DOWN, "7").wait("‹ 7 ›")
    t.keys("\x1b").wait("q quit")
    assert env.job(a)["prio"] == 0


def test_marked_jobs_change_together(env, top):
    a, b, c = held(env, "a", "b", "c")
    env.gq("set", b, "--prio", "4")                       # order: b a c
    t = top()
    t.keys(" ", " ").wait("2 marked", "■")
    t.keys("\n").wait("CHANGE 2 JOBS", "#2 #1", "various")
    t.keys("2").wait("‹ 2 ›")
    t.keys(DOWN, DOWN, DOWN, DOWN, RIGHT, RIGHT).wait("‹ last ›")
    t.keys("\n").wait("(and 1 more)")
    assert env.job(a)["gpu_ids"] == env.job(b)["gpu_ids"] == "2" and not env.job(c)["gpu_ids"]
    assert queue(env) == [c, b, a]


def test_quick_keys_and_a_refusal(env, top):
    a, b = held(env, "a", "b")
    t = top()
    t.keys("+++").wait("priority 2 → 3")                  # three presses in one read
    assert env.job(a)["prio"] == 3
    t.keys("]").wait("priority 3 → 0", "place 1 → 2")     # it moved below b, with b's priority
    assert queue(env) == [b, a]
    t.keys("\n", "9").wait("‹ 9 ›")
    t.keys("\n").wait("only 0 are allowed among --gpu-ids 9")
    assert not env.job(a)["gpu_ids"]


def test_the_card_fits_a_small_window(env, top):
    held(env, *"abcdefgh")
    t = top(rows=24, cols=80)
    t.wait("Enter change", "Space mark", "+- priority", "c cancel", "q quit")
    t.keys("\n").wait("CHANGE #1 a", "place", "among your queued jobs", "Esc close")
    t.keys("9", "\n").wait("among --gpu-ids 9", "CHANGE #1 a")  # a long message is not cut


@pytest.mark.parametrize("w,h", [(149, 51), (134, 37), (120, 30), (100, 30), (89, 46), (80, 24)])
def test_every_shortcut_is_at_the_bottom_for_every_job(w, h):
    snap, tall = busy(), set()
    snap["jobs"][-1]["state"] = "HELD"
    rows = tui.shown(snap, folded=False)
    for sel, marks in ((0, ()), (12, ()), (len(rows) - 1, ()), (12, {rows[12]["id"]})):
        lines, _ = tui.frame(snap, sel, w, h, marks=marks, folded=False, last="x")
        about = max(n for n, t in enumerate(lines) if t.startswith(f" #{rows[sel]['id']} "))
        foot = " ".join(lines[about:])
        for key, word in tui.keys_for(rows[sel], len(marks)):
            assert f"{key} {word}" in foot
        assert "m setup" in foot and lines[-1].endswith("q quit")
        tall.add(next(n for n, t in enumerate(lines) if t.startswith("┼ QUEUE")))
    assert len(tall) == 1                                                   # and the screen does not move


def test_the_last_line_names_what_the_job_can_do(env):
    def words(**j):
        return dict(tui.keys_for(dict({"mine": True, "state": "PENDING"}, **j)))
    assert words()["Enter"] == "change" and words()["h"] == "hold"
    assert words(state="HELD")["h"] == "release"
    assert "Enter" not in words(state="RUNNING") and words(state="RUNNING")["c"] == "cancel"
    assert words(state="FAILED")["r"] == "retry" and words(state="RUNNING")["R"] == "requeue"
    assert "c" not in words(mine=False) and "Enter" not in words(mine=False)
    assert tui.split_keys(b"++\x1b[A\x1b[3~\x1bx\x1b") == [b"+", b"+", b"\x1b[A", b"\x1b[3~",
                                                          b"\x1bx", b"\x1b"]


# ---------------------------------------------------------------- what is on the screen

def busy(gpus=4, running=2, queued=70, **more):
    """A snapshot with running jobs on each GPU, a queue and its forecast."""
    now, jobs, cards, bars, n = 1_800_000_000, [], [], [], 0

    def job(**kw):
        return dict(dict(user="alice", uid=1, mine=True, mem_mb=20480, mode="shareable", prio=0, seq=n,
                         start_ts=None, end_ts=None, peak_mb=0, gpus=None, gpu_ids=None, ngpus=1, cores=2,
                         reason=None, est_s=None, cmd=["python", "train.py", "--lr", "1"], hidden=False,
                         learning=False), **kw)
    for g in range(gpus):
        for _ in range(running):
            n += 1
            jobs.append(job(id=n, name=f"train_{n}_{'x' * 30}", state="RUNNING", start_ts=now - 4000,
                            gpus=str(g), used={g: 15000}))
            bars.append(dict(id=n, state="running", start=now - 4000, end=now + 3600 * n, gpus=[g], est=False,
                             end_src="given", mem_mb=20480, mode="shareable", user="alice", name="t",
                             reason=None, service=0))
        cards.append(dict(index=g, total=95000, free=40000, util=80, allowed=True, ours_used=30000,
                          foreign_used=3000, reserved=0, avail=9000, reserved_by=[], jobs=[
                              j["id"] for j in jobs if j["gpus"] == str(g)],
                          foreign=[dict(pid=99000 + g, mem=3000, user="bob")]))
    for k in range(queued):
        n += 1
        jobs.append(job(id=n, name=f"{'abc'[k % 3]}_eval_{n}", state="PENDING", reason="wait: GPU memory"))
        bars.append(dict(id=n, state="queued", start=now + 600 * k + 300, end=now + 600 * k + 4000,
                         gpus=[k % gpus], est=False, end_src="given", mem_mb=20480, mode="shareable",
                         user="alice", name="q", reason=None, service=0))
    return dict(dict(now=now, me=dict(user="alice", uid=1), gpus=cards, jobs=jobs, bars=bars, closed=[],
                     ended=dict(count=9, failed_today=2), config=dict(gpus="all"),
                     cores=dict(pool=32, used=8, free=24)), **more)


@pytest.mark.parametrize("w,h", ((60, 20), (80, 24), (80, 30), (136, 31), (89, 46), (140, 48), (200, 60)))
@pytest.mark.parametrize("sel", (0, 7, 40, 77))
def test_every_gpu_the_cursor_and_the_queue_fit_the_window(w, h, sel):
    lines, ids = tui.frame(busy(), sel=sel, width=w, height=h, last="step 1")
    text = "\n".join(lines)
    assert len(lines) == h and all(len(t) < w for t in lines) and len(ids) == 78
    assert all(re.search(f"\n[ ▸] GPU {g}  LOAD .* 9G free", text) for g in range(4))
    assert re.search(f"▸[ ■](├─|└─|◌)? ?.?#{ids[sel]} |▸ GPU .*#{ids[sel]}\\b|▸ +[├└]─ .*#{ids[sel]} ", text)
    queue = sum(t.count("◌ #") for t in lines if not t.startswith(" #"))
    assert 3 <= queue <= 8                                  # short: it scrolls
    assert text.count(f"#{ids[sel]} ") >= 2                 # its row, and the lines about it
    chart = lines[next((n for n, t in enumerate(lines) if t.startswith("┼ TIMELINE ")), h):]
    assert bool(chart) == (h >= 30)
    if chart:                                               # every GPU, and what runs on each
        assert [t[:5] for t in chart if t.startswith("GPU")] == [f"GPU {g}" for g in range(4)]
        tree = "\n".join(lines[:next(n for n, t in enumerate(lines) if t.startswith("┼ QUEUE "))])
        assert all(re.search(f"#{i}  +\\S.*G", tree) for i in ids[:8]) and tree.count("pid") == 4


@pytest.mark.parametrize("w,h,rows", ((136, 31, 8), (80, 30, 8), (80, 24, 8), (150, 48, 12)))
def test_what_runs_stays_under_its_gpu_in_a_low_window(w, h, rows):
    """name, memory (and the end, if it is wide) of each; two on a line when it is low."""
    snap = busy()
    lines, _ = tui.frame(snap, width=w, height=h, last="")
    tree = [t for t in lines if re.match(".{4}[├└]─ ", t)]
    assert len(tree) == rows
    first = [next(n for n, t in enumerate(lines) if t[2:7] == f"GPU {g}") for g in range(4)] + [99]
    for g, c in enumerate(snap["gpus"]):
        under = "\n".join(lines[first[g]:first[g + 1]])
        assert all(f"#{i} " in under for i in c["jobs"]) and str(c["foreign"][0]["pid"]) in under
        assert w < 100 or under.count("ends ") >= 2


def test_with_too_many_running_jobs_the_timeline_stays_and_the_gpu_names_them():
    lines, ids = tui.frame(busy(running=9), sel=20, width=136, height=31, last="")
    assert any(t.startswith("┼ TIMELINE ") for t in lines) and f"#{ids[20]}" in next(
        t for t in lines if t.startswith("▸ GPU"))


@pytest.mark.parametrize("h", (31, 48))
def test_the_layout_does_not_move_with_the_cursor(h):
    snap = busy()
    where = {tuple(n for n, t in enumerate(tui.frame(snap, sel=sel, width=136, height=h,
                                                     last="step 1" if sel < 8 else "")[0])
                   if t.startswith(("┼", "GPU"))) for sel in range(78)}
    assert len(where) == 1


def test_the_bar_of_the_job_under_the_cursor_is_lit_and_always_there(monkeypatch):
    monkeypatch.setenv("COLORTERM", "truecolor")
    snap = busy()
    lit = "\x1b[0;1;38;2;26;29;35;48;2;205;214;223m"
    near = [b["id"] for b in snap["bars"] if b["start"] < snap["now"] + 10 * 3600]
    for sel, jid in enumerate([j["id"] for j in snap["jobs"]]):
        lines, ids = tui.frame(snap, sel=sel, width=136, height=31, color=True, last="")
        chart = "\n".join(lines[next(n for n, t in enumerate(lines) if "TIMELINE" in t):-2])
        assert ids[sel] == jid and (lit in chart) == (jid in near), jid


@pytest.mark.parametrize("w", (60, 70, 76, 80, 99, 119, 160))
def test_a_closed_gpu_says_so_in_every_window(w):
    lines, _ = tui.frame(busy(closed=[1]), width=w, height=40, hist={g: [50] * 24 for g in range(4)}, last="")
    gpus = [t for t in lines if t.startswith("  GPU ")]
    assert [("closed" in t and t.endswith(": F"), t.endswith("9G free")) for t in gpus] == \
        [(g == 1, g != 1) for g in range(4)]


def many_users():
    """busy(), but only #1 (running) and #70 (the 62nd of the queue) are alice's."""
    snap = busy()
    for x in snap["jobs"] + snap["bars"]:
        if x["id"] not in (1, 70):
            x.update(user=f"user{x['id'] % 9}", uid=5000 + x["id"] % 9)
    return snap


def test_a_user_has_one_colour_on_the_whole_screen_and_never_that_of_an_error(monkeypatch):
    monkeypatch.setenv("COLORTERM", "truecolor")
    snap = many_users()
    look = Look().meet(snap)
    colors = dict(look.people)
    assert colors.pop("alice") == look.job and len(colors) == 10               # and bob, outside gpuq
    assert not {look.bad, look.alien, look.grey, look.job} & set(colors.values())
    lines, _ = tui.frame(snap, sel=9, width=150, height=50, color=True, last="")
    plain = [re.sub("\x1b\\[[0-9;]*m", "", t) for t in lines]
    assert "8 running (1 yours)" in plain[0] and "70 queued (1 yours)" in plain[0]
    chart = "\n".join(plain[next(n for n, t in enumerate(plain) if "TIMELINE" in t):])
    assert "#2 user2: " in chart and "#1 t " in chart                          # the user first, not you
    snap["bars"][-1]["start"] = None
    assert tui.whole(snap, [0, 1, 2, 3], 150, Look())[-1].count(snap["bars"][-1]["user"]) == 1


def test_your_jobs_have_a_place_on_the_timeline_before_those_of_the_others():
    snap = many_users()
    b = next(b for b in snap["bars"] if b["id"] == 70)
    b.update(start=snap["now"] + 4 * 3600, end=snap["now"] + 9 * 3600)
    lines, _ = tui.frame(snap, width=136, height=31, last="")
    chart = "\n".join(lines[next(n for n, t in enumerate(lines) if "TIMELINE" in t):-2])
    assert "#70 q" in chart and all(f"#{i} " in chart for i in range(1, 8))    # 7 lines for 8 running jobs
    assert re.search(r"\n\+3G +\+\d+ ", chart)                                # outside gpuq; jobs with no room


def test_lines_are_shared_running_jobs_first():
    assert gantt.share([(0, 0, 1), (1, 2, 5), (2, 3, 5), (3, 4, 5)], 11) == ({0: 1, 1: 3, 2: 3, 3: 4}, False)
    assert gantt.share([(0, 0, 1), (1, 1, 2)], 9) == ({0: 1, 1: 2}, True)       # all of it, and air
    assert gantt.share([(0, 3, 9), (1, 0, 9)], 2) == ({0: 1, 1: 1}, False)      # never less than a line


def test_a_running_job_is_on_the_screen_once():
    snap = busy(queued=3)
    lines, ids = tui.frame(snap, width=140, height=60, timeline=False)
    for i in ids:
        assert sum(f"#{i} " in t for t in lines) == 1
    assert ids[:8] == [i for c in snap["gpus"] for i in c["jobs"]]  # the cursor goes down the screen


def test_memory_over_what_was_asked_and_the_priority_are_in_the_row():
    snap = busy(gpus=1, running=1, queued=1)
    snap["jobs"][0].update(peak_mb=30000, used={0: 30000}, prio=7)
    lines, _ = tui.frame(snap, width=80, height=24, last="")
    row = next(t for t in lines if "├─ #1 " in t)
    assert "29.3/20.0G!" in row and "prio 7" in row
    assert "over what it asked" in "\n".join(tui.frame(snap, width=140, height=24, last="")[0])
    red = "\n".join(tui.frame(snap, width=80, height=24, color=True)[0])
    assert re.search("\x1b\\[0;1;[0-9;]*m29.3/20.0G!", red)


def test_a_folded_row_says_when_its_jobs_start():
    snap = busy(gpus=1, running=0, queued=0)
    for k in range(4):
        j = dict(busy(queued=1)["jobs"][-1], id=10 + k, seq=k, name=f"lr_{k}")
        snap["jobs"].append(j)
        snap["bars"].append(dict(busy(queued=1)["bars"][-1], id=10 + k, start=snap["now"] + 3600 * k + 10))
    lines, _ = tui.frame(snap, width=100, height=24)
    row = next(t for t in lines if "#10-13" in t)
    assert "4× lr_*" in row and "now → ~" in row and "GPU memory" in row


def test_the_command_is_shown_without_the_settings_before_it():
    assert tui.command(["env", "-u", "A", "B=1", "python", "t.py", "--lr", "1"]) == "… python t.py --lr 1"
    assert tui.command(["python", "t.py"]) == "python t.py" and tui.command([]) == ""
    assert tui.command(["env", "-S", "x y"]) == "env -S x y"


def test_the_search_leaves_the_gpus_as_they_are():
    lines, ids = tui.frame(busy(), width=140, height=45, query="b_eval")
    assert all("b_eval" in j["name"] for j in busy()["jobs"] if j["id"] in ids)
    assert "├─ #1 " in "\n".join(lines) and 1 not in ids


def test_pages_scroll_and_stay_in_their_text():
    text = [str(n) for n in range(100)]
    lines, off = tui.page("t", "", text, 10**6, 80, 24, Look())
    assert off == 100 - 22 and lines[-2] == "99" and "↑ 78 lines" in lines[-1]
    lines, off = tui.page("t", "", text, 0, 80, 24, Look(), end=True)
    assert off == 0 and lines[-2] == "99"
    lines, off = tui.page("t", "", text, 5, 80, 24, Look(), fixed=2)
    assert lines[1:4] == ["0", "1", "7"]
    assert len(tui.page("t", "", ["one"], 3, 80, 24, Look())[0]) == 24


# ---------------------------------------------------------------- the new keys, in a real terminal

def test_the_cursor_jumps(env, top):
    held(env, *[f"{a}{b}" for a in "abcdef" for b in "uvwxyz"])
    t = top()
    t.keys("\x1b[6~").wait("▸ ‖ #11")
    t.keys("\x1b[F").wait("▸ ‖ #36")
    t.keys("\x1b[5~").wait("▸ ‖ #26")
    t.keys("\x1b[H").wait("▸ ‖ #1 ")


def test_the_log_is_live_and_scrolls(env, top):
    s = env.sched()
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sh", "-c",
                   "seq 100; until test -e more; do sleep 0.1; done; echo the end; sleep 60")
    env.wait_state(s, j, "RUNNING")
    t = top()
    t.wait(f"#{j} ", "log 100")                             # the last line, without any key
    t.keys("l").wait(f"LOG OF #{j}", "99 100")
    t.keys("\x1b[H").wait("1 2 3", "End: follow it again")
    (env.tmp / "more").write_text("")
    t.keys("\x1b[F").wait("100 the end", timeout=15)
    t.keys("\x1b").wait("QUEUE", "q quit")
    env.gq("cancel", j)


def test_requeue_and_free_from_the_keys(env, top):
    s = env.sched()
    j = env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "1234.91")
    g = env.wait_state(s, j, "RUNNING")["gpus"]
    t = top()
    t.keys("R").wait("start again from zero, same id? [y/N]")
    t.keys("n\n").wait("q quit")
    assert env.job(j)["attempt"] == 0 and env.job(j)["state"] == "RUNNING"
    t.keys("F").wait("closed now: none")
    t.keys(f"{g}\n").wait("1 of your jobs run there")
    t.keys("y\n").wait(f"closed to your jobs: GPU {g}")
    env.run_until(s, lambda: env.job(j)["attempt"] == 1 and env.job(j)["state"] == "RUNNING")
    assert env.job(j)["gpus"] != g
    t.keys(" ").wait("closed to your jobs: F")
    t.keys("F").wait(f"closed now: {g}")
    t.keys(f"{g}\n").wait("closed to your jobs: no GPU")
    env.gq("cancel", j)
    env.wait_state(s, j, "CANCELLED")
    t.keys("f").wait(f"– #{j}")
    t.keys("R").wait(f"queued again: #{j}")
    assert env.job(j)["state"] == "PENDING"


def test_the_whole_timeline_and_the_keys_take_the_screen(env, top):
    held(env, "a")
    t = top(rows=24, cols=80)
    t.keys("t").wait("TIMELINE", "GPU 3", "Esc back")
    t.keys("\x1b").wait("q quit", "QUEUE")
    t.keys("?").wait("the view", "↓", "Esc back")            # more than 24 lines: it scrolls
    t.keys("\x1b[F").wait("change the shared GPU set")
    t.keys("q").wait("QUEUE", "q quit")
