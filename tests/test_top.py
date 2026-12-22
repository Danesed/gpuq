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

from gpuq import tui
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
    t.keys(DOWN, "\n").wait("change #2 b", "‹ any ›", "Enter save", "Esc close")
    t.keys(RIGHT, RIGHT).wait("‹ 1 ›", "was any")          # any -> 0 -> 1
    t.keys(DOWN, RIGHT, RIGHT, RIGHT).wait("‹ 3 ›")
    t.keys(DOWN, "2", "0", "g").wait("‹ 20G ›", "was 1.0G")
    t.keys("\n").wait("#2 b  priority 0 → 3 · GPU any → [1] · memory 1.0G → 20.0G")
    r = env.job(b)
    assert (r["gpu_ids"], r["prio"], r["mem_mb"], r["mode"]) == ("1", 3, 20480, "shareable")
    assert env.job(a)["prio"] == 0
    t.wait("▸ 2 ‖")                                         # b is first now; the cursor followed it


def test_escape_closes_the_card_and_changes_nothing(env, top):
    a, = held(env, "a")
    t = top()
    t.keys("\n").wait("change #1 a")
    t.keys(DOWN, "7").wait("‹ 7 ›")
    t.keys("\x1b").wait("q quit")
    assert env.job(a)["prio"] == 0


def test_marked_jobs_change_together(env, top):
    a, b, c = held(env, "a", "b", "c")
    env.gq("set", b, "--prio", "4")                       # order: b a c
    t = top()
    t.keys(" ", " ").wait("2 marked", "■")
    t.keys("\n").wait("change 2 jobs", "#2 #1", "various")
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
    t.keys("\n").wait("change #1 a", "place", "among your queued jobs", "Esc close")
    t.keys("9", "\n").wait("among --gpu-ids 9", "change #1 a")  # a long message is not cut


def test_the_last_line_names_what_the_job_can_do(env):
    def words(**j):
        return dict(tui.keys_for(dict({"mine": True, "state": "PENDING"}, **j)))
    assert words()["Enter"] == "change" and words()["h"] == "hold"
    assert words(state="HELD")["h"] == "release"
    assert "Enter" not in words(state="RUNNING") and words(state="RUNNING")["c"] == "cancel"
    assert words(state="FAILED")["r"] == "retry"
    assert "c" not in words(mine=False) and "Enter" not in words(mine=False)
    assert tui.split_keys(b"++\x1b[A\x1b[3~\x1bx\x1b") == [b"+", b"+", b"\x1b[A", b"\x1b[3~",
                                                          b"\x1bx", b"\x1b"]
