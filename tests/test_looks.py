"""The looks of gq top: themes, bars, layouts, and the setup that a user opens with m."""
import json
import os
import re

import pytest

from gpuq import gantt, looks, store, tui
from gpuq.looks import OPTIONS, PAGES, ROLES, THEMES, Look, Setup
from gpuq.ops import UserError
from test_queue import held
from test_top import DOWN, LEFT, RIGHT, busy, many_users, top  # noqa: F401 (top: a fixture)

UP, TAB, ESC = "\x1b[A", "\t", "\x1b"


def plain(lines):
    return [re.sub("\x1b\\[[0-9;]*[mK]", "", t) for t in lines]


def press(setup, *keys):
    """The answer to the last key."""
    for k in keys:
        did = setup.key(k.encode(), tui.UP, tui.DOWN, tui.LEFT, tui.RIGHT)
    return did


@pytest.mark.parametrize("name", THEMES)
def test_every_text_of_a_theme_can_be_read(name):
    look = Look({"theme": name}, "true")
    assert look.theme == name and len(THEMES) == 20
    for color in [getattr(look, r) for r in ROLES if r not in ("bg", "row", "hair")] + look.users:
        assert gantt.contrast(color, look.bg) >= 4.5
    assert gantt.contrast(look.fg, look.row) >= 4.5 and look.bad != look.run


def test_without_a_choice_the_look_is_classic(monkeypatch):
    look = Look()
    assert (look.job, look.accent, look.bad, look.grey) == (gantt.BLUE, gantt.CYAN, gantt.RED, gantt.GREY)
    assert list(THEMES)[:4] == ["classic", "indigo", "orange", "lime"]
    assert (look.memory, look.length, look.load, look.bars, look.heads) == ("line", 10, "dots", "line", "rule")
    assert [look.fill(p) for p in (10, 60, 90)] == ["run", "held", "bad"]          # the memory, by level
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert tui.frame(busy(), color=True, last="")[0] == tui.frame(busy(), look=Look({}, "true"), last="")[0]


@pytest.mark.parametrize("key", [k for k in OPTIONS if k != "reset"])
def test_every_choice_fits_every_window(key):
    snaps = busy(running=3), many_users(), busy(running=0, queued=0)
    page = next(p for p in PAGES if key in [f[0] for f in PAGES[p]])
    for value in OPTIONS[key]:
        for mode in ("true", None):
            look = Look({key: value}, mode)
            setup = Setup({key: value})
            setup.page = page
            assert getattr(look, key) == value
            for w, h in ((150, 50), (134, 37), (80, 24), (60, 18)) if mode else ((99, 40),):
                for snap in snaps:
                    for kw in ({}, {"setup": setup}):
                        lines, _ = tui.frame(snap, 2, w, h, look=look, hist={0: [5, 99] * 12}, last="x", **kw)
                        assert len(lines) == h and max(map(len, plain(lines))) < w
                        assert ("SETUP" in "\n".join(lines)) == bool(kw)
                        assert mode or "\x1b" not in "".join(lines)


def test_a_choice_shows_on_the_screen():
    def text(w=134, h=40, **conf):
        return "\n".join(plain(tui.frame(busy(), 0, w, h, look=Look(conf, "true"), hist={0: [50] * 24}, last="")[0]))
    base = text()
    assert "MEM ━━━━━━━━━━ 54/93G" in base and "┼ QUEUE" in base and "├─" in base
    assert "MEM [||||||||||||||          ] 54" in text(memory="htop", length=24)
    assert " QUEUE " in text(heads="chip") and "┼" not in text(heads="chip")
    assert "╰─" in text(tree="round") and "─ #" not in text(tree="none")
    assert text(place="above").index("TIMELINE") < text(place="above").index("QUEUE")
    assert "TIMELINE" not in text(place="off") and base.index("QUEUE") < base.index("TIMELINE")
    assert "\n\n  GPU 1" in text(air="spaced") and "\n\n  GPU 1" not in base
    def hours(t):
        return len(re.findall(r"\d\d:00", next(ln for ln in t.split("\n") if "TIMELINE" in ln)))
    assert hours(text(hours=6)) < hours(base) and "#8 " in text(hours=48)
    assert "┃" in base and "║" in text(nowline="║")
    assert len(re.findall("◌ #", text(h=60, queue=20))) > len(re.findall("◌ #", text(h=60)))


def test_the_stripes_of_a_memory_bar_say_who_holds_it():
    snap = busy(gpus=1)
    c = snap["gpus"][0]
    c.update(total=100, avail=30)
    a, b = snap["jobs"][:2]
    a.update(mem_mb=30, used={"0": 20})                      # through the socket a GPU number is text
    b.update(mem_mb=10, used={0: 10}, user="bob")
    look = Look({}, "true").meet(snap)
    cells = look.job_bar(c, [a, b, dict(pid=9, mem=20)], 20)
    assert "".join(ch for ch, _ in cells) == "▌▌▌▌▌▌││╱╱╱╱╱╱······"
    assert cells[0][1][0] == look.job and cells[4][1][0] == look.shade(look.job, .45)
    assert cells[6][1][0] == look.people["bob"] and cells[8][1][0] == look.alien


def test_a_light_theme_brings_its_background_to_every_cell():
    look = Look({"theme": "paper"}, "true")
    for line in look.paint(tui.frame(busy(), look=look, last="")[0]):
        assert line.startswith("\x1b[0;38;2;38;39;43;48;2;251;250;247m") and line.endswith("\x1b[K")
        assert all("48;2;" in code for code in re.findall("\x1b\\[([0-9;]*)m", line))
    dark = ["\x1b[0mx"]
    assert Look({}, "true").paint(dark) == dark                 # that of the terminal
    assert Look({"background": "theme"}, "true").paint(dark) != dark
    assert Look({"theme": "paper", "background": "terminal"}, "true").paint(dark) == dark
    assert Look({"theme": "paper"}).paint(["x"]) == ["x"]        # no colours: plain text


@pytest.mark.parametrize("conf", [
    None, [], "lime", 7, {"theme": "none"}, {"theme": ["lime"]}, {"length": "10"}, {"length": True},
    {"colours": 3}, {"colours": {"classic": [1]}}, {"colours": {"classic": {"job": "red", "bad": None, "x": "#000000"}}}])
def test_a_broken_choice_counts_as_none(conf):
    assert vars(Look(conf)) == vars(Look()) and Setup(conf).result() == {}
    assert looks.load({"top": conf}) == (conf if isinstance(conf, dict) else {})


def test_the_setup_keeps_only_what_is_not_the_default():
    s = Setup({"theme": "lime", "old_option": 1})
    assert press(s, LEFT) is None and s.look(None).theme == "orange"
    press(s, RIGHT, RIGHT)
    assert s.result() == {"theme": "amber"}
    press(s, TAB, UP, RIGHT)
    assert s.page == "bars" and s.result() == {"theme": "amber", "bars": "solid"}
    press(s, "\x1b[Z", UP, RIGHT)
    assert s.value("reset") == "defaults" and s.result() == {} and s.look(None).theme == "classic"
    press(s, UP, UP, UP, RIGHT)                                # a new choice, from the defaults
    assert s.result() == {"theme": "indigo"} and s.value("reset") == "as set"
    assert press(s, "\n") == "save" and press(s, ESC) == "close"


def test_a_colour_is_typed_or_chosen_for_its_theme():
    s = Setup({})
    s.page = "colours"
    press(s, *"ff80zz00")                                      # z is no such character
    assert s.result() == {"colours": {"classic": {"job": "#ff8000"}}} and s.look(None).job == (255, 128, 0)
    press(s, *"12")
    with pytest.raises(UserError, match="6 characters"):
        press(s, DOWN)
    assert s.look(None).job == (255, 128, 0)
    press(s, *["\x7f"] * 6, "\n")                              # empty: that of the theme
    assert s.result() == {}
    press(s, RIGHT)
    first = s.look(None).job
    assert first == looks.rgb(looks.SWATCHES[0]) and press(s, LEFT) is None and s.result() == {}
    s.page, s.at = "theme", 0
    press(s, RIGHT)
    s.page = "colours"
    press(s, RIGHT)
    assert list(s.result()["colours"]) == ["indigo"]


def test_m_opens_the_setup_and_enter_keeps_it(env, top):  # noqa: F811
    a, = held(env, "a")
    store.save_prefs(notify_cmd="true")
    t = top(rows=37, cols=134)
    t.keys("m").wait("SETUP", "‹ classic ›", "1 of 20", "Enter save")
    t.keys(RIGHT, RIGHT, RIGHT).wait("‹ lime ›", "4 of 20")
    t.keys(TAB).wait("‹ line ›", "timeline bars")
    t.keys(DOWN, RIGHT).wait("‹ 16 ›", "━" * 16)
    t.keys("\n").wait("saved in", "QUEUE")
    with open(store.prefs_path()) as f:
        assert json.load(f) == {"notify_cmd": "true", "top": {"theme": "lime", "length": 16}}
    t.keys("m", RIGHT).wait("‹ amber ›")
    t.keys(ESC).wait("QUEUE", "q quit")
    assert store.load_prefs()["top"]["theme"] == "lime" and env.job(a)["mode"] == "shareable"
    t.keys("M", "m").wait("SETUP")                             # M is no key
    assert env.job(a)["mode"] == "shareable"
    assert "░" * 16 in env.gq("top", "--once", "--width", "134")   # plain text, the same length


def test_a_setup_that_cannot_be_saved_says_so(env, top):  # noqa: F811
    held(env, "a")
    os.makedirs(os.path.dirname(os.path.dirname(store.prefs_path())), exist_ok=True)
    with open(os.path.dirname(store.prefs_path()), "w"):       # a file in the place of the folder
        pass
    t = top()
    t.keys("m", RIGHT, "\n").wait("not saved", "SETUP", "‹ indigo ›")
    t.keys(ESC).wait("QUEUE", "q quit")
