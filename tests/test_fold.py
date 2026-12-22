"""Similar queued jobs on one line: in gq, gq ls, gq top and the web page."""
from gpuq import api, tui, view, web
from test_queue import held
from test_top import DOWN, UP, top  # noqa: F401 - top is a fixture


def rows(*names, **kw):
    base = dict(uid=1, state="PENDING", prio=0, gpu_ids=None, mem_mb=8, mode="shareable",
                require_idle=0, ngpus=1, cores=4, after_ok=[], after_any=[], trig_ok=1)
    return [dict(base, id=i, seq=i, name=n, **kw) for i, n in enumerate(names, 10)]


def test_what_is_folded():
    one = view.fold(rows("ev_s0of4", "ev_s1of4", "ev_s2of4", "ev_s3of4"))
    assert [(view.id_text(r), r["name"], r["ids"]) for r in one] == [
        ("10-13", "ev_s*of4", [10, 11, 12, 13])]
    assert view.fold(rows("same", "same", "same"))[0]["name"] == "same"
    for apart in (rows("ev_0", "ev_1"), rows("train", "eval", "merge"),
                  rows("ev_0", "ev_1", "ev_2", state="RUNNING"),
                  rows("ev_0", "ev_1", "ev_2", state="DONE")):
        assert view.fold(apart) == apart
    mixed = rows("ev_0", "ev_1", "ev_2", "ev_3")
    mixed[1] = dict(mixed[1], prio=5)
    assert view.fold(mixed) == mixed
    gap = rows("ev_0", "ev_1", "ev_2")
    gap[2] = dict(gap[2], id=99)
    assert view.id_text(view.fold(gap)[0]) == "10 +2"


def test_gq_and_gq_ls_show_one_line(env):
    env.gq("run", "-q", "--array", "0-3", "--hold", "--name", "ev", "true", "{i}")
    env.gq("run", "-q", "--hold", "--name", "other", "true")
    for text in (env.gq("ls"), view.home(api.call("snapshot"))):
        line, = (x for x in text.splitlines() if "ev-" in x)
        assert "1-4" in line and "4 held" in line and "ev-*" in line and "gq release 1-4" in line
        assert "other" in text and "5 held" in text
    assert sum("ev-" in x for x in env.gq("ls", "-a").splitlines()) == 4


def test_a_key_in_gq_top_acts_on_the_whole_line(env, top):  # noqa: F811
    ids = held(env, "ev_0", "ev_1", "ev_2", "zz")
    t = top()
    t.wait("‖ #1-3 3× ev_*")
    t.keys("+").wait("(and 2 more)")
    assert [env.job(i)["prio"] for i in ids] == [1, 1, 1, 0]
    t.keys("]").wait("place 1 → 2")
    db_order = sorted(ids, key=lambda i: (-env.job(i)["prio"], env.job(i)["seq"]))
    assert db_order == [ids[3], *ids[:3]]
    t.keys(" ").wait("3 marked")
    t.keys("\x1b").wait("Space mark")
    t.keys("x").wait("ev_0", "ev_1", "ev_2")


def order(env, ids):
    return "".join(env.job(i)["name"][-1] for i in sorted(
        ids, key=lambda i: (-env.job(i)["prio"], env.job(i)["seq"])))


def test_brackets_move_what_the_line_shows(env, top):  # noqa: F811
    ids = held(env, "zz", "ev_0", "ev_1", "ev_2", "ev_3")
    t = top()
    t.wait("‖ #2-5 4× ev_*")
    t.keys("/").wait("search (empty")
    t.keys("ev_2\n").wait("search: ev_2")
    t.keys("[").wait("place 4 → 2")                       # one job, past the line of the others
    assert order(env, ids) == "z2013"
    t.keys("/").wait("search (empty")
    t.keys("\n").wait("zz")
    t.keys("x").wait("ev_0", "ev_3")
    t.keys(*[UP] * 5, DOWN, DOWN, " ", DOWN, " ").wait("2 marked")   # 0 and 3
    t.keys("[").wait("(and 1 more)")
    assert order(env, ids) == "z0321"
    t.keys("]").wait("(and 1 more)")
    assert order(env, ids) == "z2031"


def test_space_on_a_partly_marked_line_marks_all_of_it(env, top):  # noqa: F811
    held(env, "ev_0", "ev_1", "ev_2")
    t = top()
    t.wait("‖ #1-3 3× ev_*")
    t.keys("x").wait("ev_0", "ev_1")
    t.keys(" ").wait("1 marked")
    t.keys("x").wait("‖ #1-3 3× ev_*")
    t.keys(" ").wait("3 marked")


def test_the_page_gets_the_same_groups(env):
    ids = held(env, "ev_0", "ev_1", "ev_2", "zz")
    ui = web.UI()
    assert ui.state()["groups"] == [{"ids": ids[:3], "name": "ev_*", "text": "1-3"}]
    ui.act("/api/jobs/move", {"ids": ids[:3], "after": ids[3]})
    order = sorted(ids, key=lambda i: env.job(i)["seq"])
    assert order == [ids[3], *ids[:3]]


def test_the_cursor_stays_on_its_job_when_the_lines_fold(env):
    ids = held(env, "aa", "ev_0", "ev_1", "ev_2")
    snap = api.call("snapshot")
    assert tui.row_at(tui.shown(snap), ids[3], 0) == 1
    assert tui.row_at(tui.shown(snap, folded=False), ids[3], 0) == 3
    assert tui.row_at([], None, 0) == 0
