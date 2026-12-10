"""gq help / gpuq help list every command; typos never become queued jobs."""
import pytest

from gpuq import cli


def names():
    return [n for n in cli.parser()._subparsers._group_actions[0].choices
            if n not in ("list", "submit", "release", "status", "ui", "help")]  # named in a line of another


def test_gq_help_names_every_command(capsys):
    cli.main(["help"], name="gq")
    out = capsys.readouterr().out
    for name in names():
        assert f"gq {name}" in out, name
    for word in ("gq release", "gq status", "gq ui", "gpuq CMD", "gq help agents"):
        assert word in out
    assert "\x1b" not in out  # no colour in a pipe


def test_gq_help_all_lists_every_command(capsys):
    cli.main(["help", "all"], name="gq")
    out = capsys.readouterr().out
    for name in names() + ["release", "status", "ui", "help"]:
        assert f"gq {name}" in out
    assert "gpuq [options] CMD" in out


@pytest.mark.parametrize("argv,name", [(["help"], "gpuq"), ([], "gpuq"), (["-h"], "gq")])
def test_guide_everywhere(argv, name, capsys):
    cli.main(argv, name=name)
    assert "Start a job" in capsys.readouterr().out


def test_help_agents_is_the_agents_file(capsys):
    import os
    from gpuq import onboard
    cli.main(["help", "agents"], name="gq")
    assert capsys.readouterr().out.strip() == onboard.AGENTS.strip()
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "AGENTS.md")
    assert open(path).read().strip() == onboard.AGENTS.strip()  # one source: python3 -m gpuq.cli help agents > AGENTS.md


def test_gq_help_topic(capsys):
    cli.main(["help", "cancel"], name="gq")
    assert "usage: gq cancel" in capsys.readouterr().out


def test_unknown_word_is_refused_not_queued():
    with pytest.raises(SystemExit, match="no gq command"):
        cli.main(["lsit"], name="gq")


def test_list_is_ls():
    a = cli.parser().parse_args(["list"])
    assert a.command == "list"
