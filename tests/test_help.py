"""gq help / gpuq help list every command; typos never become queued jobs."""
import pytest

from gpuq import cli


def test_gq_help_lists_every_command(capsys):
    cli.main(["help"], name="gq")
    out = capsys.readouterr().out
    for name in cli.parser()._subparsers._group_actions[0].choices:
        if name != "list":  # alias of ls, shown as ls
            assert f"gq {name}" in out
    assert "gpuq [options] CMD" in out


@pytest.mark.parametrize("argv", [["help"], []])
def test_gpuq_help_and_bare(argv, capsys):
    cli.main(argv, name="gpuq")
    assert "gq: manage the queue" in capsys.readouterr().out


def test_gq_help_topic(capsys):
    cli.main(["help", "cancel"], name="gq")
    assert "usage: gq cancel" in capsys.readouterr().out


def test_unknown_word_is_refused_not_queued():
    with pytest.raises(SystemExit, match="no gq command"):
        cli.main(["lsit"], name="gq")


def test_list_is_ls():
    a = cli.parser().parse_args(["list"])
    assert a.command == "list"
