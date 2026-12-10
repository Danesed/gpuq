"""gq version and gq upgrade. A local bare git repository stands in for
GitHub: no network is used. The root case runs with a patched geteuid and a
fetched install.sh that only records that it ran."""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

from gpuq import upgrade
from test_security_r2 import dry_run, make_tree

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c",
       "init.defaultBranch=main", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]


def git(cwd, *args):
    return subprocess.run(GIT + list(args), cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def write(base, rel, text, mode=0o644):
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    os.chmod(p, mode)


FAKE_INSTALL = '#!/bin/bash\necho "ran $*" >> "$UPGRADE_MARK"\n'


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A bare repository: tag v1 (first commit), then main with x.py
    changed and y.py added. Returns (url, sha_v1, sha_main)."""
    work = tmp_path / "work"
    for rel, text in (("LICENSE", "MIT\n"), ("bin/gq", "#!/usr/bin/env python3\n"),
                      ("bin/gpuq", "#!/usr/bin/env python3\n"),
                      ("gpuq/__init__.py", '__version__ = "9.9.9"\n'),
                      ("gpuq/x.py", "X = 1\n"), ("gpuq/web/app.js", "// js\n"),
                      ("README.md", "readme\n")):
        write(work, rel, text)
    write(work, "install.sh", FAKE_INSTALL, 0o755)
    git(tmp_path, "init", "-q", str(work))
    git(work, "add", "-A")
    git(work, "commit", "-qm", "one")
    git(work, "tag", "v1")
    v1 = git(work, "rev-parse", "HEAD")
    write(work, "gpuq/x.py", "X = 2\n")
    write(work, "gpuq/y.py", "Y = 1\n")
    write(work, "README.md", "readme 2\n")  # not installed: not listed
    git(work, "add", "-A")
    git(work, "commit", "-qm", "two")
    main = git(work, "rev-parse", "HEAD")
    bare = tmp_path / "gpuq.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(bare))
    # the installed copy: the files of v1 and a VERSION file, as install.sh writes it
    inst = tmp_path / "opt"
    for rel in ("LICENSE", "bin/gq", "bin/gpuq", "gpuq/__init__.py", "gpuq/x.py",
                "gpuq/web/app.js"):
        write(inst, rel, git(work, "show", f"v1:{rel}") + "\n")
    write(inst, "VERSION", f"version=9.9.9\ncommit={v1}\ninstalled=2026-12-01T10:00:00Z\n")
    monkeypatch.setattr(upgrade, "PREFIX", str(inst))
    monkeypatch.setenv("UPGRADE_MARK", str(tmp_path / "mark"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tmpd = tmp_path / "tmp"
    tmpd.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmpd))
    return str(bare), v1, main


def gq(env, *args):
    return env.gq(*args)


def ran(tmp_path):
    p = tmp_path / "mark"
    return p.read_text() if p.exists() else ""


# ---------------------------------------------------------------- version

def test_version_reads_the_version_file(env, remote):
    out = gq(env, "version", "--offline")
    assert "gpuq 9.9.9, commit " + remote[1][:10] in out
    assert "installed by install.sh on 2026-12-01T10:00:00Z" in out


def test_version_of_a_source_tree_reads_the_git_head(tmp_path):
    work = tmp_path / "w"
    write(work, "a", "a")
    git(tmp_path, "init", "-q", str(work))
    git(work, "add", "-A")
    git(work, "commit", "-qm", "c")
    sha = git(work, "rev-parse", "HEAD")
    assert upgrade.git_head(str(work)) == sha
    git(work, "pack-refs", "--all")  # the branch now lives in packed-refs only
    assert upgrade.git_head(str(work)) == sha
    assert upgrade.installed(str(work))[1] == sha
    assert upgrade.git_head(str(tmp_path / "none")) is None


def test_version_check_is_cached_and_never_fails(env, remote, tmp_path):
    url, v1, main = remote
    out = gq(env, "version", "--repo", url)
    assert f"GitHub main: commit {main[:10]}" in out and "sudo gq upgrade" in out
    os.rename(url, url + ".gone")      # the remote is gone: the cache answers
    assert upgrade.latest(url)[0] == main
    assert upgrade.latest(url, refresh=True) == (None, None)
    out = gq(env, "version", "--repo", str(tmp_path / "nowhere.git"))
    assert "not reachable" in out      # a failed check is one line, not an error


def test_version_says_up_to_date(env, remote, tmp_path):
    url, v1, main = remote
    (tmp_path / "opt" / "VERSION").write_text(f"version=9.9.9\ncommit={main}\n")
    assert "up to date" in gq(env, "version", "--repo", url)


# ---------------------------------------------------------------- upgrade

def test_upgrade_needs_root(env, remote, tmp_path):
    with pytest.raises(SystemExit, match="run it as root"):
        gq(env, "upgrade", "--repo", remote[0], "--yes")
    assert not ran(tmp_path)


def test_upgrade_dry_run_shows_the_change_and_installs_nothing(env, remote, tmp_path):
    url, v1, main = remote
    out = gq(env, "upgrade", "--repo", url, "--dry-run")
    assert f"installed: gpuq 9.9.9, commit {v1[:10]}" in out
    assert f"new:       commit {main[:10]}" in out
    assert "  M gpuq/x.py" in out and "  + gpuq/y.py" in out
    assert "README" not in out and "app.js" not in out   # only changed, installed files
    assert "nothing installed" in out
    assert not ran(tmp_path)
    assert os.listdir(tmp_path / "tmp") == []             # the fetched copy is removed


def test_upgrade_as_root_runs_the_fetched_install_sh(env, remote, tmp_path, monkeypatch):
    url, v1, main = remote
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    out = gq(env, "upgrade", "--repo", url, "--yes")
    assert ran(tmp_path) == "ran \n" and f"commit {main[:10]} installed" in out
    gq(env, "upgrade", "--repo", url, "--dry-run")      # root dry run: install.sh --dry-run
    assert ran(tmp_path).endswith("ran --dry-run\n")
    assert os.listdir(tmp_path / "tmp") == []


@pytest.mark.parametrize("which", ["tag", "sha"])
def test_upgrade_to_a_tag_or_a_commit(env, remote, tmp_path, monkeypatch, which):
    url, v1, main = remote
    (tmp_path / "opt" / "VERSION").write_text(f"version=9.9.9\ncommit={main}\n")
    out = gq(env, "upgrade", "--repo", url, "--dry-run", "--ref",
             "v1" if which == "tag" else v1)
    assert f"new:       commit {v1[:10]}" in out


def test_upgrade_same_commit_does_nothing(env, remote, tmp_path, monkeypatch):
    url, v1, main = remote
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    out = gq(env, "upgrade", "--repo", url, "--ref", "v1", "--yes")
    assert "already installed" in out and not ran(tmp_path)
    gq(env, "upgrade", "--repo", url, "--ref", "v1", "--yes", "--force")
    assert ran(tmp_path) == "ran \n"


def test_upgrade_asks_first(env, remote, tmp_path, monkeypatch):
    url = remote[0]
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(sys, "stdin", open(os.devnull))
    with pytest.raises(SystemExit, match="add --yes"):   # no terminal: no silent install
        gq(env, "upgrade", "--repo", url)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda q: "n")
    assert "nothing changed" in gq(env, "upgrade", "--repo", url)
    assert not ran(tmp_path)
    monkeypatch.setattr("builtins.input", lambda q: "y")
    gq(env, "upgrade", "--repo", url)
    assert ran(tmp_path) == "ran \n"


@pytest.mark.parametrize("ref", ["-x", "--upload-pack=touch /tmp/p", "a..b", "a b", ""])
def test_upgrade_refuses_bad_refs(env, remote, ref):
    with pytest.raises(SystemExit, match="bad ref"):
        gq(env, "upgrade", "--repo", remote[0], "--dry-run", f"--ref={ref}")


def test_upgrade_unknown_ref_or_no_install_sh(env, remote, tmp_path, monkeypatch):
    url = remote[0]
    with pytest.raises(SystemExit, match="git fetch failed"):
        gq(env, "upgrade", "--repo", url, "--dry-run", "--ref", "nosuchbranch")
    work = tmp_path / "work"
    git(work, "rm", "-q", "install.sh")
    git(work, "commit", "-qm", "no installer")
    git(work, "push", "-q", url, "main")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    with pytest.raises(SystemExit, match="no install.sh"):
        gq(env, "upgrade", "--repo", url, "--yes")
    assert os.listdir(tmp_path / "tmp") == []


def safe(tree):
    """git writes with the caller's umask: take group and other write away."""
    for d, dirs, files in os.walk(tree):
        for n in dirs + files:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~0o022)


def test_install_sh_records_the_commit(tmp_path):
    """install.sh reads the commit of a git checkout from its files and
    writes it to /opt/gpuq/VERSION (here: the dry-run line)."""
    src = make_tree(tmp_path)
    git(tmp_path, "init", "-q", str(src))
    git(src, "add", "-A")
    git(src, "commit", "-qm", "c")
    sha = git(src, "rev-parse", "HEAD")
    safe(src)
    r = dry_run(src, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"+ write /opt/gpuq/VERSION (gpuq {upgrade.__version__}, commit {sha})" in r.stdout
    git(src, "-c", "advice.detachedHead=false", "checkout", "-q", sha)   # detached (as gq upgrade)
    safe(src)
    assert f"commit {sha})" in dry_run(src, tmp_path).stdout
    shutil.rmtree(src / ".git")
    assert "commit unknown)" in dry_run(src, tmp_path).stdout
