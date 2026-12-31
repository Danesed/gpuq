"""`gq version` and `gq upgrade`: show the installed version; install another
one from GitHub.

Trust: `sudo gq upgrade` runs, as root, the install.sh of the code it fetches.
It fetches only from UPSTREAM (or the --repo URL that root types), at the ref
that root names (default main), into a new folder that only root can change.
It never runs code from a user's folder. Anyone who can push to the repo (or
who controls GitHub, or the network if the URL is not https) can therefore
run code as root on the next upgrade: see docs/SECURITY.md, "Upgrades".
Standard library and git only.
"""
import argparse
import hashlib
import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import tempfile
import time

from . import __version__, osread
from .ops import UserError

UPSTREAM = "https://github.com/Danesed/gpuq.git"
PACKAGE = "https://github.com/Danesed/gpuq/releases/latest/download/gpuq_all.deb"
# The folder that holds gpuq/ and bin/: /opt/gpuq after install.sh.
PREFIX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
SHA_RE = re.compile(r"[0-9a-f]{40}")
CHECK_TTL = 6 * 3600  # seconds a remote lookup of gq version is reused
CHECK_TIMEOUT = 5.0


def git_env():
    """A fixed environment for git. HOME is the home of the real user id (as
    root: root's, never the home of the user who called sudo), so git reads
    only that user's own ~/.gitconfig."""
    try:
        home = pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:
        home = "/"
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": home, "LC_ALL": "C",
            "GIT_TERMINAL_PROMPT": "0"}


# ---------------------------------------------------------------- version

def read_version_file(prefix=None):
    """The VERSION file that install.sh writes, or the package brings (key=value
    lines; package=deb), or {}."""
    try:
        text = osread.read_text(os.path.join(prefix or PREFIX, "VERSION"), 4096)
    except OSError:
        return {}
    return dict(ln.split("=", 1) for ln in text.splitlines() if "=" in ln)


def git_head(tree):
    """The commit of a git checkout, read from its files (no git process, so
    no repository config is ever run). None if unknown."""
    g = os.path.join(tree, ".git")
    try:
        head = osread.read_text(os.path.join(g, "HEAD"), 200).strip()
        if head.startswith("ref: "):
            ref = head[5:]
            if not re.fullmatch(r"refs/[A-Za-z0-9._/-]+", ref) or ".." in ref:
                return None
            try:
                head = osread.read_text(os.path.join(g, ref), 64).strip()
            except FileNotFoundError:
                head = next((ln.split()[0] for ln in osread.lines(os.path.join(g, "packed-refs"))
                             if ln.rstrip().endswith(" " + ref)), "")
    except OSError:
        return None
    return head if SHA_RE.fullmatch(head) else None


def installed(prefix=None):
    """(version, commit, how): what this gq runs."""
    prefix = prefix or PREFIX
    v = read_version_file(prefix)
    if v.get("package"):
        return (v.get("version", __version__), v.get("commit", "unknown"),
                f"installed as a {v['package']} package in {prefix}")
    if v:
        return (v.get("version", __version__), v.get("commit", "unknown"),
                f"installed by install.sh on {v.get('installed', '?')} in {prefix}")
    return __version__, git_head(prefix) or "unknown", f"run from the source folder {prefix}"


def remote_head(repo, branch="main", timeout=CHECK_TIMEOUT):
    """The commit of BRANCH in REPO, by `git ls-remote` (no code is fetched)."""
    r = osread.run(["git", "ls-remote", "--heads", "--", repo, f"refs/heads/{branch}"],
                   capture_output=True, timeout=timeout, cwd="/", env=git_env(),
                   stdin=subprocess.DEVNULL)
    if r.returncode:
        raise UserError(f"git ls-remote {repo}: {r.stderr.strip()[:300]}")
    sha = (r.stdout.split() or [None])[0]
    return sha if sha and SHA_RE.fullmatch(sha) else None


def cache_path():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "gpuq", "upstream.json")


def latest(repo=UPSTREAM, ref="main", refresh=False):
    """(commit, age_s) of REF upstream: from a cache younger than CHECK_TTL,
    else from one ls-remote with a short timeout. (None, None) on any problem:
    a version check never fails a command."""
    path, now = cache_path(), time.time()
    try:
        c = json.loads(osread.read_text(path, 4096))
        if not refresh and c.get("repo") == repo and c.get("ref") == ref and \
                0 <= now - float(c["t"]) < CHECK_TTL:
            return c["commit"], now - float(c["t"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        sha = remote_head(repo, ref)
    except (UserError, OSError, subprocess.SubprocessError):
        return None, None
    if not sha:
        return None, None
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(dict(repo=repo, ref=ref, commit=sha, t=now), f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass
    return sha, 0.0


def short(sha):
    return sha[:10] if sha and SHA_RE.fullmatch(sha) else (sha or "unknown")


def cmd_version(a):
    ver, commit, how = installed()
    print(f"gpuq {ver}, commit {short(commit)}")
    print(f"  {how}")
    if a.offline:
        return
    sha, age = latest(a.repo, "main", refresh=a.refresh)
    if not sha:
        print(f"  GitHub: not reachable now (checked {a.repo}, {CHECK_TIMEOUT:.0f} s timeout)")
    elif commit != "unknown" and sha == commit:
        print("  GitHub main: the same commit (up to date)")
    else:
        when = "just now" if not age else f"{int(age // 60)} min ago"
        print(f"  GitHub main: commit {short(sha)} (checked {when}). "
              + ("The newest package: " + PACKAGE if read_version_file().get("package") else
                 "To install it: sudo gq upgrade"))


# ---------------------------------------------------------------- upgrade

def install_set(tree):
    """The files that install.sh copies, relative to the tree: the only ones
    that change what runs."""
    out = ["LICENSE", "bin/gq", "bin/gpuq"]
    for sub, pat in (("gpuq", re.compile(r"[^/]+\.py")),
                     ("gpuq/fillsite", re.compile(r"sitecustomize\.py")),
                     ("gpuq/web", re.compile(r"index\.html|app\.js|app\.css"))):
        try:
            out += [f"{sub}/{n}" for n in os.listdir(os.path.join(tree, sub)) if pat.fullmatch(n)]
        except OSError:
            pass
    return set(out)


def digest(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def changes(old, new):
    """[(mark, path)]: + added, - removed, M changed (installed set only)."""
    a, b = install_set(old), install_set(new)
    out = [("+", p) for p in b - a] + [("-", p) for p in a - b]
    out += [("M", p) for p in a & b
            if digest(os.path.join(old, p)) != digest(os.path.join(new, p))]
    return sorted(out, key=lambda x: x[1])


def git(args, cwd, timeout=300):
    r = osread.run(["git"] + args, cwd=cwd, env=git_env(), capture_output=True,
                   timeout=timeout, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise UserError(f"git {args[0]} failed: {(r.stderr or r.stdout).strip()[:400]}")
    return r.stdout.strip()


def fetch(repo, ref, dest):
    """A shallow copy of REPO at REF (branch, tag or full commit) in DEST.
    Returns its commit."""
    git(["init", "-q", dest], cwd="/")
    git(["fetch", "-q", "--depth", "1", "--no-tags", "--", repo, ref], cwd=dest)
    git(["-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"], cwd=dest)
    return git(["rev-parse", "HEAD"], cwd=dest)


def confirm(question, yes):
    if yes:
        return True
    if not sys.stdin.isatty():
        raise UserError("no terminal to ask on: add --yes to confirm")
    return input(question + " [y/N] ").strip().lower() in ("y", "yes")


def cmd_upgrade(a):
    ref = a.ref
    if not REF_RE.fullmatch(ref) or ".." in ref:
        raise UserError(f"bad ref {ref!r}: use a branch, a tag or a full commit hash")
    if read_version_file().get("package"):
        raise UserError("gpuq is installed as a package here: upgrade it with the new package "
                        f"(curl -fLO {PACKAGE} && sudo apt install ./gpuq_all.deb)")
    root = os.geteuid() == 0
    if not root and not a.dry_run:
        raise UserError("the upgrade installs code that runs as root: run it as root "
                        "(sudo gq upgrade), or add --dry-run to only see what would change")
    ver, old, _ = installed()
    old_umask = os.umask(0o022)  # install.sh refuses files writable by group or others
    tmp = tempfile.mkdtemp(prefix="gpuq-upgrade-")  # mode 0700, owned by the caller
    try:
        src = os.path.join(tmp, "gpuq")
        print(f"gq upgrade: fetching {a.repo} at {ref} ...", flush=True)
        new = fetch(a.repo, ref, src)
        diff = changes(PREFIX, src)
        print(f"installed: gpuq {ver}, commit {short(old)}  ({PREFIX})")
        print(f"new:       commit {short(new)}  ({a.repo} {ref})")
        if not diff:
            print("no installed file changes.")
        for mark, p in diff:
            print(f"  {mark} {p}")
        if not os.path.isfile(os.path.join(src, "install.sh")):
            raise UserError(f"{a.repo} at {ref} has no install.sh: not a gpuq tree")
        if new == old and not a.force:
            print("already installed: nothing to do (--force installs it again).")
            return
        if a.dry_run and not root:
            print("dry run: nothing installed. As root, this would run its install.sh.")
            return
        if not a.dry_run and not confirm(f"install commit {short(new)} now? The daemon "
                                         "restarts; running jobs go on.", a.yes):
            print("nothing changed.")
            return
        cmd = ["/bin/bash", os.path.join(src, "install.sh")] + (["--dry-run"] if a.dry_run else [])
        print("+ " + " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=src, stdin=subprocess.DEVNULL)
        if r.returncode:
            raise UserError(f"install.sh failed (exit {r.returncode}); the old version may "
                            "be partly replaced: fix the problem and run gq upgrade again")
        if not a.dry_run:
            print(f"gq upgrade: commit {short(new)} installed. Check: gq version; gq doctor")
    finally:
        os.umask(old_umask)
        shutil.rmtree(tmp, ignore_errors=True)


def add_parsers(sub):
    s = sub.add_parser("version", help="installed version, and the newest on GitHub")
    s.add_argument("--offline", action="store_true", help="do not ask GitHub")
    s.add_argument("--refresh", action="store_true", help="ask GitHub now (no cache)")
    s.add_argument("--repo", default=UPSTREAM, help=argparse.SUPPRESS)
    s = sub.add_parser("upgrade", help="as root: install the newest gpuq from GitHub "
                       "(running jobs go on)")
    s.add_argument("--ref", default="main",
                   help="branch, tag or full commit to install (default main)")
    s.add_argument("--dry-run", action="store_true",
                   help="fetch and show the changes; install nothing")
    s.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    s.add_argument("--force", action="store_true", help="install even the same commit")
    s.add_argument("--repo", default=UPSTREAM,
                   help=f"git URL to fetch from (default {UPSTREAM}); root runs its code")

