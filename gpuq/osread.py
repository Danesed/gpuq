"""The one reader of text that the OS or users control (R8-1, R8-2).

/proc, /sys, mountinfo, cgroup files, limits files, nvidia-smi and systemctl
output: any of them can hold bytes that are not UTF-8 (a process name set
with prctl, a cgroup or mount path that a user chose). Every such read in
gpuq goes through this module: bytes in, and text decoded with
`surrogateescape`, which never raises (a bad byte becomes a lone surrogate
that matches no pattern of ours). Nothing here decodes strictly.

tests/test_osread_lint.py fails on a text-mode open() or a subprocess text
decoding anywhere else in gpuq/, except an explicit allowlist (the daemon's
own files and the client's own files)."""
import subprocess

ENC, ERR = "utf-8", "surrogateescape"


def text(data):
    """bytes -> str; never raises."""
    return data.decode(ENC, ERR)


def shown(data):
    """bytes -> str for text that may be stored or shown (a reason, a log
    line): bad bytes become U+FFFD, so the result is always valid UTF-8."""
    return data.decode(ENC, "replace")


def read_bytes(path, limit=-1):
    """The bytes of a file (at most limit). Raises OSError as open() does."""
    with open(path, "rb") as f:
        return f.read(limit)


def read_text(path, limit=-1):
    """The text of a file, surrogateescape-decoded. Raises OSError only."""
    return text(read_bytes(path, limit))


def lines(path, limit=-1):
    return read_text(path, limit).splitlines()


def run(argv, **kw):
    """subprocess.run that captures bytes and returns stdout and stderr as
    surrogateescape text. Never pass text=, encoding= or errors=."""
    for k in ("text", "encoding", "errors", "universal_newlines"):
        if k in kw:
            raise TypeError(f"osread.run decodes itself; do not pass {k}")
    r = subprocess.run(argv, **kw)
    if isinstance(r.stdout, bytes):
        r.stdout = text(r.stdout)
    if isinstance(r.stderr, bytes):
        r.stderr = text(r.stderr)
    return r
