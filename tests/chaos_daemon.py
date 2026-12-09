"""The real gpuq serve (system mode, fake systemd) with a hostile host
(R8 chaos test): /proc/self/mountinfo has a mount point with \\xff bytes
(a user's FUSE mount), and the GPU process GPUQ_CHAOS_PID is in a cgroup
whose name has \\xff bytes (a user's own delegated subtree). The kernel
files cannot be faked without root, so open() serves these two paths with
those bytes, in binary or text mode exactly as the real files would be."""
import builtins
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BAD = os.environ["GPUQ_CHAOS_PID"]
_open = builtins.open
with _open("/proc/self/mountinfo", "rb") as f:
    MOUNTS = f.read() + (b"999 1 0:99 / /home/u/m_\xff\xfe rw,nosuid,nodev - fuse.rclone "
                         b":memory: ro,user_id=1000\n")
FAKE = {f"/proc/{BAD}/cgroup":
        b"0::/user.slice/user-1000.slice/user@1000.service/app.slice/\xff\xfe.scope\n",
        "/proc/self/mountinfo": MOUNTS}


def chaos_open(file, mode="r", *a, **kw):
    if isinstance(file, str) and file in FAKE:
        data = io.BytesIO(FAKE[file])
        if "b" in mode:
            return data
        return io.TextIOWrapper(data, encoding=kw.get("encoding") or "utf-8",
                                errors=kw.get("errors"))
    return _open(file, mode, *a, **kw)


builtins.open = chaos_open
from gpuq import cli  # noqa: E402

cli.main(["serve"])
