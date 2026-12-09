"""scripts/footprint.py always stops its daemon (by explicit PID) and
removes its temporary folder: on a forced error, and on SIGTERM. A run on
2026-12-09 left a `gpuq serve` and its /tmp folder behind."""
import os
import re
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "footprint.py")


def env_for(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUQ_")}
    env.update(TMPDIR=str(tmp_path), **extra)
    return env


def leftovers(tmp_path):
    """Live processes whose environment names a folder under tmp_path, and
    the folders left there."""
    procs = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/environ", "rb") as f:
                    if str(tmp_path).encode() in f.read():
                        with open(f"/proc/{name}/stat") as g:
                            if g.read().rsplit(")", 1)[1].split()[0] not in "ZX":
                                procs.append(int(name))
            except OSError:
                pass
    return procs, [n for n in os.listdir(tmp_path) if n.startswith("gpuq-footprint-")]


def gone(pid, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_a_forced_failure_leaves_no_daemon_and_no_folder(tmp_path):
    r = subprocess.run([sys.executable, SCRIPT, "--seconds", "1"], capture_output=True,
                       text=True, timeout=60, env=env_for(tmp_path, GPUQ_FOOTPRINT_FAIL="1"))
    assert r.returncode != 0 and "forced failure" in r.stderr, r.stderr
    pid = int(re.search(r"daemon pid (\d+)", r.stderr).group(1))
    assert gone(pid), f"daemon {pid} survived"
    assert leftovers(tmp_path) == ([], []), leftovers(tmp_path)


def test_a_full_run_leaves_no_job_daemon_or_folder(tmp_path):
    """The 2026-12-09 audit found 8 `sleep 3600` jobs left by every run: a
    job's command has its own process group, which outlived the wrapper."""
    r = subprocess.run([sys.executable, SCRIPT, "--seconds", "1"], capture_output=True,
                       text=True, timeout=120, env=env_for(tmp_path))
    assert r.returncode == 0 and '"running": 8' in r.stdout, (r.stdout, r.stderr[-2000:])
    pid = int(re.search(r"daemon pid (\d+)", r.stderr).group(1))
    assert gone(pid), f"daemon {pid} survived"
    assert leftovers(tmp_path) == ([], []), leftovers(tmp_path)


def test_sigterm_leaves_no_daemon_and_no_folder(tmp_path):
    p = subprocess.Popen([sys.executable, SCRIPT, "--seconds", "30"], stderr=subprocess.PIPE,
                         stdout=subprocess.DEVNULL, text=True, env=env_for(tmp_path))
    try:
        pid = None
        for line in p.stderr:
            m = re.search(r"daemon pid (\d+)", line)
            if m:
                pid = int(m.group(1))
                break
        assert pid, "the daemon did not start"
        time.sleep(1)
        p.send_signal(signal.SIGTERM)
        assert p.wait(30) != 0
        assert gone(pid), f"daemon {pid} survived"
        assert leftovers(tmp_path) == ([], []), leftovers(tmp_path)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
