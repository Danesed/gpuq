"""No test, and no part of gpuq, may signal a process that is not its own."""
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

import conftest
from gpuq import api, ops


def test_a_scheduler_that_has_not_written_its_pid_yet(env, monkeypatch):
    """agent_pid() was -1 then, and os.kill(-1, SIGTERM) ends every process
    of the user."""
    with open(api.agent_lock_path(), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)

        def write():
            time.sleep(0.2)
            f.write("4242")
            f.flush()
        t = threading.Thread(target=write)
        t.start()
        assert api.agent_pid() == 4242
        t.join()
        f.truncate(0)
        monkeypatch.setattr(api.time, "sleep", lambda s: None)
        with pytest.raises(ops.UserError, match="its pid is not there"):
            api.agent_pid()
    assert api.agent_pid() is None


def test_a_test_cannot_signal_other_processes():
    # Signal 0 would be harmless: these numbers never reach the real os.kill.
    for call, pid in ((os.kill, -1), (os.kill, 0), (os.kill, 1), (os.killpg, 1), (os.killpg, 0)):
        with pytest.raises(pytest.fail.Exception, match="not a "):
            call(pid, signal.SIGCONT)
    env = {k: v for k, v in os.environ.items() if k != "GPUQ_TEST_RUN"}
    # A process of somebody else: no mark, and its parent (the shell) has ended.
    out = subprocess.run(["sh", "-c", "setsid sleep 30 >/dev/null 2>&1 & echo $!"], env=env,
                         capture_output=True, text=True).stdout
    end = time.time() + 5
    while time.time() < end and conftest.ours(int(out)):
        time.sleep(0.05)
    with pytest.raises(pytest.fail.Exception):
        os.kill(int(out), signal.SIGKILL)
    subprocess.run(["kill", "-9", out.strip()], check=True)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    os.killpg(p.pid, signal.SIGKILL)
    assert p.wait(5) == -signal.SIGKILL
