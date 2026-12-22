"""Test fixture: a private GPUQ_HOME and a fake nvidia-smi. No real GPU is used."""
import contextlib
import io
import json
import os
import time

import pytest

from gpuq import cli, gpu, limits, ops, past, sched, store

FAKE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_nvidia_smi.py")
FAKE_SD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_systemd.py")
RUN = f"{os.getpid()}.{time.time_ns()}"
os.environ["GPUQ_TEST_RUN"] = RUN  # every process that this test run starts inherits it


def proc(pid):
    """(state, parent, process group) of a live process, else None. Not through
    gpuq's own functions, which tests replace."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            state, parent, pgid = f.read().rsplit(b")", 1)[1].split()[:3]
    except OSError:
        return None
    return None if state in b"ZX" else (state, int(parent), int(pgid))


def ours(pid):
    """Did this test run start the process pid? It has RUN in its environment,
    or it runs this checkout's wrapper (whose environment is fixed), or that
    is true of one of its parents. A process that has just ended is no one's."""
    while pid != os.getpid():
        try:
            with open(f"/proc/{pid}/environ", "rb") as f, open(f"/proc/{pid}/cmdline", "rb") as g:
                if f"GPUQ_TEST_RUN={RUN}".encode() in f.read().split(b"\0") or \
                        sched.WRAP.encode() in g.read().split(b"\0"):
                    return True
        except OSError:
            pass
        st = proc(pid)
        if st is None or st[1] <= 1:
            return False
        pid = st[1]
    return True


@pytest.fixture(autouse=True, scope="session")
def signals_stay_inside():
    """No test signals a process that this test run did not start. On
    2026-12-22 a test called os.kill(-1, SIGTERM): it ended every process of
    the user, 21 running jobs of the real queue among them."""
    kill, killpg = os.kill, os.killpg

    def check(call, pid, sig, targets):
        for _ in range(20):  # a process that is just starting a program shows no environment
            other = [p for p in targets if not ours(p) and proc(p)]
            if not sig or pid <= 1 or not other:
                break
            time.sleep(0.05)
        if sig and (pid <= 1 or other):
            pytest.fail(f"a test tried {call}({pid}, {sig}): not a process of this test run {other}")

    def safe_kill(pid, sig):
        check("os.kill", pid, sig, [pid])
        return kill(pid, sig)

    def safe_killpg(pgid, sig):
        check("os.killpg", pgid, sig, [
            p for p in map(int, filter(str.isdigit, os.listdir("/proc"))) if (proc(p) or [0] * 3)[2] == pgid])
        return killpg(pgid, sig)
    os.kill, os.killpg = safe_kill, safe_killpg
    yield
    os.kill, os.killpg = kill, killpg


class Env:
    def __init__(self, tmp):
        self.tmp = tmp
        self.state = tmp / "smi.json"
        self.set_gpus(4)

    # fake GPU state
    def write(self, st):
        self.state.write_text(json.dumps(st))

    def read(self):
        return json.loads(self.state.read_text())

    def set_gpus(self, n, total=95000, base=0, numa=None):
        st = {"gpus": [{"total": total, "base": base} for _ in range(n)], "apps": []}
        if numa:
            st["numa"] = numa
        self.write(st)

    def set_base(self, g, mb):
        st = self.read()
        st["gpus"][g]["base"] = mb
        self.write(st)

    def set_app(self, g, pid, mb):
        st = self.read()
        st["apps"] = [a for a in st["apps"] if not (a["gpu"] == g and a["pid"] == pid)]
        if mb:
            st["apps"].append({"gpu": g, "pid": pid, "mem": mb})
        self.write(st)

    def program(self, name):
        """A program on the jobs' PATH, for a job that is queued and never run."""
        (self.tmp / "bin" / name).symlink_to("/bin/true")

    # gpuq
    def gq(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main([str(a) for a in args])
        return buf.getvalue()

    def submit(self, *args):
        return int(self.gq("submit", *args).strip())

    def job(self, jid):
        db = store.connect()
        try:
            return dict(db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())
        finally:
            db.close()

    def sched(self):
        return sched.Scheduler(system=False)

    def run_until(self, s, pred, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            s.tick()
            if pred():
                return True
            time.sleep(0.05)
        raise AssertionError(f"condition not reached in time; jobs: {self.dump()}")

    def wait_state(self, s, jid, *states, timeout=15):
        self.run_until(s, lambda: self.job(jid)["state"] in states, timeout)
        return self.job(jid)

    def dump(self):
        db = store.connect()
        try:
            return [(r["id"], r["uid"], r["state"], r["reason"]) for r in db.execute("SELECT * FROM jobs")]
        finally:
            db.close()

    def events(self):
        db = store.connect()
        try:
            return "\n".join(store.events_text(db, n=100000))
        finally:
            db.close()


@pytest.fixture
def env(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "nvidia-smi").symlink_to(FAKE)
    for name in ("systemd-run", "systemctl"):  # system mode: fake transient units
        (bindir / name).symlink_to(FAKE_SD)
    monkeypatch.setenv("GPUQ_SYSTEMD_RUN", str(bindir / "systemd-run"))
    monkeypatch.setenv("GPUQ_SYSTEMCTL", str(bindir / "systemctl"))
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    (tmp_path / "state").mkdir(mode=0o700)
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("GPUQ_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GPUQ_NO_AUTOSTART", "1")
    monkeypatch.setenv("GPUQ_SOCKET", str(tmp_path / "no.sock"))
    monkeypatch.setenv("GPUQ_SYSTEM_MARKER", str(tmp_path / "no_marker"))
    for k in ("GPUQ_SHARED", "GPUQ_SYSTEM", "GPUQ_TEST_MODE", "GPUQ_TEST_UID",
              "XDG_CONFIG_HOME", "GPUQ_TICK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GPUQ_NVSMI", str(bindir / "nvidia-smi"))
    monkeypatch.setenv("GPUQ_FAKE_STATE", str(tmp_path / "smi.json"))
    monkeypatch.setenv("GPUQ_SYS_NODE", str(tmp_path / "no_nodes"))
    monkeypatch.setenv("GPUQ_BUSY_CORE", "2")  # host load check off unless a test sets it
    monkeypatch.chdir(tmp_path)
    sched.TOPO.clear()     # caches of the process: each test starts fresh
    limits.CACHE.clear()
    for cache in (past._stamps, past._runs, past._names, past._times):
        cache.clear()
    monkeypatch.setitem(ops._GPU_CACHE, "t", 0.0)
    monkeypatch.setattr(ops, "_plan_budget", {})  # refused-plan budgets are per test
    e = Env(tmp_path)
    db = store.connect()
    store.set_config(db, "daemon_core", "none")
    db.close()
    e.gq("cores", ",".join(map(str, sorted(os.sched_getaffinity(0)))))
    yield e
    db = store.connect()
    for j in db.execute("SELECT * FROM jobs WHERE pid IS NOT NULL"):
        if sched.owns_group(j) and gpu.session_alive(j["pid"]):
            sched.kill_session(j["pid"], grace=2)
    db.close()
