"""Test fixture: a private GPUQ_HOME and a fake nvidia-smi. No real GPU is used."""
import contextlib
import io
import json
import os
import time

import pytest

from gpuq import cli, gpu, limits, ops, sched, store

FAKE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_nvidia_smi.py")
FAKE_SD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_systemd.py")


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
