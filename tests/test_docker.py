"""Jobs that run in a Docker container: their GPU processes are not children of
the job, and they go on when the docker client dies.

The fake docker is bash under that name: `docker run ...` runs the file `run`
of the current folder. So its command line and process name are real ones."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid

import pytest

from gpuq import gpu, sched, store, wrap

CID, OTHER = "a" * 64, "b" * 64
FILES = {
    # a container whose process ignores SIGTERM: it ends only by `docker kill`
    "run": 'trap "" TERM\ntouch box\nwhile [ -e box ]; do sleep 0.1; done\nexit 137\n',
    "ps": f'[ -e box ] && echo {CID}\n[ -e other ] && echo {OTHER}\ntrue\n',
    "inspect": 'for i in "$@"; do cat "$i.json" 2>/dev/null; done; true\n',
    "kill": f'echo "$@" >> killed\ncase "$*" in *{CID}*) rm -f box;; esac\n',
}


@pytest.fixture
def docker(env):
    (env.tmp / "bin" / "docker").symlink_to(shutil.which("bash"))
    for name, text in FILES.items():
        (env.tmp / name).write_text(text)

    def box(cid, name, image="img"):
        (env.tmp / f"{cid}.json").write_text(json.dumps([cid, "/" + name, image]) + "\n")
    env.box = box
    return env


def client(*args):
    """A live `docker run ARGS` in its own session, as a job has it."""
    p = subprocess.Popen(["docker", "run", *args], start_new_session=True)
    end = time.time() + 5
    while time.time() < end and wrap.docker_run(p.pid) is None and "--name" in " ".join(args):
        time.sleep(0.01)
    return p


def stop(p):
    p.kill()
    p.wait()


def test_a_container_is_found_by_its_name(docker):
    docker.box(CID, "train")
    docker.box(OTHER, "somebody")
    p = client("--rm", "--name", "train", "img", "python", "x.py")
    try:
        assert wrap.boxes({"ids": [CID, OTHER], "jobs": [[7, p.pid, None]]}) == {CID: 7, OTHER: None}
    finally:
        stop(p)


def test_a_name_option_of_the_program_is_not_a_container_name(docker):
    docker.box(OTHER, "foo", image="otherimg")
    p = client("--rm", "img", "python", "x.py", "--name", "foo")
    try:
        assert wrap.boxes({"ids": [OTHER], "jobs": [[7, p.pid, None]]}) == {OTHER: None}
    finally:
        stop(p)


def test_only_dockers_own_cgroups_count(monkeypatch):
    where = {}
    monkeypatch.setattr(gpu.osread, "lines", lambda path: [where["is"]])
    for line, cid in (
            (f"0::/system.slice/docker-{CID}.scope", CID),
            (f"0::/system.slice/docker-{CID}.scope/init", CID),
            (f"0::/docker/{CID}", CID),
            (f"0::/user.slice/user-5.slice/user@5.service/docker-{CID}.scope", None),
            ("0::/system.slice/docker.service", None)):
        where["is"] = line
        assert gpu.box(1) == cid, line


def fake_box_pid(monkeypatch, pid):
    monkeypatch.setattr(gpu, "box", lambda p: CID if p == pid else None)


def test_the_answer_gives_the_job_its_memory(env, monkeypatch):
    pid = 4000000  # no such process here: a container's process, seen by its cgroup only
    fake_box_pid(monkeypatch, pid)
    jid = env.submit("--mem", "10G", "--", "sleep", "30")
    s = env.sched()
    env.wait_state(s, jid, "RUNNING")
    g = int(env.job(jid)["gpus"])
    env.set_app(g, pid, 8000)
    calls = []
    monkeypatch.setattr(s, "start_helper", lambda key, what, uid, data, ctx:
                        calls.append((key, data, ctx)))
    s.tick()
    assert calls == [(("boxes", os.getuid()),
                      {"ids": [CID], "jobs": [[jid, env.job(jid)["pid"], None]]}, [jid])]
    s.tick()
    assert len(calls) == 1  # not asked again at every tick

    db = store.connect()
    before = sched.live_pool(db, gpu.read_gpus())[0]
    assert before.foreign[g] == [(pid, 8000)]
    s.got_boxes([jid], {CID: jid})
    after = sched.live_pool(db, gpu.read_gpus())[0]
    assert after.foreign[g] == []
    assert after.avail[g] - before.avail[g] == 8000  # was counted twice
    s.tick()
    assert env.job(jid)["peak_mb"] == 8000


def test_an_answer_is_not_trusted(env, monkeypatch):
    jid = env.submit("--", "sleep", "30")
    s = env.sched()
    env.wait_state(s, jid, "RUNNING")
    for ans in (None, sched.BAD, [CID], {CID: str(jid)}, {CID: True}, {CID: jid + 1},
                {"x": jid}, {CID: [jid]}):
        s.got_boxes([jid], ans)
        assert env.job(jid)["boxes"] is None, ans
    s.got_boxes([], {CID: jid})  # not one of the asked jobs
    assert env.job(jid)["boxes"] is None
    s.got_boxes([jid], {CID: jid})
    s.got_boxes([jid], {CID: jid})
    assert env.job(jid)["boxes"] == CID


def test_cancel_kills_the_container_after_the_grace(docker):
    docker.box(CID, "train")
    docker.box(OTHER, "somebody")
    (docker.tmp / "other").touch()
    jid = docker.submit("--mem", "1G", "--", "docker", "run", "--name", "train", "img")
    s = docker.sched()
    docker.wait_state(s, jid, "RUNNING")
    docker.run_until(s, (docker.tmp / "box").exists)
    t = time.time()
    docker.gq("cancel", jid, "--grace", "1")
    assert 1 <= time.time() - t < 5
    assert not (docker.tmp / "box").exists()
    assert (docker.tmp / "killed").read_text().split() == [CID]  # and nobody else's
    assert docker.job(jid)["state"] == "CANCELLED"


def test_cancel_of_a_job_without_docker_does_not_wait_longer(env):
    jid = env.submit("--", "sh", "-c", "trap '' TERM; while :; do sleep 0.1; done")
    s = env.sched()
    env.wait_state(s, jid, "RUNNING")
    time.sleep(0.3)
    t = time.time()
    env.gq("cancel", jid, "--grace", "1")
    assert time.time() - t < 3


@pytest.mark.parametrize("old_build", (False, True))
def test_kill_unit_asks_the_wrapper_first(monkeypatch, old_build):
    """System mode: the same step, on the unit's main process. old_build: uv's
    and conda's Python 3.9 has no signal.pidfd_send_signal."""
    if old_build:
        monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    code = ("import signal, sys, time\nsignal.signal(signal.SIGTERM, lambda *a: None)\n"
            "signal.signal(signal.SIGUSR2, lambda *a: sys.exit(0))\nprint('up', flush=True)\n"
            "while True: time.sleep(1)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    p.stdout.readline()
    sent = []

    class Ok:
        returncode = 0
    monkeypatch.setattr(sched, "unit_lookup", lambda unit, uid: ("running", p.pid))
    monkeypatch.setattr(sched, "systemctl", lambda *a: sent.append(a) or Ok)
    monkeypatch.setattr(gpu, "unit_pids", lambda uid, unit: [p.pid])
    monkeypatch.setattr(sched, "runs_docker", lambda pids: list(pids) == [p.pid])
    try:
        assert sched.kill_unit("u.service", 0.2, 5)
        assert p.wait(5) == 0
        assert sent == [("kill", "--signal=SIGTERM", "u.service")]  # no SIGKILL needed
    finally:
        stop(p)


# ---------------------------------------------------------------- the real Docker

def real(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True).stdout.strip()


@pytest.mark.skipif(not shutil.which("docker") or not real("image", "ls", "-q", "alpine:latest"),
                    reason="needs Docker and the image alpine:latest")
def test_a_real_container(env):
    """alpine, no GPU: the fake nvidia-smi shows the container's process."""
    name = "gpuq-test-" + uuid.uuid4().hex[:8]
    jid = env.submit("--mem", "10G", "--shell",
                     f"echo start; docker run --rm --name {name} alpine:latest sleep 60")
    s = env.sched()
    try:
        env.wait_state(s, jid, "RUNNING")
        pid = lambda: int(real("inspect", "-f", "{{.State.Pid}}", name) or 0)  # noqa: E731
        env.run_until(s, pid, 30)
        g, pid = int(env.job(jid)["gpus"]), pid()
        # a container of another queue, whose job has the same number
        real("run", "-d", "--rm", "--name", name + "-other", "-e", f"GPUQ_JOB_ID={jid}",
             "alpine:latest", "sleep", "60")
        env.set_app(g, pid, 3000)
        env.run_until(s, lambda: env.job(jid)["peak_mb"] == 3000)
        assert env.job(jid)["boxes"] == real("inspect", "-f", "{{.Id}}", name)
        env.gq("cancel", jid, "--grace", "1")
        assert env.job(jid)["state"] == "CANCELLED"
        end = time.time() + 5
        while real("ps", "-aq", "--filter", f"name=^{name}$") and time.time() < end:
            time.sleep(0.1)
        assert real("ps", "-a", "--format", "{{.Names}}", "--filter", f"name={name}") == name + "-other"
    finally:
        real("rm", "-f", name, name + "-other")
