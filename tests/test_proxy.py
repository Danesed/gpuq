"""The gpuq prefix: `gpuq CMD` must behave like CMD (output, exit code,
signals), only queued. A private scheduler runs in the background for these
tests and is stopped by its PID."""
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from gpuq import api, cli, store

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPUQ = [sys.executable, os.path.join(ROOT, "bin", "gpuq")]


@pytest.fixture
def daemon(env):
    e = dict(os.environ, GPUQ_TICK_BUSY="0.2", GPUQ_TICK_RUN="0.2", GPUQ_TICK_IDLE="0.2",
             PYTHONPATH=ROOT)
    d = subprocess.Popen([sys.executable, "-m", "gpuq", "serve"], env=e, cwd="/",
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    time.sleep(0.5)
    yield d
    os.kill(d.pid, signal.SIGTERM)
    d.wait(10)


def gpuq(*args, env=None, **kw):
    e = dict(os.environ, **(env or {}))
    return subprocess.run([*GPUQ, *args], env=e, timeout=60, **kw)


def sh(script, **kw):
    """Run a shell line where `gpuq` is our command (like an alias)."""
    e = dict(os.environ, **kw.pop("env", {}))
    e["PATH"] = os.path.join(ROOT, "bin") + os.pathsep + e["PATH"]
    return subprocess.run(["bash", "-c", script], env=e, capture_output=True, timeout=60, **kw)


def last_job(env):
    db = store.connect()
    try:
        return dict(db.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT 1").fetchone())
    finally:
        db.close()


def wait_running(env, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        try:
            j = last_job(env)
            if j["state"] == "RUNNING":
                return j
        except TypeError:
            pass
        time.sleep(0.05)
    raise AssertionError(f"no job running: {env.dump()}")


def gone(pid, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


def test_prefix_dispatch():
    assert cli.is_prefix(["python", "train.py"]) and cli.is_prefix(["--gpus", "2", "x"])
    assert not cli.is_prefix(["ls"]) and not cli.is_prefix(["run", "x"])
    assert not cli.is_prefix([]) and not cli.is_prefix(["-h"])


def test_redirects_and_exit_code(env, daemon, tmp_path):
    out, err = tmp_path / "o", tmp_path / "e"
    r = sh(f"gpuq sh -c 'echo out; echo err >&2; exit 3' > {out} 2> {err}; echo rc=$?")
    assert r.stdout.decode().strip() == "rc=3"
    assert out.read_bytes() == b"out\n"
    e = err.read_text()
    assert "err\n" in e and "gpuq: queued as #" in e and " on GPU " in e


def test_quiet_and_byte_exact_output(env, daemon, tmp_path):
    blob = tmp_path / "blob"
    blob.write_bytes(os.urandom(300000) + b"\x00\x1b[0m\r\n" + bytes(range(256)))
    r = gpuq("cat", str(blob), capture_output=True, env={"GPUQ_QUIET": "1"})
    assert r.returncode == 0 and r.stdout == blob.read_bytes() and r.stderr == b""
    r = gpuq("sh", "-c", "printf a; printf b >&2; exit 0", capture_output=True,
             env={"GPUQ_QUIET": "1"})
    assert (r.stdout, r.stderr) == (b"a", b"b")


def test_2_and_1_together_like_the_shell(env, daemon, tmp_path):
    log = tmp_path / "train.log"
    r = sh(f"gpuq nohup sh -c 'echo one; echo two >&2; echo three' > {log} 2>&1",
           env={"GPUQ_QUIET": "1"})
    assert r.returncode == 0
    assert sorted(log.read_text().split()) == ["one", "three", "two"]


def test_pipes(env, daemon):
    r = sh("gpuq seq 1 500 | wc -l", env={"GPUQ_QUIET": "1"})
    assert r.stdout.decode().strip() == "500"
    t0 = time.time()
    r = sh("gpuq yes | head -n 2; echo rc=${PIPESTATUS[0]}", env={"GPUQ_QUIET": "1"})
    assert r.stdout.decode().split() == ["y", "y", "rc=141"]  # like yes | head: SIGPIPE
    assert time.time() - t0 < 20
    j = last_job(env)
    assert j["state"] == "FAILED" and gone(j["pid"])


@pytest.mark.parametrize("sig,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_signal_reaches_the_running_job(env, daemon, sig, code):
    p = subprocess.Popen([*GPUQ, "sleep", "60"], stderr=subprocess.PIPE)
    j = wait_running(env)
    time.sleep(0.5)
    p.send_signal(sig)
    assert p.wait(20) == code
    assert gone(j["pid"])
    assert last_job(env)["state"] in ("FAILED", "CANCELLED")


def test_kill_of_a_backgrounded_client(env, daemon, tmp_path):
    pidf = tmp_path / "client.pid"
    try:
        r = sh(f"gpuq sleep 60 2>{tmp_path}/err & c=$!; echo $c > {pidf}\n"
               f"while ! grep -q running {tmp_path}/err; do sleep 0.1; done\n"
               "kill $c; wait $c; echo rc=$?")
        assert r.stdout.decode().strip() == "rc=143"
        assert gone(last_job(env)["pid"])
    finally:  # a failed or timed-out run must not leave the client behind
        if pidf.exists():
            try:
                pid = int(pidf.read_text())
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    if b"bin/gpuq" in f.read():  # still our client, not a reused PID
                        os.kill(pid, signal.SIGKILL)
            except (OSError, ValueError):
                pass


def test_signal_while_queued_cancels(env, daemon):
    p = subprocess.Popen([*GPUQ, "--hold", "sleep", "60"], stderr=subprocess.PIPE)
    end = time.time() + 10
    while time.time() < end and not env.dump():
        time.sleep(0.05)
    time.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    assert p.wait(20) == 143
    assert last_job(env)["state"] == "CANCELLED"


def test_job_killed_by_a_signal_gives_128_plus_n(env, daemon):
    r = gpuq("sh", "-c", "kill -9 $$", capture_output=True)
    assert r.returncode == 137


def test_client_death_leaves_the_job_running(env, daemon, tmp_path):
    flag = tmp_path / "done.flag"
    p = subprocess.Popen([*GPUQ, "sh", "-c", f"sleep 2; touch {flag}"],
                         stderr=subprocess.DEVNULL)
    j = wait_running(env)
    p.kill()
    p.wait()
    end = time.time() + 20
    while not flag.exists() and time.time() < end:
        time.sleep(0.1)
    assert flag.exists()
    end = time.time() + 10
    while env.job(j["id"])["state"] == "RUNNING" and time.time() < end:
        time.sleep(0.1)
    assert env.job(j["id"])["state"] == "DONE"
    assert "keeps running" in open(env.job(j["id"])["log"]).read()


def test_shell_prefixes(env, daemon, tmp_path):
    # round 8 (R8-D1): GNU env takes its options before NAME=VALUE
    r = sh("gpuq nohup env -u HOME FOO=bar setsid stdbuf -oL sh -c 'echo $FOO ${HOME:-nohome}'",
           env={"GPUQ_QUIET": "1"})
    assert r.stdout.decode().strip() == "bar nohome"
    (tmp_path / "sub").mkdir()
    r = gpuq("env", "-C", str(tmp_path / "sub"), "pwd", capture_output=True,
             env={"GPUQ_QUIET": "1"})
    assert r.stdout.decode().strip() == str(tmp_path / "sub")


def test_cuda_visible_devices_is_a_pin(env, daemon):
    r = gpuq("sh", "-c", "echo $CUDA_VISIBLE_DEVICES", capture_output=True,
             env={"CUDA_VISIBLE_DEVICES": "2", "GPUQ_QUIET": "1"})
    assert r.stdout.decode().strip() == "2"
    j = last_job(env)
    assert j["gpu_ids"] == "2" and j["gpus"] == "2"
    r = gpuq("sh", "-c", "echo $CUDA_VISIBLE_DEVICES", capture_output=True,
             env={"CUDA_VISIBLE_DEVICES": "1,3", "GPUQ_QUIET": "1"})
    assert sorted(r.stdout.decode().strip().split(",")) == ["1", "3"]
    assert last_job(env)["ngpus"] == 2
    r = gpuq("true", capture_output=True, env={"CUDA_VISIBLE_DEVICES": "GPU-abc"})
    assert r.returncode != 0 and b"GPU numbers" in r.stderr


def test_torchrun_gets_its_gpus_and_a_free_port(env, daemon, tmp_path):
    fake = tmp_path / "bin" / "torchrun"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text("#!/bin/sh\necho \"$@\"; echo cvd=$CUDA_VISIBLE_DEVICES\n")
    fake.chmod(0o755)
    path = f"{fake.parent}:{os.environ['PATH']}"
    r = gpuq("torchrun", "--nproc-per-node", "2", "train.py", capture_output=True,
             env={"PATH": path, "GPUQ_QUIET": "1"})
    out = r.stdout.decode()
    assert r.returncode == 0 and "--master_port=" in out and "train.py" in out
    assert len(out.split("cvd=")[1].strip().split(",")) == 2
    assert last_job(env)["ngpus"] == 2


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


FAKE_VLLM = """#!{py}
import signal, socket, sys
a = sys.argv
port = int(a[a.index("--port") + 1])
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", port)); s.listen()
print("serving on", port, flush=True)
signal.signal(signal.SIGTERM, lambda *x: sys.exit(0))
while True:
    c, _ = s.accept(); c.sendall(b"ok"); c.close()
"""


def test_fake_vllm_service(env, daemon, tmp_path):
    fake = tmp_path / "bin" / "vllm"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(FAKE_VLLM.format(py=sys.executable))
    fake.chmod(0o755)
    path = f"{fake.parent}:{os.environ['PATH']}"
    port = free_port()
    args = ["vllm", "serve", "my/model", "--tensor-parallel-size", "2",
            "--gpu-memory-utilization", "0.5", "--port", str(port)]
    p = subprocess.Popen([*GPUQ, *args], env=dict(os.environ, PATH=path),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    j = wait_running(env)
    assert j["service"] == 1 and j["port"] == port and j["ngpus"] == 2
    assert j["mem_mb"] == int(0.5 * 95000)
    end = time.time() + 15
    while time.time() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1) as c:
                assert c.recv(2) == b"ok"
                break
        except OSError:
            time.sleep(0.1)
    else:
        raise AssertionError("the service never answered")
    bars = [b for b in api.call("snapshot")["bars"] if b["id"] == j["id"]]
    assert bars and bars[0]["service"]
    r = gpuq(*args, capture_output=True, env={"PATH": path})       # same port again
    assert r.returncode != 0 and b"already in use" in r.stderr and b"--port" in r.stderr
    p.send_signal(signal.SIGTERM)
    assert p.wait(20) in (0, 143)
    assert b"serving on" in p.stdout.read()
    assert gone(j["pid"])
