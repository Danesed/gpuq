"""--fill-mem: what is refused, what reaches the wrapper, and the part inside
the job's Python processes (with a small fake torch: no GPU is used)."""
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading

import pytest

from gpuq import fillmem, store, wrap

SITE = fillmem.SITE


def refused(env, *args):
    with pytest.raises(SystemExit) as e:
        env.submit("--fill-mem", "--cores", "0", *args)
    return str(e.value)


def test_refuses_what_cannot_work(env):
    assert "--mem" in refused(env, "--", "sleep", "1")
    assert "one GPU" in refused(env, "--mem", "10G", "--gpus", "2", "--", "sleep", "1")
    assert "Docker" in refused(env, "--mem", "10G", "--", "sh", "-c", "docker run --rm x")


def test_stored_and_kept_by_retry(env):
    j = env.submit("--mem", "10G", "--fill-mem", "--cores", "0", "--", "sleep", "1")
    assert env.job(j)["fill_mem"] == 1
    assert env.job(env.submit("--mem", "10G", "--cores", "0", "--", "sleep", "1"))["fill_mem"] == 0
    env.gq("cancel", j)
    new = max(j, *(r["id"] for r in rows() if r["id"] > j))
    env.gq("retry", j)
    newest = max(r["id"] for r in rows())
    assert newest > new and env.job(newest)["fill_mem"] == 1


def rows():
    db = store.connect()
    try:
        return [dict(r) for r in db.execute("SELECT * FROM jobs")]
    finally:
        db.close()


def test_job_runs_as_usual_if_the_holder_cannot_start(env):
    """Here is no GPU driver: the job runs, keeps its exit code, and says why."""
    s = env.sched()
    j = env.submit("--mem", "10G", "--fill-mem", "--cores", "0", "--", "sh", "-c",
                   "echo [$GPUQ_FILL_SOCK] [$PYTHONPATH]; exit 3")
    env.run_until(s, lambda: env.job(j)["state"] == "FAILED")
    r = env.job(j)
    text = open(r["log"]).read()
    assert r["exit_code"] == 3 and "[] []" in text
    assert "[fill-mem] off, the job runs as without it" in text


def test_what_it_occupies_is_not_learned(env):
    s = env.sched()
    j = env.submit("--mem", "10G", "--fill-mem", "--cores", "0", "--", "sleep", "30")
    env.run_until(s, lambda: env.job(j)["state"] == "RUNNING")
    env.set_app(int(env.job(j)["gpus"]), env.job(j)["pid"], 10 * 1024)
    for _ in range(3):
        s.tick()
    assert not env.job(j)["peak_mb"]
    env.set_app(int(env.job(j)["gpus"]), env.job(j)["pid"], 12 * 1024)  # it grew beyond: a real need
    env.run_until(s, lambda: env.job(j)["peak_mb"] == 12 * 1024)
    env.gq("cancel", j)
    env.run_until(s, lambda: env.job(j)["state"] == "CANCELLED")


def test_wrapper_passes_on_the_environment(tmp_path, monkeypatch):
    """The command gets the socket and the folder; the holder ends with it."""
    closed = []

    class Fake:
        def __init__(self, mem, env, name):
            assert mem == 5000
            self.env = dict(env, GPUQ_FILL_SOCK="S")

        def close(self):
            closed.append(1)
    real = wrap._load
    monkeypatch.setattr(wrap, "_load", lambda n: type("M", (), {"Fill": Fake})
                        if n == "fillmem" else real(n))
    out = tmp_path / "o"
    r = subprocess.run([sys.executable, "-c", "pass"])
    assert r.returncode == 0
    pid = os.fork()
    if pid == 0:                      # execute() changes signals and the folder: in a child
        try:
            wrap.execute(dict(cwd=str(tmp_path), env={"PATH": os.environ["PATH"]}, fill_mem=5000,
                              header="job 1", log=str(tmp_path / "log"),
                              exitf=str(tmp_path / "exit")),
                         ["sh", "-c", f"echo $GPUQ_FILL_SOCK > {out}"], {})
            os._exit(0 if closed == [1] else 9)
        finally:
            os._exit(8)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert out.read_text() == "S\n" and json.loads((tmp_path / "exit").read_text())["rc"] == 0


TORCH = '''
import os
__version__ = os.environ.get("TORCH_VERSION", "2.15.0+cu132")
uint8 = "uint8"
conf_at_import = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
class _C:
    def _cuda_emptyCache(): cuda.log.append("given back")
class cuda:
    class OutOfMemoryError(RuntimeError): pass
    calls, log, room = [], [], int(os.environ.get("ROOM", 5000))
    class memory:
        def mem_get_info(d=None): return 100, 1000
    mem_get_info = memory.mem_get_info
    def _lazy_call(f): cuda.calls.append(f)
    def memory_reserved(): return 700
    def memory_allocated(): return 300
    def max_memory_allocated(): return 42 << 20
    def reset_peak_memory_stats(): cuda.log.append("reset")
class empty:
    def __init__(self, n, dtype=None, device=None):
        if n >> 20 > cuda.room: raise cuda.OutOfMemoryError("full")
        cuda.room -= n >> 20
        cuda.log.append(n >> 20)
        self.numel = lambda: n
'''
CUDA = '''
import ctypes, os
class Driver:
    left = int(os.environ.get("CTX_FAILS", 0))
    def cuDevicePrimaryCtxRetain(self, *a):
        Driver.left -= 1
        return 2 if Driver.left >= 0 else 0
    def __getattr__(self, name): return lambda *a: 0
ctypes.CDLL = lambda *a, **k: Driver()
'''


def python(tmp_path, code, says, **env):
    '''Run code in a Python with the hook, a fake torch and driver, and a fake
    holder that says these answers. Return (its output, what it was asked).'''
    (tmp_path / "lib").mkdir(exist_ok=True)
    (tmp_path / "lib" / "torch.py").write_text(TORCH)
    path, asked, says = str(tmp_path / f"s{len(os.listdir(tmp_path))}"), [], list(says)
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(path)
    srv.listen(8)
    srv.settimeout(30)

    def serve():
        try:
            c, _ = srv.accept()
        except OSError:
            return
        with c:
            while True:
                words = c.recv(100).decode().splitlines()
                asked.extend(words)
                if not words:
                    return
                if words[-1] in ("door", "next"):
                    if not says:
                        return              # the holder is gone
                    c.sendall(says.pop(0).encode())
    t = threading.Thread(target=serve, daemon=True)
    t.start()
    r = subprocess.run([sys.executable, "-c", CUDA + textwrap.dedent(code)], text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30,
                       env=dict(os.environ, GPUQ_FILL_SOCK=path,
                                PYTHONPATH=f"{SITE}{os.pathsep}{tmp_path / 'lib'}", **env))
    if "import torch" in code:
        t.join(10)
    srv.close()
    assert r.returncode == 0, r.stdout
    return r.stdout.strip(), asked


USE = '''
import torch
for f in torch.cuda.calls: f()
print(torch.cuda.log, torch.cuda.mem_get_info(), torch.conf_at_import)
'''


def test_hook_moves_the_memory_piece_by_piece(tmp_path):
    out, asked = python(tmp_path, USE, ["open", "240", "240", "16", "16", "end"],
                        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False,backend:native")
    assert out == "[240, 240, 20, 'reset'] (500, 1000) backend:native,expandable_segments:True"
    assert asked == ["door"] + ["next"] * 5 + ["got 500", "peak 42"]


def test_hook_takes_what_is_left_if_somebody_was_faster(tmp_path):
    out, asked = python(tmp_path, USE, ["open", "240", "240", "end"], ROOM="400")
    assert out.startswith("[240, 120, 'reset']") and "got 360" in asked


def test_hook_asks_for_another_door_if_cuda_could_not_start(tmp_path):
    out, asked = python(tmp_path, USE, ["open", "open", "240", "end"], CTX_FAILS="1")
    assert out.startswith("[240, 'reset']") and asked[:3] == ["door", "door", "next"]


@pytest.mark.parametrize("says", [["busy"], ["end"], ["nonsense"], []])
def test_hook_does_nothing_without_a_yes(tmp_path, says):
    out, asked = python(tmp_path, USE, says)
    assert out == "[] (100, 1000) expandable_segments:True" and asked == ["door"]


def test_hook_leaves_an_old_torch_alone(tmp_path):
    out, asked = python(tmp_path, USE, ["open"], TORCH_VERSION="1.13.1")
    assert "off in process" in out and "[] (100, 1000)" in out and not asked


def test_empty_cache_keeps_the_pool(tmp_path):
    out, _ = python(tmp_path, USE + "torch._C._cuda_emptyCache(); print(torch.cuda.log)",
                    ["open", "240", "end"])
    assert out.endswith("[240, 'reset']")               # nothing was given back


def test_hook_never_breaks_a_program(tmp_path):
    code = "import sys; print([p for p in sys.path if 'fillsite' in p])"
    assert python(tmp_path, code, []) == ("[]", [])      # no torch: nothing asked
    out, _ = python(tmp_path, USE, ["open", "240"])      # the holder dies in the middle
    assert "[240, 'reset'] (500, 1000)" in out
    r = subprocess.run([sys.executable, "-c", CUDA + USE], text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=30,
                       env=dict(os.environ, GPUQ_FILL_SOCK=str(tmp_path / "lib"),  # no socket
                                PYTHONPATH=f"{SITE}{os.pathsep}{tmp_path / 'lib'}"))
    assert r.returncode == 0 and r.stdout.startswith("[] (100, 1000)")


def test_hook_keeps_the_users_sitecustomize(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "sitecustomize.py").write_text("import sys; sys.mine = 1")
    out, _ = python(tmp_path, "import sys, sitecustomize; print(sys.mine, sitecustomize.__file__)", [])
    assert out == f"1 {tmp_path / 'lib' / 'sitecustomize.py'}"
