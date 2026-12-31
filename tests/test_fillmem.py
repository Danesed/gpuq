"""--fill-mem: what is refused, what reaches the wrapper, the holder (with a
fake driver) and the part inside the job's Python processes (with a small fake
torch). No GPU is used."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from gpuq import fillmem, sched, store, wrap

SITE = fillmem.SITE


def refused(env, *args):
    with pytest.raises(SystemExit) as e:
        env.submit("--fill-mem", "--cores", "0", *args)
    return str(e.value)


def test_only_together_with_exclusive(env):
    assert "--exclusive" in refused(env, "--mem", "10G", "--", "sleep", "1")
    assert "--exclusive" in refused(env, "--mode", "shareable", "--", "sleep", "1")
    j = env.submit("--exclusive", "--mem", "10G", "--fill-mem", "--cores", "0", "--", "sleep", "1")
    k = env.submit("--exclusive", "--mem", "10G", "--cores", "0", "--", "sleep", "1")
    assert env.job(j)["fill_mem"] == 1 and env.job(k)["fill_mem"] == 0  # --exclusive alone: as ever
    with pytest.raises(SystemExit, match="--exclusive"):
        env.gq("set", j, "--mode", "shareable")
    assert env.job(j)["mode"] == "reserved"
    env.gq("set", k, "--mode", "shareable")
    assert env.job(k)["mode"] == "shareable"


def test_refuses_what_cannot_work(env):
    assert "one GPU" in refused(env, "--exclusive", "--gpus", "2", "--", "sleep", "1")
    assert "Docker" in refused(env, "--exclusive", "--", "sh", "-c", "docker run --rm x")
    env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", "sh", "docker/run.py",
               "--data", "/data/docker", "--name", "run")


def test_without_mem_it_is_the_whole_gpu(env):
    """Also if an earlier run of the command has a measured memory."""
    s, cmd = env.sched(), ("--cores", "0", "--", "sleep", "1.5")
    j = env.submit("--mem", "10G", *cmd)
    env.run_until(s, lambda: env.job(j)["state"] == "RUNNING")
    env.set_app(int(env.job(j)["gpus"]), env.job(j)["pid"], 8 * 1024)
    env.run_until(s, lambda: env.job(j)["state"] == "DONE")
    assert env.job(env.submit(*cmd))["mem_mb"] > 0
    k = env.submit("--exclusive", "--fill-mem", *cmd)
    assert env.job(k)["mem_mb"] == 0 and env.job(k)["fill_mem"] == 1


def test_the_whole_gpu_is_never_one_that_somebody_uses(env):
    """The holder also takes memory that becomes free later: beside a program
    from outside it would take that program's memory."""
    s = env.sched()
    env.set_app(0, os.getpid(), 500)    # small now: it can grow
    env.set_app(1, os.getpid(), 60000)
    env.set_base(2, 50000)              # memory of a process that the driver does not list
    j = env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", "sleep", "1")
    env.run_until(s, lambda: env.job(j)["state"] == "DONE")
    assert env.job(j)["gpus"] == "3"


def test_a_waiting_job_does_not_stop_the_others(env, monkeypatch):
    """No GPU will ever be empty enough for it (a desktop is on each), also not
    when gpuq's own jobs end: it must not hold back the jobs behind it."""
    monkeypatch.setenv("GPUQ_STARVE", "0")
    s = env.sched()
    for g in range(4):
        env.set_base(g, 5000)
    big = env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", "sleep", "1")
    small = env.submit("--mem", "2G", "--cores", "0", "--", "sleep", "1")
    env.run_until(s, lambda: env.job(small)["state"] == "DONE")
    assert env.job(big)["state"] == "PENDING"
    env.gq("set", big, "--mem", "20G")      # beside the desktop is enough now
    env.run_until(s, lambda: env.job(big)["state"] == "DONE")


def test_kept_by_retry(env):
    j = env.submit("--exclusive", "--mem", "10G", "--fill-mem", "--cores", "0", "--", "sleep", "1")
    env.gq("cancel", j)
    env.gq("retry", j)
    new = max(rows(), key=lambda r: r["id"])
    assert new["id"] > j and new["fill_mem"] == 1 and new["mode"] == "reserved"


def rows():
    db = store.connect()
    try:
        return [dict(r) for r in db.execute("SELECT * FROM jobs")]
    finally:
        db.close()


def test_job_runs_as_usual_if_the_holder_cannot_start(env):
    """Here is no GPU driver: the job runs, keeps its exit code, and says why."""
    s = env.sched()
    j = env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", "sh", "-c",
                   "echo [$GPUQ_FILL_SOCK] [$PYTHONPATH]; exit 3")
    env.run_until(s, lambda: env.job(j)["state"] == "FAILED")
    r = env.job(j)
    text = open(r["log"]).read()
    assert r["exit_code"] == 3 and "[] []" in text
    assert "[fill-mem] off, the job runs as without it" in text


@pytest.mark.parametrize("mem", [(), ("--mem", "10G")])
def test_what_it_occupies_is_not_learned(env, mem):
    s = env.sched()
    j = env.submit("--exclusive", *mem, "--fill-mem", "--cores", "0", "--", "sleep", "30")
    env.run_until(s, lambda: env.job(j)["state"] == "RUNNING")
    env.set_app(int(env.job(j)["gpus"]), env.job(j)["pid"], 10 * 1024)
    for _ in range(3):
        s.tick()
    assert not env.job(j)["peak_mb"]
    if mem:                                             # it grew beyond: a real need
        env.set_app(int(env.job(j)["gpus"]), env.job(j)["pid"], 12 * 1024)
        env.run_until(s, lambda: env.job(j)["peak_mb"] == 12 * 1024)
    env.gq("cancel", j)
    env.run_until(s, lambda: env.job(j)["state"] == "CANCELLED")


@pytest.mark.parametrize("mb", [5000, 0])
def test_wrapper_passes_on_the_environment(tmp_path, monkeypatch, mb):
    """The command gets the socket and the folder; the holder ends with it."""
    closed = []

    class Fake:
        p = None

        def __init__(self, mem, env, stop):
            assert mem == mb and not stop()
            self.env = dict(env, GPUQ_FILL_SOCK="S")

        def close(self):
            closed.append(1)
    real = wrap._load
    monkeypatch.setattr(wrap, "_load", lambda n: type("M", (), {"Fill": Fake})
                        if n == "fillmem" else real(n))
    out = tmp_path / "o"
    pid = os.fork()
    if pid == 0:                      # execute() changes signals and the folder: in a child
        try:
            wrap.execute(dict(cwd=str(tmp_path), env={"PATH": os.environ["PATH"]}, fill_mem=mb,
                              header="job 1", log=str(tmp_path / "log"),
                              exitf=str(tmp_path / "exit")),
                         ["sh", "-c", f"echo $GPUQ_FILL_SOCK > {out}"], {})
            os._exit(0 if closed == [1] else 9)
        finally:
            os._exit(8)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert out.read_text() == "S\n" and json.loads((tmp_path / "exit").read_text())["rc"] == 0


# the holder, with a fake driver

@pytest.fixture(scope="session")
def driver(tmp_path_factory):
    if not shutil.which("cc"):
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("driver")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_cuda.c")
    subprocess.run(["cc", "-w", "-shared", "-fPIC", "-o", d / "libcuda.so.1", src], check=True)
    shutil.copy(d / "libcuda.so.1", d / "libnvidia-ml.so.1")
    return str(d)


@pytest.fixture
def fake(driver, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", driver)


def test_signals_reach_the_command_not_the_holder(env, fake, tmp_path):
    s, out = env.sched(), tmp_path / "o"
    prog = tmp_path / "p.py"
    prog.write_text(f"import signal, time\ndef got(*a): open({str(out)!r}, 'a').write('got')\n"
                    f"signal.signal(signal.SIGUSR1, got)\nopen({str(out)!r}, 'w').write('up ')\n"
                    "for i in range(300): time.sleep(.1)\n")
    j = env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", sys.executable, str(prog))
    env.run_until(s, lambda: out.exists() and out.read_text())
    assert "are occupied for this job" in open(env.job(j)["log"]).read()
    assert sched.signal_job(env.job(j), signal.SIGUSR1)
    env.run_until(s, lambda: out.read_text() == "up got")
    assert sched.signal_job(env.job(j), signal.SIGINT, "group")     # Ctrl-C
    env.run_until(s, lambda: env.job(j)["state"] not in ("RUNNING", "STARTING"))
    text = open(env.job(j)["log"]).read()
    assert "KeyboardInterrupt" in text and "fillmem.py" not in text


def test_a_cancel_while_the_holder_starts_never_starts_the_command(env, fake, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CUINIT_S", "8")
    s, ran = env.sched(), tmp_path / "ran"
    j = env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", "touch", str(ran))
    env.run_until(s, lambda: env.job(j)["state"] == "RUNNING")
    time.sleep(1)
    t = time.monotonic()
    env.gq("cancel", j)
    env.run_until(s, lambda: env.job(j)["state"] == "CANCELLED")
    assert time.monotonic() - t < 5 and not ran.exists()


def test_the_holder_lives_as_long_as_the_job(env, fake, tmp_path):
    """The command may leave programs behind: the job goes on until they end."""
    s, out = env.sched(), tmp_path / "o"
    late = f"sleep 3; pgrep -f 'fillmem.py [h]older' > {out}"
    j = env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", "sh", "-c", f"({late}) &")
    env.run_until(s, lambda: env.job(j)["state"] == "DONE", 20)
    assert len(out.read_text().split()) == 1
    assert "it started still run" in open(env.job(j)["log"]).read()


@pytest.mark.parametrize("mode", ["0", "3"])
def test_not_on_a_gpu_that_accepts_one_process(fake, monkeypatch, mode):
    monkeypatch.setenv("FAKE_MODE", mode)
    f = fillmem.Fill(4096, dict(os.environ))
    f.close()
    assert (fillmem.SOCK in f.env) == (mode == "0")


def test_a_job_submitted_inside_does_not_get_the_memory(env, fake, tmp_path, monkeypatch):
    """It would empty the holder, and allocate that much on its own GPU."""
    s, out = env.sched(), tmp_path / "o"
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.setenv("PYTHONPATH", src)
    show = f"echo sock=$GPUQ_FILL_SOCK path=$PYTHONPATH >> {out}"
    a = tmp_path / "a.sh"
    a.write_text(f"{show}\n{sys.executable} -m gpuq.cli submit --mem 1G --cores 0 -- sh -c "
                 f"'{show}'\n")
    env.submit("--exclusive", "--fill-mem", "--cores", "0", "--", "sh", str(a))
    env.run_until(s, lambda: out.exists() and len(out.read_text().splitlines()) == 2, 20)
    first, second = out.read_text().splitlines()
    assert "sock=gpuq-fill-" in first and f"path={SITE}:{src}" in first
    assert second == f"sock= path={src}"


def test_without_removes_only_what_fill_mem_added():
    env = {"A": "1", "PYTHONPATH": "/x"}
    assert fillmem.without(env) == env
    assert fillmem.without({"PYTHONPATH": SITE, fillmem.SOCK: "s"}) == {}


@pytest.fixture
def holder(fake, tmp_path, monkeypatch):
    """A holder of 4 GB, and what it said."""
    monkeypatch.setenv("FAKE_PIDS", str(tmp_path / "pids"))
    log = tmp_path / "said"
    real, fd = os.dup(2), os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(fd, 2)          # the holder inherits it
    try:
        f = fillmem.Fill(4096, dict(os.environ))
    finally:
        os.dup2(real, 2)
        os.close(real)
        os.close(fd)

    def says(text, wait=10):
        end = time.monotonic() + wait
        while text not in log.read_text() and time.monotonic() < end:
            time.sleep(0.02)
        return text in log.read_text()
    f.says, f.pids = says, tmp_path / "pids"
    assert says("GB of 4.0 GB are occupied", 0)
    yield f
    f.close()


CLIENT = '''
import os, socket, sys
def line():
    s = socket.socket(socket.AF_UNIX); s.settimeout(5); s.connect("\\0" + os.environ["GPUQ_FILL_SOCK"])
    return s
def ask(s, text):
    s.sendall(text.encode()); return s.recv(64).decode()
def take(s):
    n = 0
    while ask(s, "next") == "240": n += 1
    return n
HERE, OTHER = "door " + "01" * 16, "door " + "02" * 16
'''


def client(holder, code):
    r = subprocess.run([sys.executable, "-c", CLIENT + textwrap.dedent(code)], env=holder.env,
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    assert r.returncode == 0, r.stdout
    return r.stdout.split()


def test_holder_gives_only_on_its_own_gpu_and_takes_back(holder):
    out = client(holder, """
        s = line(); print(ask(s, OTHER), take(s)); s.close()    # another GPU: nothing
        s = line(); print(ask(s, HERE), take(s))""")
    assert out[:3] == ["end", "0", "open"] and int(out[3]) >= 10
    # the next process finds the same again, also after a kill -9
    assert client(holder, """
        import signal
        if not os.fork():
            s = line(); ask(s, HERE); take(s); os.kill(os.getpid(), 9)
        os.wait(); s = line(); print(ask(s, HERE), take(s))""") == ["open", out[3]]


def test_holder_steps_aside_for_a_process_that_gave_up(holder):
    """It lives on and uses the GPU: the holder must not take its memory."""
    p = subprocess.Popen([sys.executable, "-c", CLIENT + "s = line(); ask(s, HERE); take(s)\n"
                          "s.sendall(b'off\\n'); s.close(); print('off', flush=True)\ninput()"],
                         env=holder.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert p.stdout.readline() == b"off\n"
    time.sleep(0.3)
    assert client(holder, "s = line(); print(ask(s, HERE))") == ["end"]
    p.communicate(b"\n")
    time.sleep(0.3)
    assert client(holder, "s = line(); print(ask(s, HERE))") == ["open"]


@pytest.mark.parametrize("env", ["job", "none"])
def test_holder_steps_aside_for_a_process_that_does_not_ask(holder, env):
    """Also one with an empty environment: it is known by its session and parents."""
    p = subprocess.Popen(["sleep", "30"], env=holder.env if env == "job" else {})
    try:
        holder.pids.write_text(str(p.pid))
        assert holder.says(f"process {p.pid} uses the GPU and did not take")
    finally:
        p.kill()
        p.wait()


def test_holder_ignores_the_programs_of_others(holder):
    out = subprocess.run(["setsid", "-f", "sh", "-c", "echo $$; exec sleep 3 >&-"], env={},
                         stdout=subprocess.PIPE, text=True)     # its parent is not of the job
    holder.pids.write_text(out.stdout.strip())
    assert not holder.says("uses the GPU", 0.5)


TORCH = '''
import os
__version__ = os.environ.get("TORCH_VERSION", "2.15.0+cu132")
uint8 = "uint8"
class _C:
    def _cuda_emptyCache(): cuda.log.append("given back"); print("given back", flush=True)
    peak = 42 << 20
    def _cuda_memoryStats(d): return {"num_alloc_retries": len([x for x in cuda.log if x == "retry"]),
                                      "oversize_alloc": {"current": 0, "peak": 0},
                                      "allocated_bytes": {"all": {"current": 1, "peak": _C.peak}}}
    def _cuda_resetPeakMemoryStats(d): _C.peak = 42 << 20
    def _accelerator_getDeviceStats(d):     # with fewer entries
        return {"allocated_bytes": _C._cuda_memoryStats(d)["allocated_bytes"]}
    _accelerator_resetPeakStats = _cuda_resetPeakMemoryStats
class cuda:
    class OutOfMemoryError(RuntimeError): pass
    calls, log, room = [], [], int(os.environ.get("ROOM", 5000))
    class memory:
        def mem_get_info(d=None): return 100, 1000
        def get_allocator_backend(): return os.environ.get("BACKEND", "native")
        def _set_allocator_settings(text): cuda.log.append(text)
    mem_get_info = memory.mem_get_info
    def _lazy_call(f): cuda.calls.append(f)
    def memory_reserved(): return 700
    def memory_allocated(): return 300
    def max_memory_allocated(): return _C._cuda_memoryStats(0)["allocated_bytes"]["all"]["peak"]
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


def python(tmp_path, code, says, lines=1, **env):
    '''Run code in a Python with the hook, a fake torch and driver, and a fake
    holder that says these answers. Return (its output, what it was asked).'''
    (tmp_path / "lib").mkdir(exist_ok=True)
    (tmp_path / "lib" / "torch.py").write_text(TORCH)
    path, asked, says = f"gpuq-test-{os.urandom(8).hex()}", [], list(says)
    srv = socket.socket(socket.AF_UNIX)
    srv.bind("\0" + path)
    srv.listen(8)
    srv.settimeout(30)

    def serve():
        for _ in range(lines):
            try:
                c, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=talk, args=(c,), daemon=True).start()

    def talk(c):
        with c:
            while True:
                words = c.recv(100).decode().splitlines()
                asked.extend(words)
                if not words:
                    return
                if words[-1][:4] in ("door", "next"):
                    if not says:
                        return              # the holder is gone
                    c.sendall(says.pop(0).encode())
    t = threading.Thread(target=serve, daemon=True)
    t.start()
    r = subprocess.run([sys.executable, "-c", CUDA + textwrap.dedent(code)], text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30,
                       env=dict(os.environ, GPUQ_FILL_SOCK=path,
                                PYTHONPATH=f"{SITE}{os.pathsep}{tmp_path / 'lib'}", **env))
    if "torch" in code:
        t.join(10)
    srv.close()
    assert r.returncode == 0, r.stdout
    return r.stdout.strip(), asked


DOOR = "door " + "00" * 16
USE = '''
import torch
for f in torch.cuda.calls: f()
print(torch.cuda.log, torch.cuda.mem_get_info())
'''
ONE = "expandable_segments:True,max_split_size_mb:100000000"


def test_hook_moves_the_memory_piece_by_piece(tmp_path):
    out, asked = python(tmp_path, USE, ["open", "240", "240", "16", "16", "end"])
    assert out.splitlines()[0] == f"['{ONE}', 240, 240, 20, 'reset'] (500, 1000)"
    assert asked == [DOOR] + ["next"] * 5 + ["got 500", "peak 42 0", "bye"]


@pytest.mark.parametrize("before", ["import importlib.util as u; u.find_spec('torch'); u.find_spec('torch')",
                                    "import sys; assert not [f for f in sys.meta_path if f.find_spec('no', None)]"])
def test_hook_works_if_a_package_only_looked_for_torch(tmp_path, before):
    """`import datasets` and `import transformers` do so, often before `import torch`."""
    out, asked = python(tmp_path, before + USE, ["open", "240", "end"])
    assert out.startswith(f"['{ONE}', 240, 'reset']") and asked[0] == DOOR


def test_hook_leaves_the_users_settings(tmp_path):
    """Child processes inherit them, and other jobs that the script submits."""
    show = "\nprint([v for k, v in os.environ.items() if 'ALLOC_CONF' in k])"
    code = f"import os, torch{show}\nfor f in torch.cuda.calls: f(){show}"
    out, _ = python(tmp_path, code, ["open", "240", "end"], PYTORCH_ALLOC_CONF="max_split_size_mb:64")
    assert out.splitlines()[:2] == ["['max_split_size_mb:64']"] * 2


@pytest.mark.parametrize("how", ["multiprocessing", "fork"])
def test_hook_in_a_forked_child(tmp_path, how):
    """The usual loop: import torch, then one child process for each configuration."""
    code = """
        import multiprocessing, os, torch
        def work():
            for f in torch.cuda.calls: f()
            print(torch.cuda.log, flush=True)
        if %r == "fork":
            if not os.fork(): work(); os._exit(0)
            os.wait()
        else:
            p = multiprocessing.get_context("fork").Process(target=work); p.start(); p.join()
        """ % how
    out, asked = python(tmp_path, code, ["open", "240", "end"], lines=2)
    assert f"['{ONE}', 240, 'reset']" in out and asked[0] == DOOR and "got 240" in asked
    assert ("bye" in asked) == (how == "multiprocessing")


def test_hook_gives_the_memory_back_after_the_users_exit_functions(tmp_path):
    code = USE + "import atexit; atexit.register(lambda: print('mine'))"
    code = "import atexit; atexit.register(lambda: print('first', flush=True))" + code
    out, asked = python(tmp_path, code, ["open", "240", "end"])
    assert out.splitlines()[1:] == ["mine", "first", "given back"] and asked[-1] == "bye"


def test_hook_says_that_the_pool_was_lost(tmp_path):
    out, asked = python(tmp_path, USE + "torch.cuda.log.append('retry')", ["open", "240", "end"])
    assert "peak 42 1" in asked


def test_hook_takes_what_is_left_if_somebody_was_faster(tmp_path):
    out, asked = python(tmp_path, USE, ["open", "240", "240", "end"], ROOM="400")
    assert out.startswith(f"['{ONE}', 240, 120, 'reset']") and "got 360" in asked


def test_hook_asks_for_another_door_if_cuda_could_not_start(tmp_path):
    out, asked = python(tmp_path, USE, ["open", "open", "240", "end"], CTX_FAILS="1")
    assert out.startswith(f"['{ONE}', 240, 'reset']") and asked[:3] == [DOOR, DOOR, "next"]


@pytest.mark.parametrize("says", [["busy"], ["end"], ["nonsense"], []])
def test_hook_does_nothing_without_a_yes(tmp_path, says):
    out, asked = python(tmp_path, USE, says)
    assert out == "[] (100, 1000)" and asked == [DOOR]


def test_hook_leaves_an_old_torch_alone(tmp_path):
    out, asked = python(tmp_path, USE, ["open"], TORCH_VERSION="1.13.1")
    assert "off in process" in out and "[] (100, 1000)" in out and asked == ["off"]
    for env in dict(PYTORCH_NO_CUDA_MEMORY_CACHING="1"), dict(BACKEND="cudaMallocAsync"):
        out, asked = python(tmp_path, USE, ["open"], **env)
        assert "off in process" in out and "[] (100, 1000)" in out and asked == ["off"]


def test_empty_cache_keeps_the_pool(tmp_path):
    out, _ = python(tmp_path, USE + "torch._C._cuda_emptyCache(); print(torch.cuda.log)",
                    ["open", "240", "end"])
    assert out.splitlines()[-2:] == [f"['{ONE}', 240, 'reset']", "given back"]  # only at the end


def test_empty_cache_takes_the_memory_again(tmp_path):
    """There may be none, or a limit that the script set: no error then. The
    peak that the script reads is that of its own tensors, until it resets it."""
    code = USE + """
cuda = torch.cuda; cuda.memory_reserved = lambda: 0; cuda.room = 300; torch._C.peak = 70 << 20
def peaks(): return [f(d)["allocated_bytes"]["all"]["peak"] >> 20 for d in (0, 1)
                     for f in (torch._C._cuda_memoryStats, torch._C._accelerator_getDeviceStats)]
torch._C._cuda_emptyCache(); print(cuda.log, peaks())
torch._C._accelerator_resetPeakStats(1); print(peaks())
torch._C._accelerator_resetPeakStats(0); print(peaks())"""
    code = code.replace("import torch\n", "import torch\ntorch.cuda.memory.mem_get_info = lambda: (9 << 30, 9 << 30)\n")
    out, _ = python(tmp_path, code, ["open", "240", "240", "end"])
    assert out.splitlines()[-4:] == [f"['{ONE}', 240, 240, 'reset', 240] [70, 70, 42, 42]",
                                     "[70, 70, 42, 42]", "[42, 42, 42, 42]", "given back"]


def test_hook_never_breaks_a_program(tmp_path):
    code = "import sys; print([p for p in sys.path if 'fillsite' in p])"
    assert python(tmp_path, code, []) == ("[]", [])      # no torch: nothing asked
    out, _ = python(tmp_path, USE, ["open", "240"])      # the holder dies in the middle
    assert "240, 'reset'] (500, 1000)" in out
    r = subprocess.run([sys.executable, "-c", CUDA + USE], text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=30,
                       env=dict(os.environ, GPUQ_FILL_SOCK="nobody",
                                PYTHONPATH=f"{SITE}{os.pathsep}{tmp_path / 'lib'}"))
    assert r.returncode == 0 and r.stdout.startswith("[] (100, 1000)")


def test_hook_keeps_the_users_sitecustomize(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "sitecustomize.py").write_text("import sys; sys.mine = 1")
    out, _ = python(tmp_path, "import sys, sitecustomize; print(sys.mine, sitecustomize.__file__)", [])
    assert out == f"1 {tmp_path / 'lib' / 'sitecustomize.py'}"
