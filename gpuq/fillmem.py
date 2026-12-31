"""gq run --fill-mem: a job really occupies the GPU memory that it asked for.

Without it, the memory that a running job does not use at this moment is kept
only in gpuq's books: a program outside gpuq sees it free, takes it, and the
job fails when it grows again. With it, one of two holds that memory:

    the holder    a small process, while no process of the job uses the GPU
                  (the start, or the time between two commands of a script)
    the process   from its first use of CUDA to its end: the memory goes into
                  PyTorch's own pool, where the script finds it as usual

A process gets it like this. PYTHONPATH makes Python load
fillsite/sitecustomize.py; the user's script is not changed. It opens one
connection to the holder at `import torch` and keeps it.
  "door"  CUDA is about to start, which needs about half a GB before the first
          tensor: the holder frees only that.
  "next"  the holder frees one small piece (STEP) and the process takes it, and
          so on until all is moved. What is free in between is less than
          another program needs only to start CUDA.
When the connection closes (the end of the process, also by kill -9: the
kernel closes it before the driver gives the memory back), the holder takes
the memory again, piece by piece, as it becomes free.

It never holds more than --mem, and only while the job runs. A process of the
job that uses the GPU without PyTorch (JAX, a C++ program) does not ask: the
holder sees it in the driver's list and steps aside until it ends. If
anything here fails, the job runs as without --fill-mem.

    python -I fillmem.py run [--mem 40G] CMD ...   (also without the option of gq run)
    python -I fillmem.py holder SOCKET MIB NAME    (internal)

Standard library only; it does not import the gpuq package (wrap.py loads it
by path, as the job's owner).
"""
import ctypes
import errno
import json
import os
import re
import selectors
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

MB = 1 << 20
HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "fillsite")
WATCH = 0.02   # seconds between two looks at the driver's process list
STEP = 240     # MiB moved at once: a multiple of 20 MiB, PyTorch's unit of memory
SOCK = "GPUQ_FILL_SOCK"  # in the environment of every process of the job


def say(text):
    try:
        os.write(2, f"[fill-mem] {text}\n".encode())
    except OSError:
        pass


def gb(mb):
    return f"{mb / 1024:.1f} GB"


# ---------------------------------------------------------------- the holder

class _Process(ctypes.Structure):  # nvmlProcessInfo_t, as the _v3 call fills it
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


class Holder:
    def __init__(self, path, mem, name):
        self.cu, self.nv, self.held = ctypes.CDLL("libcuda.so.1"), None, []
        self.path, self.mem, self.name = path, mem, name
        self.owner = None       # the process that has the memory, or that a door is open for
        self.guests = set()     # processes of the job that did not ask: we hold nothing
        self.past = set()       # processes that had the memory and are ending
        self.line, self.fd = {}, {}  # pid: its connection; pid: its pidfd
        self.seen = {}          # pid on the GPU: since when, or None if it is not of this job
        dev, ctx, uuid = ctypes.c_int(), ctypes.c_void_p(), (ctypes.c_ubyte * 16)()
        self.ck(self.cu.cuInit(0), "cuInit")
        self.ck(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self.ck(self.cu.cuDeviceGetUuid_v2(ctypes.byref(uuid), dev), "cuDeviceGetUuid")
        self.ck(self.cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
        self.nv, self.dev = ctypes.CDLL("libnvidia-ml.so.1"), ctypes.c_void_p()
        self.ck(self.nv.nvmlInit_v2(), "nvmlInit")
        h = bytes(uuid).hex()
        text = f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
        self.ck(self.nv.nvmlDeviceGetHandleByUUID(text.encode(), ctypes.byref(self.dev)), text)
        self.own = self.on_gpu().get(os.getpid(), 600)  # MiB of this process's CUDA context
        self.target = mem - self.own
        self.door = -(-(self.own + 48) // STEP)  # pieces: another process needs as much for CUDA
        self.sel = selectors.DefaultSelector()
        self.srv = socket.socket(socket.AF_UNIX)
        self.srv.bind(path)
        self.srv.listen(64)
        self.sel.register(self.srv, selectors.EVENT_READ, (self.accept, None))

    @staticmethod
    def ck(rc, what):
        if rc:
            raise RuntimeError(f"{what}: error {rc}")

    def on_gpu(self):
        """{pid: MiB} of the processes that the driver lists on this GPU."""
        n = ctypes.c_uint(256)
        buf = (_Process * 256)()
        if self.nv.nvmlDeviceGetComputeRunningProcesses_v3(self.dev, ctypes.byref(n), buf):
            return {}
        return {p.pid: 0 if p.used >= 1 << 63 else p.used // MB for p in buf[:n.value]}

    # the memory

    def held_mb(self):
        return len(self.held) * STEP

    def fill(self):
        """Take what is missing, as far as the GPU has it free. True: all is held."""
        while self.target - self.held_mb() >= STEP:
            p = ctypes.c_ulonglong()
            if self.cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(STEP * MB)):
                return False
            self.held.append(p)
        return True

    def free(self, pieces):
        for _ in range(min(pieces, len(self.held))):
            self.cu.cuMemFree_v2(self.held.pop())

    # the job's processes

    def accept(self, _):
        c, _ = self.srv.accept()
        c.settimeout(1)
        pid = struct.unpack("3i", c.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]
        if pid in self.line:            # the same process started another program (exec)
            self.gone(pid)
        self.past.discard(pid)
        self.line[pid] = c
        self.sel.register(c, selectors.EVENT_READ, (self.answer, pid))

    def gone(self, pid):
        """The connection of pid closed: it ends, or it gave up."""
        c = self.line.pop(pid, None)
        if c:
            self.sel.unregister(c)
            c.close()
        if self.owner == pid:
            self.owner = None
            self.past.add(pid)

    def follow(self, pid):
        """Learn when pid ends (a pidfd becomes readable then), also if a
        child process still has a copy of its connection."""
        if pid not in self.fd:
            try:
                fd = os.pidfd_open(pid)
            except OSError:
                return
            self.fd[pid] = fd
            self.sel.register(fd, selectors.EVENT_READ, (self.ended, pid))

    def ended(self, pid):
        fd = self.fd.pop(pid)
        self.sel.unregister(fd)
        os.close(fd)
        self.gone(pid)
        self.guests.discard(pid)
        self.past.discard(pid)

    def answer(self, pid):
        c = self.line[pid]
        try:
            words = c.recv(100)
            if not words:
                return self.gone(pid)
            for word, *rest in map(bytes.split, words.splitlines()):
                if word == b"door":
                    c.sendall(self.open_door(pid))
                elif word == b"next":
                    more = self.owner == pid and self.held
                    self.free(1 if more else 0)
                    c.sendall(str(STEP).encode() if more else b"end")
                elif word == b"got":
                    say(f"process {pid} has {gb(int(rest[0]))} in its own pool")
                elif word == b"peak":
                    say(f"process {pid} used at most {gb(int(rest[0]))} of it for tensors")
        except (OSError, ValueError, IndexError):
            self.gone(pid)

    def open_door(self, pid):
        if self.owner not in (None, pid):
            say(f"process {pid} uses the GPU beside process {self.owner} of the same job, which "
                "has all the memory of the job: use --fill-mem only when one process at a time "
                "uses the GPU")
            return b"busy"
        if not self.held:
            return b"end"
        self.follow(pid)
        self.owner = pid
        self.guests.discard(pid)
        self.free(self.door)
        return b"open"

    def watch(self):
        """Step aside for a process of this job that uses the GPU and did not
        ask for the memory (no PyTorch in it, or another library beside it)."""
        now, pids = time.monotonic(), self.on_gpu()
        self.seen = {p: t for p, t in self.seen.items() if p in pids}
        for pid in pids:
            if pid == os.getpid() or pid in self.guests or pid in self.past:
                continue
            if pid not in self.seen:
                self.seen[pid] = now if mine(pid, self.path) else None
            if self.seen[pid] is None or pid in self.line and now - self.seen[pid] < 1:
                continue                # not of this job; or it imported torch and asks now
            self.follow(pid)
            if pid in self.fd:
                self.guests.add(pid)
                self.free(len(self.held))
                say(f"process {pid} uses the GPU and did not take the memory of the job (no "
                    "PyTorch in it?): the memory is free for it until it ends, as without --fill-mem")

    def loop(self):
        full, since = self.fill(), time.monotonic()
        had = self.held_mb()
        print("ready", had + self.own, flush=True)
        while True:
            if self.owner is not None or self.guests:
                full, since, wait = False, time.monotonic(), None
            elif full:
                wait = WATCH
            else:       # after the end of a process every ms counts; later we ask less often
                full = self.fill()
                if self.held_mb() != had:
                    since = time.monotonic()
                age = time.monotonic() - since
                wait = 0 if full or age < 0.5 else 0.001 if age < 5 else 0.05
            had = self.held_mb()
            events = self.sel.select(wait)
            for key, _ in events:
                do, pid = key.data
                if pid is None or pid in self.line or pid in self.fd:
                    do(pid)
            if not events and self.owner is None and not self.guests:
                self.watch()


def mine(pid, path):
    """Is pid a process of this job? Every one has the socket's path in its
    environment (a process of another user cannot be read: not ours)."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return f"{SOCK}={path}".encode() in f.read().split(b"\0")
    except OSError:
        return False


def holder(path, mem, name):
    libc = ctypes.CDLL(None)
    libc.prctl(1, signal.SIGKILL)           # PR_SET_PDEATHSIG: never outlive the job
    libc.prctl(15, b"gpuq-fill-mem", 0, 0, 0)
    Holder(path, int(mem), name).loop()


# ---------------------------------------------------------------- the job's side

class Fill:
    """Start the holder, and give the environment for the job's command."""

    def __init__(self, mem, env=None, name="", wait=20):
        self.dir, self.p, self.env = tempfile.mkdtemp(prefix="gpuq-fill-"), None, env
        env = dict(os.environ if env is None else env)
        path = os.path.join(self.dir, "s")
        try:
            self.p = subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__), "holder", path, str(mem), name],
                env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, start_new_session=False,
                **({"process_group": 0} if sys.version_info >= (3, 11) else
                   {"preexec_fn": lambda: os.setpgid(0, 0)}))
            sel = selectors.DefaultSelector()
            sel.register(self.p.stdout, selectors.EVENT_READ)
            line = self.p.stdout.readline().split() if sel.select(wait) else []
            if len(line) != 2 or line[0] != b"ready":
                raise RuntimeError("the holder did not start")
            got = int(line[1])
        except (OSError, ValueError, RuntimeError) as e:
            say(f"off, the job runs as without it: {e}")
            return self.close()
        say(f"{gb(got)} of {gb(mem)} are occupied for this job"
            + ("" if got > mem - STEP else "; the rest follows as soon as it is free"))
        old = env.get("PYTHONPATH")
        env.update({SOCK: path, "PYTHONPATH": SITE + (os.pathsep + old if old else "")})
        self.env = env

    def close(self):
        if self.p:
            self.p.kill()
            self.p.wait()
            self.p.stdout.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def mem_of_job():
    """The --mem of the gpuq job that this process runs in, in MiB."""
    jid = os.environ.get("GPUQ_JOB_ID")
    if not jid:
        return 0
    r = subprocess.run(["gq", "show", jid, "--json"], stdout=subprocess.PIPE)
    d = json.loads(r.stdout or b"{}")
    return int((d.get("job") or d).get("mem_mb") or 0)


def run(argv):
    mem = 0
    if argv[:1] == ["--mem"]:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)([GM]?)", argv[1].upper()) if len(argv) > 1 else None
        if not m:
            sys.exit("fill-mem: --mem needs a size, e.g. 40G")
        mem, argv = int(float(m[1]) * (1 if m[2] == "M" else 1024)), argv[2:]
    argv = argv[1:] if argv[:1] == ["--"] else argv
    if not argv:
        sys.exit("usage: fill-mem [--mem 40G] CMD ...")
    mem = mem or mem_of_job()
    if not mem:
        sys.exit("fill-mem: give --mem, e.g. fill-mem --mem 40G python train.py")
    fill = Fill(mem, name=f"job {os.environ.get('GPUQ_JOB_ID', '-')}")
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(s, lambda *a: None)   # the command gets them too: its end is ours
    try:
        rc = subprocess.call(argv, env=fill.env)
    except OSError as e:
        say(f"cannot start: {e}")
        rc = 127 if e.errno == errno.ENOENT else 126
    fill.close()
    if rc < 0:                              # ended by a signal: end in the same way
        signal.signal(-rc, signal.SIG_DFL) if -rc not in (signal.SIGKILL, signal.SIGSTOP) else None
        os.kill(os.getpid(), -rc)
    sys.exit(rc)


if __name__ == "__main__":
    if sys.argv[1:2] == ["holder"]:
        holder(*sys.argv[2:5])
    elif sys.argv[1:2] == ["run"]:
        run(sys.argv[2:])
    else:
        sys.exit(__doc__)
