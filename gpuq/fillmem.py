"""gq run --exclusive --fill-mem: a job really occupies the GPU memory that it asked for.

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
  "door"  CUDA is about to start on this GPU, which needs about half a GB
          before the first tensor: the holder frees only that.
  "next"  the holder frees one small piece (STEP) and the process takes it, and
          so on until all is moved. What is free in between is less than
          another program needs only to start CUDA.
  "bye"   the process ends and gives the memory back.
  "off"   something failed in the process: the holder steps aside for it.
When the connection closes (the end of the process, also by kill -9: the
kernel closes it before the driver gives the memory back), the holder takes
the memory again, piece by piece, as it becomes free.

It never holds more than --mem (without --mem: the whole GPU, less SPARE), and
only while the job runs. A process of the job that uses the GPU and did not ask
(JAX, a C++ program, python -I) is seen in the driver's list: the holder steps
aside until it ends, so the job then runs as without --fill-mem.

The holder is in the process group of the job's wrapper and ignores the signals
that end a job: Ctrl-C and gq cancel go to the command, and the wrapper ends
the holder. The socket has no file (Linux abstract socket); the holder answers
only the user of the job.

    python -I fillmem.py holder SOCKET MIB PARENT    (internal)

Standard library only; it does not import the gpuq package (wrap.py loads it
by path, as the job's owner).
"""
import ctypes
import os
import selectors
import signal
import socket
import struct
import subprocess
import sys
import time

MB = 1 << 20
HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "fillsite")
WATCH = 0.02   # seconds between two looks at the driver's process list
STEP = 240     # MiB moved at once: a multiple of 20 MiB, PyTorch's unit of memory
SPARE = 1024   # MiB left free without --mem: CUDA libraries take some beside PyTorch's pool
SOCK = "GPUQ_FILL_SOCK"  # in the environment of every process of the job


def say(text):
    try:
        os.write(2, f"[fill-mem] {text}\n".encode())
    except OSError:
        pass


def gb(mb):
    return f"{mb / 1024:.1f} GB"


def without(env):
    """env as it was before --fill-mem. A job that is submitted from inside a
    --fill-mem job must not get the memory of that job (sched.py)."""
    env = dict(env)
    if env.pop(SOCK, None) is not None and "PYTHONPATH" in env:
        rest = [p for p in env["PYTHONPATH"].split(os.pathsep)
                if not p.endswith(os.path.join("gpuq", "fillsite"))]
        env["PYTHONPATH"] = os.pathsep.join(rest)
        if not rest:
            del env["PYTHONPATH"]
    return env


# ---------------------------------------------------------------- the holder

class _Process(ctypes.Structure):  # nvmlProcessInfo_t, as the _v3 call fills it
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


class Holder:
    def __init__(self, name, mem):
        self.cu, self.nv, self.held = ctypes.CDLL("libcuda.so.1"), None, []
        self.name = name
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
        os.close(os.pidfd_open(os.getpid()))    # without it (Linux before 5.3) we could not work
        self.uuid = h = bytes(uuid).hex()
        text = f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
        self.ck(self.nv.nvmlDeviceGetHandleByUUID(text.encode(), ctypes.byref(self.dev)), text)
        mode = ctypes.c_int()
        self.ck(self.nv.nvmlDeviceGetComputeMode(self.dev, ctypes.byref(mode)), "nvmlDeviceGetComputeMode")
        if mode.value > 1:
            raise RuntimeError("this GPU accepts only one process (its compute mode)")
        self.own = self.on_gpu().get(os.getpid(), 600)  # MiB of this process's CUDA context
        total = ctypes.c_size_t()
        self.ck(self.cu.cuDeviceTotalMem_v2(ctypes.byref(total), dev), "cuDeviceTotalMem")
        self.target = (mem or total.value // MB - SPARE) - self.own
        self.door = -(-(self.own + 48) // STEP)  # pieces: another process needs as much for CUDA
        self.sel = selectors.DefaultSelector()
        self.srv = socket.socket(socket.AF_UNIX)
        self.srv.bind("\0" + name)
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
        pid, uid, _ = struct.unpack("3i", c.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if uid != os.getuid():
            return c.close()
        c.settimeout(1)
        if pid in self.line:            # the same process started another program (exec)
            self.gone(pid)
        self.past.discard(pid)
        self.line[pid] = c
        self.sel.register(c, selectors.EVENT_READ, (self.answer, pid))

    def gone(self, pid):
        """The connection of pid closed: it ends, or it closed all its files."""
        c = self.line.pop(pid, None)
        if c:
            self.sel.unregister(c)
            c.close()
        if self.owner == pid:
            self.owner = None
            if exiting(pid):        # else it lives: watch() steps aside if it uses the GPU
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

    def aside(self, pid):
        """Hold nothing until pid ends. False if its end cannot be seen."""
        self.follow(pid)
        if pid not in self.fd:
            return False
        if self.owner == pid:
            self.owner = None
        self.guests.add(pid)
        self.free(len(self.held))
        return True

    def answer(self, pid):
        c = self.line[pid]
        try:
            words = c.recv(200)
            if not words:
                return self.gone(pid)
            for word, *rest in map(bytes.split, words.splitlines()):
                if word == b"door":
                    c.sendall(self.open_door(pid, rest[0]))
                elif word == b"next":
                    more = self.owner == pid and self.held
                    self.free(1 if more else 0)
                    c.sendall(str(STEP).encode() if more else b"end")
                elif word == b"got":
                    say(f"process {pid} has {gb(int(rest[0]))} in its own pool")
                elif word == b"peak":
                    say(f"process {pid} used at most {gb(int(rest[0]))} of it for tensors")
                    if int(rest[1]):
                        say(f"process {pid}: PyTorch gave its pool back to the GPU {int(rest[1])} "
                            "times (an out-of-memory error, a second CUDA stream, CUDA graphs, or "
                            "many tensors under 1 MB): after that the memory was not held, until "
                            "the script called torch.cuda.empty_cache()")
                elif word == b"bye" and self.owner == pid:
                    self.owner = None
                    self.past.add(pid)
                elif word == b"off":
                    self.aside(pid)
        except (OSError, ValueError, IndexError):
            self.gone(pid)

    def open_door(self, pid, uuid):
        if uuid != self.uuid.encode():           # it uses another GPU: nothing of this job is there
            return b"end"
        if self.owner not in (None, pid):
            say(f"process {pid} uses the GPU beside process {self.owner} of the same job, which "
                "has all the memory of the job: use --fill-mem only when one process at a time "
                "uses the GPU")
            self.aside(pid)
            return b"busy"
        if self.owner is None and not self.guests:
            # The process before it has just ended: its memory comes back now.
            had, since = -1, time.monotonic()
            while not self.fill() and time.monotonic() - since < 0.5:
                if self.held_mb() != had:
                    had, since = self.held_mb(), time.monotonic()
                time.sleep(0.001)
        if not self.held:
            self.aside(pid)
            return b"end"
        self.follow(pid)
        self.owner = pid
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
                self.seen[pid] = now if mine(pid, self.name) else None
            if self.seen[pid] is None or pid in self.line and now - self.seen[pid] < 1:
                continue                # not of this job; or it imported torch and asks now
            if self.aside(pid):
                say(f"process {pid} uses the GPU and did not take the memory of the job (no "
                    "PyTorch in it, or started with python -I or with a PYTHONPATH of its own?): "
                    "the memory is free for it until it ends, as without --fill-mem")

    def loop(self):
        full, since = self.fill(), time.monotonic()
        had = self.held_mb()
        print("ready", had + self.own, "all" if full else "part", flush=True)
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


def stat(pid):
    """The fields of /proc/PID/stat after the name: state, ppid, pgrp, session, ..."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rpartition(b")")[2].split()
    except OSError:
        return []


def exiting(pid):
    """True if pid ends now (the kernel's PF_EXITING flag), or has ended."""
    s = stat(pid)
    return not s or s[0] in b"ZX" or bool(int(s[6]) & 4)


def mine(pid, name):
    """Is pid a process of this job? By the socket's name in its environment,
    by the session, or by its parents (up to the job's wrapper, our parent)."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            if f"{SOCK}={name}".encode() in f.read().split(b"\0"):
                return True
    except OSError:
        pass                            # another user's process, or it has ended
    wrapper, s = os.getppid(), stat(pid)
    if s and int(s[3]) == os.getsid(0):
        return True
    for _ in range(100):
        if not s or int(s[1]) <= 1:
            return False
        if int(s[1]) == wrapper:
            return True
        s = stat(int(s[1]))
    return False


def holder(name, mem, parent):
    libc = ctypes.CDLL(None)
    libc.prctl(1, signal.SIGKILL)           # PR_SET_PDEATHSIG: never outlive the job
    libc.prctl(15, b"gpuq-fill-mem", 0, 0, 0)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT, signal.SIGUSR1,
              signal.SIGUSR2):
        signal.signal(s, signal.SIG_IGN)
    if os.getppid() == int(parent):         # else the wrapper ended before prctl
        Holder(name, int(mem)).loop()


# ---------------------------------------------------------------- the job's side

class Fill:
    """Start the holder, and give the environment for the job's command.
    stop: a function that says if the job was cancelled in the meantime."""

    def __init__(self, mem, env=None, stop=lambda: False, wait=20):
        self.p, self.env = None, env
        env = dict(os.environ if env is None else env)
        name = f"gpuq-fill-{os.urandom(12).hex()}"
        try:
            self.p = subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__), "holder", name, str(mem),
                 str(os.getpid())], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            sel, end = selectors.DefaultSelector(), time.monotonic() + wait
            sel.register(self.p.stdout, selectors.EVENT_READ)
            while not (ready := sel.select(0.05)) and time.monotonic() < end and not stop():
                pass
            line = self.p.stdout.readline().split() if ready else []
            if len(line) != 3 or line[0] != b"ready":
                raise RuntimeError("the holder did not start")
            got = int(line[1])
        except Exception as e:  # noqa: BLE001 - whatever it is, the job must run
            if not stop():
                say(f"off, the job runs as without it: {e}")
            return self.close()
        want = f"{gb(mem)}" if mem else "the whole GPU"
        say(f"{gb(got)} of {want} are occupied for this job"
            + ("" if line[2] == b"all" else "; the rest follows as soon as it is free"))
        old = env.get("PYTHONPATH")
        env.update({SOCK: name, "PYTHONPATH": SITE + (os.pathsep + old if old else "")})
        self.env = env

    def close(self):
        if self.p:
            self.p.kill()
            self.p.stdout.close()
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:   # stuck in the driver: it ends by itself
                pass
            self.p = None


if __name__ == "__main__":
    if sys.argv[1:2] == ["holder"]:
        holder(*sys.argv[2:5])
    else:
        sys.exit(__doc__)
