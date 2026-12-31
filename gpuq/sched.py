"""Admission policy, daemon tick, launch, reap, retry and cancel.

The same policy code (Pool, ready, choose) runs in the daemon and in the
forecast of `gq gantt`, so the forecast follows the real rules.
"""
import collections
import errno
import fcntl
import json
import math
import os
import pwd
import re
import select
import signal
import subprocess
import sys
import time

from . import fillmem, gpu, limits, osread, past, store
from .store import ints

WRAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrap.py")
# Root starts processes only by absolute path, with this environment and no
# other: nothing from a user's environment (PATH, LD_*, PYTHON*) is used
# before the wrapper has switched to the user.
FIXED_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
FIXED_ENV = {"PATH": FIXED_PATH, "LANG": "C.UTF-8"}
HELPER_DEADLINE = {"read-exit": 10.0, "check": 10.0, "notify": 90.0, "boxes": 10.0}
OUT_LIMIT = 1 << 20  # bytes of a helper's answer
NOTIFY_QUEUE = 100   # waiting notifications per user (older ones are dropped)
LAUNCH_TIMEOUT = 60.0  # seconds for systemd-run to start a job's unit
BAD = object()  # a helper answer that is not strict UTF-8 JSON of valid text (R7-1)
BAD_RECORD = {"rc": None, "error": "bad exit record"}
# The CPUs this process may use, read once at import (before any thread could
# change its own affinity): the default core pool.
START_CPUS = frozenset(os.sched_getaffinity(0))


def decode_answer(raw):
    """A helper's answer (bytes, written as its owner) as a Python value, or
    BAD: everything that crosses from a user into the daemon is untrusted
    bytes (R7-1). Strict UTF-8, JSON, at most 32 levels deep, every string
    (also a key) valid UTF-8 without NUL or lone surrogate. None if empty."""
    if not raw:
        return None
    try:
        obj = json.loads(raw[:OUT_LIMIT].decode("utf-8"))
    except (ValueError, RecursionError):
        return BAD
    todo = [(obj, 0)]
    while todo:
        x, depth = todo.pop()
        if depth > 32:
            return BAD
        if isinstance(x, str):
            if not store.valid_text(x, OUT_LIMIT):
                return BAD
        elif isinstance(x, list):
            todo.extend((y, depth + 1) for y in x)
        elif isinstance(x, dict):
            for k, v in x.items():
                if not store.valid_text(k, 256):
                    return BAD
                todo.append((v, depth + 1))
    return obj


def exit_record(rec):
    """One record of a read-exit answer, checked again in the daemon (R7-1):
    the valid record, None (no answer for it: asked again), or BAD_RECORD."""
    if rec is None:
        return None
    if not isinstance(rec, dict):
        return dict(BAD_RECORD)
    if rec.get("missing") is True:
        return {"missing": True}
    rc, err = rec.get("rc"), rec.get("error")
    if not (rc is None or (type(rc) is int and -255 <= rc <= 255)):
        return dict(BAD_RECORD)
    if err is not None and not store.valid_text(err, 1024):
        return dict(BAD_RECORD)
    return {"rc": rc, "oom": rec.get("oom") is True, "expect_ok": rec.get("expect_ok") is True,
            "error": err}


def exit_records(ids, ans):
    """The records of a read-exit answer, one per id: None for a missing
    answer, BAD_RECORD for every job if the answer is BAD or not a list of
    the right length (the helper wrote it; nothing in it is trusted)."""
    if ans is None:
        return [None] * len(ids)
    if ans is BAD or not isinstance(ans, list) or len(ans) != len(ids):
        return [dict(BAD_RECORD) for _ in ids]
    return [exit_record(r) for r in ans]


def systemd_run():
    """Absolute path of systemd-run (GPUQ_SYSTEMD_RUN in the daemon's own
    environment, else the system's copy). Never a PATH lookup."""
    path = os.environ.get("GPUQ_SYSTEMD_RUN")
    if path:
        if not os.path.isabs(path):
            raise ValueError("GPUQ_SYSTEMD_RUN must be an absolute path")
        return path
    for path in ("/usr/bin/systemd-run", "/bin/systemd-run"):
        if os.path.exists(path):
            return path
    return "/usr/bin/systemd-run"


def systemctl_path():
    """Absolute path of systemctl (GPUQ_SYSTEMCTL in the daemon's own
    environment, else the system's copy). Never a PATH lookup."""
    path = os.environ.get("GPUQ_SYSTEMCTL")
    if path:
        if not os.path.isabs(path):
            raise ValueError("GPUQ_SYSTEMCTL must be an absolute path")
        return path
    for path in ("/usr/bin/systemctl", "/bin/systemctl"):
        if os.path.exists(path):
            return path
    return "/usr/bin/systemctl"


def systemctl(*args, timeout=10):
    """Run systemctl as the daemon, with FIXED_ENV. Return CompletedProcess."""
    return osread.run([systemctl_path(), *args], env=FIXED_ENV, cwd="/",
                      stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)


UNIT_NAME = re.compile(r"gpuq-([0-9a-f]{8})-(\d+)-(\d+)\.service")


def unit_name(jid, attempt, tag):
    """The transient systemd unit of one attempt of a job (system mode).
    tag: this installation's random tag (store.unit_tag)."""
    return f"gpuq-{tag}-{int(jid)}-{int(attempt)}.service"


SHOW_PROPS = "--property=LoadState,ActiveState,MainPID,Slice"


def parse_show(text, n):
    """The output of `systemctl show --property=... U1 U2 ...`: one block of
    KEY=VALUE lines per unit, in the order asked, blocks separated by an
    empty line. Return n dicts (MainPID as int), or None if the output does
    not have n blocks."""
    blocks = [b for b in text.strip("\n").split("\n\n")] if text.strip() else []
    if len(blocks) != n:
        return None
    out = []
    for b in blocks:
        kv = dict(ln.partition("=")[::2] for ln in b.splitlines())
        pid = kv.get("MainPID", "0")
        kv["MainPID"] = int(pid) if pid.isdigit() else 0
        out.append(kv)
    return out


def unit_state(unit):
    """The unit's LoadState, ActiveState, MainPID and Slice, as a dict. Raise
    OSError or SubprocessError if systemctl cannot answer. Used off the loop
    only (cancel, kill_unit); the loop asks through Scheduler.ask (D6-1)."""
    r = systemctl("show", SHOW_PROPS, unit, timeout=10)
    if r.returncode:
        raise OSError(f"systemctl show {unit}: exit {r.returncode}")
    kv = parse_show(r.stdout, 1)
    if kv is None:
        raise OSError(f"systemctl show {unit}: no answer")
    return kv[0]


def unit_lookup(unit, uid):
    """What the service manager knows of a job's unit, for the owner uid:
    ("running", pid): it runs, in its owner's slice, its main process runs as
        root (before the drop) or as uid (R5-6);
    ("gone", 0): not loaded (--collect unloads it when it ends), or loaded
        and ended: it will never run (again);
    ("foreign", pid): a unit of that name that is not the job's (another
        slice, or another user's process): never adopted, never signalled;
    ("unknown", 0): systemctl failed, or the unit is still starting with no
        main process: ask again later; never a reason to requeue (R5-3)."""
    try:
        kv = unit_state(unit)
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unknown", 0
    return unit_verdict(kv, uid)


def unit_verdict(kv, uid):
    """unit_lookup's answer from the unit's properties (a dict of unit_state)."""
    load, active, pid = kv.get("LoadState", ""), kv.get("ActiveState", ""), kv["MainPID"]
    if load == "not-found" or (load == "loaded" and active in ("inactive", "failed")):
        return "gone", 0
    if load != "loaded" or not pid:
        return "unknown", 0
    if kv.get("Slice") not in [name for name, _ in gpu.slices_of(uid)]:
        return "foreign", pid
    uids = proc_uids(pid)
    if uids is None:  # the process ended meanwhile, or cannot be read: ask again
        return "unknown", 0
    if not set(uids) <= {0, uid}:
        return "foreign", pid
    return "running", pid


def allowed_programs():
    """The only programs the daemon starts (besides nvidia-smi)."""
    progs = {sys.executable}
    for fn in (systemd_run, systemctl_path):
        try:
            progs.add(fn())
        except ValueError:
            pass
    return progs


# Linux calls that some Python builds lack (D9-1): python-build-standalone
# (uv) and conda builds of 3.9 have no os.pidfd_open or os.memfd_create, and
# even their 3.11 has no fcntl.F_ADD_SEALS. The values below are Linux's own
# (linux/fcntl.h, linux/memfd.h) and the same on every architecture.
F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
SEALS = (getattr(fcntl, "F_SEAL_SEAL", 1) | getattr(fcntl, "F_SEAL_SHRINK", 2)
         | getattr(fcntl, "F_SEAL_GROW", 4) | getattr(fcntl, "F_SEAL_WRITE", 8))
MFD_CLOEXEC, MFD_ALLOW_SEALING = 1, 2


def _libc_call(name, *args):
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    fd = getattr(libc, name)(*args)
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return fd


def memfd_create(name, flags):
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, flags)
    # the raw syscall, not glibc's wrapper (only from glibc 2.27, D10-1)
    import platform
    nr = {"x86_64": 319, "aarch64": 279}.get(platform.machine())
    if nr is None:
        raise OSError(errno.ENOSYS, "memfd_create: unknown architecture")
    return _libc_call("syscall", nr, name.encode(), flags)


def pidfd_open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _libc_call("syscall", 434, pid, 0)  # SYS_pidfd_open on every architecture


def pidfd_signal(fd, sig):
    if hasattr(signal, "pidfd_send_signal"):
        return signal.pidfd_send_signal(fd, sig)
    return _libc_call("syscall", 424, fd, int(sig), None, 0)  # SYS_pidfd_send_signal


def sealed_memfd(data):
    """A read-only memory file with data, positioned at 0: the input of a
    wrapper or helper. Writing it never blocks, and nobody can change it."""
    fd = memfd_create("gpuq-input", MFD_CLOEXEC | MFD_ALLOW_SEALING)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        fcntl.fcntl(fd, F_ADD_SEALS, SEALS)
        os.lseek(fd, 0, os.SEEK_SET)
    except BaseException:
        os.close(fd)
        raise
    return fd


def readable(fd):
    """True if fd (a pidfd) is readable now. poll(), not select(): no limit
    on the fd number."""
    p = select.poll()
    p.register(fd, select.POLLIN)
    return bool(p.poll(0))


def env_float(name, default):
    return float(os.environ.get(name, default))


# ---------------------------------------------------------------- topology

def numa_of_gpus():
    """{gpu index: NUMA node} from `nvidia-smi topo -m`; {} if not available."""
    try:
        out = osread.run([gpu.nvsmi(), "topo", "-m"], capture_output=True,
                         timeout=60).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in out.splitlines()]
    try:  # any unexpected layout gives {} (D9-4): the daemon starts without NUMA hints
        col = [c.strip() for c in lines[0].split("\t")].index("NUMA Affinity")
        res = {}
        for ln in lines[1:]:
            cells = [c.strip() for c in ln.split("\t")]
            if cells and re.fullmatch(r"GPU\d+", cells[0]) and len(cells) > col:
                if cells[col].isdigit():
                    res[int(cells[0][3:])] = int(cells[col])
        return res
    except (IndexError, ValueError):
        return {}


TOPO = {}  # cached topology: nvidia-smi topo is slow and takes driver locks


def topology(max_age=3600.0):
    """(numa_of_gpus(), node_cpus()), read at most once per max_age seconds
    (in the daemon and in every view: a view never runs nvidia-smi topo)."""
    if not TOPO or time.monotonic() - TOPO["t"] > max_age:
        TOPO.update(t=time.monotonic(), v=(numa_of_gpus(), node_cpus()))
    return TOPO["v"]


def read_mountinfo():
    """A user's mount point may hold any bytes (FUSE, R8-2): surrogateescape."""
    return osread.read_text("/proc/self/mountinfo")


def proc_mount_problem(text, gids):
    """A message if /proc hides other users' processes from this process
    (hidepid other than 0/off, and we are not in its gid= group), else None.
    Root without CAP_SYS_PTRACE does not see them either."""
    for ln in text.splitlines():
        left, sep, right = ln.partition(" - ")
        f = left.split()
        if not sep or len(f) < 5 or f[4] != "/proc" or not right.startswith("proc "):
            continue
        opts = dict(o.partition("=")[::2] for o in right.split()[-1].split(","))
        hp = opts.get("hidepid")
        if hp in (None, "0", "off"):
            return None
        if opts.get("gid", "").isdigit() and int(opts["gid"]) in gids:
            return None
        return (f"/proc is mounted with hidepid={hp}: the daemon cannot see the jobs' "
                "processes, so it could not watch, signal or cancel them. Remount it "
                "with hidepid=2,gid=GROUP and add SupplementaryGroups=GROUP to "
                "gpuq.service (docs/SECURITY.md, section hidepid)")
    return None


def node_cpus():
    """{NUMA node: set of cpus} from /sys/devices/system/node; {} if missing."""
    root = os.environ.get("GPUQ_SYS_NODE", "/sys/devices/system/node")
    res = {}
    try:
        names = os.listdir(root)
    except OSError:
        return res
    for name in names:
        if re.fullmatch(r"node\d+", name):
            try:
                res[int(name[4:])] = store.parse_cpus(
                    osread.read_text(os.path.join(root, name, "cpulist")).strip())
            except (OSError, ValueError):
                pass
    return res


def cpu_times():
    """{cpu: (busy, total)} jiffies from /proc/stat."""
    res = {}
    for ln in osread.lines(os.environ.get("GPUQ_PROC_STAT", "/proc/stat")):
        p = ln.split()
        if p and re.fullmatch(r"cpu\d+", p[0]):
            v = [int(x) for x in p[1:]]
            idle = v[3] + (v[4] if len(v) > 4 else 0)
            res[int(p[0][3:])] = (sum(v) - idle, sum(v))
    return res


def busy_cpus(prev, cur):
    """CPUs busier than GPUQ_BUSY_CORE (default 0.5) between two samples."""
    thr = env_float("GPUQ_BUSY_CORE", 0.5)
    out = set()
    for c, (b, t) in cur.items():
        if c in prev and t > prev[c][1] and (b - prev[c][0]) / (t - prev[c][1]) > thr:
            out.add(c)
    return out


# ---------------------------------------------------------------- policy

class Pool:
    """Free resources at one moment. Memory in MiB per GPU, cores as a set."""

    def __init__(self, gpus, headroom, cpu_pool, numa, nodes):
        self.cap = {g: d["total"] - headroom.get(g, 0) for g, d in gpus.items()}
        self.avail = {g: d["free"] - headroom.get(g, 0) for g, d in gpus.items()}
        self.drained = dict(self.avail)            # free if all our jobs ended
        self.count = {g: 0 for g in gpus}          # our jobs per GPU
        self.reserved = set()                      # GPUs held by a reserved job
        self.foreign = {g: [] for g in gpus}       # [(pid, MiB)] not ours
        self.free_cpus = set(cpu_pool)
        self.forever = set()                       # GPUs with a running service
        self.near = {g: nodes.get(numa[g], set()) for g in gpus if g in numa}
        self.held = {g: {} for g in gpus}          # {our job there: MiB back when it ends}

    def fit(self, j, allowed):
        """Return (gpus, cpus) for job j, or a reason string."""
        pins, avoid, n, mem = ints(j["gpu_ids"]), ints(j["avoid"]), j["ngpus"], j["mem_mb"]
        if learning(j):
            mem = store.parse_mem(os.environ.get("GPUQ_LEARN_MIN", "4G"))
        cand = [g for g in allowed if (not pins or g in pins) and g not in avoid]
        if sum(1 for g in cand if self.cap[g] >= mem) < n:
            return "never fits on allowed GPUs"
        cand = [g for g in cand if g not in self.reserved]
        if j["mode"] == "reserved" or learning(j):
            cand = [g for g in cand if self.count[g] == 0 and self.idle(j, g, self.avail)]
        fit = sorted((self.avail[g], g) for g in cand if self.avail[g] >= mem)
        if len(fit) < n:
            return "wait: GPU free" if j["mode"] == "reserved" else "wait: GPU memory"
        gpus = sorted(g for _, g in fit[:n])  # best fit: smallest gap first
        cpus = self.pick_cpus(j, gpus)
        if cpus is None:
            return "wait: CPU cores"
        return gpus, cpus

    def idle(self, j, g, free):
        """False if job j may not use GPU g because of programs outside gpuq.
        --fill-mem without --mem occupies all of the GPU, so nobody else may
        be there, also nobody that the driver does not list (a desktop)."""
        whole = j["fill_mem"] and not j["mem_mb"]
        return not ((j["require_idle"] or whole) and self.foreign[g]
                    or whole and free[g] < 0.97 * self.cap[g])

    def fits_when_drained(self, j, allowed):
        """True if j would fit once all our own jobs have ended. Only such a
        job may stop the backfill behind it (anti-starvation): a job that waits
        for memory held by others' processes, or that can never fit, must not
        stop the whole queue."""
        pins, avoid, n, mem = ints(j["gpu_ids"]), ints(j["avoid"]), j["ngpus"], j["mem_mb"]
        if learning(j):
            mem = store.parse_mem(os.environ.get("GPUQ_LEARN_MIN", "4G"))
        cand = [g for g in allowed if (not pins or g in pins) and g not in avoid]
        cand = [g for g in cand if self.idle(j, g, self.drained)]
        if j["mode"] == "reserved" or learning(j):
            cand = [g for g in cand if g not in self.forever]  # a server never ends
        return sum(1 for g in cand if self.drained[g] >= mem) >= n

    def room(self, j, g):
        """MiB that other jobs may take on GPU g without delaying job j, which
        waits for it, in whatever order the jobs there end: for each set of
        them whose end lets j start, what is left then."""
        held = self.held[g].values()
        if j["mode"] == "reserved" or learning(j) or len(held) > 12:
            return 0
        free = {self.avail[g]}
        for mb in held:
            free |= {f + mb for f in free}
        return min((f - j["mem_mb"] for f in free if f >= j["mem_mb"]), default=0)

    def pick_cpus(self, j, gpus):
        n = j["cores"]
        if n <= 0:
            return set()
        near = set().union(*(self.near.get(g, set()) for g in gpus))
        order = sorted(self.free_cpus & near) + sorted(self.free_cpus - near)
        if len(order) >= n:
            return set(order[:n])
        if j["cores_flex"] and order:
            return set(order)
        return None

    def take(self, j, gpus, cpus, held=None):
        for g in gpus:
            self.avail[g] -= j["mem_mb"] if held is None else held
            if held is None and not j.get("service"):
                self.held[g][j["id"]] = j["mem_mb"]
            self.count[g] += 1
            if j["mode"] == "reserved":
                self.reserved.add(g)
        self.free_cpus -= cpus

    def give(self, j, gpus, cpus, held, cpu_pool):
        for g in gpus:
            self.avail[g] += held
            self.held[g].pop(j["id"], None)
            self.count[g] -= 1
            if j["mode"] == "reserved":
                self.reserved.discard(g)
        self.free_cpus |= cpus & cpu_pool


def learning(j):
    """A first run with unknown memory: it gets a GPU without our other jobs and
    reserves all its free memory, so it cannot be squeezed while we measure it."""
    return j["learn"] and not j["mem_mb"] and j["mode"] == "shareable"


def ready(j, dep):
    """True, or a reason. dep(id, any_end) -> 'ok' | 'wait' | 'dead'.
    Triggers are checked by the job owner's side (with the owner's rights),
    which sets trig_ok; the admission only reads that flag."""
    for d in store.jlist(j["after_ok"]):
        s = dep(d, False)
        if s == "dead":
            return f"dependency {d} failed"
        if s == "wait":
            return f"wait: after {d}"
    for d in store.jlist(j["after_any"]):
        if dep(d, True) == "wait":
            return f"wait: after-any {d}"
    if (j["when_file"] or j["when_log"]) and not j["trig_ok"]:
        return "trigger: " + ("file" if j["when_file"] else "log")
    return True


def choose(order, pool, allowed, dep, now, released=None, barriers=None):
    """Apply the policy. Return ([(job, gpus, cpus)], {id: reason}).
    released: if a list, gets the ids of starving jobs whose barrier ended.
    barriers: {(uid, ""): start} of earlier barriers of the same user: a
    retry, a new submit, or another command of the same user keeps the first
    barrier's start, so a user never restarts the cycle within
    GPUQ_BARRIER_COOLDOWN (1 day; R4-2, R5-4). New starts are added."""
    starve = env_float("GPUQ_STARVE", 1800)
    hold_max = env_float("GPUQ_BARRIER_MAX", 4 * 3600)
    cooldown = env_float("GPUQ_BARRIER_COOLDOWN", 86400)
    picks, reasons = [], {}
    big, kept = None, {}  # the first starving job; {GPU kept for one: MiB that others may take}
    for j in order:
        r = ready(j, dep)
        if r is not True:
            reasons[j["id"]] = r
            continue
        may = {g for g in allowed if not j["gpu_ids"] or g in ints(j["gpu_ids"])}
        alone = j["mode"] == "reserved" or learning(j)
        got = pool.fit(j, [g for g in allowed if g not in kept or
                           not alone and j["mem_mb"] <= kept[g]])
        behind = big and (may & set(kept) if isinstance(got, str) else  # it keeps its cores too
                          len(pool.free_cpus - set(got[1])) < big["cores"])
        if behind or isinstance(got, str):
            if behind:
                got = pool.fit(j, allowed)  # what it would wait for without the starving job
                got = got if isinstance(got, str) else "wait: GPU"
            if got.startswith("never fits") and j.get("closed"):
                got = f"wait: GPU {j['closed']} closed (gq free --undo)"
            reasons[j["id"]] = f"wait: behind starving job {big['id']}" if behind else got
            # Anti-starvation: a job that waited too long stops backfill behind it
            # on the GPUs it may use, but only if the end of our own jobs (servers
            # excluded: they never end) would let it start, and for at most
            # GPUQ_BARRIER_MAX seconds.
            if (got.startswith("wait: GPU") and now - j["submit_ts"] > starve
                    and pool.fits_when_drained(j, allowed)):
                ident = (j["uid"], "")  # one barrier cycle per user (R5-4)
                first = (barriers or {}).get(ident)
                if first is None or now - first > cooldown:
                    first = j["submit_ts"] + starve  # a new barrier cycle
                    if barriers is not None:
                        barriers[ident] = first
                if now - first > hold_max:
                    if released is not None:
                        released.append(j["id"])
                    continue
                big = big or j
                for g in may - set(ints(j["avoid"])):
                    kept[g] = min(pool.room(j, g), kept.get(g, 1 << 40))
            continue
        if learning(j):
            j["mem_mb"] = max(0, min(pool.avail[g] for g in got[0]))
        pool.take(j, *got)
        for g in set(got[0]) & set(kept):
            kept[g] -= j["mem_mb"]
        picks.append((j, *got))
    return picks, reasons


# ---------------------------------------------------------------- live view

def allowed_gpus(db, gpus):
    spec = store.get_config(db, "gpus", "all")
    return sorted(gpus) if spec == "all" else [g for g in ints(spec) if g in gpus]


def closed_gpus(db):
    """{uid: GPUs that this user closed to their own jobs} (gq free)."""
    return {int(k[5:]): set(ints(v)) for k, v in db.execute(
        "SELECT key, value FROM config WHERE key LIKE 'free:%'") if v}


def close_gpus(jobs, closed):
    """Keep queued rows off the GPUs their user closed. A job that asked only
    for closed GPUs may use any other one meanwhile. The database keeps what
    was asked: opening the GPU again undoes it."""
    for j in jobs:
        shut = closed.get(j["uid"])
        if shut:
            pins = set(ints(j["gpu_ids"]))
            if pins and len(pins - shut) < j["ngpus"]:
                j["gpu_ids"] = None
            j["avoid"] = ",".join(map(str, sorted(set(ints(j["avoid"])) | shut)))
            j["closed"] = ",".join(map(str, sorted(shut)))


def parse_headroom(spec, gpus=()):
    """'2G' or '1=4G,2=1G' -> {gpu: MiB}. Raise ValueError on a bad spec."""
    out = {}
    for part in (spec or "").split(","):
        if "=" in part:
            g, v = part.split("=", 1)
            out[int(g)] = store.parse_mem(v)
        elif part.strip():
            out.update({g: store.parse_mem(part) for g in gpus})
    return out


def headroom(db, gpus):
    try:
        return parse_headroom(store.get_config(db, "headroom", ""), gpus)
    except ValueError:  # set_config checks it; never stop admission over it
        return {}


def base_pool(db):
    """The configured core pool, else the CPUs this process could use when it
    started (read once: a thread's own affinity never shrinks the pool)."""
    spec = store.get_config(db, "cores", "")
    return store.parse_cpus(spec) if spec else set(START_CPUS)


def daemon_core(db):
    """A core kept out of the jobs' pool: 'none' (default), 'auto' = the
    highest core of the pool, or a core number. The scheduler is never pinned
    to it (nor to any core): it runs at normal priority on any core."""
    spec = store.get_config(db, "daemon_core", "none")
    if spec == "none":
        return None
    return max(base_pool(db), default=None) if spec == "auto" else int(spec)


def cpu_pool(db):
    pool = base_pool(db) - store.parse_cpus(store.get_config(db, "core_reserve", ""))
    return pool - {daemon_core(db)}


def order_pending(db, states=("PENDING",)):
    """Queued rows in policy order, without the command (not needed here)."""
    q = ",".join("?" * len(states))
    cols = ",".join(r[1] for r in db.execute("PRAGMA table_info(jobs)") if r[1] != "cmd")
    return [dict(r) for r in db.execute(
        f"SELECT {cols} FROM jobs WHERE state IN ({q}) ORDER BY prio DESC, seq ASC", states)]


def live_pool(db, gpus, busy=frozenset(), topo=None):
    """Build the Pool from nvidia-smi data and our running jobs.

    Each running job keeps a reservation: declared peak minus what it uses now.
    """
    numa, nodes = topo if topo else topology()
    cpool = cpu_pool(db)
    pool = Pool(gpus, headroom(db, gpus), cpool, numa, nodes)
    running = [dict(r) for r in db.execute(
        "SELECT * FROM jobs WHERE state IN ('ADMITTED','STARTING','RUNNING')")]
    job_of = owner_map(gpus, running, store.get_config(db, "unit_tag"))
    for g, d in gpus.items():
        for pid, mem in d["apps"]:
            if job_of.get(pid) is None:
                pool.foreign[g].append((pid, mem))
    for j in running:
        j["used"] = {}
        try:  # one row never fails the pool (R8, per-item isolation)
            for g in ints(j["gpus"]):
                if g not in gpus:
                    continue
                used = sum(m for p, m in gpus[g]["apps"] if job_of.get(p) == j["id"])
                j["used"][g] = used
                if j["service"]:
                    pool.forever.add(g)  # a server never ends: never "drains"
                else:
                    pool.drained[g] += used
                    pool.held[g][j["id"]] = max(j["mem_mb"], used)
                pool.take(j, [g], set(), held=max(0, j["mem_mb"] - used))
            pool.free_cpus -= store.parse_cpus(j["cpus"] or "")
        except Exception as e:  # noqa: BLE001
            gpu.warn(f"job {j['id']} left out of the pool: {e!r}")
    pool.free_cpus -= busy
    return pool, running, cpool


def compact(cpus):
    """{0,1,2,5} -> '0-2,5'."""
    out, run = [], []
    for c in sorted(cpus):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out) or "none"


def owner_map(gpus, running, tag=None):
    """{GPU process pid: id of our job that owns it, or None}. A job owns the
    processes of the session its wrapper leads (sid = the wrapper's pid) and,
    in system mode (tag: this install's unit tag), every process of its
    systemd unit (also those that left the session with setsid), but only if
    the cgroup path is exactly the job's unit in its owner's slice, with the
    row's uid and attempt (R5-2). A process in a Docker container belongs to
    the job that started the container (the row's boxes, see find_boxes)."""
    by_sid = {j["pid"]: j["id"] for j in running if j.get("pid")}
    by_box = {cid: j["id"] for j in running for cid in boxes_of(j)}
    rows = {j["id"]: j for j in running}
    out = {}
    for d in gpus.values():
        for pid, _ in d["apps"]:
            if pid in out:
                continue
            jid = None
            try:  # one process never fails the map: an error makes it foreign (R8-1)
                u = gpu.unit_job(pid) if tag else None
                if u:
                    uid, utag, ujid, attempt = u
                    j = rows.get(ujid)
                    if j and utag == tag and j["uid"] == uid and int(j["attempt"]) == attempt:
                        jid = ujid
                if jid is None:
                    st = gpu.stat_or_none(pid)
                    jid = by_sid.get(st["sid"]) if st else None
                if jid is None and by_box:
                    jid = by_box.get(gpu.box(pid))
            except Exception as e:  # noqa: BLE001
                gpu.warn(f"GPU process {pid} counted as foreign: {e!r}")
                jid = None
            out[pid] = jid
    return out


def boxes_of(j):
    """The ids of the Docker containers that a job is known to run."""
    return [c for c in (j.get("boxes") or "").split(",") if c]


def load_barriers(db):
    """{(uid, key): start} of the barriers of the last GPUQ_BARRIER_COOLDOWN."""
    since = time.time() - env_float("GPUQ_BARRIER_COOLDOWN", 86400)
    return {(u, k): t for u, k, t in db.execute(
        "SELECT uid, key, start FROM barriers WHERE start > ?", (since,))}


def live_dep(db):
    states = dict(db.execute("SELECT id, state FROM jobs").fetchall())

    def dep(d, any_end):
        s = states.get(d)
        if s == "DONE" or (any_end and s in store.TERMINAL):
            return "ok"
        if s is None or s in ("FAILED", "CANCELLED"):
            return "dead"
        return "wait"
    return dep


MAX_ROWS = 5000  # rows (all states) kept per user; config key max_rows


def dep_ids(db):
    """Ids that a queued or running job waits for (--after, --after-any)."""
    out = set()
    for a, b in db.execute("SELECT after_ok, after_any FROM jobs WHERE state NOT IN "
                           "('DONE','FAILED','CANCELLED') AND (after_ok != '[]' OR "
                           "after_any != '[]')"):
        out.update(store.jlist(a) + store.jlist(b))
    return out


def delete_rows(db, ids):
    for jid in ids:
        store.drop_spec(jid)
        db.execute("DELETE FROM jobs WHERE id=?", (jid,))


def trim_rows(db, uid, n):
    """Delete n finished rows of uid, oldest first (cancelled jobs that never
    started first), never one that a queued job waits for. Return how many
    were deleted."""
    if n <= 0:
        return 0
    needed = dep_ids(db)
    rows = [r[0] for r in db.execute(
        "SELECT id FROM jobs WHERE uid=? AND state IN ('DONE','FAILED','CANCELLED') "
        "ORDER BY start_ts IS NOT NULL, id LIMIT ?", (uid, n + len(needed)))
        if r[0] not in needed][:n]
    delete_rows(db, rows)
    return len(rows)


FAILS, FAST_S = 3, 60  # so many failures in a row, each within so many seconds: hold the rest
KILLED_S, TOGETHER_S, SETTLE_S = 1800, 15, 5  # see Scheduler.relaunch

SERVICE_S = 10 * 365 * 86400  # "no end" for the forecast of a server


def duration(db, j, src=False):
    """Return (seconds, is_estimate) for a job. With src=True, also where the
    number comes from: "service", "history" (similar past runs, which agree),
    "given" (--est; people ask for far more than a job takes, so history comes
    first) or "default" (not known: only a number for the forecast)."""
    d, where = _duration(db, j)
    est = where in ("history", "default")
    return (d, est, where) if src else (d, est)


def _duration(db, j):
    if j.get("service"):
        return SERVICE_S, "service"  # a server runs until it is stopped
    cmd = j["cmd"] if "cmd" in j else db.execute(  # the rows of order_pending are light
        "SELECT cmd FROM jobs WHERE id=?", (j["id"],)).fetchone()[0]
    took, sure = past.time_of(db, j["uid"], j["key"], cmd) or (None, False)
    ran = time.time() - j["start_ts"] if j.get("start_ts") else 0
    if sure and not (j["est_s"] and took < ran < j["est_s"]):  # it already takes longer
        return took, "history"
    if j["est_s"]:
        return j["est_s"], "given"
    if took:
        return took, "default"
    return env_float("GPUQ_DEFAULT_EST", 3600), "default"


# ---------------------------------------------------------------- process control

SIGNALS = {"INT": signal.SIGINT, "TERM": signal.SIGTERM, "HUP": signal.SIGHUP,
           "QUIT": signal.SIGQUIT, "USR1": signal.SIGUSR1, "USR2": signal.SIGUSR2,
           "PIPE": signal.SIGPIPE, "KILL": signal.SIGKILL}


def kill_group(pgid, grace=10.0):
    """Kill one process group by its recorded PGID. Never a name pattern."""
    if not pgid or pgid <= 1 or pgid == os.getpgrp():
        raise ValueError(f"refuse to kill process group {pgid}")
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    end = time.time() + grace
    while time.time() < end and gpu.group_alive(pgid):
        time.sleep(0.1)
    if gpu.group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def owns_group(j):
    """True if the recorded job is still this job (no PID reuse): its wrapper
    runs (same pid and start time), or the wrapper is gone and its session
    still has members (a session id is not reused while it has members)."""
    if not j["pid"]:
        return False
    live = gpu.liveness(j["pid"], j["pstart"])
    if live != "dead":
        return live == "alive"
    try:
        gone = gpu.proc_stat(j["pid"]) is None
        return gone and bool(gpu.session_procs(j["pid"]))
    except gpu.Unknown:
        return False


owns_job = owns_group


def proc_uids(pid):
    """The real, effective, saved and filesystem uid of pid (from
    /proc/PID/status, which shows them even for a non-dumpable process)."""
    try:
        for ln in osread.lines(f"/proc/{int(pid)}/status"):
            if ln.startswith("Uid:"):
                return [int(x) for x in ln.split()[1:5]]
    except (OSError, ValueError):
        pass
    return None


def as_owner(j, wait=2.0):
    """True once the job's wrapper runs as the owner (it starts as root and
    drops within milliseconds). A user's request never makes the daemon
    signal a process that still runs as root (N12, R4-12)."""
    end = time.monotonic() + wait
    while True:
        uids = proc_uids(j["pid"])
        if uids is None or set(uids) == {j["uid"]}:
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.02)


def job_leader(j):
    """The job's command: the wrapper's child, leader of its own process
    group (the wrapper starts it like a shell starts a job). None if it has
    ended."""
    for pid in gpu.children(j["pid"]):
        st = gpu.stat_or_none(pid)
        if st and st["pgid"] == pid:
            return pid
    return None


def signal_job(j, sig, whom="leader"):
    """Send one signal to a running job, as a shell would: whom="leader"
    (`kill -SIG $!`) reaches the command's process only; whom="group" (Ctrl-C
    at a terminal) reaches the command's process group. True if sent. Not
    while the command does not run as the owner (N12)."""
    if j["state"] != "RUNNING" or not owns_group(j):
        return False
    pid = job_leader(j)
    if pid is None:
        if whom != "group":
            return False  # like `kill $!` after the command ended: no such process
        targets = [pg for _, pg in session_or_empty(j["pid"]) if pg != j["pid"]]
    else:
        targets = [pid]
    for t in targets:
        uids = proc_uids(t)
        if uids is not None and set(uids) != {j["uid"]}:
            return False
    sent = False
    for t in set(targets):
        try:
            if whom == "group":
                os.killpg(t, sig)
            else:
                os.kill(t, sig)
            sent = True
        except ProcessLookupError:
            pass
    return sent


def session_or_empty(sid):
    try:
        return gpu.session_procs(sid)
    except gpu.Unknown:
        return []


BOX_KILL_S = 5.0  # time for the wrapper's `docker kill`, after the grace


def runs_docker(pids):
    """True if one of these processes is a Docker client. A container is not
    the client's child: it goes on after the client's SIGKILL."""
    for pid in pids:
        try:
            if osread.read_bytes(f"/proc/{int(pid)}/comm").strip() == b"docker":
                return True
        except OSError:
            pass
    return False


def kill_session(sid, grace=10.0, wrapper=None):
    """Stop every process group of session sid (the job's): SIGTERM, then
    SIGKILL after grace seconds. This also reaches processes that made their
    own group (GNU timeout, make, set -m). wrapper: the wrapper's pid, which
    gets the signal last (it records the command's exit)."""
    if not sid or sid <= 1 or sid == os.getsid(0):
        raise ValueError(f"refuse to kill session {sid}")

    def send(sig):
        groups = {pg for _, pg in session_or_empty(sid)}
        for pg in sorted(groups, key=lambda g: g == wrapper):
            if pg > 1:
                try:
                    os.killpg(pg, sig)
                except (ProcessLookupError, PermissionError):
                    pass
        return groups
    if not send(signal.SIGTERM):
        return
    end = time.time() + grace
    while time.time() < end and gpu.session_alive(sid):
        time.sleep(0.1)
    if wrapper and runs_docker(p for p, _ in session_or_empty(sid)):
        try:  # the wrapper kills the job's containers (wrap.kill_boxes)
            os.kill(wrapper, signal.SIGUSR2)
        except (ProcessLookupError, PermissionError):
            pass
        end = time.time() + BOX_KILL_S
        while time.time() < end and gpu.session_alive(sid):
            time.sleep(0.1)
    if gpu.session_alive(sid):
        send(signal.SIGKILL)


# systemd-run errors that mean "the system is short of something now": the
# job waits and is tried again for as long as it takes (R4-10). Any other
# error is a fault (an unknown property, a policy refusal, a broken install):
# after SD_FAULT_TRIES tries the job fails with systemd-run's own message
# (L-D5-1).
SD_TRANSIENT = re.compile(r"resource temporarily unavailable|cannot allocate memory|too many "
                          r"(open files|tasks)|no buffer space|connection timed out|timed? ?out"
                          r"|transport endpoint|connection refused|no such file or directory.*"
                          r"bus|failed to connect to bus|activation.*timed out|EAGAIN|ENOMEM",
                          re.I)
SD_FAULT_TRIES = 3


def kill_unit(unit, grace=10.0, uid=None):
    """Stop every process of a job's systemd unit (its whole cgroup, also
    processes that left the session): SIGTERM, then SIGKILL after grace.
    systemctl kill --kill-whom defaults to all. uid: the job's owner; the
    unit must then be in uid's slice with a main process of root or uid
    (R5-6). True if the unit took the signal. It waits on the main process's
    pidfd (no systemctl call per poll, R5-8)."""
    pid = 0
    if uid is not None:
        what, pid = unit_lookup(unit, uid)
        if what != "running":
            return False
    try:
        fd = pidfd_open(pid) if pid else None
    except OSError:
        fd = None
    try:
        try:
            if systemctl("kill", "--signal=SIGTERM", unit).returncode:
                return False
        except (OSError, subprocess.SubprocessError):
            return False
        if fd is not None:
            p = select.poll()  # poll(): fd numbers above 1023 are fine (N4)
            p.register(fd, select.POLLIN)
            p.poll(grace * 1000)
            done = readable(fd)
            if not done and runs_docker(gpu.unit_pids(uid, unit)):
                try:  # the wrapper kills the job's containers (wrap.kill_boxes)
                    pidfd_signal(fd, signal.SIGUSR2)
                    p.poll(BOX_KILL_S * 1000)
                except OSError:
                    pass
                done = readable(fd)
        else:
            end, done = time.time() + grace, False
            while time.time() < end and not done:
                try:
                    done = unit_state(unit).get("ActiveState") not in (
                        "active", "activating", "deactivating")
                except (OSError, subprocess.SubprocessError):
                    pass
                if not done:
                    time.sleep(0.5)
        if not done:
            try:
                systemctl("kill", "--signal=SIGKILL", unit)
            except (OSError, subprocess.SubprocessError):
                pass
        return True
    finally:
        if fd is not None:
            os.close(fd)


def stop_job(j, grace, system, tag=None):
    """Send SIGTERM (then SIGKILL) to all of a running job. True if sent."""
    if system and tag and kill_unit(unit_name(j["id"], j["attempt"], tag), grace, j["uid"]):
        return True
    if not session_or_empty(j["pid"]):
        return False
    kill_session(j["pid"], grace, wrapper=j["pid"])
    return True


def back_to_queue(db, jid, frm, reason, **new):
    """The same job, queued again: same id and place, next attempt number (a
    new exit file name). Jobs that failed only because this one did wait for
    it again. True if the row was in state frm."""
    sets = "".join(f", {k}=?" for k in new)
    if not db.execute(
            "UPDATE jobs SET state='PENDING', attempt=attempt+1, submit_ts=?, reason=?, "
            "gpus=NULL, cpus=NULL, pid=NULL, pgid=NULL, pstart=NULL, exitf=NULL, boxes=NULL, "
            "admit_ts=NULL, start_ts=NULL, end_ts=NULL, exit_code=NULL, peak_mb=NULL, cpu_s=NULL, "
            # a first run got all the memory of its GPU: it is measured again
            f"killed=0, mem_mb=CASE WHEN learn THEN 0 ELSE mem_mb END{sets} WHERE id=? AND state=?",
            (time.time(), reason, *new.values(), jid, frm)).rowcount:
        return False
    store.event(db, "REQUEUE", jid, was=frm, why=reason.replace(" ", "_"))
    todo, failed = [jid], collections.defaultdict(list)
    for k, why in db.execute("SELECT id, reason FROM jobs WHERE state='FAILED' AND start_ts IS NULL "
                             "AND reason LIKE 'dependency%' AND uid=(SELECT uid FROM jobs WHERE "
                             "id=?)", (jid,)).fetchall():
        failed[why].append(k)
    while todo:
        d = todo.pop()
        for k in failed.pop(f"dependency {d} failed", ()):
            if db.execute("UPDATE jobs SET state='PENDING', end_ts=NULL, submit_ts=?, reason=? "
                          "WHERE id=? AND state='FAILED'",
                          (time.time(), f"wait: after {d}", k)).rowcount:
                store.event(db, "REQUEUE", k, was="FAILED", why=f"after_{d}")
                todo.append(k)
    return True


def cancel(db, jid, grace=10.0, system=None, by=None, by_uid=None, again=False):
    """Cancel a job. A running job is marked CANCELLED only after SIGTERM
    reached it (its systemd unit in system mode, else every process group
    of its session); if that cannot be done (its processes cannot be seen,
    e.g. /proc with hidepid, or its wrapper still runs as root), return
    "NOT_SENT" and change nothing. by, by_uid: who asked (the event log
    names them, R6-4). again: a running job is stopped the same way, but goes
    back to the queue (finish() does it, when its last process has ended)."""
    mark = REQUEUE_MARK if again else CANCEL_MARK
    system = store.system_mode() if system is None else system
    j = db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
    if j["state"] in store.TERMINAL:
        return j["state"]
    tag = store.get_config(db, "unit_tag")
    nothing = False  # a RUNNING row with no process left: nothing to signal (R7-1)
    if j["state"] == "RUNNING":
        if not owns_group(j) or not as_owner(j):
            if not no_process(j, system, tag):
                return "NOT_SENT"
            nothing = True
    if j["state"] == "RUNNING" and not nothing:
        # Signal first (R8-3): the row stays RUNNING, with its GPUs, marked
        # CANCEL_MARK, until the stop was sent. A job that ends meanwhile
        # (killed by this signal) is ended CANCELLED by finish(). On any
        # failure the mark goes and the job runs on as before.
        # Only the cancel that wrote the mark removes it (D9-3): a second
        # cancel meanwhile sends its stop too, but never restores the row.
        before = None if j["reason"] in MARKS else j["reason"]
        mine = db.execute("UPDATE jobs SET reason=? WHERE id=? AND state='RUNNING' "
                          "AND reason IS NOT ?", (mark, jid, mark)).rowcount
        if not mine:
            now = db.execute("SELECT state, reason FROM jobs WHERE id=?", (jid,)).fetchone()
            if now["state"] != "RUNNING" or now["reason"] != mark:
                return cancel(db, jid, grace, system, by, by_uid, again)  # it changed meanwhile

        def restore():
            if mine:
                db.execute("UPDATE jobs SET reason=? WHERE id=? AND state='RUNNING' "
                           "AND reason=?", (before, jid, mark))
        try:
            sent = stop_job(j, grace, system, tag)
        except BaseException as e:  # also Ctrl-C of a private-mode gq cancel (R9-3)
            print(f"[gpuq] job {jid} cancel: {e!r}", file=sys.stderr, flush=True)
            restore()
            if not isinstance(e, Exception):
                raise
            sent = False
        if not sent:
            restore()
            return "NOT_SENT"
    if again:
        return "RUNNING" if not nothing else \
            "PENDING" if back_to_queue(db, jid, "RUNNING", "requeued") else "NOT_SENT"
    cur = db.execute("UPDATE jobs SET state='CANCELLED', end_ts=?, reason='cancelled' "
                     "WHERE id=? AND state=? AND attempt=?",
                     (time.time(), jid, j["state"], j["attempt"]))
    if not cur.rowcount:  # its state changed meanwhile: answer the new one
        if j["state"] != "RUNNING":
            return cancel(db, jid, grace, system, by, by_uid)
        now = db.execute("SELECT state FROM jobs WHERE id=?", (jid,)).fetchone()[0]
        if now != "CANCELLED":
            return now
    store.event(db, "CANCEL", jid, by=by, uid=by_uid)
    return "CANCELLED"


CANCEL_MARK = "cancel requested"  # reason of a RUNNING row while its stop is sent
REQUEUE_MARK = "requeue requested"  # the same, and then it goes back to the queue
SIGNAL_MARK = "you sent it a signal"  # by gq or the gpuq prefix: it is not killed from outside
MARKS = (CANCEL_MARK, REQUEUE_MARK)

# How a job ends that somebody else killed (kill, a logout, a reboot, the
# kernel out of host memory), as a direct child or through a shell (128 + n).
KILLS = {1: "SIGHUP", 9: "SIGKILL: maybe the host was out of memory", 15: "SIGTERM"}


def killed_by(rc):
    return KILLS.get(-rc if rc < 0 else rc - 128)


def no_process(j, system, tag):
    """True only if a RUNNING job certainly has no process left. System mode:
    the service manager says its unit is gone (its whole cgroup ended).
    Private mode: no process has the wrapper's pid or is in the job's process
    group (kill 0 gives ESRCH: this does not depend on what /proc shows,
    R3-4). A doubt (EPERM, systemctl failing) is False."""
    if system:
        return bool(tag) and unit_lookup(unit_name(j["id"], j["attempt"], tag),
                                         j["uid"])[0] == "gone"
    for fn, x in ((os.kill, j["pid"]), (os.killpg, j["pgid"])):
        if x:
            try:
                fn(x, 0)
                return False
            except ProcessLookupError:
                pass
            except OSError:
                return False
    return True


def drop_info(uid, with_limits=False):
    """What the wrapper needs to become uid: gid, groups, home, name and (for
    a job) the limits.conf limits of that user. Raise KeyError if uid has no
    passwd entry, PermissionError for root (unless GPUQ_ALLOW_ROOT_JOBS)."""
    allow_root = bool(os.environ.get("GPUQ_ALLOW_ROOT_JOBS"))
    if uid == 0 and not allow_root:
        raise PermissionError("jobs and helpers never run as root")
    pw = pwd.getpwuid(uid)
    groups = os.getgrouplist(pw.pw_name, pw.pw_gid)
    d = {"uid": uid, "gid": pw.pw_gid, "groups": groups, "home": pw.pw_dir,
         "user": pw.pw_name, "allow_root": allow_root and uid == 0}
    if uid == os.getuid() != 0:  # private mode: keep this user's own home
        d.update(home=os.environ.get("HOME", pw.pw_dir))
    if with_limits:
        lim = limits.for_user(limits.read_rules(), pw.pw_name, uid, pw.pw_gid, groups)
        d["limits"] = {k: list(v) for k, v in lim.items()}
    return d


def wake():
    """Wake the private scheduler now. Harmless if it is not running."""
    try:
        fd = os.open(os.path.join(store.home(), "wake.fifo"), os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return
    try:
        os.write(fd, b"x")
    except OSError:
        pass
    finally:
        os.close(fd)


def find_wrappers():
    """{(job id, attempt): pid} of the job wrappers that run now, from their
    exact command line: python -I WRAP run --job=ID.ATTEMPT."""
    out = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            argv = osread.read_bytes(f"/proc/{name}/cmdline").split(b"\0")[:-1]
        except OSError:
            continue
        if (len(argv) == 5 and argv[1:4] == [b"-I", WRAP.encode(), b"run"]
                and argv[4].startswith(b"--job=")):
            m = re.fullmatch(rb"--job=(\d+)\.(\d+)", argv[4])
            try:  # the same program the daemon starts, not a look-alike
                exe = os.readlink(f"/proc/{name}/exe")
            except OSError:
                continue
            if m and exe.removesuffix(" (deleted)") == os.path.realpath(sys.executable):
                out[(int(m[1]), int(m[2]))] = int(name)
    return out


def kill_helper(p):
    """SIGKILL a helper's own process group (it was started with setsid)."""
    if p.pid > 1 and p.pid != os.getpgrp():
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def raise_nofile():
    """More file descriptors for the daemon: one pidfd per job, sockets."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = hard if hard != resource.RLIM_INFINITY else 1 << 16
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(want, 1 << 20)), hard))
    except (ValueError, OSError):
        pass


# ---------------------------------------------------------------- daemon

class Scheduler:
    """One loop that admits jobs and starts, watches and reaps them: every
    user's jobs in system mode (each started as its owner), the user's own jobs
    in private mode. One job's bad data never stops the loop: each job is
    handled in its own try block, and a job that cannot be handled fails alone.
    The loop never waits for a process that a user controls: wrappers and
    helpers get their input in a memfd, helpers answer into a memfd, and the
    loop collects the answers in a later tick (a helper that is too slow, for
    example stopped with SIGSTOP by its owner, is killed after its deadline)."""

    def __init__(self, system=None):
        self.system = store.system_mode() if system is None else system
        self.uid = os.getuid()
        self.db = store.connect()
        self.children, self.prev_stat = [], {}
        self.last_tick_s, self._gpus = 0.0, None
        self.pidfds, self.read_fail = {}, {}
        self.dead = set()  # pids whose end the last reap saw: their pidfd stays readable
        self.helpers = {}  # (what, uid or job id) -> running helper (dict)
        self.recovering, self.recover_fail = set(), {}  # STARTING rows from a crash
        self.backoff = {}   # job id -> (launch tries, not before: monotonic s)
        self.released = {r[0] for r in self.db.execute(  # starving jobs whose barrier ended (logged once)
            "SELECT job FROM events WHERE kind='BARRIER_RELEASED'")}
        self.notes = {}        # uid -> [notification], one notify helper per user
        # System mode: units being started (systemd-run runs off the loop, R5-8):
        # job id -> {"p": Popen, "fd": pidfd, "path": launch file, "unit", "end"}
        self.launching, self.last_sweep = {}, 0.0
        self.ran = set()  # STARTING jobs whose unit certainly started: never requeued
        self.sd_fault = {}  # job id -> systemd-run faults (not shortages) so far
        self.sweeping = None  # the running `systemctl list-units` of a sweep
        # Every systemctl call of the loop runs off it (D6-1): unit states are
        # asked with ask() and answered in a later tick (one `systemctl show`
        # for many units at a time); stops never wait.
        self.want = {}         # job id -> (unit, uid): states to ask
        self.answers = {}      # job id -> unit_verdict answer, not used yet
        self.showing = None    # the running `systemctl show` (dict)
        self.stopping = []     # running `systemctl stop --no-block` calls
        self.launch_done = {}  # job id -> (systemd-run exit code, its stderr, unit)
        self.pending_res = {}  # job id -> exit record of a recovered job, settled
        #                        after a fresh lookup of its unit (R5-3)
        self.next_check = {}   # uid -> monotonic time of its next trigger check
        self.asked = {}  # (container id, uid) -> (monotonic time to ask again, delay)
        self.tag = store.unit_tag(self.db) if self.system else None
        if self.system:  # an optional check: a warning, never a refusal to start (R8-2)
            try:
                why = proc_mount_problem(read_mountinfo(), set(os.getgroups()) | {os.getegid()})
            except Exception as e:  # noqa: BLE001
                why = f"cannot check how /proc is mounted: {e!r}"
            if why:
                print(f"[gpuq] warning: {why}", file=sys.stderr, flush=True)
        if not cpu_pool(self.db):
            raise store.StateError(
                f"no CPU core is left for jobs: the core pool ({store.get_config(self.db, 'cores', '') or 'the cores this process may use: ' + compact(START_CPUS)}) "
                "minus the reserved cores is empty. Fix it with gq cores POOL --reserve SET")
        self.wake_r, self.wake_w = os.pipe()  # anything written here wakes the loop
        os.set_blocking(self.wake_r, False)
        os.set_blocking(self.wake_w, False)
        self.topo = topology()
        self.killed = {r[0] for r in self.db.execute(  # users with jobs killed from outside
            "SELECT DISTINCT uid FROM jobs WHERE end_ts > ? AND killed=1 AND relaunched=0",
            (time.time() - KILLED_S,))}
        self.reconcile()
        for j in self.mine("state='RUNNING'"):
            live = gpu.liveness(j["pid"], j["pstart"])
            if live == "alive":
                self.watch(j)
                store.event(self.db, "ADOPT", j["id"], pid=j["pid"], gpus=j["gpus"],
                            cpus=j["cpus"])
            if j["reason"] in MARKS and live != "dead":
                # The process that cancelled died before its stop was sent (R9-3):
                # the job runs on, so the cancel did not happen. A wrapper that is
                # certainly dead keeps the mark (the stop may have ended it).
                self.db.execute("UPDATE jobs SET reason=NULL WHERE id=? AND state='RUNNING' "
                                "AND reason=?", (j["id"], j["reason"]))
                print(f"[gpuq] job {j['id']}: an unfinished cancel was dropped (the job "
                      "still runs); cancel it again if you want", file=sys.stderr, flush=True)

    def reconcile(self):
        """At startup: rows that an earlier daemon left between admission and
        RUNNING (it stopped in between). ADMITTED rows go back to PENDING. A
        STARTING row whose wrapper runs is adopted as RUNNING: never a second
        copy. System mode finds it by its systemd unit name
        (gpuq-TAG-ID-ATTEMPT.service in the owner's slice; only root can
        create such a unit);
        private mode by the wrapper's exact command line and program (the same
        user's process, so /proc/PID/exe can be read). A STARTING row without
        a wrapper may have run and ended already: its exit file is read first
        (as the owner, in the recover phase); only if there is none does the
        job go back to PENDING, with the next attempt number."""
        for j in self.mine("state='ADMITTED'"):
            self.requeue(j, "ADMITTED")
        starting = self.mine("state='STARTING'")
        found = find_wrappers() if starting and not self.system else {}
        for j in starting:
            if self.system:
                self.recovering.add(j["id"])  # its unit is looked up off the loop (D6-1)
                continue
            pid = found.get((j["id"], int(j["attempt"])))
            uids = proc_uids(pid) if pid else None
            st = gpu.stat_or_none(pid) if pid else None
            if not (pid and st and uids and set(uids) <= {0, j["uid"]} and st["pgid"] == pid):
                self.recovering.add(j["id"])
                continue
            self.set_running(j, pid, st["start"], "ADOPT")

    def exit_path(self, j):
        return os.path.join(store.user_base(j["uid"]), "run",
                            f"{int(j['id'])}.{int(j['attempt'])}.exit")

    def set_running(self, j, pid, pstart, kind):
        """STARTING -> RUNNING with the wrapper's pid (it leads the job's
        session). True if the row changed."""
        if self.db.execute("UPDATE jobs SET state='RUNNING', start_ts=COALESCE(start_ts,?),"
                           " pid=?, pgid=?, pstart=?, exitf=?, reason=NULL WHERE id=? AND "
                           "state='STARTING'", (time.time(), pid, pid, pstart, self.exit_path(j),
                                                j["id"])).rowcount:
            store.event(self.db, kind, j["id"], pid=pid, gpus=j["gpus"], cpus=j["cpus"],
                        attempt=int(j["attempt"]))
            return True
        return False

    def unit(self, j):
        return unit_name(j["id"], j["attempt"], self.tag)

    def adopt_unit(self, j, what):
        """System mode: if the job's unit runs (in its owner's slice, R5-6),
        record its main process (the wrapper) as RUNNING. what: the answer
        of a lookup (unit_verdict). True if adopted."""
        what, pid = what
        st = gpu.stat_or_none(pid) if what == "running" else None
        if not st:
            return False
        if self.set_running(j, pid, st["start"], "ADOPT"):
            self.watch(dict(j, pid=pid, pstart=st["start"]))
        return True

    def requeue(self, j, frm, reason="requeued after a daemon restart"):
        """Back to PENDING with the next attempt number (a new exit file name:
        nothing an earlier start wrote is read as this run's result)."""
        if self.db.execute("UPDATE jobs SET state='PENDING', gpus=NULL, cpus=NULL, admit_ts=NULL,"
                           " pid=NULL, pgid=NULL, pstart=NULL, exitf=NULL, attempt=attempt+1,"
                           " reason=? WHERE id=? AND state=?", (reason, j["id"], frm)
                           ).rowcount:
            store.event(self.db, "REQUEUE", j["id"], was=frm)

    def recover(self):
        """STARTING rows left by a crash, without a wrapper: read their exit
        files through one read-exit helper per owner (collected later). In
        system mode the unit is looked up first (off the loop, D6-1)."""
        if not self.recovering:
            return
        rows = self.mine(f"state='STARTING' AND id IN ({','.join('?' * len(self.recovering))})",
                         tuple(self.recovering))
        self.recovering &= {j["id"] for j in rows}
        reading = {jid for (what, _), h in self.helpers.items() if what == "recover"
                   for jid in h["ctx"]}
        by_uid = {}
        for j in rows:
            jid = j["id"]
            if jid in self.launching or jid in self.launch_done or jid in reading:
                continue  # systemd-run, or the exit file helper, still runs: wait
            if self.system:
                what = self.answer(jid, self.unit(j), j["uid"])
                if what is None:  # asked: answered in a later tick
                    continue
                if self.adopt_unit(j, what):  # its unit runs: adopted
                    self.recovering.discard(jid)
                    self.pending_res.pop(jid, None)
                    continue
                if what[0] == "unknown":  # no requeue on a doubt (R5-3): ask again
                    self.ask(jid, self.unit(j), j["uid"])
                    continue
                if jid in self.pending_res:  # the exit file was read, the unit is gone
                    self.settle(j, self.pending_res.pop(jid))
                    continue
            by_uid.setdefault(j["uid"], []).append(j)
        for uid, js in by_uid.items():
            if ("recover", uid) in self.helpers:
                continue
            paths = [self.exit_path(j) for j in js]
            try:
                self.start_helper(("recover", uid), "read-exit", uid, paths,
                                  [j["id"] for j in js])
            except (KeyError, PermissionError) as e:  # the owner cannot be run as
                ran = [j["id"] for j in js if j["id"] in self.ran]
                self.got_recovered(ran, [{"rc": None, "error": "cannot read the exit file "
                                          f"({type(e).__name__})"}] * len(ran))
                for j in js:
                    if j["id"] not in self.ran:
                        self.recovering.discard(j["id"])
                        self.requeue(j, "STARTING")
            except Exception as e:  # noqa: BLE001 - e.g. fork failed: next tick
                print(f"[gpuq] recover uid {uid}: {e!r}", file=sys.stderr, flush=True)

    def got_recovered(self, ids, ans):
        """The answer of a recover helper. In system mode it is settled only
        after the service manager says again (a fresh lookup) that the unit
        is gone (R5-3); private mode settles it now."""
        recs = exit_records(ids, ans)
        for k, jid in enumerate(ids):
            rows = self.mine("id=? AND state='STARTING'", (jid,))
            if not rows:
                self.recovering.discard(jid)
                continue
            j = rows[0]
            res = recs[k]
            if self.system:
                self.pending_res[jid] = res
                self.ask(jid, self.unit(j), j["uid"])
                continue
            self.settle(j, res)

    def settle(self, j, res):
        """A valid exit record: the job ran and ended; record it (never run it
        again). None there: requeue. No answer (3 times): requeue."""
        jid = j["id"]
        if res is None:
            n = self.recover_fail[jid] = self.recover_fail.get(jid, 0) + 1
            if n < 3:
                return
        self.recovering.discard(jid)
        self.recover_fail.pop(jid, None)
        if jid in self.ran:  # it started: finish it as reap would, never run it again
            self.ran.discard(jid)
            if res is None:
                res = {"rc": None, "error": "cannot read the exit file (the helper did "
                                            "not answer)"}
        elif res is None or res.get("missing"):
            self.requeue(j, "STARTING")
            return
        if self.db.execute("UPDATE jobs SET state='RUNNING', start_ts=COALESCE(start_ts,?) "
                           "WHERE id=? AND state='STARTING'", (time.time(), jid)).rowcount:
            store.event(self.db, "RECOVER", jid)
            self.end_dead(dict(j, state="RUNNING"), None if res.get("missing") else res)

    # ---- the service manager, off the loop (D6-1)
    def ask(self, jid, unit, uid):
        """Ask for the state of a job's unit; a fresh answer (from a
        `systemctl show` started after this call) comes in a later tick."""
        self.answers.pop(jid, None)
        self.want[jid] = (unit, uid)

    def answer(self, jid, unit, uid):
        """The answer for jid's unit (unit_verdict), or None: then it is
        asked, unless it already is."""
        a = self.answers.pop(jid, None)
        busy = self.showing is not None and jid in self.showing["ids"]
        if a is None and jid not in self.want and not busy:
            self.want[jid] = (unit, uid)
        return a

    def sd_poll(self):
        """Collect the systemctl calls that ended (killing those past 10 s:
        then every answer is "unknown"), and start one `systemctl show` for
        the units asked meanwhile. Never waits."""
        import tempfile
        now = time.monotonic()
        for c in list(self.stopping):
            if c["p"].poll() is None and now < c["end"]:
                continue
            if c["p"].poll() is None:
                c["p"].kill()
                c["p"].wait()
            self.stopping.remove(c)
        S = self.showing
        if S is not None:
            if S["p"].poll() is None and now < S["end"]:
                return
            if S["p"].poll() is None:
                S["p"].kill()
                S["p"].wait()
            self.showing = None
            S["out"].seek(0)
            text = osread.text(S["out"].read(1 << 20))
            S["out"].close()
            if S["fd"] is not None:
                os.close(S["fd"])
            kvs = parse_show(text, len(S["batch"])) if S["p"].returncode == 0 else None
            for k, (jid, unit, uid) in enumerate(S["batch"]):
                if jid not in self.want:  # asked again meanwhile: wait for that answer
                    self.answers[jid] = unit_verdict(kvs[k], uid) if kvs else ("unknown", 0)
        if not self.want:
            return
        batch = [(jid, u, uid) for jid, (u, uid) in list(self.want.items())[:256]]
        out = tempfile.TemporaryFile()
        try:
            p = subprocess.Popen([systemctl_path(), "show", SHOW_PROPS, *[u for _, u, _ in batch]],
                                 env=FIXED_ENV, cwd="/", stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.DEVNULL)
        except OSError:
            out.close()
            raise
        for jid, _, _ in batch:
            del self.want[jid]
        try:
            fd = pidfd_open(p.pid)
        except OSError:
            fd = None
        self.showing = {"p": p, "out": out, "fd": fd, "end": now + 10, "batch": batch,
                        "ids": {jid for jid, _, _ in batch}}

    def stop_units(self, units):
        """systemctl stop --no-block for these units, off the loop (D6-1). If
        it fails, the sweep stops orphan job units later; helper units end
        by their RuntimeMaxSec."""
        if not units:
            return
        try:
            p = subprocess.Popen([systemctl_path(), "stop", "--no-block", *units],
                                 env=FIXED_ENV, cwd="/", stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            print(f"[gpuq] systemctl stop: {e!r}", file=sys.stderr, flush=True)
            return
        self.stopping.append({"p": p, "end": time.monotonic() + 10})

    def mine(self, where, args=()):
        """Rows this process may execute: any uid in system mode, else only its own."""
        q = f"SELECT * FROM jobs WHERE ({where})"
        if not self.system:
            q, args = q + " AND uid=?", tuple(args) + (self.uid,)
        return [dict(r) for r in self.db.execute(q + " ORDER BY prio DESC, seq", args)]

    def gpus_now(self):
        if self._gpus is None:
            self._gpus = gpu.read_gpus()
        return self._gpus

    def safe(self, j, what, fn, *a):
        """Run fn for one job. An error fails that job (if it is not running)
        and the loop goes on. The error path itself cannot raise."""
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001 - isolate one job's failure
            try:
                print(f"[gpuq] job {j['id']} {what}: {e!r}", file=sys.stderr, flush=True)
                states = ("ADMITTED", "STARTING")
                if what == "reap":
                    return  # a running job stays RUNNING (its end is checked again)
                reason = f"{what} error: {type(e).__name__}"
                if self.db.execute(
                        f"UPDATE jobs SET state='FAILED', end_ts=?, reason=? WHERE id=? AND "
                        f"state IN ({','.join('?' * len(states))})",
                        (time.time(), reason, j["id"], *states)).rowcount:
                    store.event(self.db, "FAIL", j["id"], reason=reason.replace(" ", "_"))
            except Exception as e2:  # noqa: BLE001
                print(f"[gpuq] job {j.get('id')} {what}: error path: {e2!r}",
                      file=sys.stderr, flush=True)

    def phase(self, name, fn, *a):
        """Run one phase of a tick; an error in it never stops the others."""
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            print(f"[gpuq] tick {name}: {e!r}", file=sys.stderr, flush=True)

    def tick(self):
        self._gpus = None
        self.children = [p for p in self.children if p.poll() is None]
        if self.system:
            self.phase("systemd", self.sd_poll)
        if self.launching or self.launch_done:
            self.phase("launched", self.launched)
        if self.system and (self.sweeping is not None or
                            time.monotonic() - self.last_sweep > env_float("GPUQ_SWEEP_S", 300)):
            self.phase("sweep", self.sweep)
        self.phase("recover", self.recover)
        self.phase("collect", self.collect)
        self.phase("reap", self.reap)
        if self.killed:
            self.phase("relaunch", self.relaunch)
        self.phase("triggers", self.check_triggers)
        self.phase("admit", self.admit)
        for j in self.phase("launch", self.mine, "state='ADMITTED'") or []:
            self.safe(j, "launch", self.launch, j)
        running = self.phase("measure", self.mine, "state='RUNNING'")
        if running:
            self.phase("measure", self.measure, running)
        if self.notes:
            self.phase("notify", self.send_notes)
        if self.system and self.want and self.showing is None:
            self.phase("systemd", self.sd_poll)  # ask now what this tick wants to know

    def admit(self):
        db, now = self.db, time.time()
        cur = cpu_times()  # sampled every tick, so load is known at admission time
        busy = busy_cpus(self.prev_stat, cur)
        self.prev_stat = cur
        mono = time.monotonic()
        # A requeued job waits until nothing of its last attempt is under way: a
        # start that is not collected yet, or an exit file that is being read.
        old = {*self.launching, *self.launch_done, *self.recovering, *(
            jid for h in self.helpers.values() if h["what"] == "read-exit" for jid in h["ctx"])}
        pending = [j for j in order_pending(db)
                   if self.backoff.get(j["id"], (0, 0))[1] <= mono and j["id"] not in old]
        if not pending:
            return
        gpus = self.gpus_now()
        pool, _, _ = live_pool(db, gpus, busy, self.topo)
        released, barriers = [], load_barriers(db)
        before = dict(barriers)
        asked = {j["id"]: (j["gpu_ids"], j["mode"], j["mem_mb"], j["cores"]) for j in pending}
        close_gpus(pending, closed_gpus(db))
        picks, reasons = choose(pending, pool, allowed_gpus(db, gpus), live_dep(db), now,
                                released, barriers)
        for (uid, key), t in barriers.items():
            if before.get((uid, key)) != t:
                db.execute("INSERT INTO barriers(uid, key, start) VALUES(?,?,?) ON CONFLICT"
                           "(uid, key) DO UPDATE SET start=excluded.start", (uid, key, t))
        for jid in set(released) - self.released:
            self.released.add(jid)
            store.event(db, "BARRIER_RELEASED", jid,
                        after_s=int(env_float("GPUQ_BARRIER_MAX", 4 * 3600)))
        for jid, why in reasons.items():
            if why.startswith("dependency"):
                if db.execute("UPDATE jobs SET state='FAILED', end_ts=?, reason=? "
                              "WHERE id=? AND state='PENDING'", (now, why, jid)).rowcount:
                    store.event(db, "FAIL", jid, reason=why.replace(" ", "_"))
            else:
                db.execute("UPDATE jobs SET reason=? WHERE id=? AND reason IS NOT ?",
                           (why, jid, why))
        for j, g, c in picks:
            if db.execute("UPDATE jobs SET state='ADMITTED', gpus=?, cpus=?, mem_mb=?, "
                          "admit_ts=?, reason=NULL WHERE id=? AND state='PENDING' "
                          # not if gq set changed it since it was read: the next tick
                          "AND gpu_ids IS ? AND mode IS ? AND mem_mb IS ? AND cores IS ?",
                          (",".join(map(str, g)), ",".join(map(str, sorted(c))),
                           j["mem_mb"], now, j["id"], *asked[j["id"]])).rowcount:
                store.event(db, "ADMIT", j["id"], gpus=",".join(map(str, g)))

    # ---- helpers: wrap.py <what> as the owner, collected in a later tick
    def start_helper(self, key, what, uid, data, ctx):
        """Start wrap.py <what> for uid; the loop never waits for it. Raise on
        failure. System mode: as a transient service in the owner's slice
        (start_helper_unit). Private mode: a child in a new session; its input
        is a sealed memfd, its answer goes to a memfd."""
        if self.system:
            return self.start_helper_unit(key, what, uid, data, ctx)
        inp = sealed_memfd(json.dumps({"drop": drop_info(uid, with_limits=True),
                                       "data": data}).encode())
        out = memfd_create("gpuq-answer", MFD_CLOEXEC)
        try:
            p = subprocess.Popen([sys.executable, "-I", WRAP, what], cwd="/", env=FIXED_ENV,
                                 stdin=inp, stdout=out, stderr=subprocess.DEVNULL,
                                 start_new_session=True)
        except BaseException:
            os.close(out)
            raise
        finally:
            os.close(inp)
        try:
            fd = pidfd_open(p.pid)
        except OSError:
            fd = None
        self.helpers[key] = dict(p=p, out=out, fd=fd, what=what, ctx=ctx,
                                 end=time.monotonic() + HELPER_DEADLINE[what])

    def start_helper_unit(self, key, what, uid, data, ctx):
        """System mode: nothing of a user runs in gpuq.service (R6-1). A helper
        (read-exit, check, notify: it runs as the user, and notify runs the
        user's own command) is a transient service in gpuq-uUID.slice, started
        by the service manager like a job: the user's slice limits and
        limits.conf apply, it is killed as a whole cgroup when it ends or
        after RuntimeMaxSec (its deadline), and its fixed name
        gpuq-TAG-WHAT-UID.service allows one per user and kind at a time
        (also across a daemon restart: systemd refuses a second unit of that
        name). Its input is a root-only file opened by the manager as stdin,
        its answer a root-only file opened as stdout. Only `systemd-run
        --wait` (a fixed program) runs here, as our child: its end wakes the
        loop, which then reads the answer file."""
        folder = os.path.join(store.home(), "helper")
        os.makedirs(folder, mode=0o700, exist_ok=True)
        # A fresh input and answer name for each start (R7-D7): an older
        # unit of this name that the manager starts late finds its own
        # input removed (it fails to start) and never reads this batch.
        # No helper of this key runs now, so every older file goes.
        prefix = f"{key[0]}-{int(uid)}-"
        for name in os.listdir(folder):
            if name.startswith(prefix):
                self.remove_launch_file(os.path.join(folder, name))
        base = os.path.join(folder, prefix + os.urandom(8).hex())
        inp, outp = base + ".in", base + ".out"
        data = json.dumps({"drop": drop_info(uid, with_limits=True), "data": data}).encode()
        fd = os.open(inp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        deadline = HELPER_DEADLINE[what]
        unit = f"gpuq-{self.tag}-{key[0]}-{int(uid)}.service"
        argv = [systemd_run(), "--wait", "--quiet", "--collect", "--no-ask-password",
                "--service-type=exec", f"--unit={unit}", f"--slice={gpu.slice_of(uid)}",
                "-p", f"RuntimeMaxSec={int(deadline)}", "-p", f"StandardInput=file:{inp}",
                "-p", f"StandardOutput=truncate:{outp}", "-p", "StandardError=null", "--",
                sys.executable, "-I", WRAP, what]
        try:
            p = subprocess.Popen(argv, env=FIXED_ENV, cwd="/", stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except BaseException:
            self.remove_launch_file(inp)
            raise
        try:
            pfd = pidfd_open(p.pid)
        except OSError:
            pfd = None
        self.helpers[key] = dict(p=p, out=None, fd=pfd, what=what, ctx=ctx, unit=unit,
                                 inp=inp, outp=outp, end=time.monotonic() + deadline + 15)

    def collect(self):
        """Take the answers of the helpers that ended; kill those past their deadline."""
        now = time.monotonic()
        for key, h in list(self.helpers.items()):
            started = True
            if h["p"].poll() is None:
                if now < h["end"]:
                    continue
                if "unit" in h:  # our systemd-run --wait; the unit is stopped
                    h["p"].kill()
                    h["p"].wait()
                    self.stop_units([h["unit"]])
                else:
                    kill_helper(h["p"])  # stopped or too slow: its owner's problem only
                    if h["p"].poll() is None:
                        h["end"] = now + 1.0  # not gone yet: look again next tick
                        continue
                ans = None
            elif "unit" in h:
                try:  # no answer file: the unit never started (e.g. one of that name runs)
                    with open(h["outp"], "rb") as f:
                        raw = f.read(OUT_LIMIT)
                except OSError:
                    raw, started = b"", False
                ans = decode_answer(raw)
            else:
                ans = decode_answer(os.pread(h["out"], OUT_LIMIT, 0))
            del self.helpers[key]
            if "unit" in h:
                self.remove_launch_file(h["inp"])
                self.remove_launch_file(h["outp"])
            else:
                os.close(h["out"])
            if h["fd"] is not None:
                os.close(h["fd"])
            if not started:  # tried again in a later tick, never counted as an answer
                if key[0] == "notify" and h["ctx"]:
                    self.notes[key[1]] = h["ctx"] + self.notes.get(key[1], [])
                continue
            handler = {"read-exit": self.got_exits, "check": self.got_checks,
                       "boxes": self.got_boxes, "recover": self.got_recovered}.get(key[0])
            if handler:
                self.phase(key[0], handler, h["ctx"], ans)

    def got_checks(self, ids, ans):
        for jid, good in zip(ids, ans if isinstance(ans, list) else []):
            if good is True:
                self.db.execute("UPDATE jobs SET trig_ok=1 WHERE id=? AND trig_ok=0", (jid,))

    # ---- Docker: whose container is a GPU process in?
    def find_boxes(self, running, pids):
        """pids: GPU processes of no job. For those in a Docker container, ask
        each user with running jobs whether one of them started it: a helper
        that runs as that user asks Docker (never this daemon). A container
        that nobody claims is asked again after 30 s, 60 s, ... up to 1 h."""
        ids = {gpu.box(pid) for pid in pids} - {None}
        self.asked = {k: v for k, v in self.asked.items() if k[0] in ids}
        now, by_uid = time.monotonic(), {}
        for j in running:
            by_uid.setdefault(j["uid"], []).append(j)
        for uid, js in by_uid.items() if ids else ():
            todo = sorted(c for c in ids if self.asked.get((c, uid), (0, 0))[0] <= now)[:256]
            if not todo or ("boxes", uid) in self.helpers:
                continue
            for c in todo:
                delay = min(3600, 2 * self.asked.get((c, uid), (0, 15))[1])
                self.asked[c, uid] = (now + delay, delay)
            data = {"ids": todo, "jobs": [[j["id"], j["pid"], self.unit(j) if self.system
                                           else None] for j in js]}
            try:
                self.start_helper(("boxes", uid), "boxes", uid, data, [j["id"] for j in js])
            except Exception as e:  # noqa: BLE001 - its containers stay foreign for now
                print(f"[gpuq] containers of uid {uid}: {e!r}", file=sys.stderr, flush=True)

    def got_boxes(self, ids, ans):
        """{container id: job id}: recorded for running jobs of the asked user
        (ids) only, and never for a container that another job already has."""
        if not isinstance(ans, dict):
            return
        rows = self.mine("state='RUNNING'")
        taken = {c for j in rows for c in boxes_of(j)}
        for j in rows:
            new = [c for c, jid in ans.items() if type(jid) is int and jid == j["id"] in ids
                   and re.fullmatch("[0-9a-f]{64}", c) and c not in taken]
            if new:
                self.db.execute("UPDATE jobs SET boxes=? WHERE id=? AND state='RUNNING'",
                                (",".join((boxes_of(j) + new)[-15:]), j["id"]))

    # ---- triggers: checked by a helper that runs as the owner, never blocking the loop
    def check_triggers(self):
        jobs = self.mine("state IN ('PENDING','HELD') AND trig_ok=0 AND "
                         "(when_file IS NOT NULL OR when_log IS NOT NULL)")
        by_uid = {}
        for j in jobs:
            by_uid.setdefault(j["uid"], []).append(j)
        now = time.monotonic()
        for uid, js in by_uid.items():
            if ("check", uid) in self.helpers or now < self.next_check.get(uid, 0):
                continue
            if self.system:  # a check is a transient unit: not more often than this
                self.next_check[uid] = now + env_float("GPUQ_CHECK_S", 10)
            try:
                self.start_helper(("check", uid), "check", uid,
                                  [{"file": j["when_file"], "log": j["when_log"]} for j in js],
                                  [j["id"] for j in js])
            except Exception as e:  # noqa: BLE001 - this user's triggers wait
                print(f"[gpuq] trigger check for uid {uid}: {e!r}", file=sys.stderr, flush=True)

    def fail(self, j, reason, frm="STARTING"):
        reason = store.clip(reason, 1024)
        if self.db.execute("UPDATE jobs SET state='FAILED', end_ts=?, reason=? "
                           "WHERE id=? AND state=?", (time.time(), reason, j["id"], frm)
                           ).rowcount:
            store.event(self.db, "FAIL", j["id"], reason=reason.replace(" ", "_"))

    def launch(self, j):
        """Start an admitted job as its owner. Refuse anything not provably theirs."""
        db, uid = self.db, j["uid"]
        if not self.system and uid != self.uid:
            return  # never execute another user's row
        if not db.execute("UPDATE jobs SET state='STARTING' WHERE id=? AND state='ADMITTED'",
                          (j["id"],)).rowcount:
            return
        j["state"] = "STARTING"
        spec = store.load_spec(j["id"], uid)
        if not spec:
            return self.fail(j, "refused: no private command file for this job and uid")
        if uid == 0 and not os.environ.get("GPUQ_ALLOW_ROOT_JOBS"):
            return self.fail(j, "refused: jobs as root are not allowed")
        try:
            drop = drop_info(uid, with_limits=True)
        except KeyError:
            return self.fail(j, f"refused: uid {uid} has no passwd entry")
        gpus, cpus, attempt = ints(j["gpus"]), j["cpus"] or "", int(j["attempt"])
        # The user's environment, exactly as captured (also its unset
        # HOME/USER/LOGNAME, like `env -u HOME`): only for the job's command,
        # after the drop. gpuq adds only where the job runs (the GPUs, and
        # GPUQ_JOB_ID for information), and the thread counts if asked to.
        env = fillmem.without(spec["env"])
        if cpus and spec.get("threads"):
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env.setdefault(k, str(len(cpus.split(","))))
        order = env.get("CUDA_DEVICE_ORDER")
        if order in (None, "PCI_BUS_ID"):  # nvidia-smi numbers = PCI bus order
            env.update(CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
                       CUDA_DEVICE_ORDER="PCI_BUS_ID")
        else:  # the user's own order: name the GPUs by UUID, which any order maps
            info = self.gpus_now()
            uuids = [str((info.get(g) or {}).get("uuid") or "") for g in gpus]
            if not all(re.fullmatch(r"(GPU|MIG)-[\w-]+", u) for u in uuids):
                return self.fail(j, f"refused: CUDA_DEVICE_ORDER={order} is set and the UUID "
                                    f"of GPU {j['gpus']} is unknown; unset CUDA_DEVICE_ORDER "
                                    "or set it to PCI_BUS_ID"[:300])
            env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        env["GPUQ_JOB_ID"] = str(j["id"])
        exitf = self.exit_path(j)
        wspec = dict(uid=uid, cmd=spec["cmd"], env=env, exitf=exitf, cpus=cpus, log=spec["log"],
                     allow_root=drop["allow_root"],
                     out=spec.get("out"), err=spec.get("err"), umask=spec["umask"],
                     cwd=spec["cwd"], expect=spec["expect"], rlimits=spec.get("rlimits"),
                     free_port=spec.get("free_port"), free_env=spec.get("free_env"),
                     nice=spec.get("nice"), fill_mem=j["mem_mb"] if j["fill_mem"] else None,
                     unit=self.unit(j) if self.system else None,
                     header=f"job {j['id']} attempt {attempt} gpus={j['gpus']} "
                            f"cpus={cpus or '-'}")
        data = json.dumps({"drop": drop, "data": wspec}).encode()
        if self.system:
            return self.launch_unit(j, data)
        return self.launch_child(j, data)

    def launch_child(self, j, data):
        """Private mode: the wrapper is our child, in a new session."""
        attempt = int(j["attempt"])
        try:
            inp = sealed_memfd(data)
        except OSError as e:
            return self.launch_later(j, e)
        argv = [sys.executable, "-I", WRAP, "run", f"--job={int(j['id'])}.{attempt}"]
        try:  # Popen returns at exec: it never waits for the user's process
            p = subprocess.Popen(argv, env=FIXED_ENV, cwd="/", stdin=inp,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True)
        except OSError as e:
            return self.launch_later(j, e)
        except Exception as e:  # noqa: BLE001
            return self.fail(j, f"launch error: {e}"[:200])
        finally:
            os.close(inp)
        self.backoff.pop(j["id"], None)
        self.children.append(p)
        try:
            st = gpu.stat_or_none(p.pid)
            ok = self.set_running(j, p.pid, st["start"] if st else "", "START")
        except BaseException:
            kill_group(p.pid, 2)  # never leave a process that no row tracks
            raise
        if not ok:  # cancelled while starting
            kill_group(p.pid, 2)
            return
        try:
            self.pidfds[p.pid] = pidfd_open(p.pid)
        except OSError:
            pass

    def launch_unit(self, j, data):
        """System mode: the job runs as its own transient systemd service in
        the owner's slice (gpuq-uUID.slice), forked by the service manager, not
        by this daemon. So it inherits nothing of gpuq.service (its sandbox,
        NoNewPrivileges, capability bounding set, cgroup and task budget), and
        `systemctl kill` reaches every process of its cgroup. The wrapper runs
        as root inside the unit (fixed program, -I, the manager's clean
        environment) and drops to the owner first, as before. Its input is a
        root-only file that the service manager opens as its stdin
        (StandardInput=file:); it is removed as soon as systemd-run returns.
        systemd-run runs off the loop (R5-8): it is started here, and the
        `launched` phase collects it when its pidfd wakes the loop.
        Sources: systemd-run(1), systemd.exec(5), systemd.service(5),
        systemd.resource-control(5); see docs/SECURITY.md."""
        jid, attempt = int(j["id"]), int(j["attempt"])
        unit = self.unit(j)
        folder = os.path.join(store.home(), "launch")
        path = os.path.join(folder, f"{jid}.{attempt}.json")
        p = None
        try:
            os.makedirs(folder, mode=0o700, exist_ok=True)
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            argv = [systemd_run(), "--quiet", "--collect", "--no-ask-password",
                    "--service-type=exec", f"--unit={unit}", f"--slice={gpu.slice_of(j['uid'])}",
                    "-p", f"StandardInput=file:{path}", "-p", "StandardOutput=null",
                    "-p", "StandardError=null", "--",
                    sys.executable, "-I", WRAP, "run", f"--job={jid}.{attempt}"]
            p = subprocess.Popen(argv, env=FIXED_ENV, cwd="/", stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            os.set_blocking(p.stderr.fileno(), False)
            pfd = pidfd_open(p.pid)
        except OSError as e:
            if p is not None:  # pidfd_open failed: wait for it here (it is short)
                self.launching[jid] = {"p": p, "fd": None, "path": path, "unit": unit,
                                       "end": time.monotonic() + LAUNCH_TIMEOUT}
                return
            self.remove_launch_file(path)
            return self.launch_later(j, e)
        except Exception as e:  # noqa: BLE001
            self.remove_launch_file(path)
            return self.fail(j, f"launch error: {e}"[:200])
        self.launching[jid] = {"p": p, "fd": pfd, "path": path, "unit": unit,
                               "end": time.monotonic() + LAUNCH_TIMEOUT}

    def launched(self):
        """Collect the systemd-run processes that ended, and stop those that
        take too long. After a timeout the unit may still start later (PID 1
        keeps the start job that systemd-run queued): the launch file is
        removed at once (a late start then fails: its stdin file is gone), the
        unit is stopped by name, and the row stays STARTING until the service
        manager says the unit is gone (R5-3). The unit's state is asked off
        the loop (D6-1): a job whose systemd-run ended waits in launch_done
        for that answer."""
        for jid, L in list(self.launching.items()):
            p = L["p"]
            if p.poll() is None:
                if time.monotonic() < L["end"]:
                    continue
                p.kill()
                p.wait()
                self.remove_launch_file(L["path"])
                self.stop_units([L["unit"]])
                self.end_launch(jid)
                self.recovering.add(jid)
                continue
            self.remove_launch_file(L["path"])
            try:
                err = osread.shown(p.stderr.read() or b"")
            except OSError:
                err = ""
            self.end_launch(jid)
            self.launch_done[jid] = (p.returncode, err, L["unit"])
        for jid, (rc, err, unit) in list(self.launch_done.items()):
            rows = self.mine("id=? AND state='STARTING'", (jid,))
            if not rows:  # cancelled while it started: stop whatever runs
                del self.launch_done[jid]
                self.want.pop(jid, None)
                self.answers.pop(jid, None)
                self.stop_units([unit])
                continue
            j = rows[0]
            what = self.answer(jid, unit, j["uid"])
            if what is None:
                continue
            del self.launch_done[jid]
            pid = what[1]
            st = gpu.stat_or_none(pid) if what[0] == "running" else None
            if st:
                self.backoff.pop(jid, None)
                if not self.set_running(j, pid, st["start"], "START"):
                    self.stop_units([unit])
                    continue
                self.watch(dict(j, pid=pid, pstart=st["start"]))
            elif what[0] == "gone" and rc:
                why = (err.strip().splitlines()[-1:] or [f"exit {rc}"])[0][:150]
                if rc < 0 or SD_TRANSIENT.search(err):
                    self.sd_fault.pop(jid, None)
                    self.launch_later(j, OSError(errno.EAGAIN, f"systemd-run: {why}"))
                    continue
                n = self.sd_fault[jid] = self.sd_fault.get(jid, 0) + 1
                if n >= SD_FAULT_TRIES:
                    self.sd_fault.pop(jid, None)
                    self.fail(j, f"launch error: systemd-run: {why}"[:300])
                    continue
                self.launch_later(j, OSError(errno.EAGAIN, f"systemd-run: {why}"),
                                  reason=f"wait: systemd-run failed, try {n} of "
                                         f"{SD_FAULT_TRIES}")
            else:  # it ran (maybe it already ended), or no clear answer: recover
                if rc == 0:
                    self.ran.add(jid)  # exec done: it ran, so it is never run again
                self.recovering.add(jid)

    def end_launch(self, jid):
        L = self.launching.pop(jid, None)
        if L:
            if L["fd"] is not None:
                os.close(L["fd"])
            try:
                L["p"].stderr.close()
            except OSError:
                pass

    def sweep(self):
        """System mode, at start and every GPUQ_SWEEP_S (300 s): stop every
        unit of this install that no live row tracks (same id and attempt,
        STARTING or RUNNING), for example one that started after a timeout,
        and remove launch files that no start in progress uses (R5-3). The
        loop never waits for systemd (L-D5-3): `systemctl list-units` runs as
        a child whose output goes to a file; a later tick reads it, and one
        that takes more than 10 s is killed and the sweep is skipped."""
        if self.sweeping is None:
            import tempfile
            out = tempfile.TemporaryFile()
            try:
                p = subprocess.Popen([systemctl_path(), "list-units", "--all", "--plain",
                                      "--no-legend", "--full", f"gpuq-{self.tag}-*"],
                                     env=FIXED_ENV, cwd="/", stdin=subprocess.DEVNULL,
                                     stdout=out, stderr=subprocess.DEVNULL)
            except OSError:
                out.close()
                self.last_sweep = time.monotonic()
                raise
            self.sweeping = {"p": p, "out": out, "end": time.monotonic() + 10}
            return
        S = self.sweeping
        if S["p"].poll() is None:
            if time.monotonic() < S["end"]:
                return
            S["p"].kill()
            S["p"].wait()
        self.sweeping = None
        self.last_sweep = time.monotonic()
        S["out"].seek(0)
        text = osread.text(S["out"].read(1 << 20))
        S["out"].close()
        if S["p"].returncode:
            return
        live = {(j["id"], int(j["attempt"])) for j in
                self.mine("state IN ('STARTING','RUNNING')")}
        orphans = []
        for ln in text.splitlines():
            m = UNIT_NAME.fullmatch(ln.split()[0]) if ln.split() else None
            if not m or m[1] != self.tag:
                continue
            jid, attempt = int(m[2]), int(m[3])
            if (jid, attempt) in live or jid in self.launching or jid in self.launch_done:
                continue
            store.event(self.db, "ORPHAN_UNIT", jid, attempt=attempt)
            orphans.append(ln.split()[0])
        self.stop_units(orphans[:256])
        folder = os.path.join(store.home(), "launch")
        busy = {os.path.basename(L["path"]) for L in self.launching.values()}
        try:
            names = os.listdir(folder)
        except FileNotFoundError:
            names = []
        for name in names:
            if name not in busy:
                self.remove_launch_file(os.path.join(folder, name))

    @staticmethod
    def remove_launch_file(path):
        try:
            os.remove(path)
        except OSError:
            pass

    def launch_later(self, j, e, reason="wait: system busy (cannot start a process now)"):
        """A shortage of processes, memory or file descriptors (often caused by
        someone else), or a service manager that cannot start the unit now, is
        never a reason to fail a job: back to PENDING, tried again after a
        growing pause (at most 60 s), for as long as it takes. The job's reason
        says why it waits. Other OS errors fail it."""
        transient = (errno.EAGAIN, errno.ENOMEM, errno.EMFILE, errno.ENFILE)
        if e.errno not in transient:
            return self.fail(j, f"launch error: {e}"[:200])
        n = self.backoff.get(j["id"], (0, 0))[0] + 1
        pause = min(60.0, env_float("GPUQ_LAUNCH_BACKOFF", 0.5) * 2 ** min(n - 1, 20))
        self.backoff[j["id"]] = (n, time.monotonic() + pause)
        if self.db.execute("UPDATE jobs SET state='PENDING', gpus=NULL, cpus=NULL, "
                           "admit_ts=NULL, reason=? WHERE id=? AND state='STARTING'",
                           (reason, j["id"])).rowcount:
            store.event(self.db, "LAUNCH_RETRY", j["id"], n=n, error=errno.errorcode.get(
                e.errno, str(e.errno)), pause=f"{pause:g}s")

    def watch(self, j):
        """Hold a pidfd for a running job's wrapper (any process, not only our
        child): then its end is certain, even when /proc cannot be read. Open
        it first, then check the start time, so the fd cannot belong to a
        newer process with the same number."""
        if j["pid"] in self.pidfds:
            return
        try:
            fd = pidfd_open(j["pid"])
        except OSError:
            return
        if gpu.liveness(j["pid"], j["pstart"]) == "alive":
            self.pidfds[j["pid"]] = fd
        else:
            os.close(fd)

    def ended(self, j):
        """True only if the job has certainly ended: its wrapper ended, and no
        process of its session is left (private mode; a wrapper killed by its
        owner must not free the cores while its command still runs). In
        system mode the service manager stops the rest of the unit when the
        wrapper ends."""
        fd = self.pidfds.get(j["pid"])
        if fd is not None:
            dead = readable(fd)
        else:
            dead = gpu.liveness(j["pid"], j["pstart"]) == "dead"
        if not dead:
            return False
        self.dead.add(j["pid"])
        if self.system:
            return True
        return not gpu.session_alive(j["pid"])

    def measure(self, running):
        """Record each running job's GPU memory peak and CPU time (for learning)."""
        gpus = self.gpus_now()
        # System mode: also processes of the job's exact unit that left its
        # session (setsid), as admission counts them (D6-2).
        job_of = owner_map(gpus, running, self.tag if self.system else None)
        per = {}
        for d in gpus.values():
            for pid, mem in d["apps"]:
                jid = job_of.get(pid)
                if jid is not None:
                    per.setdefault(jid, {}).setdefault(d["index"], 0)
                    per[jid][d["index"]] += mem
        self.phase("containers", self.find_boxes, running,
                   [pid for pid, jid in job_of.items() if jid is None])
        # CPU time: system mode reads the unit's own cgroup (every process of
        # the job, D6-2); otherwise, or if that cannot be read, a scan of
        # /proc by session, at most every 30 s.
        unit_cpu = {j["id"]: gpu.unit_cpu(j["uid"], self.unit(j)) for j in running} \
            if self.system else {}
        if any(unit_cpu.get(j["id"]) is None for j in running) and \
                time.monotonic() - getattr(self, "_cpu_t", -1e9) >= 30:
            self._cpu_t, self._cpu = time.monotonic(), gpu.session_cpu()
        cpu = getattr(self, "_cpu", {})
        for j in running:
            peak = max(per.get(j["id"], {}).values(), default=0)
            used = unit_cpu.get(j["id"])
            used = cpu.get(j["pid"], 0) if used is None else used
            top = 1.02 * j["mem_mb"]
            if j["mode"] == "shareable" and 0 < top < peak and (j["peak_mb"] or 0) <= top:
                store.event(self.db, "OVER_MEMORY", j["id"], asked=store.fmt_mem(j["mem_mb"]),
                            uses=store.fmt_mem(peak))
                self.notify(j, "OVER_MEMORY", f"it uses {store.fmt_mem(peak)} of GPU memory and "
                            f"asked for {store.fmt_mem(j['mem_mb'])}: its neighbours may fail")
            if j["fill_mem"] and (not top or peak <= top):
                peak = 0  # it occupies what it asked for: nothing to learn from
            self.safe(j, "measure", self.db.execute,
                      "UPDATE jobs SET peak_mb=MAX(COALESCE(peak_mb,0),?), "
                      "cpu_s=MAX(COALESCE(cpu_s,0),?) WHERE id=?",
                      (peak, used + sum(map(gpu.box_cpu, boxes_of(j))), j["id"]))

    def reap(self):
        """Jobs whose leader ended: read their exit files, through one read-exit
        helper per user (as that user), collected in a later tick."""
        reading = {jid for (what, _), h in self.helpers.items() if what == "read-exit"
                   for jid in h["ctx"]}
        by_uid, self.dead = {}, set()
        for j in self.mine("state='RUNNING'"):
            if j["id"] in reading:
                self.dead.add(j["pid"])
            elif self.safe(j, "reap", self.ended, j):
                by_uid.setdefault(j["uid"], []).append(j)
        for uid, js in by_uid.items():
            if ("read-exit", uid) in self.helpers:
                continue  # the next batch starts when this one is collected
            paths = [self.exit_path(j) for j in js]
            try:
                self.start_helper(("read-exit", uid), "read-exit", uid, paths,
                                  [j["id"] for j in js])
            except (KeyError, PermissionError) as e:  # the owner cannot be run as
                self.got_exits([j["id"] for j in js], None, e)
            except Exception as e:  # noqa: BLE001 - e.g. fork failed: next tick,
                # never counted against the job (it may have ended with exit 0)
                print(f"[gpuq] read-exit for uid {uid}: {e!r}", file=sys.stderr, flush=True)

    def got_exits(self, ids, ans, err=None):
        """The answer of a read-exit helper: one record per job, or None if a
        helper that ran gave no answer (then try again; after 5 such answers
        the job fails). err: the owner cannot be run as (no passwd entry)."""
        recs = exit_records(ids, ans)
        for k, jid in enumerate(ids):
            rows = self.mine("id=? AND state='RUNNING'", (jid,))
            if not rows:
                continue
            j = rows[0]
            res = recs[k]
            if res is None:
                n = self.read_fail[jid] = self.read_fail.get(jid, 0) + 1
                if n < 5 and not isinstance(err, (KeyError, PermissionError)):
                    continue  # try again in a later tick
                why = type(err).__name__ if err else "the helper did not answer"
                res = {"rc": None, "error": f"cannot read the exit file ({why})"}
            self.read_fail.pop(jid, None)
            fd = self.pidfds.pop(j["pid"], None)
            if fd is not None:
                os.close(fd)
            self.end_dead(j, None if res.get("missing") else res)

    def end_dead(self, j, res):
        """Finish a job whose wrapper has certainly ended. If that fails for
        any reason (a bad record, a database error), the row still ends:
        FAILED, "bad exit record", no text of the user's. A job with no
        process never stays RUNNING (R7-1)."""
        try:
            self.finish(j, res)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[gpuq] job {j['id']} finish: {e!r}", file=sys.stderr, flush=True)
        try:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            if self.db.execute("UPDATE jobs SET state=CASE WHEN reason=? THEN 'CANCELLED' "
                               "ELSE 'FAILED' END, end_ts=?, exit_code=NULL, reason=CASE "
                               "WHEN reason=? THEN 'cancelled' ELSE 'bad exit record' END "
                               "WHERE id=? AND state='RUNNING'",
                               (CANCEL_MARK, time.time(), CANCEL_MARK, j["id"])).rowcount:
                store.event(self.db, "FAIL", j["id"], reason="bad_exit_record")
        except Exception as e:  # noqa: BLE001 - tried again at the next reap
            print(f"[gpuq] job {j['id']} end: {e!r}", file=sys.stderr, flush=True)

    def finish(self, j, res):
        """res: the validated exit record (wrap.parse_exit), or None."""
        db, now = self.db, time.time()
        res = res if isinstance(res, dict) else {}
        rc = res.get("rc") if type(res.get("rc")) is int else None
        mark = db.execute("SELECT reason FROM jobs WHERE id=?", (j["id"],)).fetchone()
        mark = mark and mark[0]
        if mark == REQUEUE_MARK:
            back_to_queue(db, j["id"], "RUNNING", "requeued")
            return

        def end(state, reason, killed=0):
            # A row marked by cancel (its stop was being sent) ends CANCELLED:
            # cancel() records that event (R8-3).
            reason = None if reason is None else store.clip(reason, 1024)
            if db.execute("UPDATE jobs SET state=CASE WHEN reason=? THEN 'CANCELLED' ELSE ? "
                          "END, end_ts=?, exit_code=?, killed=?, reason=CASE WHEN reason=? THEN "
                          "'cancelled' ELSE ? END WHERE id=? AND state='RUNNING'",
                          (CANCEL_MARK, state, now, rc, killed, CANCEL_MARK, reason,
                           j["id"])).rowcount:
                got = db.execute("SELECT state FROM jobs WHERE id=?", (j["id"],)).fetchone()[0]
                if got == state:
                    store.event(db, "END" if state == "DONE" else "FAIL", j["id"], rc=rc,
                                reason=(reason or "ok").replace(" ", "_"))
                self.notify(j, got, reason if got == state else "cancelled")
                if got == "FAILED" and killed:
                    self.killed.add(j["uid"])
                elif got == "FAILED":
                    self.pause(j)

        if rc is None:
            err = res.get("error")
            if isinstance(err, str) and err:
                return end("FAILED", err)
            return end("FAILED", "process ended without an exit record", 1)
        if rc == 0:
            if res.get("expect_ok") is not True:
                return end("FAILED", "exit 0 but expected output missing")
            return end("DONE", None)
        if res.get("oom") is True and j.get("retry_oom") and not j.get("oom_retried"):
            # only with --retry-oom: a re-run may repeat side effects. The queue
            # cap check and the requeue are one transaction (R6-5, R7-4).
            from . import ops
            self.gpus_now()  # read nvidia-smi (if not yet) before the write lock
            db.execute("BEGIN IMMEDIATE")
            try:
                marked = db.execute("SELECT reason FROM jobs WHERE id=?", (j["id"],)
                                    ).fetchone()[0] == CANCEL_MARK
                if marked:  # a cancel is being sent: never requeue it (R8-3)
                    end("FAILED", f"exit {rc}")
                elif ops.queued(db, j["uid"]) >= ops.limit(db, "max_queued", ops.MAX_QUEUED):
                    end("FAILED", f"exit {rc} (OOM; not retried: your queue is full)")
                else:
                    self.retry(j)
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
            return
        if killed_by(rc) and not res.get("oom") and mark != SIGNAL_MARK:
            return end("FAILED", f"killed from outside ({killed_by(rc)})", 1)
        return end("FAILED", f"exit {rc}" + (" (OOM after retry)" if res.get("oom") else ""))

    def pause(self, j):
        """A script that failed FAILS times in a row, each time within FAST_S,
        would fail for the rest of the queue too: hold its queued jobs."""
        inline = " -c" in (j["key"] or "")  # sh -c '...': the script in it counts
        script = past.script(j["cmd"]) if inline else None
        if not j["key"] or inline and not script:
            return

        def same(rows):
            return [r for r in rows if not inline or past.script(r["cmd"]) == script]
        last = same(self.db.execute(
            "SELECT cmd, state, killed, end_ts - start_ts AS took FROM jobs WHERE uid=? AND key=? AND "
            "state IN ('DONE','FAILED') AND start_ts IS NOT NULL ORDER BY end_ts DESC LIMIT ?",
            (j["uid"], j["key"], 50 if inline else FAILS)))[:FAILS]
        if len(last) < FAILS or not all(
                r["state"] == "FAILED" and not r["killed"] and r["took"] < FAST_S for r in last):
            return
        why = f"held: {FAILS} runs of this script failed at once (last: gq logs {j['id']})"
        ids = [r["id"] for r in same(self.db.execute(
            "SELECT id, cmd FROM jobs WHERE state='PENDING' AND uid=? AND key=?",
            (j["uid"], j["key"])))]
        for jid in ids:
            self.db.execute("UPDATE jobs SET state='HELD', reason=? WHERE id=? AND state='PENDING'",
                            (why, jid))
            store.event(self.db, "HELD", jid, why=f"{FAILS}_fast_failures", last=j["id"])
        if ids:
            self.notify(j, "HELD", f"{len(ids)} queued jobs are on hold: {FAILS} runs of "
                        f"{script or j['key']} failed at once. Look at gq logs {j['id']}, then gq release")

    def relaunch(self):
        """Jobs killed from outside together with every other running job of
        their user (a logout, a reboot, kill -1): nobody chose that, so they go
        back to the queue, once. One job killed alone, or some of several, may
        be what the user wanted: it only says so."""
        db, now = self.db, time.time()
        for uid in list(self.killed):
            rows = db.execute("SELECT id, start_ts, end_ts, proxy, relaunched FROM jobs WHERE "
                              "end_ts > ? AND uid=? AND state='FAILED' AND killed=1 ORDER BY end_ts",
                              (now - KILLED_S, uid)).fetchall()
            rows = [r for r in rows if r["end_ts"] > rows[-1]["end_ts"] - TOGETHER_S]
            if rows and now - rows[-1]["end_ts"] < SETTLE_S:
                continue  # others may be ending now
            self.killed.discard(uid)
            if len(rows) < 2 or db.execute(
                    # one that lived on, also if it has ended since; a gpuq CMD ends by the
                    # signal that its client passes on: that says nothing
                    "SELECT 1 FROM jobs WHERE uid=? AND start_ts < ? AND (state='RUNNING' OR "
                    "end_ts > ? AND NOT killed AND NOT proxy)",
                    (uid, rows[0]["end_ts"], rows[0]["end_ts"])).fetchone():
                continue
            for r in rows:
                if not r["proxy"] and not r["relaunched"]:  # a gpuq CMD: its client saw the end
                    back_to_queue(db, r["id"], "FAILED", "requeued: killed from outside with all "
                                  "your running jobs", relaunched=1)

    def retry(self, j):
        """Retry once and change exactly one condition: other GPU, or more memory."""
        allowed = allowed_gpus(self.db, self.gpus_now())
        prev, pins = ints(j["gpus"]), ints(j["gpu_ids"])
        others = [g for g in allowed if g not in prev and (not pins or g in pins)]
        mem, avoid = j["mem_mb"], ""
        if len(others) >= j["ngpus"]:
            avoid, change = j["gpus"], f"avoid_gpus={j['gpus']}"
        else:
            mem = math.ceil(mem * 1.25)
            change = f"mem={store.fmt_mem(j['mem_mb'])}->{store.fmt_mem(mem)}"
        if self.db.execute(
                "UPDATE jobs SET state='PENDING', attempt=attempt+1, oom_retried=1, avoid=?, mem_mb=?, "
                "gpus=NULL, cpus=NULL, pid=NULL, pgid=NULL, start_ts=NULL, admit_ts=NULL, "
                "exitf=NULL, boxes=NULL, reason='retry after OOM' WHERE id=? AND state='RUNNING'",
                (avoid, mem, j["id"])).rowcount:
            store.event(self.db, "RETRY", j["id"], cause="OOM", change=change)

    def notify(self, j, state, reason):
        """Queue a notification for the owner. The notify phase runs at most
        one notify helper per user (as that user), with up to 10 queued
        notifications; the helper reads the owner's prefs itself."""
        info = {"id": j["id"], "name": j["name"], "state": state,
                "reason": store.clip(reason or "", 300), "gpus": j["gpus"] or ""}
        q = self.notes.setdefault(j["uid"], [])
        q.append(info)
        del q[:-NOTIFY_QUEUE]

    def send_notes(self):
        for uid in list(self.notes):
            if ("notify", uid) in self.helpers or not self.notes[uid]:
                continue
            batch = self.notes[uid][:10]
            try:
                self.start_helper(("notify", uid), "notify", uid, batch, batch)
            except (KeyError, PermissionError):
                pass  # no such user any more: drop them
            except Exception as e:  # noqa: BLE001 - e.g. fork failed: next tick
                print(f"[gpuq] notify uid {uid}: {e!r}", file=sys.stderr, flush=True)
                continue
            del self.notes[uid][:len(batch)]
            if not self.notes[uid]:
                del self.notes[uid]

    # ---- loop
    def counts(self):
        return dict(self.db.execute(
            "SELECT state, COUNT(*) FROM jobs WHERE state IN ('PENDING','ADMITTED','RUNNING')"
            " GROUP BY state").fetchall())

    def next_wait(self):
        """Adaptive polling: short while jobs wait, longer while jobs run, long when idle."""
        n = self.counts()
        if (n.get("PENDING") or n.get("ADMITTED") or self.helpers or self.notes
                or self.launching or self.recovering or self.launch_done or self.want
                or self.showing or self.stopping or self.dead or self.killed):
            return env_float("GPUQ_TICK_BUSY", 3)
        if n.get("RUNNING"):
            return env_float("GPUQ_TICK_RUN", 10)
        return env_float("GPUQ_TICK_IDLE", 30)

    def prune(self):
        """Keep the state small: drop finished jobs older than keep_days (but
        keep the last 10 successful runs of each user's command, for learning),
        keep at most max_rows rows per user (the oldest finished ones go
        first), drop private job files (command, environment) of jobs that
        ended more than spec_days ago, and keep the last max_events events of
        each user (R6-3; a user's events never push out another's). A
        finished job that a queued job waits for (--after) is kept."""
        now = time.time()
        days = float(store.get_config(self.db, "keep_days", "30"))
        spec_days = float(store.get_config(self.db, "spec_days", "7"))
        old = [r[0] for r in self.db.execute(
            "SELECT id FROM jobs WHERE state IN ('DONE','FAILED','CANCELLED') AND end_ts < ? "
            "AND spec_b > 0", (now - min(days, spec_days) * 86400,))]
        for jid in old:
            store.drop_spec(jid)
            self.db.execute("UPDATE jobs SET spec_b=0 WHERE id=?", (jid,))
        needed = dep_ids(self.db)
        gone = [r[0] for r in self.db.execute(
            "SELECT id FROM jobs WHERE state IN ('DONE','FAILED','CANCELLED') AND end_ts < ? "
            "AND id NOT IN (SELECT id FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY uid, "
            "key ORDER BY id DESC) AS n FROM jobs WHERE state='DONE') WHERE n <= 10)",
            (now - days * 86400,)) if r[0] not in needed]
        delete_rows(self.db, gone)
        top = int(store.get_config(self.db, "max_rows", str(MAX_ROWS)))
        for uid, n in self.db.execute("SELECT uid, COUNT(*) FROM jobs GROUP BY uid "
                                      "HAVING COUNT(*) > ?", (top,)).fetchall():
            trim_rows(self.db, uid, n - top)
        self.db.execute("DELETE FROM barriers WHERE start < ?",
                        (now - env_float("GPUQ_BARRIER_COOLDOWN", 86400),))
        for (uid,) in self.db.execute("SELECT DISTINCT uid FROM events WHERE uid IS NOT NULL"
                                      ).fetchall():
            store.trim_events(self.db, uid)
        self.db.execute("DELETE FROM events WHERE uid IS NULL AND n < (SELECT MAX(n) FROM "
                        "events) - 100000")  # rows from before R6-3 with no owner

    def wait_fds(self):
        """The fds that wake the loop: one pidfd per running job, helper and
        start in progress. The pidfd of a process that ended stays readable
        for ever, so poll() would return at once, again and again: the pidfd
        of a job that is no longer RUNNING (cancelled: got_exits never sees
        it) is closed here, and one whose end reap has already seen is left
        out (its helper's fd, or the next timed tick, goes on with it)."""
        rows = self.mine("state='RUNNING'")
        for pid in set(self.pidfds) - {j["pid"] for j in rows}:
            os.close(self.pidfds.pop(pid))
        for j in rows:
            if j["pid"] and j["pid"] not in self.pidfds:
                self.watch(j)
        fds = {fd for pid, fd in self.pidfds.items() if pid not in self.dead}
        fds |= {h["fd"] for h in self.helpers.values()} | {L["fd"] for L in
                                                          self.launching.values()}
        if self.showing:
            fds.add(self.showing["fd"])
        return fds - {None}

    def serve(self, tick_s=None, extra_fds=()):
        """Main loop. Between ticks it sleeps in poll() on: a wake-up pipe
        (SIGTERM, the socket server), the private wake FIFO (gq commands write to
        it), one pidfd per running job and one per helper, so a job exit, a
        helper's answer or a new job wakes it at once. poll() has no limit on
        the fd number (select() fails above 1023)."""
        raise_nofile()
        rfd, wfd = self.wake_r, self.wake_w
        signal.set_wakeup_fd(wfd)
        stop = []
        signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
        waits = [rfd] + list(extra_fds)
        if not self.system:
            fifo = os.path.join(store.home(), "wake.fifo")
            if not os.path.exists(fifo):
                os.mkfifo(fifo, 0o600)
            waits.append(os.open(fifo, os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW))
        last_prune = 0.0
        while not stop:
            t0 = time.monotonic()
            try:
                self.tick()
                if time.time() - last_prune > 3600:
                    self.prune()
                    last_prune = time.time()
            except Exception as e:  # keep the daemon alive; jobs are independent
                print(f"[gpuq] tick error: {e!r}", file=sys.stderr, flush=True)
            self.last_tick_s = time.monotonic() - t0
            fds = set()
            try:
                fds = self.wait_fds()
                wait = tick_s or self.next_wait()
            except Exception as e:  # noqa: BLE001
                print(f"[gpuq] loop error: {e!r}", file=sys.stderr, flush=True)
                wait = 1.0
            try:
                poll = select.poll()
                for fd in set(waits) | fds:
                    poll.register(fd, select.POLLIN)
                poll.poll(wait * 1000)
            except (InterruptedError, ValueError, OSError):
                time.sleep(min(wait, 1))
            for fd in waits:
                try:
                    while os.read(fd, 4096):
                        pass
                except (BlockingIOError, OSError):
                    pass
