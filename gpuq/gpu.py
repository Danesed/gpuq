"""Read GPUs (NVML, else nvidia-smi) and processes (/proc). No GPU is touched."""
import ctypes
import os
import sys
import threading

from . import osread


def nvsmi():
    """Absolute path of nvidia-smi: GPUQ_NVSMI (must be absolute), else the
    driver's copy in /usr/bin or /bin. Never a PATH lookup (the root daemon
    runs it)."""
    path = os.environ.get("GPUQ_NVSMI")
    if path:
        if not os.path.isabs(path):
            raise ValueError("GPUQ_NVSMI must be an absolute path")
        return path
    for path in ("/usr/bin/nvidia-smi", "/bin/nvidia-smi"):
        if os.path.exists(path):
            return path
    return "/usr/bin/nvidia-smi"  # fails closed: FileNotFoundError when run


def _smi(query):
    out = osread.run([nvsmi(), query, "--format=csv,noheader,nounits"],
                     capture_output=True, timeout=60, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def _num(text):
    try:
        return int(float(text))
    except ValueError:  # "[N/A]"
        return 0


def read_gpus():
    """Return {index: {index, uuid, total, free, util, apps: [(pid, MiB)]}} (MiB).

    Reads the driver's own library, libnvidia-ml (NVML), through ctypes: about
    7 ms of CPU per read, where the two nvidia-smi calls take about 300 ms.
    nvidia-smi is the fallback (no library, an old driver without the calls
    below, or an NVML error such as a driver that was just replaced). Neither
    creates a CUDA context. GPUQ_NVSMI forces nvidia-smi.
    """
    if not os.environ.get("GPUQ_NVSMI"):
        try:
            return _read_nvml(_nvml())
        except (OSError, AttributeError) as e:  # AttributeError: a call this driver lacks
            _forget_nvml()
            warn(f"NVML not used, reading with nvidia-smi: {e}")
    return _read_smi()


class _Memory(ctypes.Structure):  # nvmlMemory_t
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):  # nvmlUtilization_t
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Process(ctypes.Structure):  # nvmlProcessInfo_t, as the _v3 call fills it
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


NO_VALUE = 2 ** 64 - 1  # NVML_VALUE_NOT_AVAILABLE
_NVML, _NVML_LOCK = None, threading.Lock()


def _call(fn, *args):
    rc = fn(*args)
    if rc:  # NVML_SUCCESS is 0
        raise OSError(f"{getattr(fn, '__name__', 'NVML')}: error {rc}")


def _nvml():
    """The loaded library, initialised once per process (it is thread-safe).
    Raise OSError if there is none or it cannot start."""
    global _NVML
    with _NVML_LOCK:
        if _NVML is None:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            _call(lib.nvmlInit_v2)
            _NVML = lib
        return _NVML


def nvml_works():
    """True if read_gpus() uses NVML here (gq doctor)."""
    try:
        return not os.environ.get("GPUQ_NVSMI") and bool(_nvml())
    except (OSError, AttributeError):
        return False


def _forget_nvml():
    global _NVML
    with _NVML_LOCK:
        _NVML = None  # the next read starts it again


def _read_nvml(nv):
    mib = 1024 * 1024
    n, gpus = ctypes.c_uint(), {}
    _call(nv.nvmlDeviceGetCount_v2, ctypes.byref(n))
    for i in range(n.value):
        try:  # one GPU that cannot be read is skipped, never the whole read
            h, mem, util = ctypes.c_void_p(), _Memory(), _Utilization()
            _call(nv.nvmlDeviceGetHandleByIndex_v2, i, ctypes.byref(h))
            _call(nv.nvmlDeviceGetMemoryInfo, h, ctypes.byref(mem))
            uuid = ctypes.create_string_buffer(96)
            _call(nv.nvmlDeviceGetUUID, h, uuid, 96)
            if nv.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)):
                util.gpu = 0  # not supported (MIG): no load to show
            gpus[i] = dict(index=i, uuid=osread.text(uuid.value), total=mem.total // mib,
                           free=mem.free // mib, util=util.gpu, apps=_nvml_apps(nv, h))
        except OSError as e:
            warn(f"NVML GPU {i} skipped: {e}")
    if n.value and not gpus:
        raise OSError("no GPU could be read")
    return gpus


INSUFFICIENT_SIZE = 7  # NVML_ERROR_INSUFFICIENT_SIZE


def _nvml_apps(nv, h):
    size = 256
    while True:
        n, buf = ctypes.c_uint(size), (_Process * size)()
        rc = nv.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(n), buf)
        if rc == INSUFFICIENT_SIZE and size < 1 << 16:
            size *= 4
            continue
        if rc:
            raise OSError(f"nvmlDeviceGetComputeRunningProcesses_v3: error {rc}")
        return [(p.pid, 0 if p.used == NO_VALUE else p.used >> 20) for p in buf[:n.value]]


def _read_smi():
    """Each row on its own (R8, per-item isolation): a row that does not
    parse is skipped with a warning, never the whole read."""
    gpus = {}
    for row in _smi("--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu"):
        try:
            idx, uuid, total, free, util = row
            gpus[int(idx)] = dict(index=int(idx), uuid=uuid, total=_num(total),
                                  free=_num(free), util=_num(util), apps=[])
        except (ValueError, TypeError) as e:
            warn(f"nvidia-smi GPU row skipped: {e!r}")
    by_uuid = {g["uuid"]: g for g in gpus.values()}
    for row in _smi("--query-compute-apps=gpu_uuid,pid,used_memory"):
        try:
            uuid, pid, mem = row
            if uuid in by_uuid:
                by_uuid[uuid]["apps"].append((int(pid), _num(mem)))
        except (ValueError, TypeError) as e:
            warn(f"nvidia-smi process row skipped: {e!r}")
    return gpus


_WARNED = {}


def warn(msg):
    """Log a warning at most once a minute per message start."""
    import time
    key, now = msg[:60], time.monotonic()
    if now - _WARNED.get(key, -1e9) >= 60:
        _WARNED[key] = now
        if len(_WARNED) > 1000:
            _WARNED.clear()
        print(f"[gpuq] warning: {msg[:300]!r}", file=sys.stderr, flush=True)


class Unknown(Exception):
    """/proc could not be read for another reason than "no such process" (for
    example: no free file descriptors). The caller must not conclude anything."""


class Unparsable(Unknown):
    """One process's stat could not be parsed. A scan of all processes skips
    that one process (it is not a doubt about every process, R8)."""


def proc_stat(pid):
    """Return {state, ppid, pgid, sid, start, cpu} of a process, or None if it
    does not exist. Raise Unknown on any other error. cpu = user + system clock
    ticks of the process and its reaped children."""
    try:
        data = osread.read_bytes(f"/proc/{int(pid)}/stat")
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError as e:
        raise Unknown(str(e))
    try:  # bytes: the name (comm) between the parentheses may be any 16 bytes (R8-1)
        rest = data[data.rindex(b")") + 2:].split()
        return dict(state=rest[0].decode("ascii"), ppid=int(rest[1]), pgid=int(rest[2]),
                    sid=int(rest[3]), start=rest[19].decode("ascii"),
                    cpu=sum(int(x) for x in rest[11:15]))
    except (ValueError, IndexError) as e:
        raise Unparsable(f"/proc/{pid}/stat: {e!r}")


def stat_or_none(pid):
    """proc_stat for display and measurement only: errors give None."""
    try:
        return proc_stat(pid)
    except Unknown:
        return None


def liveness(pid, pstart):
    """'alive', 'dead' or 'unknown' for the process pid started at pstart."""
    if not pid:
        return "dead"
    try:
        st = proc_stat(pid)
    except Unknown:
        return "unknown"
    if st is None or st["state"] in "ZX" or st["start"] != pstart:
        return "dead"
    return "alive"


def alive(pid, pstart):
    """True if the process lives and is the same process (same start time).
    'unknown' counts as alive: never give up a job on a doubt."""
    return liveness(pid, pstart) != "dead"


def proc_owner(pid):
    """{user} of a process, for display ('?' if hidden). The command line is
    never read: other users' arguments are private (and hidepid is respected)."""
    import pwd
    try:
        uid = os.stat(f"/proc/{int(pid)}").st_uid
    except OSError:
        return {"user": "?"}
    try:
        return {"user": pwd.getpwuid(uid).pw_name}
    except KeyError:
        return {"user": str(uid)}


def session_cpu():
    """{sid: CPU seconds used so far by the live processes of that session}.
    A job is the session its wrapper leads (sid = the wrapper's pid)."""
    tick = os.sysconf("SC_CLK_TCK")
    out = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            st = stat_or_none(int(name))
            if st:
                out[st["sid"]] = out.get(st["sid"], 0) + st["cpu"] / tick
    return out


def session_procs(sid):
    """[(pid, pgid)] of the live (not zombie) processes of session sid.
    Raise Unknown if /proc cannot be read: the caller must not conclude
    "empty" on a doubt."""
    try:
        names = os.listdir("/proc")
    except OSError as e:
        raise Unknown(str(e))
    out = []
    for name in names:
        if name.isdigit():
            try:
                st = proc_stat(int(name))
            except Unparsable as e:
                warn(f"process skipped: {e}")
                continue
            if st and st["sid"] == sid and st["state"] not in "ZX":
                out.append((int(name), st["pgid"]))
    return out


def session_alive(sid):
    """True if session sid has a live process. Unknown counts as alive."""
    try:
        return bool(session_procs(sid))
    except Unknown:
        return True


def children(pid):
    """Live direct children of pid, from /proc/PID/stat (world-readable:
    no ptrace right is needed)."""
    out = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if name.isdigit():
            st = stat_or_none(int(name))
            if st and st["ppid"] == pid and st["state"] not in "ZX":
                out.append(int(name))
    return out


def slice_of(uid):
    """The slice of a user's jobs. Not user-UID.slice, where the login sessions
    are: ending those (loginctl kill-user, terminate-user) must not end jobs."""
    return f"gpuq-u{int(uid)}.slice"


def slices_of(uid):
    """[(slice, its cgroup)]: today's, and that of jobs started before 0.2.1."""
    old = f"user-{int(uid)}.slice"
    return [(slice_of(uid), f"gpuq.slice/{slice_of(uid)}"), (old, f"user.slice/{old}")]


UNIT_RE = None


def unit_job(pid):
    """(uid, tag, job id, attempt) of the gpuq unit that holds pid, or None.
    Only the exact place where the daemon puts a job counts: the cgroup
    0::/gpuq.slice/gpuq-uUID.slice/gpuq-TAG-ID-ATTEMPT.service (or below it;
    for a job started before 0.2.1: 0::/user.slice/user-UID.slice/...).
    A unit of the same name that a user starts with systemd-run --user lives
    under user@UID.service and does not match (R5-2). The caller checks uid,
    tag and attempt against the job's row. From /proc/PID/cgroup
    (world-readable); this also finds processes that left the session."""
    global UNIT_RE
    import re
    if UNIT_RE is None:
        UNIT_RE = re.compile(r"0::/(?:gpuq\.slice/gpuq-u|user\.slice/user-)(\d+)\.slice/"
                             r"gpuq-([0-9a-f]{8})-(\d+)-(\d+)\.service(/.*)?")
    try:  # a user may name cgroups in their own subtree with any bytes (R8-1)
        lines = osread.lines(f"/proc/{int(pid)}/cgroup")
    except OSError:
        return None
    for ln in lines:
        m = UNIT_RE.fullmatch(ln)
        if m:
            return int(m[1]), m[2], int(m[3]), int(m[4])
    return None


BOX_RE = None


def box(pid):
    """The id of the Docker container that holds pid, or None. Only the two
    places where the Docker daemon (root) puts a container count, with its
    systemd or its cgroupfs driver: a user cannot create a cgroup there."""
    global BOX_RE
    import re
    if BOX_RE is None:
        BOX_RE = re.compile(r"0::/(?:system\.slice/docker-([0-9a-f]{64})\.scope|"
                            r"docker/([0-9a-f]{64}))(?:/.*)?")
    try:
        lines = osread.lines(f"/proc/{int(pid)}/cgroup")
    except OSError:
        return None
    for ln in lines:
        m = BOX_RE.fullmatch(ln)
        if m:
            return m[1] or m[2]
    return None


CGROUP_ROOT = "/sys/fs/cgroup"


def unit_cpu(uid, unit):
    """CPU seconds used so far by every process of a job's systemd unit (its
    cgroup's cpu.stat, usage_usec), or None if it cannot be read (D6-2)."""
    for _, where in slices_of(uid):
        used = cgroup_cpu(f"{where}/{unit}")
        if used is not None:
            return used
    return None


def box_cpu(cid):
    """The same for a Docker container (0 if it is gone)."""
    return cgroup_cpu(f"system.slice/docker-{cid}.scope") or cgroup_cpu(f"docker/{cid}") or 0


def cgroup_cpu(cgroup):
    path = f"{CGROUP_ROOT}/{cgroup}/cpu.stat"
    try:
        for ln in osread.lines(path):
            k, _, v = ln.partition(" ")
            if k == "usage_usec":
                return int(v) / 1e6
    except (OSError, ValueError):
        pass
    return None


def unit_pids(uid, unit):
    """The processes of a job's systemd unit ([] if they cannot be read)."""
    for _, where in slices_of(uid):
        try:
            return [int(x) for x in osread.read_bytes(
                f"{CGROUP_ROOT}/{where}/{unit}/cgroup.procs").split()]
        except (OSError, ValueError):
            pass
    return []


def group_alive(pgid):
    """True if any live (not zombie) process is in process group pgid.
    On a read error it answers True (unknown is never "gone")."""
    try:
        names = os.listdir("/proc")
    except OSError:
        return True
    for name in names:
        if name.isdigit():
            try:
                st = proc_stat(int(name))
            except Unparsable as e:
                warn(f"process skipped: {e}")
                continue
            except Unknown:
                return True
            if st and st["pgid"] == pgid and st["state"] not in "ZX":
                return True
    return False
