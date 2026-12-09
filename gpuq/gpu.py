"""Read GPUs from nvidia-smi and processes from /proc. No GPU is touched."""
import os
import sys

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

    Uses NVML (the optional nvidia-ml-py package) when it is installed, else
    nvidia-smi. Neither creates a CUDA context. GPUQ_NVSMI forces nvidia-smi.
    """
    if not os.environ.get("GPUQ_NVSMI"):
        try:
            import pynvml
        except ImportError:
            pynvml = None
        if pynvml is not None:
            return _read_nvml(pynvml)
    return _read_smi()


_NVML_READY = False


def _read_nvml(nv):
    global _NVML_READY
    if not _NVML_READY:
        nv.nvmlInit()
        _NVML_READY = True
    mib = 1024 * 1024
    gpus = {}
    for i in range(nv.nvmlDeviceGetCount()):
        try:  # one GPU that cannot be read is skipped, never the whole read
            h = nv.nvmlDeviceGetHandleByIndex(i)
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            try:
                util = nv.nvmlDeviceGetUtilizationRates(h).gpu
            except nv.NVMLError:
                util = 0
            uuid = nv.nvmlDeviceGetUUID(h)
            apps = [(p.pid, (p.usedGpuMemory or 0) // mib)
                    for p in nv.nvmlDeviceGetComputeRunningProcesses(h)]
            gpus[i] = dict(index=i, uuid=uuid if isinstance(uuid, str) else osread.text(uuid),
                           total=mem.total // mib, free=mem.free // mib, util=util, apps=apps)
        except Exception as e:  # noqa: BLE001
            warn(f"NVML GPU {i} skipped: {e!r}")
    return gpus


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


UNIT_RE = None


def unit_job(pid):
    """(uid, tag, job id, attempt) of the gpuq unit that holds pid, or None.
    Only the exact place where the daemon puts a job counts: the cgroup
    0::/user.slice/user-UID.slice/gpuq-TAG-ID-ATTEMPT.service (or below it).
    A unit of the same name that a user starts with systemd-run --user lives
    under user@UID.service and does not match (R5-2). The caller checks uid,
    tag and attempt against the job's row. From /proc/PID/cgroup
    (world-readable); this also finds processes that left the session."""
    global UNIT_RE
    import re
    if UNIT_RE is None:
        UNIT_RE = re.compile(r"0::/user\.slice/user-(\d+)\.slice/gpuq-([0-9a-f]{8})-(\d+)-"
                             r"(\d+)\.service(/.*)?")
    try:  # a user may name cgroups in their own subtree with any bytes (R8-1)
        lines = osread.lines(f"/proc/{int(pid)}/cgroup")
    except OSError:
        return None
    for ln in lines:
        m = UNIT_RE.fullmatch(ln)
        if m:
            return int(m[1]), m[2], int(m[3]), int(m[4])
    return None


CGROUP_ROOT = "/sys/fs/cgroup"


def unit_cpu(uid, unit):
    """CPU seconds used so far by every process of a job's systemd unit (its
    cgroup's cpu.stat, usage_usec), or None if it cannot be read (D6-2)."""
    path = f"{CGROUP_ROOT}/user.slice/user-{int(uid)}.slice/{unit}/cpu.stat"
    try:
        for ln in osread.lines(path):
            k, _, v = ln.partition(" ")
            if k == "usage_usec":
                return int(v) / 1e6
    except (OSError, ValueError):
        pass
    return None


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
