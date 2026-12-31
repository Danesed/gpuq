"""Job wrapper and user-side helpers.

    python -I wrap.py run          run one job
    python -I wrap.py read-exit    read exit files    (JSON answer on stdout)
    python -I wrap.py check        check triggers     (JSON answer on stdout)
    python -I wrap.py notify       run the user's notify hook
    python -I wrap.py boxes        whose containers    (JSON answer on stdout)

Input, on stdin: {"drop": {...}, "data": ...}. The daemon puts it in a sealed
memory file (memfd) that it owns: it never writes to a pipe that a user's
process could stop reading.

The root daemon starts this file by absolute path, with a fixed environment
(PATH, LANG only), in "/" and without switching user. The first thing it does
is drop(): set the owner's limits from limits.conf (as pam_limits would at a
login), then setgroups, setgid and setuid to the owner. Only then does it read
or run anything of the user's. The user's environment reaches only the job's
command (data["env"], after the drop). Without root (private mode) drop()
only checks that it already runs as the owner.

The job spec holds: uid, cmd, env, cwd, umask, log, out, err, exitf, cpus,
expect, rlimits, nice, free_port, fill_mem, unit, header. The wrapper removes a stale
exit file, opens the log files, sets the client's limits (as a shell would:
the soft limit up to the hard one, the hard one only down) and nice value,
changes directory, pins the CPUs and runs the command as the leader of its
own process group (as an interactive shell starts a job). When the command
ends it waits until no other process of the job is left (its systemd unit's
cgroup in system mode, else its session), and writes {"rc", "oom",
"expect_ok"} to exitf. If processes are left when the command ends, it first
writes {"rc"} to exitf + ".cmd": the gpuq prefix returns then, as `wait $!`
would. The wrapper leads the job's session (the daemon starts it with
setsid, or systemd starts it as a service's main process), and the exit
file survives a daemon restart.
Standard library only; it does not import the gpuq package. It loads two
files of it from its own folder (root-owned, as this file is), by path:
osread.py (the one reader of OS and user text, R8) and, for a job with
--fill-mem, fillmem.py.
"""
import errno
import json
import os
import re
import resource
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time


def _load(name):
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")
    spec = importlib.util.spec_from_file_location("gpuq_wrap_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


osread = _load("osread")

OOM_RE = re.compile(r"CUDA out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|"
                    r"cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED")
LIMIT = 4 << 20  # bytes read from a user file (log tail, trigger log)
# Linux resource numbers (Python's resource module lacks some, e.g. LOCKS).
RLIMITS = {name: getattr(resource, "RLIMIT_" + name.upper(), num) for name, num in (
    ("cpu", 0), ("fsize", 1), ("data", 2), ("stack", 3), ("core", 4), ("rss", 5),
    ("nproc", 6), ("nofile", 7), ("memlock", 8), ("as", 9), ("locks", 10),
    ("sigpending", 11), ("msgqueue", 12), ("nice", 13), ("rtprio", 14))}
FIXED_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"


# ---------------------------------------------------------------- small helpers

def open_regular(path, flags=os.O_RDONLY):
    """Open a regular file, no symlink at the last step, no FIFO or device."""
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"{path} is not a regular file")
    os.set_blocking(fd, True)
    return fd


def read_tail(path, limit=LIMIT):
    fd = open_regular(path)
    try:
        size = os.fstat(fd).st_size
        os.lseek(fd, max(0, size - limit), 0)
        return osread.shown(os.read(fd, limit))
    finally:
        os.close(fd)


def parse_exit(text):
    """Validate an exit record. Return a clean dict; a bad record becomes an
    error record (never an exception): the record is written by user code."""
    bad = {"rc": None, "oom": False, "expect_ok": False, "error": "bad exit record"}
    try:
        res = json.loads(text)
    except (ValueError, RecursionError):
        return bad
    if not isinstance(res, dict):
        return bad
    rc = res.get("rc")
    if not (rc is None or (type(rc) is int and -255 <= rc <= 255)):
        return bad
    err = res.get("error")
    if err is not None:  # valid UTF-8 text without NUL, or the record is bad (R7-1)
        try:
            if not isinstance(err, str) or "\0" in err:
                return bad
            err.encode("utf-8")
        except UnicodeEncodeError:
            return bad
    return {"rc": rc, "oom": res.get("oom") is True, "expect_ok": res.get("expect_ok") is True,
            "error": err[:200] if err else None}


def write_exit(path, res):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(res, f)
    os.replace(tmp, path)


def local_port_range():
    try:
        lo, hi = (int(x) for x in osread.read_text(
            "/proc/sys/net/ipv4/ip_local_port_range").split())
        return lo, hi
    except (OSError, ValueError):
        return 32768, 60999


def free_port(tries=64):
    """A port that is free on all addresses now, outside the kernel's
    ephemeral range (ip_local_port_range): an outgoing connection never takes
    it before the launcher binds it. Still best effort: another program may
    bind it first."""
    import random
    lo, hi = local_port_range()
    pool = [p for p in range(20000, 65536) if not lo <= p <= hi] or list(range(1024, 65536))
    for _ in range(tries):
        port = random.choice(pool)
        try:
            with socket.socket() as s:
                s.bind(("", port))  # the wildcard address, as launchers bind
            return port
        except OSError:
            continue
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- privilege drop

def apply_limits(limits, root):
    """limits: {item: [soft, hard]}; None = keep the current value. As root
    the values are set as given (limits.conf may raise or lower them); without
    root a hard limit can only go down."""
    inf = resource.RLIM_INFINITY
    big = lambda v: float("inf") if v == inf else v  # noqa: E731
    for name, pair in (limits or {}).items():
        res = RLIMITS.get(name)
        if res is None or not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        cur_s, cur_h = resource.getrlimit(res)
        soft, hard = (cur_s if pair[0] is None else int(pair[0]),
                      cur_h if pair[1] is None else int(pair[1]))
        if not root and big(hard) > big(cur_h):
            hard = cur_h
        if big(soft) > big(hard):
            soft = hard
        try:
            resource.setrlimit(res, (soft, hard))
        except (ValueError, OSError):
            pass


def login_priority(limits):
    """limits.conf "priority": the nice value pam_limits gives a login's
    processes (for any type: soft, hard or -)."""
    prio = (limits or {}).get("priority")
    v = next((x for x in prio if type(x) is int), None) if isinstance(prio, (list, tuple)) \
        else None
    if v is not None:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, max(-20, min(19, v)))
        except OSError:
            pass


def drop(d):
    """Become the owner d["uid"] (with its gid and groups) after setting the
    owner's limits. As root: limits first (raising needs root), then groups,
    gid, uid. Without root: only check that we already are the owner."""
    uid = int(d["uid"])
    if uid == 0 and not d.get("allow_root"):
        raise PermissionError("refused: jobs and helpers never run as root")
    if os.geteuid() == 0:
        apply_limits(d.get("limits"), True)
        login_priority(d.get("limits"))
        os.setgroups([int(g) for g in d.get("groups") or [d["gid"]]])
        os.setgid(int(d["gid"]))
        os.setuid(uid)
    else:
        if os.getuid() != uid or os.geteuid() != uid:
            raise PermissionError(f"refused: this helper runs as uid {os.getuid()}, "
                                  f"not as the owner {uid}")
        apply_limits(d.get("limits"), False)
        login_priority(d.get("limits"))  # without root: only a higher nice works
    if os.getuid() != uid or os.geteuid() != uid:
        raise PermissionError("refused: the uid switch did not happen")
    env = {"PATH": FIXED_PATH, "LANG": os.environ.get("LANG", "C.UTF-8")}
    for k, v in (("HOME", d.get("home")), ("USER", d.get("user")),
                 ("LOGNAME", d.get("user"))):
        if v:
            env[k] = v
    os.environ.clear()
    os.environ.update(env)


# ---------------------------------------------------------------- helpers run by the daemon

def read_exits(paths):
    return [read_exit({"path": p}) for p in paths]


def read_exit(req):
    """{"path"} -> the validated record, or {"missing": true}. The file is
    removed after reading (it belongs to the user, who runs this)."""
    try:
        os.remove(req["path"] + ".cmd")  # the prefix's early exit record
    except OSError:
        pass
    try:
        fd = open_regular(req["path"])
    except FileNotFoundError:
        return {"missing": True}
    except OSError as e:
        return {"rc": None, "oom": False, "expect_ok": False, "error": f"exit file: {e}"[:200]}
    with os.fdopen(fd, "rb") as f:
        res = parse_exit(osread.shown(f.read(65536)))
    try:
        os.remove(req["path"])
    except OSError:
        pass
    return res


def trigger_ok(t):
    """t = {"file": path or None, "log": "path:regex" or None}."""
    if t.get("file") and not os.path.exists(t["file"]):
        return False
    if t.get("log"):
        path, _, rx = t["log"].partition(":")
        try:
            return bool(re.search(rx, read_tail(path), re.M))
        except (OSError, re.error):
            return False
    return True


def open_below(base, parts):
    """Open base (as given), then each part below it with O_NOFOLLOW: no
    symbolic link in the middle or at the end of the path. Return a file fd."""
    fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in parts[:-1]:
            nxt = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        f = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    finally:
        os.close(fd)
    if not stat.S_ISREG(os.fstat(f).st_mode):
        os.close(f)
        raise OSError("not a regular file")
    return f


def read_prefs():
    """The user's ~/.config/gpuq/prefs.json (the one place the client writes
    too; XDG_CONFIG_HOME is not used on either side), with no symbolic link
    below the home."""
    fd = open_below(os.path.expanduser("~"), [".config", "gpuq", "prefs.json"])
    with os.fdopen(fd, "rb") as f:
        return json.loads(osread.shown(f.read(65536)))


def notify(infos):
    """Run the hook from the user's own prefs (read here, as the user), once
    per notification, within the helper's deadline (80 s in all)."""
    try:
        prefs = read_prefs()
    except (OSError, ValueError):
        return
    if not isinstance(prefs, dict):
        return
    end = time.monotonic() + 80
    for info in infos if isinstance(infos, list) else [infos]:
        left = end - time.monotonic()
        if left < 1:
            return
        try:
            notify_one(prefs, info, min(60, left))
        except Exception:  # noqa: BLE001 - one bad hook run never stops the others
            pass


def notify_one(prefs, info, timeout):
    env = dict(os.environ, **{f"GPUQ_JOB_{k.upper()}": str(v) for k, v in info.items()})
    if isinstance(prefs.get("notify_cmd"), str) and prefs["notify_cmd"]:
        # Its output goes nowhere: the helper's stdout is its answer (a
        # root-only file in system mode), never the hook's.
        subprocess.run(prefs["notify_cmd"], shell=True, env=env, timeout=timeout,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    if isinstance(prefs.get("notify_url"), str) and prefs["notify_url"].startswith(
            ("http://", "https://")):
        import urllib.request
        req = urllib.request.Request(prefs["notify_url"], data=json.dumps(info).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=min(10, timeout)).close()


# ---------------------------------------------------------------- Docker containers

def docker_run(pid):
    """(NAME, the arguments after it) if pid is a live `docker run --name NAME
    ...` command, else None."""
    try:
        argv = [osread.shown(a) for a in osread.read_bytes(f"/proc/{pid}/cmdline").split(b"\0")]
    except OSError:
        return None
    if os.path.basename(argv[0]) != "docker" or "run" not in argv:
        return None
    for i, arg in enumerate(argv[:-1]):
        if arg == "--name":
            return argv[i + 1], argv[i + 2:]
        if arg.startswith("--name="):
            return arg[7:], argv[i + 1:]
    return None


def docker(*args, env=None):
    """The output lines of a docker command ([] if there is no docker)."""
    exe = shutil.which("docker", path=(os.environ if env is None else env).get("PATH"))
    if not exe:
        return []
    r = osread.run([exe, *args], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                   stderr=subprocess.DEVNULL, timeout=8)
    return r.stdout.splitlines()


def owned(ids, runs, env=None):
    """{container id: job id or None} for the containers ids that Docker
    knows. A container is a job's if a `docker run` of the job (runs: {name:
    (job id, arguments after the name)}) gave it its name, which is unique in
    Docker. The image must come after the name there: in `docker run IMAGE
    python x.py --name foo`, foo is not a container name, and a container
    called foo is somebody else's. (Not by GPUQ_JOB_ID in the container's
    environment: every private queue has a job 1.)"""
    out = {}
    for ln in docker("inspect", "--type=container", "--format",
                     "[{{json .Id}},{{json .Name}},{{json .Config.Image}}]",
                     *ids, env=env) if ids else []:
        try:
            cid, name, image = json.loads(ln)
        except ValueError:
            continue
        run = runs.get(name.lstrip("/"))
        out[cid] = run[0] if run and image in run[1] else None
    return out


def boxes(data):
    """Which of the containers data["ids"] do the jobs data["jobs"] ([job id,
    wrapper's pid, systemd unit or None]) run?"""
    by_sid = {sid: jid for jid, sid, _ in data["jobs"]}
    units = {unit: jid for jid, _, unit in data["jobs"] if unit}
    runs = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        run = docker_run(pid)
        if run:
            try:
                jid = by_sid.get(os.getsid(int(pid)))
                for part in osread.read_text(f"/proc/{pid}/cgroup").strip().split("/"):
                    jid = units.get(part, jid)
            except OSError:
                continue
            if jid is not None:
                runs[run[0]] = (jid, run[1])
    return owned(data["ids"], runs)


def kill_boxes(spec):
    """SIGUSR2 from the daemon: the job is being stopped, its grace is over and
    a docker client of it still runs. Its containers would go on after the
    client's SIGKILL: kill them now (the first process of a container ignores
    a SIGTERM that it does not handle)."""
    env = spec.get("env") if isinstance(spec.get("env"), dict) else None
    runs = [docker_run(pid) for pid in job_left(own_cgroup(spec.get("unit")))]
    try:
        mine = owned(docker("ps", "-q", "--no-trunc", env=env),
                     {r[0]: (True, r[1]) for r in runs if r}, env)
        ids = [cid for cid, j in mine.items() if j]
        if ids:
            docker("kill", *ids, env=env)
            note(spec, f"docker kill {' '.join(c[:12] for c in ids)}")
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        note(spec, f"cannot kill the job's containers: {e}")


# ---------------------------------------------------------------- run a job

def set_limits(limits):
    """Apply the limits the client captured from the submitting shell, as
    `ulimit` lets a user do: the hard limit can only go down from the one set
    before the drop (limits.conf), and the soft limit may be anything up to
    the new hard limit (so it may go up)."""
    inf = resource.RLIM_INFINITY
    big = lambda v: float("inf") if v == inf else v  # noqa: E731
    for name, pair in (limits or {}).items():
        res = RLIMITS.get(name)
        if res is None or not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        cur_s, cur_h = resource.getrlimit(res)
        try:
            soft, hard = int(pair[0]), int(pair[1])
        except (TypeError, ValueError):
            continue
        hard = hard if big(hard) < big(cur_h) else cur_h
        if big(soft) > big(hard):
            soft = hard
        try:
            resource.setrlimit(res, (soft, hard))
        except (ValueError, OSError):
            pass


def open_out(path):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)


def note(spec, text):
    with os.fdopen(open_out(spec["log"]), "a") as f:
        f.write(f"[gpuq] {text}\n")


def run(spec):
    if os.getuid() != spec["uid"] or os.geteuid() != spec["uid"] or os.getuid() == 0 and \
            not spec.get("allow_root"):
        return write_exit(spec["exitf"], {"rc": None, "error": "refused: the wrapper does not "
                                          "run as the job owner"})
    for path in (spec["exitf"], spec["exitf"] + ".cmd"):
        try:  # an exit file left by an earlier run of this attempt is not ours
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as e:
            return write_exit(spec["exitf"], {"rc": None, "error": f"stale exit file: {e}"[:200]})
    try:  # the wrapper's own errors go to the job log, never to /dev/null (D9-1)
        fd = open_out(spec["log"])
        os.dup2(fd, 2)
        os.close(fd)
    except (OSError, KeyError, TypeError):
        pass
    try:
        cmd, offsets = setup(spec)
    except Exception as e:  # record why the job could not start
        return write_exit(spec["exitf"], {"rc": None, "error": f"cannot start: {e}"[:200]})
    try:
        execute(spec, cmd, offsets)
    except Exception as e:  # any error: the job never ends without an exit record (D9-1)
        import traceback
        traceback.print_exc()
        if not os.path.exists(spec["exitf"]):
            write_exit(spec["exitf"], {"rc": None, "error": f"wrapper error: {e!r}"[:200]})


def setup(spec):
    os.umask(spec.get("umask", 0o022))
    set_limits(spec.get("rlimits"))
    if type(spec.get("nice")) is int:  # the submitting shell's nice value
        try:
            os.setpriority(os.PRIO_PROCESS, 0, max(-20, min(19, spec["nice"])))
        except OSError:
            pass  # lower than allowed (RLIMIT_NICE): keep the login's value
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    log = open_out(spec["log"])
    out = open_out(spec["out"]) if spec.get("out") else log
    err = open_out(spec["err"]) if spec.get("err") else log
    offsets = {p: os.lseek(fd, 0, os.SEEK_END) for p, fd in
               ((spec.get("out") or spec["log"], out), (spec.get("err") or spec["log"], err))}
    os.dup2(out, 1)
    os.dup2(err, 2)
    if spec.get("cpus"):  # the command and its children inherit this CPU set
        os.sched_setaffinity(0, {int(c) for c in spec["cpus"].split(",")})
    cmd = list(spec["cmd"])
    added = []
    fp = spec.get("free_port") or []
    pairs = fp if fp and isinstance(fp[0], list) else ([fp] if fp else [])
    for pos, flag in sorted(pairs, reverse=True):
        # a fresh value for each option: a free port, or (TGI's shard socket
        # path) a name nobody can guess (D6-6)
        value = (f"/tmp/gpuq-{os.urandom(8).hex()}" if flag == "--shard-uds-path"
                 else free_port())
        cmd.insert(pos, f"{flag}={value}")
        added.insert(0, f"{flag}={value}")  # in argv order
    env = spec.get("env")
    if spec.get("free_env") and not isinstance(env, dict):
        env = spec["env"] = dict(os.environ)
    for name in spec.get("free_env") or []:
        # a launcher option given through its environment variable, never
        # argv (R7-3): only if the user did not set it
        if name not in env:
            env[name] = (f"/tmp/gpuq-{os.urandom(8).hex()}" if name == "SHARD_UDS_PATH"
                         else str(free_port()))
            added.append(f"{name}={env[name]}")
    with os.fdopen(log, "a") as f:
        f.write(f"[gpuq] {spec.get('header', '')} start {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        if spec.get("out"):
            f.write(f"[gpuq] output: {spec['out']} (stdout) and {spec['err']} (stderr)\n"
                    "[gpuq] started through the gpuq prefix: if that terminal or client "
                    "exits, this job keeps running and its output stays in these files; "
                    "stop it with gq cancel ID\n")
        if added:
            f.write(f"[gpuq] added {' '.join(added)} (free ports, so two runs never "
                    "collide)\n")
    return cmd, offsets


def start(cmd, env):
    """Start the command as the leader of its own process group, as an
    interactive shell starts a job (so `timeout`, `make` or `set -m` stay in
    it). A file without #! (ENOEXEC) runs through /bin/sh, as bash and
    execvp do."""
    try:
        return subprocess.Popen(cmd, env=env, **group_kw())
    except OSError as e:
        if e.errno != errno.ENOEXEC:
            raise
    path = cmd[0] if "/" in cmd[0] else shutil.which(
        cmd[0], path=(env or os.environ).get("PATH", os.defpath))
    return subprocess.Popen(["/bin/sh", path or cmd[0]] + list(cmd[1:]), env=env,
                            **group_kw())


def group_kw():
    """Popen's process_group exists from Python 3.11 (D9-1). Before, the
    child calls setpgid(0, 0) itself; preexec_fn is safe here, because the
    wrapper has one thread."""
    if sys.version_info >= (3, 11):
        return {"process_group": 0}
    return {"preexec_fn": lambda: os.setpgid(0, 0)}


def execute(spec, cmd, offsets):
    # Catch (not ignore) the signals: a caught signal resets to default in the
    # child after exec, so the command still dies on SIGTERM; the wrapper lives
    # on and records the exit code (gq cancel stops all of the job, the
    # wrapper too).
    ends, got = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT), []
    for s in ends:
        signal.signal(s, lambda n, _: got.append(n))
    signal.signal(signal.SIGUSR1, lambda *a: None)
    signal.signal(signal.SIGUSR2, lambda *a: kill_boxes(spec))
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)  # the child gets the default back
    fill = None
    try:
        os.chdir(spec["cwd"])
        env = spec.get("env")
        env = env if isinstance(env, dict) else None
        if spec.get("fill_mem") is not None:
            fill = _load("fillmem").Fill(int(spec["fill_mem"]), env, lambda: bool(got))
            env = fill.env
        # Cancelled while the holder started (about 1 s): the command never starts.
        rc = -got[0] if fill and got else None
        p = start(cmd, env) if rc is None else None
        while p:
            try:
                rc = p.wait()
                break
            except InterruptedError:
                continue
    except FileNotFoundError as e:
        os.write(2, f"gpuq: cannot start: {e}\n".encode())
        rc = 127
    except PermissionError as e:
        os.write(2, f"gpuq: cannot start: {e}\n".encode())
        rc = 126
    except OSError as e:  # fork as the user failed: EAGAIN (nproc), ENOMEM, ...
        os.write(2, f"gpuq: cannot start: {e}\n".encode())
        if fill:
            fill.close()
        return write_exit(spec["exitf"], {"rc": None, "error": f"cannot start: {e}"[:200]})
    wait_job(spec, rc, fill and fill.p and fill.p.pid)
    if fill:
        fill.close()
    note(spec, f"exit {rc} at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    oom = False
    for path, off in offsets.items():
        try:
            fd = open_regular(path)
            with os.fdopen(fd, "rb") as f:
                f.seek(max(off, os.fstat(f.fileno()).st_size - LIMIT))
                oom = oom or bool(OOM_RE.search(osread.shown(f.read())))
        except OSError:
            pass
    exp = spec.get("expect")
    write_exit(spec["exitf"], {"rc": rc, "oom": oom, "t": time.time(),
                               "expect_ok": not exp or os.path.exists(
                                   os.path.join(spec["cwd"], exp))})


def own_cgroup(unit):
    """The cgroup.procs file of this process's own systemd unit, if it runs
    in it (system mode), else None."""
    if not unit:
        return None
    try:
        for ln in osread.lines("/proc/self/cgroup"):
            path = ln.split(":", 2)[-1]
            if ln.startswith("0::") and path.endswith("/" + unit):
                procs = "/sys/fs/cgroup" + path + "/cgroup.procs"
                return procs if os.path.exists(procs) else None
    except OSError:
        pass
    return None


def job_left(procs, holder=None):
    """Other live processes of the job: of its unit's cgroup (procs), else of
    the wrapper's session. holder: the pid of our own helper (fillmem.py)."""
    me = os.getpid(), holder
    if procs:
        try:
            pids = [int(x) for x in osread.read_bytes(procs).split() if int(x) not in me]
        except (OSError, ValueError):
            pids = None
        if pids is not None:
            return [p for p in pids if state_of(p) not in ("Z", "X", None)]
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) in me:
            continue
        try:  # bytes: another user's process name may be any bytes (R8-3)
            rest = osread.read_bytes(f"/proc/{name}/stat").rsplit(b")", 1)[1].split()
            if int(rest[3]) == me[0] and rest[0] not in (b"Z", b"X"):
                out.append(int(name))
        except (OSError, IndexError, ValueError):
            continue
    return out


def state_of(pid):
    try:
        return osread.read_bytes(f"/proc/{pid}/stat").rsplit(b")", 1)[1].split()[0].decode(
            "ascii")
    except (OSError, IndexError, ValueError):
        return None


def wait_job(spec, rc, holder=None):
    """The job is all its processes, not only its first one: a command that
    leaves processes behind (`sh -c 'server & exit 0'`) keeps the job
    running, with its GPUs and cores, until they end; gq cancel stops them
    all. In system mode this is the job's systemd unit (its cgroup, which
    also holds processes that called setsid); in private mode the wrapper's
    session. The command's own exit is written at once to exitf + ".cmd"
    for the gpuq prefix, which returns then (as `wait $!` would)."""
    procs = own_cgroup(spec.get("unit"))
    left = job_left(procs, holder)
    if not left:
        return
    try:
        write_exit(spec["exitf"] + ".cmd", {"rc": rc})
    except OSError:
        pass
    note(spec, f"the command ended (exit {rc}); {len(left)} process(es) it started still "
               "run: the job ends when they end (gq cancel stops them)")
    while left:
        time.sleep(1.0)
        left = job_left(procs, holder)


def main():
    what = sys.argv[1]
    req = json.loads(sys.stdin.read())  # a memfd or a root-only file: never blocks
    null = os.open(os.devnull, os.O_RDONLY)  # nothing of the daemon's input stays open
    os.dup2(null, 0)
    os.close(null)
    drop(req["drop"])
    data = req["data"]
    if what == "run":
        run(data)
    elif what == "read-exit":
        print(json.dumps(read_exits(data)))
    elif what == "check":
        print(json.dumps([trigger_ok(t) for t in data]))
    elif what == "notify":
        notify(data)
    elif what == "boxes":
        print(json.dumps(boxes(data)))


if __name__ == "__main__":
    main()
