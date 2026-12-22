"""How a gq command reaches the scheduler, in both deployment modes.

System mode (an admin installed the root daemon): the daemon listens on a Unix
socket (GPUQ_SOCKET, default /run/gpuq/gpuq.sock). A client sends one JSON
request. The daemon learns the caller's uid from the kernel (SO_PEERCRED) and
acts as that user. A name or uid inside the request is never trusted.

Private mode (one user, no root): there is no socket. The client opens the
user's own state folder (~/.gpuq, 0700) directly, and a small scheduler process
of the same user starts the jobs. Multi-user needs system mode.
"""
import collections
import contextlib
import fcntl
import grp
import json
import os
import pwd
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time

from . import adapters, ops, osread, sched, schema, store

MAX_REQ = 1 << 20  # bytes per request
WORKERS = 8                          # threads that serve requests
ACTIVE_PER_UID = 2                   # of them, at most this many for one user
MAX_CONN_PER_UID = 10                # connections of one user, waiting or served
QUEUE_TOTAL = 4096                   # connections waiting, all users
RATE, BURST = 50.0, 200.0            # new connections per second and user (token bucket)
REQ_DEADLINE = 5.0                   # seconds to send one whole request
BUSY = b'{"ok": false, "busy": true, "error": "the gpuq daemon is busy; try again"}\n'
RETRIES = 6                          # client: tries when the daemon is busy
PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The only operations a client may call, with their allowed argument names
# (types, sizes and counts: gpuq/schema.py).
OPS = {op: set(spec) for op, (spec, _) in schema.OPS.items()}
CHANGES = {"submit", "submit_many", "set_job", "move", "hold", "cancel", "retry", "requeue",
           "free", "set_config", "signal"}


def socket_path():
    return os.environ.get("GPUQ_SOCKET", "/run/gpuq/gpuq.sock")


def marker_path():
    """install.sh writes this root-owned file: the machine uses system mode."""
    return os.environ.get("GPUQ_SYSTEM_MARKER", "/etc/gpuq/system")


def mode():
    """'system' if the daemon socket exists, else 'private'. On a machine with
    a system install, a missing socket is an error, never a silent fallback to
    a private queue that would use the GPUs without the others."""
    import stat as st
    try:
        if st.S_ISSOCK(os.stat(socket_path()).st_mode):
            return "system"
    except OSError:
        pass
    if os.path.exists(marker_path()):
        raise ops.UserError(f"the gpuq system daemon does not answer (no socket at "
                            f"{socket_path()}). Ask the admin to run: systemctl status gpuq")
    return "private"


def call(op, **kw):
    """Run one operation as the current user, in either mode."""
    if op not in OPS:
        raise ops.UserError(f"unknown operation {op}")
    if mode() == "system":
        return rpc(op, kw)
    kw = schema.validate(op, kw)  # the same check as the daemon's
    db = store.connect()
    try:
        res = getattr(ops, op)(db, ops.local_caller(), **kw)
    finally:
        db.close()
    if op in CHANGES:
        sched.wake()
    return res


def rpc(op, kw, path=None):
    """One request. If the daemon is busy (its listen queue is full, or it
    refused us), try again a few times with a growing pause (0.1 s to 3.2 s)."""
    for n in range(RETRIES + 1):
        try:
            return rpc_once(op, kw, path)
        except Busy as e:
            if n == RETRIES:
                raise ops.UserError(f"the gpuq daemon is busy ({e}); try again in a minute")
            time.sleep(0.1 * 2 ** n)


class Busy(Exception):
    pass


def rpc_once(op, kw, path=None):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        # A blocking connect waits while the daemon's listen queue is full (a
        # connect with a timeout would fail at once with EAGAIN).
        s.connect(path or socket_path())
        s.settimeout(120)
    except BlockingIOError as e:
        s.close()
        raise Busy(e)
    except OSError as e:
        s.close()
        raise ops.UserError(f"cannot reach the gpuq daemon at {path or socket_path()} ({e}). "
                            "Ask the admin to run: systemctl status gpuq")
    with s:
        try:
            s.sendall(json.dumps({"op": op, "args": kw}).encode() + b"\n")
            data = b""
            while not data.endswith(b"\n"):
                chunk = s.recv(1 << 16)
                if not chunk:
                    break
                data += chunk
        except OSError as e:
            raise ops.UserError(f"the gpuq daemon did not answer ({e}); try again")
    try:
        resp = json.loads(data or b'{"ok": false, "error": "empty answer from the daemon"}')
    except ValueError:
        raise ops.UserError("bad answer from the gpuq daemon; try again")
    if not resp.get("ok"):
        if resp.get("busy"):
            raise Busy(resp.get("error"))
        raise ops.UserError(resp.get("error", "unknown error"))
    return resp["result"]


# ---------------------------------------------------------------- system daemon side

def caller_for(uid):
    """Identity from the kernel uid. Admin = root or member of the operators
    group (GPUQ_OPERATORS, default 'gpuq')."""
    try:
        pw = pwd.getpwuid(uid)
        name, groups = pw.pw_name, os.getgrouplist(pw.pw_name, pw.pw_gid)
    except KeyError:
        name, groups = str(uid), []
    try:
        op_gid = grp.getgrnam(os.environ.get("GPUQ_OPERATORS", "gpuq")).gr_gid
    except KeyError:
        op_gid = None
    return ops.Caller(uid, name, uid == 0 or (op_gid is not None and op_gid in groups))


def peer_uid(sock):
    """The uid of the process at the other end, as the kernel reports it."""
    creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    _pid, uid, _gid = struct.unpack("3i", creds)
    return uid


_LOCAL = threading.local()


@contextlib.contextmanager
def thread_db():
    """This worker thread's own database connection. It stays open: opening
    one (schema, migrations, triggers) takes longer than most requests. After
    an error, or in a transaction that was left open, it is closed."""
    home, db = store.home(), getattr(_LOCAL, "db", None)
    if db is not None and _LOCAL.home != home:
        db.close()
        db = None
    if db is None:
        db = store.connect()
        db.execute("PRAGMA cache_size=-256")  # KiB: one for each of the WORKERS threads
    _LOCAL.db, _LOCAL.home = None, home
    try:
        yield db
        if not db.in_transaction:
            _LOCAL.db, db = db, None
    finally:
        if db is not None:
            db.close()


def handle_request(line, uid, wake_fd=None):
    """Validate and run one request. Return the JSON answer (bytes)."""
    try:
        if len(line) > MAX_REQ or not line.endswith(b"\n"):
            raise ops.UserError(f"request too large (limit {MAX_REQ} bytes)")
        req = json.loads(line.decode("utf-8"))  # strict UTF-8 (R7-1); strings: schema
        if not isinstance(req, dict) or set(req) - {"op", "args"}:
            raise ops.UserError("bad request")
        op, args = req.get("op"), req.get("args", {})
        if op not in OPS or not isinstance(args, dict):
            raise ops.UserError(f"unknown operation {op!r}"[:200])
        if op == "submit_many":  # a plan refused by the schema costs its budget too (R7-2)
            if ops.plan_budget(uid) <= 0:
                raise ops.UserError("too many of your plans were refused just now; fix the "
                                    "plan and try again in a minute")
            try:
                args = schema.validate(op, args)
            except Exception:
                jobs = args.get("jobs")
                ops.plan_budget(uid, max(1, len(jobs) if isinstance(jobs, list) else 1))
                raise
        else:
            args = schema.validate(op, args)
        with thread_db() as db:
            res = getattr(ops, op)(db, caller_for(uid), **args)
        if op in CHANGES and wake_fd is not None:
            try:
                os.write(wake_fd, b"r")
            except OSError:
                pass
        return json.dumps({"ok": True, "result": res}).encode() + b"\n"
    except (ops.UserError, ValueError, TypeError, KeyError, RecursionError) as e:
        return json.dumps({"ok": False, "error": str(e)[:500]}).encode() + b"\n"
    except Exception as e:  # noqa: BLE001 - one bad request never kills the server
        print(f"[gpuq] request error: {e!r}", file=sys.stderr, flush=True)
        return json.dumps({"ok": False, "error": "internal error"}).encode() + b"\n"


def read_request(conn, deadline):
    """One line, at most MAX_REQ + 1 bytes, all of it before the deadline."""
    data = b""
    while not data.endswith(b"\n") and len(data) <= MAX_REQ:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("request too slow")
        conn.settimeout(left)
        try:
            chunk = conn.recv(min(1 << 16, MAX_REQ + 1 - len(data)) or 1)
        except socket.timeout:  # not yet TimeoutError on Python 3.9
            raise TimeoutError("request too slow")
        if not chunk:
            break
        data += chunk
    return data


class Server:
    """The daemon's Unix socket, fair between users.

    One accept thread (normal priority) takes each connection, learns its uid
    from SO_PEERCRED and puts it in that user's queue. It never waits for a
    client. A fixed pool of WORKERS threads serves the queues round-robin, with
    at most ACTIVE_PER_UID workers on one user. A request must arrive within
    REQ_DEADLINE seconds of the moment a worker takes it (time spent waiting
    in the queue, e.g. behind a slow cancel, does not count). A user over the rate limit (token
    bucket) or with MAX_CONN_PER_UID connections open gets a "busy" answer at
    once (the client tries again later). So one user's
    flood of connections cannot make another user's request fail or wait for
    long; it only slows that user's own requests."""

    def __init__(self, path, wake_fd):
        if os.path.exists(path):
            os.remove(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(path)
        os.chmod(path, 0o666)  # anyone may connect; identity comes from SO_PEERCRED
        self.sock.listen(socket.SOMAXCONN)
        self.wake_fd = wake_fd
        self.cond = threading.Condition()
        self.queues, self.active, self.order = {}, {}, collections.deque()
        self.tokens, self.total = {}, 0

    def allow(self, uid, now):
        """Token bucket per uid: RATE connections per second, bursts of BURST."""
        tokens, last = self.tokens.get(uid, (BURST, now))
        tokens = min(BURST, tokens + (now - last) * RATE)
        if tokens < 1:
            self.tokens[uid] = (tokens, now)
            return False
        self.tokens[uid] = (tokens - 1, now)
        if len(self.tokens) > 10000:  # forget idle users
            self.tokens = {u: v for u, v in self.tokens.items() if now - v[1] < 60}
        return True

    def serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:  # e.g. no free file descriptor: wait, never spin
                time.sleep(0.05)
                continue
            try:
                uid = peer_uid(conn)
            except OSError:
                conn.close()
                continue
            with self.cond:
                q = self.queues.setdefault(uid, collections.deque())
                ok = (self.total < QUEUE_TOTAL
                      and len(q) + self.active.get(uid, 0) < MAX_CONN_PER_UID
                      and self.allow(uid, time.monotonic()))
                if ok:
                    q.append(conn)
                    self.total += 1
                    if uid not in self.order:
                        self.order.append(uid)
                    self.cond.notify()
            if not ok:
                self.refuse(conn)

    @staticmethod
    def refuse(conn):
        """Answer "busy" without waiting: a client that does not read loses it."""
        try:
            conn.setblocking(False)
            conn.send(BUSY)
        except OSError:
            pass
        conn.close()

    def next_conn(self):
        """The next connection, round-robin over users with a waiting
        connection and fewer than ACTIVE_PER_UID active requests."""
        with self.cond:
            while True:
                for _ in range(len(self.order)):
                    uid = self.order[0]
                    self.order.rotate(-1)
                    q = self.queues.get(uid)
                    if q and self.active.get(uid, 0) < ACTIVE_PER_UID:
                        conn = q.popleft()
                        self.total -= 1
                        if not q:
                            del self.queues[uid]
                            self.order.remove(uid)
                        self.active[uid] = self.active.get(uid, 0) + 1
                        # the deadline starts when a worker takes the request
                        return conn, uid, time.monotonic() + REQ_DEADLINE
                self.cond.wait()

    def worker(self):
        while True:
            conn, uid, deadline = self.next_conn()
            try:
                self.handle(conn, uid, deadline)
            finally:
                with self.cond:
                    self.active[uid] -= 1
                    if not self.active[uid]:
                        del self.active[uid]
                    self.cond.notify_all()

    def handle(self, conn, uid, deadline):
        try:
            line = read_request(conn, deadline)
            if not line:
                return  # the client went away
            answer = handle_request(line, uid, self.wake_fd)
            conn.settimeout(REQ_DEADLINE)
            conn.sendall(answer)
        except OSError:
            pass
        finally:
            conn.close()


def start_socket(path, wake_fd):
    """Listen on the Unix socket: one accept thread and WORKERS worker threads,
    all created here, before the scheduler lowers its own thread's priority,
    so they keep normal priority."""
    srv = Server(path, wake_fd)
    for _ in range(WORKERS):
        threading.Thread(target=srv.worker, daemon=True).start()
    threading.Thread(target=srv.serve, daemon=True).start()
    return srv


# ---------------------------------------------------------------- private scheduler

def agent_lock_path():
    return os.path.join(store.home(), "agent.lock")


def agent_pid():
    """PID of this user's private scheduler, or None. Never a number like -1:
    os.kill(-1, ...) reaches every process of the user."""
    fd = os.open(agent_lock_path(), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as f:
        for _ in range(100):
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.seek(0)
                txt = f.read().strip()
                if txt.isdigit() and int(txt) > 1:
                    return int(txt)
                time.sleep(0.02)  # it has just taken the lock: it writes its pid now
                continue
            fcntl.flock(f, fcntl.LOCK_UN)
            return None
    raise ops.UserError(f"a scheduler holds {agent_lock_path()} but its pid is not there")


def ensure_agent(quiet=False):
    """Private mode: start this user's scheduler (setsid) if it is not running."""
    if mode() == "system" or os.environ.get("GPUQ_NO_AUTOSTART"):
        return None
    pid = agent_pid()
    if pid:
        return pid
    path = os.path.join(store.home(), "agent.log")
    log = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
                            0o600), "ab")
    env = dict(os.environ, PYTHONPATH=PKG_ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    p = subprocess.Popen([sys.executable, "-m", "gpuq", "serve"], cwd="/", env=env,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True)
    for _ in range(50):
        if agent_pid():
            break
        time.sleep(0.1)
    if not quiet:
        print(f"gpuq: started your scheduler in the background (pid {p.pid}, log {path})",
              file=sys.stderr)
    return p.pid


# ---------------------------------------------------------------- client helpers

def current_umask():
    m = os.umask(0)
    os.umask(m)
    return m


def user_limits():
    """The limits of this shell (they come from the user's login, pam_limits)."""
    import resource
    from .wrap import RLIMITS
    return {k: list(resource.getrlimit(v)) for k, v in RLIMITS.items()}


def port_busy(port):
    """True if something already listens on this TCP port of this machine."""
    for fam, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(fam) as s:
                s.settimeout(0.5)
                if s.connect_ex((addr, port)) == 0:
                    return True
        except OSError:
            pass
    return False


def visible_pin(env):
    """CUDA_VISIBLE_DEVICES set by the user = a pin to those GPUs: numbers
    (in PCI bus order, as nvidia-smi counts) or UUIDs (GPU-...)."""
    cvd = env.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return None
    ids = [x.strip() for x in cvd.split(",") if x.strip()]
    if ids and all(x.isdigit() for x in ids):
        order = env.get("CUDA_DEVICE_ORDER")
        if order not in (None, "PCI_BUS_ID"):
            raise ops.UserError(f"CUDA_VISIBLE_DEVICES={cvd!r} with CUDA_DEVICE_ORDER={order}:"
                                " these numbers are not nvidia-smi's. Use GPU UUIDs "
                                "(nvidia-smi -L), --gpu-ids, or unset CUDA_DEVICE_ORDER")
        return [int(x) for x in ids]
    if ids and all(x.startswith("GPU-") for x in ids):
        by_uuid = {d.get("uuid"): g for g, d in ops.read_gpus_cached(30.0).items()}
        if all(x in by_uuid for x in ids):
            return [by_uuid[x] for x in ids]
    raise ops.UserError(f"CUDA_VISIBLE_DEVICES={cvd!r}: gpuq understands GPU numbers "
                        "(e.g. 0,1) or the UUIDs of this machine's GPUs. Unset it, or "
                        "use --gpu-ids")


def submit(cmd, env=None, infer=True, keep_argv=False, **kw):
    """Submit from this process: capture env, cwd, umask and limits here; apply
    prefs; infer GPUs and memory from known launchers (explicit options win).
    keep_argv: never add a free port to a launcher's command."""
    env = dict(os.environ if env is None else env)
    kw, notes = prepare(cmd, env, infer, keep_argv, **kw)
    res = call("submit", env=env, **client_common(), **kw)
    res["notes"] = notes + res["notes"]
    return res


def client_common():
    """What every job of this process shares: umask, limits and nice."""
    return dict(umask=current_umask(), rlimits=user_limits(),
                nice=os.getpriority(os.PRIO_PROCESS, 0))


def check_program(word, env, kw):
    """Refuse a program that does not exist now, instead of after hours in the
    queue (exit 127): a typo, or a value that lost its option (gq run 0 --mem
    36G). A path may still appear if the job waits for something first."""
    if "/" in word:
        found = os.path.exists(os.path.join(kw["cwd"], word)) or any(
            kw.get(k) for k in ("after", "after_any", "when_file", "when_log"))
    else:  # as the job will look for it: relative PATH entries from its folder
        found = shutil.which(word, path=os.pathsep.join(
            os.path.join(kw["cwd"], d) for d in env.get("PATH", os.defpath).split(os.pathsep)))
    if not found:
        raise ops.UserError(
            f"there is no program {word!r}, so nothing was queued. "
            + (f"To set a variable:  env {word} CMD" if "=" in word else
               "The options of gpuq go before the command, as in: gq run --mem 20G python "
               "x.py; shell code needs --shell '...'; all commands: gq help"))


def prepare(cmd, env, infer=True, keep_argv=False, **kw):
    """The submit arguments of one job (without env, umask, limits and nice),
    and the notes for the user."""
    prefs = store.load_prefs()
    notes = []
    kw["cwd"] = os.path.abspath(kw.get("cwd") or os.getcwd())
    check_program(cmd[0], dict(env, **(kw.get("env_set") or {})), kw)
    if infer:
        try:
            a = adapters.infer(cmd, env)
        except adapters.AdapterError as e:
            raise ops.UserError(str(e))
        pin = visible_pin(env)
        explicit_gpus = kw.get("gpus") is not None
        if kw.get("gpu_ids") is None and (a.get("gpu_ids") or pin):
            kw["gpu_ids"] = ",".join(map(str, a.get("gpu_ids") or pin))
            if pin and not a.get("gpu_ids"):
                notes.append(f"pinned to GPU {kw['gpu_ids']} (from CUDA_VISIBLE_DEVICES)")
        if not explicit_gpus:
            if a.get("gpus"):
                kw["gpus"] = a["gpus"]
            elif a.get("gpus_from_visible") and pin:
                kw["gpus"] = len(pin)
            elif a.get("gpus_from_visible"):
                raise ops.UserError("torchrun --nproc-per-node gpu/auto: say how many GPUs, "
                                    "e.g. --nproc-per-node 2 (or gpuq --gpus 2 torchrun ...)")
            elif pin:
                kw["gpus"] = len(pin)
            if kw.get("gpus") and kw["gpus"] > 1 and a["kind"] != "program":
                notes.append(f"{kw['gpus']} GPUs (from {a['kind']} options)")
        if a["pins_cores"] and kw.get("cores") is None:
            kw["cores"] = 0
            notes.append("cores: left to your taskset/numactl")
        if kw.get("mem") is None and kw.get("mode") is None:
            if a.get("mem_frac") is not None:
                kw["mem_frac"] = a["mem_frac"]
            elif a.get("whole_gpu"):
                kw["mode"] = "reserved"
        if a.get("service"):
            kw["service"], kw["port"] = True, a["port"]
            if port_busy(a["port"]):
                raise ops.UserError(f"port {a['port']} is already in use on this machine. "
                                    f"Choose a free one: {a['port_flag']} {a['port'] + 1}")
        if a.get("free_port") and not keep_argv:
            kw["free_port"] = a["free_port"]
            fp = a["free_port"] if isinstance(a["free_port"][0], list) else [a["free_port"]]
            notes.append(f"{a['kind']}: gpuq adds {', '.join(f[1] + '=<free>' for f in fp)} "
                         "when it starts (so two runs never collide; --keep-argv runs the "
                         "command exactly as typed)")
        if a.get("free_env"):
            kw["free_env"] = a["free_env"]
            notes.append(f"{a['kind']}: gpuq sets {', '.join(n + '=<free>' for n in a['free_env'])} "
                         "in its environment when it starts (so two runs never collide; your "
                         "command line stays as typed)")
        notes += a["notes"]
    if kw.get("gpu_ids") is None and prefs.get("default_gpus"):
        kw["gpu_ids"] = prefs["default_gpus"]
    if kw.get("mode") is None:
        kw["mode"] = prefs.get("default_mode", "shareable")
    return dict({k: v for k, v in kw.items() if v is not None}, cmd=list(cmd)), notes


def load_plan(path):
    """Read a plan: .toml, .yaml/.yml (needs PyYAML) or text (one command per line)."""
    with open(path, "rb") as f:
        raw = f.read()
    if path.endswith(".toml"):
        try:
            import tomllib
        except ImportError:  # Python 3.9 and 3.10 (D9-1)
            try:
                import tomli as tomllib
            except ImportError:
                raise ops.UserError(f"TOML plans need Python 3.11 or later (this is "
                                    f"{sys.version.split()[0]}), or tomli (pip install "
                                    "tomli); or write the plan as .yaml, or as one "
                                    "command per line")
        data = tomllib.loads(raw.decode())
    elif path.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError:
            raise ops.UserError("YAML plans need PyYAML (pip install pyyaml); "
                                "or write the plan as .toml")
        data = yaml.safe_load(raw) or {}
    else:
        lines = [ln.strip() for ln in raw.decode().splitlines()]
        return [{"cmd": ln} for ln in lines if ln and not ln.startswith("#")]
    defaults = data.get("defaults", {})
    return [{**defaults, **j} for j in (data.get("job") or data.get("jobs") or [])]


def submit_plan(path, chain=False):
    """Submit every job of a plan, all or none, in one request (submit_many):
    the queue cap counts the whole plan. `after` may name earlier jobs of the
    plan. chain=True: each job runs after the one before it. Return
    [(id, name)]."""
    import shlex
    ids, jobs, prev = {}, [], None
    env = dict(os.environ)
    base = os.path.dirname(os.path.abspath(path))
    for k, j in enumerate(load_plan(path)):
        j = {key.replace("-", "_"): v for key, v in j.items()}
        if "cmd" not in j:
            raise ops.UserError(f"{path}: job {k + 1} has no cmd")
        cmd = j.pop("cmd")
        cmd = shlex.split(cmd) if isinstance(cmd, str) else [str(c) for c in cmd]

        def resolve(v):
            res = []
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, int) or str(x).isdigit():
                    res.append(int(x))
                elif x in ids:
                    res.append(f"@{ids[x]}")  # an earlier job of this plan
                else:
                    raise ops.UserError(f"{path}: unknown job {x!r} in after "
                                        "(define it earlier in the plan)")
            return res
        after = resolve(j.pop("after", []))
        after_any = resolve(j.pop("after_any", []))
        if chain and prev is not None:
            after.append(prev)
        env_set = j.pop("env", None)
        j.setdefault("cwd", base)
        if not os.path.isabs(j["cwd"]):
            j["cwd"] = os.path.join(base, j["cwd"])
        kw, _ = prepare(cmd, env, after=after, after_any=after_any, env_set=env_set, **j)
        ids[j.get("name", ops.name_for(cmd))] = len(jobs)
        prev = f"@{len(jobs)}"
        jobs.append(kw)
    if not jobs:
        return []
    res = call("submit_many", jobs=jobs, env=env, **client_common())
    return [(r["id"], r["name"]) for r in res]


def submit_array(jobs):
    """Submit the jobs of one gq run --array, all or none. jobs: [(command,
    submit arguments)]. Return their ids (consecutive: one transaction)."""
    env, notes, reqs = dict(os.environ), [], []
    for cmd, kw in jobs:
        job, notes = prepare(cmd, env, **kw)
        reqs.append(job)
    res = call("submit_many", jobs=reqs, env=env, **client_common())
    return [r["id"] for r in res], notes + res[-1]["notes"]


def each(ids, act):
    """act(id) for every job. A refusal for one job never stops the others."""
    errors = []
    for jid in ids:
        try:
            act(jid)
        except ops.UserError as e:
            errors.append(str(e))
    if errors:
        raise ops.UserError("\n".join(errors))


def move_jobs(ids, before=None, after=None, first=False, last=False):
    """Move queued jobs to one place of the queue; they stay in the order given."""
    done = []

    def move(jid):
        where = ({"before": before} if before else {"last": True} if last else
                 {"after": done[-1]} if done else {"first": True} if first else {"after": after})
        call("move", id=jid, **where)
        done.append(jid)
    each(ids, move)


def log_tail(job, n=200):
    """Read the end of one of your job's logs, with your own rights. Never for
    other users' jobs (their paths are hidden, and this process must not open
    a path chosen by someone else)."""
    if job.get("hidden") or not job.get("mine", True) or not job.get("log"):
        return "(log hidden: not your job)"
    try:
        with open(job["log"], "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 256 * 1024))
            lines = osread.shown(f.read()).splitlines()
        return "\n".join(lines[-n:]) if n else "\n".join(lines)
    except PermissionError:
        return f"(no permission to read {job['log']})"
    except OSError:
        return "(no log yet)"
