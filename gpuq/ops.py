"""Server-side actions. Each takes the database and the caller identity (ctx).

In system mode the daemon calls these with the uid from SO_PEERCRED.
In private mode the user's own gq process calls them with its own uid.
Permission rule: a user changes only their own jobs; admins (root and the
operators group) may also cancel and hold any job and change the shared
settings. Everyone sees the queue, but only the owner (and admins) see a job's
command, folders, files and log; see job_dict().
"""
import json
import math
import os
import re
import time
from typing import NamedTuple

from . import gpu, osread, past, sched, store
from .store import ints

QUEUED = ("PENDING", "HELD")
# Set from the password database, never from the client.
IDENTITY_ENV = ("HOME", "USER", "LOGNAME")


class UserError(Exception):
    """An error the user can fix. The message says how."""


class Caller(NamedTuple):
    uid: int
    user: str
    admin: bool


def local_caller():
    """Private mode: one user, who owns the whole queue."""
    return Caller(os.getuid(), store.my_user(), True)


# Limits on numbers from a request (a huge value must not break other users' views).
MAX_MEM_MB = 4 << 20        # 4 TiB per GPU
MAX_EST_S = 366 * 86400
MAX_PRIO = 1000
ENV_NAME = re.compile(r"[^=\0]+")
# Protection of the daemon (not usage limits): what one user may keep in the
# root-owned state folder. Operators change them with store config keys
# max_queued, max_spec_mb, max_user_prio; GPUQ_MIN_FREE_MB in the daemon's env.
MAX_JOB_BYTES = 256 << 10      # argv + environment of one job
MAX_QUEUED = 1000              # jobs per user not started yet (round 5)
MAX_SPEC_MB = 64               # private job files per user
MAX_USER_PRIO = 100            # above it: operators only
MAX_FIELD = 4096               # bytes of one path or text field (PATH_MAX)
LOW_SPACE_USER_MB = 8          # with little disk space, users holding more are refused
MAX_DEPS = 64                  # ids in --after, and in --after-any
SHELLS = re.compile(r"(ba|da|z|k|c|tc|fi|)sh|python(\d+(\.\d+)*)?|perl|ruby|node")


def bounded(value, lo, hi, what):
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise UserError(f"{what} must be a whole number, not {value!r}")
    if not lo <= v <= hi:
        raise UserError(f"{what} must be between {lo} and {hi}")
    return v


def mem_of(text):
    try:
        mb = store.parse_mem(text)
    except ValueError as e:
        raise UserError(str(e))
    if not 0 <= mb <= MAX_MEM_MB:
        raise UserError(f"memory {text!r} is out of range (at most 4T)")
    return mb


def dur_of(text):
    try:
        s = store.parse_dur(text)
    except ValueError as e:
        raise UserError(str(e))
    if not 0 < s <= MAX_EST_S:
        raise UserError(f"duration {text!r} is out of range (at most 366d)")
    return s


def os_text(x):
    """True for text the OS takes: no NUL, and every surrogate is the escape
    of one byte (R9-4)."""
    if not isinstance(x, str) or "\0" in x:
        return False
    try:
        os.fsencode(x)
    except UnicodeEncodeError:
        return False
    return True


def check_strings(what, items):
    for x in items:
        if not os_text(x):
            raise UserError(f"{what}: every item must be text without NUL bytes")


def check_env(env, what):
    if env is None:
        return {}
    if not isinstance(env, dict):
        raise UserError(f"{what} must be a mapping NAME -> value")
    for k, v in env.items():
        if not isinstance(k, str) or not ENV_NAME.fullmatch(k):
            raise UserError(f"{what}: bad variable name {k!r}")
        if not os_text(v):
            raise UserError(f"{what}: the value of {k} must be text without NUL bytes")
    return env


# ---------------------------------------------------------------- learning

def cmd_key(cmd):
    """cmd_name(cmd), cut to 255 bytes (NAME_MAX): it is stored in every row
    and compared by learn() (R6-2)."""
    return store.clip(cmd_name(cmd), 255)


def cmd_name(cmd):
    """Identity of a command, used to learn from earlier runs and shown to
    other users: the script name (train.py), the module (-m pkg.mod) or the
    program name. Inline code (sh -c '...', python -c '...') shows only the
    interpreter and the first program name of the code, never the code: it
    may hold a secret (HF_TOKEN=...). A script name has no space and no '='."""
    prog = os.path.basename(cmd[0])
    for i, a in enumerate(cmd[1:], 1):
        if a == "-m" and i + 1 < len(cmd):
            return cmd[i + 1] if re.fullmatch(r"[\w.]+", cmd[i + 1]) else prog
        if (SHELLS.fullmatch(prog) and re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", a)
                and not a.startswith("--")):
            code = cmd[i + 1] if i + 1 < len(cmd) else ""
            words = [w for w in re.split(r"[\s;&|()]+", code) if w and "=" not in w]
            first = os.path.basename(words[0]) if words else ""
            return f"{prog} -c" + (f" {first}" if re.fullmatch(r"[\w.+-]+", first) else "")
        if re.search(r"\.(py|sh|ipynb|jl|R)$", a) and not re.search(r"[\s=]", a):
            return os.path.basename(a)
    return prog


def name_for(cmd):
    """'python train.py --lr 1e-4' -> 'train --lr 1e-4'."""
    key = cmd_key(cmd)
    if key.startswith(os.path.basename(cmd[0]) + " -c"):  # inline code: owners see it
        return " ".join([os.path.basename(cmd[0])] + cmd[1:])[:48]
    i = next((k for k, a in enumerate(cmd) if os.path.basename(a) == key), 0)
    stem = key.rsplit(".", 1)[-1] if i and cmd[i - 1] == "-m" else key
    stem = re.sub(r"\.(py|sh|ipynb|jl|R)$", "", stem)
    return (stem + " " + " ".join(cmd[i + 1:])).strip()[:48]


# ---------------------------------------------------------------- submit

def pin_spec(text):
    if text in (None, "", "any"):
        return None
    ids = [int(x) for x in text] if isinstance(text, list) else ints(text)
    if not ids:
        raise UserError(f"bad GPU list {text!r}: use e.g. 2,3 or any")
    return ",".join(map(str, sorted(set(ids))))


def submit(db, ctx, cmd, env, cwd, umask=0o022, **kw):
    """Add one job for ctx. Flags override the learned defaults.

    cmd is an argv list (run with exec, no shell). env is the caller's
    environment as captured by the client; the job gets it unchanged (it runs
    as the caller, after the privilege drop). The options are those of
    check_job. All checks and the learning read the database before the write
    lock is taken; the lock covers only the caps and the insert (R6-2)."""
    p = check_job(db, ctx, cmd, env, cwd, umask=umask, **kw)
    db.execute("BEGIN IMMEDIATE")
    try:
        check_queued(db, ctx.uid)
        res = insert_job(db, ctx, p, [])
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return res


def check_job(db, ctx, cmd, env, cwd, umask=0o022, mem=None, gpus=1, gpu_ids=None,
              mode="shareable", require_idle=False, cores=None, cores_flex=False, prio=0,
              after=(), after_any=(), when_file=None, when_log=None, expect=None, est=None,
              name=None, log=None, hold=False, env_set=None, mem_frac=None, service=False,
              port=None, proxy=False, free_port=None, free_env=None, rlimits=None,
              threads=False, nice=None, retry_oom=False, fill_mem=False, plan_k=None):
    """Check one job and compute what is stored for it, with reads only (no
    write lock). Return the prepared job for insert_job.

    threads: set OMP_NUM_THREADS and MKL_NUM_THREADS to the number of cores,
    unless the caller set them. nice: the caller's nice value (the job keeps
    it, as a shell child would). retry_oom: run the job once more after a
    CUDA out-of-memory error. fill_mem: the job occupies mem_mb while it runs
    (0: the whole GPU; fillmem.py), only with mode reserved. after, after_any: ids of the caller's own jobs
    (operators: any job); in a plan (plan_k = this job's index) also "@K" for
    an earlier job K of the plan. mem_frac: a launcher's memory fraction
    (vLLM ...) times the GPU size. service: a server; it has no planned end.
    proxy: the client streams the output, so stdout and stderr go to separate
    files. free_port: [[position, option], ...] (or one [position, option]):
    the wrapper inserts option=VALUE at that position of the command."""
    if not isinstance(cmd, list) or not cmd:
        raise UserError("no command given. Example: gq run python train.py --lr 1e-4")
    check_strings("command", cmd)
    check_strings("folder", [cwd])
    env, env_set = check_env(env, "environment"), check_env(env_set, "--env")
    fields = {"folder": cwd, "--log": log, "--expect": expect, "--when-file": when_file,
              "--when-log": when_log, "--name": name}
    for what, x in fields.items():
        if x is not None:
            check_strings(what, [x])
            if len(os.fsencode(x)) > MAX_FIELD:
                raise UserError(f"{what} is longer than {MAX_FIELD} bytes")
    after, after_any = deps_of(db, ctx, after, "--after", plan_k), \
        deps_of(db, ctx, after_any, "--after-any", plan_k)
    size = sum(len(json.dumps(x)) for x in (cmd, env, env_set, after, after_any) + tuple(
        x for x in fields.values() if x))
    if size > MAX_JOB_BYTES:
        raise UserError(f"this job's command and environment take {size >> 10} KiB; the "
                        f"limit is {MAX_JOB_BYTES >> 10} KiB per job. Put large data in a "
                        "file and pass its path")
    prio = bounded(prio, -MAX_PRIO, MAX_PRIO, "priority")
    check_prio(db, ctx, prio)
    check_space(db, ctx.uid)
    umask = bounded(umask, 0, 0o777, "umask")
    if nice is not None:
        nice = bounded(nice, -20, 19, "nice")
    if cores is not None:
        cores = bounded(cores, 0, 1024, "--cores")
    if ctx.uid == 0 and not os.environ.get("GPUQ_ALLOW_ROOT_JOBS"):
        raise UserError("jobs as root are refused (set GPUQ_ALLOW_ROOT_JOBS=1 on the "
                        "daemon to allow them)")
    if mode not in ("shareable", "reserved"):
        raise UserError(f"mode must be shareable or reserved, not {mode!r}")
    if not os.path.isabs(cwd):
        raise UserError("cwd must be an absolute path")
    gpus = bounded(gpus, 1, 64, "--gpus")
    if port is not None:
        port = bounded(port, 1, 65535, "port")
        port_free(db, ctx, port)
    pins = pin_spec(gpu_ids)
    if pins and len(ints(pins)) < gpus:
        raise UserError(f"--gpu-ids {pins} has fewer GPUs than --gpus {gpus}")
    if when_log:
        path, sep, rx = when_log.partition(":")
        if not sep:
            raise UserError("--when-log needs PATH:REGEX, e.g. status.log:^ALL_DONE$")
        try:
            re.compile(rx)
        except re.error as e:
            raise UserError(f"--when-log: bad regular expression ({e})")
        when_log = os.path.join(cwd, path) + ":" + rx
    # Paths joined to the folder are stored too: each has the same bound (R6-2).
    when_file = os.path.join(cwd, when_file) if when_file else None
    log = os.path.join(cwd, log) if log else None
    for what, x in (("--when-log", when_log), ("--when-file", when_file), ("--log", log)):
        if x and len(os.fsencode(x)) > MAX_FIELD:
            raise UserError(f"{what} with the folder is longer than {MAX_FIELD} bytes")
        if x and not store.valid_text(x, MAX_FIELD):  # gpuq stores and reads these paths
            raise UserError(f"{what}: the folder is not UTF-8 text; give an absolute path")
    # The row holds only valid UTF-8 (R7-2): bytes that are not UTF-8 show as
    # U+FFFD there. The job file keeps the exact bytes (R9-4).
    shown = [osread.shown(os.fsencode(a)) for a in cmd]
    key, notes = cmd_key(shown), []
    hist = past.learn(db, ctx.uid, key, shown)
    learning, peak = 0, None
    if mem not in (None, "auto"):
        mem_mb = mem_of(mem)
    elif mem_frac is not None:
        mem_mb = frac_mem(float(mem_frac), pins, gpus)
        notes.append(f"memory {store.fmt_mem(mem_mb)} per GPU (the server's memory fraction "
                     f"{float(mem_frac):g} of the GPU)")
    elif fill_mem and mode == "reserved":
        mem_mb, require_idle = 0, True
        notes.append("--fill-mem without --mem: the job occupies the whole GPU, so it waits for "
                     "one that no other program uses")
    elif "mem_mb" in hist and not service:
        mem_mb, peak = never_fits(db, hist["mem_mb"], gpus, pins, hist["peak_mb"]), hist["peak_mb"]
        notes.append(f"memory {store.fmt_mem(mem_mb)} {learned_from(hist)}")
    elif mode == "reserved":
        mem_mb = 0
    else:
        mem_mb, learning = 0, 1
        notes.append("memory not known yet: this first run gets a GPU without our other "
                     "jobs, and its peak is recorded for next time")
    if fill_mem:
        check_fill(mode, gpus, service, shown)
    if cores is None:
        cores = hist.get("cores", int(os.environ.get("GPUQ_DEFAULT_CORES", 4)))
        if "cores" in hist:
            notes.append(f"{cores} cores (from earlier runs)")
    never_fits(db, mem_mb, gpus, pins, peak)
    # Others see only `pubname`: the chosen name, or the program or script name
    # (the default name holds the arguments, which may hold a secret).
    pubname = store.clean(str(name or key))[:80]
    name = store.clean(str(name or name_for(shown)))[:80]
    est_s = dur_of(est) if est and not service else None
    free_port = ports_of(free_port, cmd)
    free_env = envs_of(free_env)
    rl = {}
    for k, v in (rlimits or {}).items():
        if (isinstance(k, str) and isinstance(v, list) and len(v) == 2
                and all(type(x) is int for x in v)):
            rl[k] = v
    row = dict(uid=ctx.uid, user=ctx.user, name=name, key=key, cmd=short_cmd(shown),
               cwd=osread.shown(os.fsencode(cwd)),
               mem_mb=mem_mb, learn=learning, ngpus=gpus, mode=mode,
               require_idle=int(bool(require_idle)), gpu_ids=pins, cores=int(cores),
               cores_flex=int(bool(cores_flex)), prio=prio, state="HELD" if hold else "PENDING",
               est_s=est_s, when_file=when_file, when_log=when_log, expect=expect,
               service=int(bool(service)), port=port, proxy=int(bool(proxy)), pubname=pubname,
               retry_oom=int(bool(retry_oom)), fill_mem=int(bool(fill_mem)))
    spec = {"cmd": cmd, "env": dict(env, **env_set), "set": sorted(env_set), "cwd": cwd,
            "umask": umask, "log": log, "expect": expect, "rlimits": rl,
            "free_port": free_port, "free_env": free_env, "threads": bool(threads),
            "nice": nice}
    # The whole job is checked here, before any write lock (R7-2): every
    # text of the row is valid UTF-8, without NUL, within its bound, so a lone
    # surrogate never reaches an INSERT. The job file is ASCII JSON: the
    # escapes of non-UTF-8 bytes in cmd, env and cwd survive (R9-4).
    try:
        store.check_row("jobs", row)
        json.dumps(spec)  # ASCII: surrogate escapes of cmd, env and cwd survive
    except (ValueError, UnicodeEncodeError) as e:
        raise UserError(f"bad text in the job: {str(e)[:200]}")
    return {"row": row, "spec": spec, "after": after, "after_any": after_any,
            "notes": notes, "proxy": bool(proxy)}


def deps_of(db, ctx, ids, what, plan_k=None):
    """The dependency list of one job: unique, at most MAX_DEPS, each the
    caller's own job (operators: any, R5-5). In a plan, "@K" names the
    earlier job K of the plan (resolved by insert_job)."""
    out = []
    for d in dict.fromkeys(ids or ()):
        if isinstance(d, str) and d.startswith("@") and plan_k is not None:
            if not re.fullmatch(r"@\d+", d) or int(d[1:]) >= plan_k:
                raise UserError(f"plan job {plan_k + 1}: {what} {d!r} must name an earlier "
                                "job of the plan")
            out.append(d)
            continue
        out.append(bounded(d, 1, 1 << 62, what))
    if len(out) > MAX_DEPS:
        raise UserError(f"--after and --after-any take at most {MAX_DEPS} jobs each")
    for d in out:
        if isinstance(d, str):
            continue
        row = db.execute("SELECT uid FROM jobs WHERE id=?", (d,)).fetchone()
        if not row:
            raise UserError(f"{what}: there is no job {d} (see gq ls -a)")
        if row[0] != ctx.uid and not ctx.admin:  # R5-5: it would pin their rows
            raise UserError(f"{what}: job {d} is not yours; you can wait only for your "
                            "own jobs")
    return out


def ports_of(free_port, cmd):
    """free_port as [[position (int), option], ...] (at most 4), or None. One
    pair [position, option] is taken as a list of one. The position is stored
    as a number: the wrapper inserts at it (R6-7)."""
    if free_port is None:
        return None
    pairs = free_port if free_port and isinstance(free_port[0], list) else [free_port]
    out = []
    for fp in pairs:
        if (not isinstance(fp, list) or len(fp) != 2 or type(fp[0]) is not int or
                not 0 < fp[0] <= len(cmd) or not isinstance(fp[1], str) or
                not re.fullmatch(r"--[a-z_-]{1,62}", fp[1])):
            raise UserError("bad free_port: give [position, --option] pairs")
        out.append([fp[0], fp[1]])
    if len(out) > 4:
        raise UserError("bad free_port: at most 4 options")
    return out or None


# Launcher settings that the wrapper may give a fresh value through the
# environment (R7-3): a free port, or a socket path nobody can guess.
FREE_ENV = ("MASTER_PORT", "PROMETHEUS_PORT", "SHARD_UDS_PATH")


def envs_of(free_env):
    """free_env as a list of names from FREE_ENV, or None."""
    if not free_env:
        return None
    if not isinstance(free_env, list) or any(n not in FREE_ENV for n in free_env):
        raise UserError(f"bad free_env: names from {', '.join(FREE_ENV)}")
    return list(dict.fromkeys(free_env))


def port_free(db, ctx, port):
    """Refuse a port that an active job already has."""
    other = db.execute("SELECT id, uid, name, pubname FROM jobs WHERE port=? AND state "
                       "NOT IN ('DONE','FAILED','CANCELLED')", (port,)).fetchone()
    if other:
        shown = other["name"] if sees_all(db, ctx, other["uid"]) else (
            other["pubname"] or "job")
        raise UserError(f"port {port} is already taken by job #{other['id']} "
                        f"({shown}). Use another one, e.g. --port {port + 1}")


def insert_job(db, ctx, p, created):
    """Insert one prepared job, inside the caller's write transaction. created:
    the ids of the plan's earlier jobs (for "@K")."""
    check_rows(db, ctx.uid)
    if p["row"].get("port") is not None:  # checked again under the lock (R7-D2)
        port_free(db, ctx, p["row"]["port"])
    deps = {f: [created[int(d[1:])] if isinstance(d, str) else d for d in p[f]]
            for f in ("after", "after_any")}
    row = dict(p["row"], after_ok=json.dumps(deps["after"]),
               after_any=json.dumps(deps["after_any"]), seq=0, log="", submit_ts=time.time())
    cols = list(row)
    cur = db.execute(f"INSERT INTO jobs({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                     [row[c] for c in cols])
    jid = cur.lastrowid
    spec = dict(p["spec"])
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", row["name"])[:40].strip("_") or "job"
    base = os.path.join(store.user_base(ctx.uid), "logs", f"{jid}-{slug}")
    spec["log"] = spec["log"] or base + ".log"
    if p["proxy"]:
        spec.update(out=base + ".out", err=base + ".err")
    if len(spec["log"].encode()) > MAX_FIELD:
        raise UserError(f"the log path is longer than {MAX_FIELD} bytes")
    spec_b = make_room(db, ctx.uid, spec)
    store.save_spec(jid, ctx.uid, spec)
    db.execute("UPDATE jobs SET seq=?, log=?, spec_b=? WHERE id=?",
               (jid, spec["log"], spec_b, jid))
    store.event(db, "SUBMIT", jid, by=ctx.user, uid=ctx.uid, name=slug)
    return {"id": jid, "name": row["name"], "log": spec["log"], "notes": p["notes"],
            "out": spec.get("out"), "err": spec.get("err")}


# Rejected plans (R6-2): each costs its number of jobs from a per-user budget
# of PLAN_BURST jobs, refilled at PLAN_RATE jobs per second; a plan is refused
# at once while the budget is empty. A plan that is accepted costs nothing.
PLAN_RATE, PLAN_BURST = 10.0, 2000.0
_plan_budget = {}


def plan_budget(uid, cost=0.0):
    """Take cost from uid's budget of rejected plan jobs; return what is left."""
    now = time.monotonic()
    left, t = _plan_budget.get(uid, (PLAN_BURST, now))
    left = min(PLAN_BURST, left + (now - t) * PLAN_RATE) - cost
    _plan_budget[uid] = (left, now)
    if len(_plan_budget) > 4096:  # forget users whose budget is full again
        for u, (x, tt) in list(_plan_budget.items()):
            if x + (now - tt) * PLAN_RATE >= PLAN_BURST:
                del _plan_budget[u]
    return left


def submit_many(db, ctx, jobs, env=None, umask=0o022, rlimits=None, nice=None):
    """Submit a whole plan in one transaction: all its jobs, or none. The
    queue cap counts the whole plan at once. A job's after/after_any may name
    an earlier job of the same plan as "@K" (K = its index, from 0). env,
    umask, rlimits and nice are the client's, shared by every job. Every job
    is checked, and learns from earlier runs, before the write lock is taken
    (R6-2); a rejected plan costs its jobs from a per-user budget."""
    if plan_budget(ctx.uid) <= 0:
        raise UserError("too many of your plans were refused just now; fix the plan and "
                        f"try again in a minute (at most {int(PLAN_BURST)} refused plan jobs, "
                        f"then {int(PLAN_RATE)} per second)")
    created = []
    try:
        prepared = []
        for k, j in enumerate(jobs):
            j = dict(j)
            if "cmd" not in j or "cwd" not in j:
                raise UserError(f"plan job {k + 1}: cmd and cwd are needed")
            cmd, cwd = j.pop("cmd"), j.pop("cwd")
            try:
                prepared.append(check_job(db, ctx, cmd, env, cwd, umask=umask,
                                          rlimits=rlimits, nice=nice, plan_k=k, **j))
            except UserError as e:
                raise UserError(f"plan job {k + 1}: {e}")
        db.execute("BEGIN IMMEDIATE")
        try:
            check_queued(db, ctx.uid, len(jobs))
            out = []
            for p in prepared:
                res = insert_job(db, ctx, p, created)
                created.append(res["id"])
                out.append(res)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            for jid in created:
                store.drop_spec(jid)
            raise
    except Exception:  # any refused plan costs its budget, not only a UserError (R7-2)
        plan_budget(ctx.uid, max(1, len(jobs) if isinstance(jobs, list) else 1))
        raise
    return out


def short_cmd(cmd):
    """The command for the database (owners' views): at most about 8 KiB.
    The full argv is only in the private job file."""
    text = json.dumps(cmd)
    if len(text) <= 8192:
        return text
    for n, cut in ((40, 200), (20, 60), (10, 20)):  # \uXXXX may take 6 bytes a character
        short = [a if len(a) <= cut else a[:cut] + "\u2026" for a in cmd[:n]]
        if len(cmd) > n:
            short.append(f"\u2026 ({len(cmd) - n} more arguments)")
        text = json.dumps(short)
        if len(text) <= 8192:
            return text
    return text


def limit(db, key, default):
    try:
        return int(store.get_config(db, key, str(default)))
    except ValueError:
        return default


def check_prio(db, ctx, prio):
    top = limit(db, "max_user_prio", MAX_USER_PRIO)
    if prio > top and not ctx.admin:
        raise UserError(f"a priority above {top} needs an operator (group gpuq): it can "
                        "stop other users' jobs. Ask one, or use a priority up to "
                        f"{top} and gq move")


def user_bytes(db, uid):
    """Bytes of the state that uid holds: every stored byte of their rows
    (every column, also the dependency lists, R5-1; bytes, not characters,
    D6-4), 512 bytes of overhead per row, their private job files, and their
    events (R6-3)."""
    def size(table):
        cols = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
        return " + ".join(f"COALESCE(length(CAST({c} AS BLOB)),0)" for c in cols)
    jobs_b = db.execute(f"SELECT COALESCE(SUM({size('jobs')} + 512 + COALESCE(spec_b,0)), 0) "
                        "FROM jobs WHERE uid=?", (uid,)).fetchone()[0]
    events_b = db.execute(f"SELECT COALESCE(SUM({size('events')} + 64), 0) FROM events "
                          "WHERE uid=?", (uid,)).fetchone()[0]
    return jobs_b + events_b


def check_space(db, uid):
    """With little free space on the state folder's file system (under
    GPUQ_MIN_FREE_MB), refuse new jobs of the users who hold more than
    GPUQ_LOW_SPACE_USER_MB of the state: the user who fills it is refused,
    the others go on (their rows are small, and per-user caps bound every
    user's share)."""
    need = int(os.environ.get("GPUQ_MIN_FREE_MB", 1024))
    st = os.statvfs(store.home())
    free = st.f_bavail * st.f_frsize >> 20
    if free >= need:
        return
    mine = user_bytes(db, uid) >> 20
    top = int(os.environ.get("GPUQ_LOW_SPACE_USER_MB", LOW_SPACE_USER_MB))
    if mine >= top:
        raise UserError(f"the gpuq state folder has only {free} MiB free and your jobs hold "
                        f"{mine} MiB of it: cancel or wait for some of your jobs, or ask an "
                        "admin to free space")


def check_rows(db, uid):
    """At most max_rows rows per user, in all states. When a user is at the
    cap, their oldest finished rows make room (cancelled jobs that never
    started first); if all their rows are queued or running, refuse."""
    top = limit(db, "max_rows", sched.MAX_ROWS)
    n = db.execute("SELECT COUNT(*) FROM jobs WHERE uid=?", (uid,)).fetchone()[0]
    if n >= top and sched.trim_rows(db, uid, n - top + 1) < n - top + 1:
        raise UserError(f"you have {n} jobs in gpuq (max_rows={top}) and none of them can "
                        "make room. Wait for some to end")


def check_queued(db, uid, adding=1):
    """At most max_queued (100) jobs per user that have not started yet:
    PENDING (also those waiting for a trigger or a dependency), HELD,
    ADMITTED and STARTING (its command does not run yet, D6-5). Running jobs
    do not count. Call it inside the transaction."""
    top = limit(db, "max_queued", MAX_QUEUED)
    n = queued(db, uid)
    if n + adding > top:
        more = f" and this plan adds {adding}" if adding > 1 else ""
        raise UserError(f"queue full: you have {n} jobs waiting{more} (limit {top}); "
                        "cancel some or wait")


def queued(db, uid):
    """uid's jobs that have not started yet (the queue cap counts them)."""
    return db.execute("SELECT COUNT(*) FROM jobs WHERE uid=? AND state IN "
                      "('PENDING','HELD','ADMITTED','STARTING')", (uid,)).fetchone()[0]


def make_room(db, uid, spec):
    """Keep one user's private job files under max_spec_mb. Files of finished
    jobs (only needed by gq retry) give way when room is needed: first those
    of cancelled jobs that never started, then the oldest. Return the size of
    this spec."""
    size = len(json.dumps(spec)) + 64
    top = limit(db, "max_spec_mb", MAX_SPEC_MB) << 20
    used = db.execute("SELECT COALESCE(SUM(spec_b),0) FROM jobs WHERE uid=?",
                      (uid,)).fetchone()[0]
    if used + size <= top:
        return size
    old = db.execute("SELECT id, spec_b FROM jobs WHERE uid=? AND spec_b>0 AND state IN "
                     "('DONE','FAILED','CANCELLED') ORDER BY start_ts IS NOT NULL, end_ts",
                     (uid,)).fetchall()
    drop = []
    for jid, b in old:
        if used + size <= top:
            break
        drop.append(jid)
        used -= b
    if used + size > top:
        raise UserError(f"your queued jobs' commands and environments take {used >> 20} MiB "
                        f"(max_spec_mb={top >> 20}). Cancel some queued jobs first")
    for jid in drop:
        store.drop_spec(jid)
        db.execute("UPDATE jobs SET spec_b=0 WHERE id=?", (jid,))
    return size


def check_fill(mode, gpus, service, cmd):
    """--fill-mem only for a job alone on its GPU, and only where it can work:
    refuse the rest with the reason."""
    why = ("it works only together with --exclusive" if mode != "reserved" else
           "it works for jobs with one GPU" if gpus != 1 else
           "a server takes its memory by itself when it starts" if service else
           "it does not reach into a Docker container"
           if re.search(r"(^|[\s;&|(/])docker\s+(container\s+)?run\s", " ".join(cmd)) else None)
    if why:
        raise UserError(f"--fill-mem: {why}")


def learned_from(hist):
    if hist["new"]:
        return (f"(first run here with {', '.join(hist['new'])}: the highest peak of this "
                "script and of the others that had it)")
    return f"(peak of {hist['runs']} earlier runs, the most similar)"


def never_fits(db, mem_mb, ngpus, pins, peak=None):
    """Refuse a job that no allowed GPU can ever hold: its memory per GPU is
    above every allowed GPU's size minus the headroom, or it asks for more GPUs
    than are allowed. (Such a job would wait forever.) If the GPUs cannot be
    read now, the scheduler still reports it as "never fits". Return the memory:
    for a learned one, whose measured peak fits, at most what the GPU offers."""
    try:
        gpus = read_gpus_cached(30.0)
    except Exception:  # noqa: BLE001 - no GPU data: the scheduler checks it later
        return mem_mb
    if not gpus:
        return mem_mb
    allowed = [g for g in sched.allowed_gpus(db, gpus) if not pins or g in ints(pins)]
    if len(allowed) < ngpus:
        raise UserError(f"this job can never fit: it asks for {ngpus} GPU(s), and only "
                        f"{len(allowed)} are allowed{' among --gpu-ids ' + pins if pins else ''}"
                        " (see gq gpus)")
    hr = sched.headroom(db, gpus)
    cap = sorted((gpus[g]["total"] - hr.get(g, 0) for g in allowed), reverse=True)
    if peak and peak <= cap[ngpus - 1]:
        return min(mem_mb, cap[ngpus - 1])
    if mem_mb and cap[ngpus - 1] < mem_mb:
        raise UserError(f"this job can never fit: it asks for {store.fmt_mem(mem_mb)} per GPU, "
                        f"and the largest allowed GPU offers {store.fmt_mem(max(cap[0], 0))} "
                        "(its size minus the headroom). Ask for less memory, e.g. "
                        f"--mem {store.fmt_mem(max(cap[ngpus - 1], 0))}")
    return mem_mb


def frac_mem(frac, pins, ngpus):
    """Memory of a server that takes a fraction of each GPU: frac x the largest
    GPU it may get (the server takes that fraction of the GPU it lands on, so
    the smallest would under-reserve on a larger GPU)."""
    gpus = read_gpus_cached()
    sizes = [d["total"] for g, d in gpus.items() if not pins or g in ints(pins)]
    if not sizes:
        raise UserError("no GPU found to size the server's memory fraction")
    if not 0 < frac <= 1:
        raise UserError("the memory fraction must be between 0 and 1")
    return int(math.ceil(frac * max(sizes)))


# ---------------------------------------------------------------- job actions

def get(db, jid):
    r = db.execute("SELECT * FROM jobs WHERE id=?", (int(jid),)).fetchone()
    if not r:
        raise UserError(f"there is no job {jid} (see gq ls -a)")
    return r


def own(db, ctx, jid, admin_ok=False):
    r = get(db, jid)
    if r["uid"] != ctx.uid and not (admin_ok and ctx.admin):
        raise UserError(f"job {jid} belongs to {r['user']}: you can only change your "
                        "own jobs")
    return r


def set_job(db, ctx, id, prio=None, gpu_ids=None, mode=None, est=None, mem=None, cores=None):
    """Change a queued job: every given field, or none if one is refused. A
    running job only accepts a new estimate."""
    r, new = own(db, ctx, id), {}
    if prio is not None:
        new["prio"] = bounded(prio, -MAX_PRIO, MAX_PRIO, "priority")
        check_prio(db, ctx, new["prio"])
    if gpu_ids is not None:
        new["gpu_ids"] = pins = pin_spec(gpu_ids)
        if pins and len(ints(pins)) < r["ngpus"]:
            raise UserError(f"job {id} needs {r['ngpus']} GPUs; give at least that many")
    if mode:
        if mode not in ("shareable", "reserved"):
            raise UserError("mode must be shareable or reserved")
        if r["fill_mem"] and mode != "reserved":
            raise UserError(f"job {id} has --fill-mem, which works only together with --exclusive")
        new["mode"] = mode
    peak = None
    if mem == "auto":
        hist = past.learn(db, r["uid"], r["key"], r["cmd"])
        if "mem_mb" not in hist:
            raise UserError(f"job {id}: no earlier run of this script has a measured memory; "
                            "give a number, e.g. --mem 20G")
        peak = hist["peak_mb"]
        new["mem_mb"], new["learn"] = never_fits(
            db, hist["mem_mb"], r["ngpus"], new.get("gpu_ids", r["gpu_ids"]), peak), 0
    elif mem is not None:
        new["mem_mb"], new["learn"] = mem_of(mem), 0
    if cores is not None:
        new["cores"] = bounded(cores, 0, 1024, "--cores")
    states = QUEUED if new else QUEUED + ("RUNNING",)
    if est:
        new["est_s"] = dur_of(est)
    if not new:
        return {"id": id}
    if "gpu_ids" in new or "mem_mb" in new:
        never_fits(db, new.get("mem_mb", r["mem_mb"]), r["ngpus"], new.get("gpu_ids", r["gpu_ids"]),
                   peak)
    change_queued(db, id, new, states)
    store.event(db, "SET", id, by=ctx.user, uid=ctx.uid, prio=prio, gpu_ids=gpu_ids,
                mode=mode, est=est, mem=mem, cores=cores)
    return {"id": id}


def change_queued(db, id, new, states=QUEUED):
    """Write the new values, only if the job is still in one of states: the
    scheduler may start it at any moment."""
    if not db.execute(f"UPDATE jobs SET {', '.join(k + '=?' for k in new)} WHERE id=? AND "
                      f"state IN ({','.join('?' * len(states))})",
                      (*new.values(), id, *states)).rowcount:
        raise UserError(f"job {id} is {get(db, id)['state']}: only queued jobs can change "
                        "(running jobs are never moved)")


def move(db, ctx, id, before=None, after=None, first=False, last=False):
    """Put a queued job just before or after another queued job, or first or
    last among your own queued jobs. It takes the priority of its new place,
    since priority comes before position. Plain users move their job only
    relative to their own jobs (moving ahead of another user's job is what
    priority and operators do)."""
    r = own(db, ctx, id)
    if first or last:
        mine = db.execute("SELECT * FROM jobs WHERE state IN ('PENDING','HELD') AND uid=? AND "
                          "id!=? ORDER BY prio DESC, seq", (ctx.uid, id)).fetchall()
        at = lambda x: (-x["prio"], x["seq"])  # noqa: E731
        if not mine or (at(r) < at(mine[0]) if first else at(r) > at(mine[-1])):
            return {"id": id}  # it is there already
        before, after = (mine[0]["id"], None) if first else (None, mine[-1]["id"])
    other_id = before if before is not None else after
    if other_id is None:
        raise UserError("give before, after, first or last")
    if int(other_id) == int(id):
        raise UserError(f"job {id} cannot move relative to itself")
    other = get(db, other_id)
    if other["uid"] != ctx.uid and not ctx.admin:
        raise UserError(f"job {other_id} belongs to {other['user']}: you can move your job "
                        "only before or after your own jobs (ask an operator)")
    for x in (r, other):
        if x["state"] not in QUEUED:
            raise UserError(f"job {x['id']} is {x['state']}: only queued jobs can move")
    if r["prio"] != other["prio"]:
        check_prio(db, ctx, other["prio"])
    for _ in range(2):
        q = db.execute("SELECT id, seq FROM jobs WHERE state IN ('PENDING','HELD') AND prio=? "
                       "AND id!=? ORDER BY seq, id", (other["prio"], id)).fetchall()
        i = [x["id"] for x in q].index(other["id"]) + (before is None)  # the place in q
        lo = q[i - 1]["seq"] if i > 0 else q[0]["seq"] - 2
        hi = q[i]["seq"] if i < len(q) else q[-1]["seq"] + 2
        new = (lo + hi) / 2
        if lo < new < hi:
            break
        # Every move halves a gap: after about 45 at one place no number is left
        # between the two. Number these jobs again, in the same order, up to the
        # last one's number (new jobs still come after them).
        db.executemany("UPDATE jobs SET seq=? WHERE id=?",
                       [(q[-1]["seq"] - n, x["id"]) for n, x in enumerate(reversed(q))])
    change_queued(db, id, {"seq": new, "prio": other["prio"]})
    store.event(db, "MOVE", id, by=ctx.user, uid=ctx.uid, before=before, after=after,
                prio=other["prio"] if r["prio"] != other["prio"] else None)
    return {"id": id}


def hold(db, ctx, id, on=True):
    src, dst = ("PENDING", "HELD") if on else ("HELD", "PENDING")
    r = own(db, ctx, id, admin_ok=True)
    if not db.execute("UPDATE jobs SET state=? WHERE id=? AND state=?",
                      (dst, id, src)).rowcount:
        raise UserError(f"job {id} is {r['state']}, not {src}")
    store.event(db, dst, id, by=ctx.user, uid=ctx.uid)
    return {"id": id, "state": dst}


def cancel(db, ctx, id, grace=10.0):
    own(db, ctx, id, admin_ok=True)
    grace = min(max(float(grace), 0.0), 60.0)
    st = sched.cancel(db, id, grace, by=ctx.user, by_uid=ctx.uid)
    if st == "NOT_SENT":
        raise UserError(f"job {id}: the stop signal could not be sent (its processes cannot "
                        "be seen in /proc, or it has just ended): it is not cancelled. "
                        "Try again in a moment; gq doctor checks /proc")
    return {"id": id, "state": st}


def signal(db, ctx, id, sig, whom="leader"):
    """Send a signal to your running job (the gpuq prefix forwards Ctrl-C,
    kill and hangup this way). whom="leader": the command's process only,
    like `kill -SIG $!`; whom="group": its process group, like Ctrl-C at a
    terminal. A queued job is cancelled instead."""
    r = own(db, ctx, id)
    if sig not in sched.SIGNALS:
        raise UserError(f"signal must be one of {', '.join(sched.SIGNALS)}")
    if whom not in ("leader", "group"):
        raise UserError("whom must be leader or group")
    if r["state"] in QUEUED:
        sched.cancel(db, id, 0, by=ctx.user, by_uid=ctx.uid)
        return {"id": id, "state": "CANCELLED"}
    if r["state"] in ("ADMITTED", "STARTING"):
        return {"id": id, "state": r["state"], "sent": False}
    # If it ends now, you did it: it was not killed from outside.
    mark = r["state"] == "RUNNING" and sig in ("INT", "TERM", "HUP", "QUIT", "KILL") and \
        db.execute("UPDATE jobs SET reason=? WHERE id=? AND state='RUNNING' AND reason IS NULL",
                   (sched.SIGNAL_MARK, id)).rowcount
    sent = sched.signal_job(r, sched.SIGNALS[sig], whom)
    if mark and not sent:
        db.execute("UPDATE jobs SET reason=NULL WHERE id=? AND state='RUNNING' AND reason=?",
                   (id, sched.SIGNAL_MARK))
    if sent:
        store.event(db, "SIGNAL", id, by=ctx.user, uid=ctx.uid, sig=sig, to=whom)
    return {"id": id, "state": r["state"], "sent": sent}


def status(db, ctx, id):
    """Small and fast: what the gpuq prefix polls about its own job."""
    r = own(db, ctx, id)
    return {k: r[k] for k in ("id", "state", "reason", "gpus", "cpus", "exit_code", "attempt",
                              "pid", "exitf")}


def requeue(db, ctx, id, grace=10.0):
    """Queue one of your jobs again under the same id: a running one is
    stopped first, a finished one goes back as it is. It starts from zero."""
    r = own(db, ctx, id)
    if r["state"] in QUEUED:
        raise UserError(f"job {id} is queued already" + (
            f" (on hold: gq release {id})" if r["state"] == "HELD" else ""))
    if not store.load_spec(id, ctx.uid):
        raise UserError(f"job {id}: its private command file is gone (kept for 7 days); "
                        "submit it again")
    check_prio(db, ctx, r["prio"])
    if r["state"] in store.TERMINAL:
        db.execute("BEGIN IMMEDIATE")  # the queue cap holds also against parallel calls
        try:
            # a gpuq CMD: its client has gone, so the output is not streamed any more
            sched.back_to_queue(db, id, r["state"], "requeued", proxy=0, relaunched=0)
            check_queued(db, ctx.uid, 0)  # with the jobs after it, which wait again
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        return {"id": id, "state": "PENDING"}
    if r["state"] != "RUNNING":
        raise UserError(f"job {id} is starting now: try again in a moment")
    st = sched.cancel(db, id, min(max(float(grace), 0.0), 60.0), by=ctx.user, by_uid=ctx.uid,
                      again=True)
    if st == "NOT_SENT":
        raise UserError(f"job {id}: the stop signal could not be sent: it runs on")
    return {"id": id, "state": st}


def free(db, ctx, gpus=None, on=True):
    """Close GPUs to your own jobs, or open them again (on=False; no gpus:
    all). Your queued jobs use the other GPUs meanwhile. Return the closed
    GPUs and your jobs that still run there."""
    key = f"free:{ctx.uid}"
    now = set(ints(store.get_config(db, key, "")))
    if gpus or not on:
        ask = set(ints(pin_spec(gpus) or "")) if gpus else now
        new = now | ask if on else now - ask
        if on:
            allowed = set(sched.allowed_gpus(db, read_gpus_cached()))
            if ask - allowed:
                raise UserError(f"there is no GPU {','.join(map(str, sorted(ask - allowed)))} for jobs "
                                f"(there are {','.join(map(str, sorted(allowed)))})")
            if not allowed - new:
                raise UserError("that leaves no GPU to your jobs; to stop your queue: gq hold '*'")
        now = new
        store.set_config(db, key, ",".join(map(str, sorted(now))))
        store.event(db, "FREE", 0, by=ctx.user, uid=ctx.uid, closed=",".join(map(str, sorted(now))) or "none")
    left = [r["id"] for r in db.execute("SELECT id, gpus FROM jobs WHERE uid=? AND state IN "
                                        "('ADMITTED','STARTING','RUNNING') ORDER BY id", (ctx.uid,))
            if now & set(ints(r["gpus"] or ""))]
    return {"closed": sorted(now), "running": left}


def retry(db, ctx, id):
    """Queue a new copy of one of your finished jobs. Return the new id."""
    r = dict(own(db, ctx, id))
    if r["state"] not in store.TERMINAL:
        raise UserError(f"job {id} is {r['state']}: only finished jobs can be retried")
    spec = store.load_spec(id, ctx.uid)
    if not spec:
        raise UserError(f"job {id}: its private command file is gone (kept for 7 days); "
                        "submit it again")
    check_prio(db, ctx, r["prio"])
    check_space(db, ctx.uid)
    db.execute("BEGIN IMMEDIATE")  # the queue cap holds also against parallel calls
    try:
        new = retry_row(db, ctx, id, r, spec)
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return {"id": new}


def retry_row(db, ctx, id, r, spec):
    check_queued(db, ctx.uid)
    check_rows(db, ctx.uid)
    keep = ("uid user name key cmd cwd mem_mb learn ngpus mode require_idle gpu_ids "
            "cores cores_flex prio est_s after_ok after_any when_file when_log "
            "expect service port pubname retry_oom fill_mem").split()
    cur = db.execute(f"INSERT INTO jobs({','.join(keep)}, seq, state, log, submit_ts) "
                     f"VALUES({','.join('?' * len(keep))}, 0, 'PENDING', '', ?)",
                     [0 if k == "mem_mb" and r["learn"] else r[k] for k in keep] + [time.time()])
    new = cur.lastrowid
    for k in ("log", "out", "err"):
        if spec.get(k):
            path = re.sub(r"/\d+-([^/]*)$", rf"/{new}-\1", spec[k])
            # a path you chose (--log) gets the new id too: the copy never
            # writes into the first job's log. The id of an earlier copy is
            # replaced, not added to: the path does not grow (D6-3).
            if path == spec[k]:
                path = re.sub(rf"\.{int(id)}$", "", spec[k]) + f".{new}"
            spec[k] = path
    spec.pop("uid", None)
    spec = checked_spec(spec)  # the copy goes through the request schema (D6-3)
    spec_b = make_room(db, ctx.uid, spec)
    store.save_spec(new, ctx.uid, spec)
    db.execute("UPDATE jobs SET seq=?, log=?, spec_b=? WHERE id=?",
               (new, spec["log"], spec_b, new))
    store.event(db, "RESUBMIT", new, by=ctx.user, uid=ctx.uid, of=id)
    return new


def checked_spec(spec):
    """A stored job spec checked again with the request schema's types and
    bounds (gq retry copies one, D6-3). Raise UserError."""
    from . import schema
    T = schema.JOB
    checks = {"cmd": T["cmd"], "env": schema.Env, "cwd": T["cwd"], "log": T["log"],
              "out": T["log"], "err": T["log"], "expect": T["expect"],
              "umask": schema.COMMON["umask"], "rlimits": schema.Rlimits,
              "nice": schema.COMMON["nice"], "threads": T["threads"],
              "set": schema.List(schema.Str(schema.MAX_PATH), schema.MAX_ENV),
              "free_port": T["free_port"], "free_env": T["free_env"]}
    out = {}
    for k, v in spec.items():
        if k not in checks:
            raise UserError(f"retry: the stored job has an unknown field {k!r}; submit it again")
        out[k] = None if v is None else checks[k](v, f"retry: {k}")
    out["free_port"] = ports_of(out.get("free_port"), out["cmd"])
    out["free_env"] = envs_of(out.get("free_env"))
    return out


# ---------------------------------------------------------------- settings

def cpus_of(spec, what):
    try:
        cpus = store.parse_cpus(spec)
    except ValueError:
        raise UserError(f"{what}: bad core list {spec!r}; use e.g. 48-191 or 48-55,60 "
                        "(a range goes from low to high)")
    if any(not 0 <= c < 4096 for c in cpus):
        raise UserError(f"{what}: cores must be between 0 and 4095")
    return cpus


CAPS = {"max_queued": (MAX_QUEUED, 1, 1 << 20), "max_spec_mb": (MAX_SPEC_MB, 1, 1 << 20),
        "max_user_prio": (MAX_USER_PRIO, -MAX_PRIO, MAX_PRIO),
        "max_rows": (sched.MAX_ROWS, 10, 1 << 20),
        "max_events": (store.EVENTS_PER_UID, 100, 1 << 20)}


def set_config(db, ctx, gpus=None, cores=None, reserve=None, headroom=None, details=None,
               caps=None):
    """Shared settings. Who changed what is kept in the event log.
    details: 'owner' (default) or 'all' = everyone sees every job's command,
    folder and log path. All values are checked before any is stored."""
    if not ctx.admin:
        raise UserError("only root or members of the operators group may change the "
                        "shared GPU set and core pool")
    if cores is not None or reserve is not None:
        new_cores = store.get_config(db, "cores", "") if cores is None else cores
        new_cores = "" if new_cores == "all" else new_cores
        base = cpus_of(new_cores, "cores") if new_cores else set(os.sched_getaffinity(0))
        res = cpus_of(store.get_config(db, "core_reserve", "") if reserve is None else reserve,
                      "reserve")
        spec = store.get_config(db, "daemon_core", "none")
        left = base - res - ({max(base)} if spec == "auto" and base else set())
        if spec not in ("auto", "none") and spec.isdigit():
            left.discard(int(spec))
        if not left:
            raise UserError("no core would be left for jobs (the pool minus the reserved "
                            "cores and the daemon's core is empty)")
    if headroom is not None:
        try:
            sched.parse_headroom(headroom, [0])
        except ValueError:
            raise UserError(f"bad headroom {headroom!r}: use 2G, or 1=4G,2=1G")
    if details is not None and details not in ("owner", "all"):
        raise UserError("details must be owner or all")
    caps = dict(caps or {})
    for k, v in caps.items():
        if k not in CAPS:
            raise UserError(f"unknown cap {k!r}: use {', '.join(CAPS)}")
        caps[k] = bounded(v, CAPS[k][1], CAPS[k][2], k)
    if gpus is not None:
        spec = "all" if gpus in ("all", "") else pin_spec(gpus)
        store.set_config(db, "gpus", spec)
        store.event(db, "CONFIG", 0, by=ctx.user, uid=ctx.uid, gpus=spec)
    if cores is not None:
        store.set_config(db, "cores", "" if cores == "all" else cores)
        store.event(db, "CONFIG", 0, by=ctx.user, uid=ctx.uid, cores=cores)
    if reserve is not None:
        store.set_config(db, "core_reserve", reserve)
        store.event(db, "CONFIG", 0, by=ctx.user, uid=ctx.uid, reserve=reserve or "none")
    if headroom is not None:
        store.set_config(db, "headroom", headroom)
        store.event(db, "CONFIG", 0, by=ctx.user, uid=ctx.uid, headroom=headroom or "none")
    if details is not None:
        store.set_config(db, "details", details)
        store.event(db, "CONFIG", 0, by=ctx.user, uid=ctx.uid, details=details)
    for k, v in caps.items():
        store.set_config(db, k, str(v))
        store.event(db, "CONFIG", 0, by=ctx.user, uid=ctx.uid, **{k: v})
    return config(db, ctx)


def config(db, ctx):
    g = lambda k, d="": store.get_config(db, k, d)  # noqa: E731
    return dict(gpus=g("gpus", "all"), cores=g("cores") or "all", reserve=g("core_reserve"),
                headroom=g("headroom"), usable_cores=len(sched.cpu_pool(db)),
                daemon_core=sched.daemon_core(db), details=g("details", "owner"),
                caps={k: limit(db, k, d) for k, (d, _, _) in CAPS.items()})


def whoami(db, ctx):
    return {"uid": ctx.uid, "user": ctx.user, "admin": ctx.admin,
            "mode": "system" if store.system_mode() else "private"}


# ---------------------------------------------------------------- views

_GPU_CACHE = {"t": 0.0, "v": None}


def read_gpus_cached(max_age=1.0):
    if time.time() - _GPU_CACHE["t"] > max_age:
        _GPU_CACHE["v"], _GPU_CACHE["t"] = gpu.read_gpus(), time.time()
    return _GPU_CACHE["v"]


PUBLIC = ("id", "uid", "user", "name", "state", "prio", "seq", "mode", "require_idle",
          "ngpus", "gpus", "gpu_ids", "mem_mb", "peak_mb", "learn", "cores", "cores_flex",
          "cpus", "submit_ts", "admit_ts", "start_ts", "end_ts", "est_s", "service",
          "attempt", "after_ok", "after_any", "exit_code", "reason", "trig_ok")
SAFE_REASON = re.compile(r"(wait: [\w -]+|trigger: (file|log)|dependency \d+ failed|exit -?\d+"
                         r"( \(OOM after retry\))?|retry after OOM|cancelled|held|"
                         r"never fits on allowed GPUs|over estimate|exit 0 but expected output missing|"
                         r"wait: system busy \(cannot start a process now\)|"
                         r"not in the forecast \(more than \d+ jobs ahead\))$")


def sees_all(db, ctx, uid):
    return uid == ctx.uid or ctx.admin or store.get_config(db, "details", "owner") == "all"


def job_dict(r, db=None, ctx=None):
    """A job for display. Other users' jobs (unless the caller is an admin, or
    the admin set details=all) show only the public fields: no command,
    folder, files, process ids or free-text reasons."""
    d = dict(r)
    d["after_ok"], d["after_any"] = store.jlist(d["after_ok"]), store.jlist(d["after_any"])
    d["learning"] = bool(sched.learning(r))
    if ctx is not None and not sees_all(db, ctx, d["uid"]):
        pub = d.get("pubname") or "job"
        d = {k: d.get(k) for k in PUBLIC + ("learning",)}
        d["name"] = pub
        if d["reason"] and not SAFE_REASON.match(d["reason"]):
            d["reason"] = "failed" if d["state"] == "FAILED" else "(details hidden)"
        d["cmd"], d["hidden"] = [], True
    else:
        try:
            d["cmd"] = json.loads(d["cmd"])
        except (TypeError, ValueError):
            d["cmd"] = []
        d["hidden"] = False
    for k in ("prio", "mem_mb", "ngpus", "cores", "attempt", "id", "uid"):
        d[k] = int(d[k]) if isinstance(d.get(k), (int, float)) else 0
    for k in ("state", "user", "name", "mode"):
        d[k] = str(d.get(k) or "")
    d["mine"] = ctx is None or d["uid"] == ctx.uid
    return d


def bar_view(b, db, ctx):
    if not sees_all(db, ctx, b["uid"]):
        b = dict(b, trigger=bool(b.get("trigger")), name=b.get("pubname") or "job")
        if b.get("reason") and not SAFE_REASON.match(b["reason"]):
            b["reason"] = "(details hidden)"
    return b


VIEW_FINISHED = 1000  # finished rows a view reads at most


def snapshot(db, ctx, days=2.0, finished=VIEW_FINISHED, cancelled=True):
    """Everything a view needs: GPUs, jobs, forecast bars, settings. finished:
    how many finished jobs at most (the newest, with the cancelled ones or
    without; "ended" counts all of them): a view that shows none does not pay
    for a thousand."""
    from . import gantt
    gpus = read_gpus_cached()
    now = time.time()
    pool, running, cpool = sched.live_pool(db, gpus)
    try:  # the forecast is optional: a failure shows no bars, never no snapshot
        bars, foreign = gantt.forecast(db, gpus, now, finished=finished)
    except Exception as e:  # noqa: BLE001
        gpu.warn(f"forecast left out of the snapshot: {e!r}")
        bars = []
    hr = sched.headroom(db, gpus)
    allowed = sched.allowed_gpus(db, gpus)
    run_by_id = {j["id"]: j for j in running}
    cards = []
    for g, d in sorted(gpus.items()):
        try:  # one GPU never fails the snapshot (R8)
            ours = [j for j in running if g in ints(j["gpus"] or "")]
            ours_used = sum(j["used"].get(g, 0) for j in ours)
            fused = sum(m for _, m in pool.foreign[g])
            cards.append(dict(
                index=g, total=d["total"], free=d["free"], util=d.get("util", 0),
                allowed=g in allowed, headroom=hr.get(g, 0), ours_used=ours_used,
                foreign_used=fused,
                reserved=max(0, d["free"] - hr.get(g, 0) - pool.avail[g]),
                avail=max(0, pool.avail[g]), jobs=[j["id"] for j in ours],
                reserved_by=[j["id"] for j in ours if j["mode"] == "reserved"],
                foreign=[dict(pid=p, mem=m, **gpu.proc_owner(p)) for p, m in pool.foreign[g]]))
        except Exception as e:  # noqa: BLE001
            gpu.warn(f"GPU {g} left out of the snapshot: {e!r}")
    jobs = []
    days = min(max(float(days), 0.0), 30.0)
    since = now - days * 86400
    for r in sorted(view_rows(db, since, finished, cancelled), key=lambda r: r["id"]):
        try:  # one row never fails the snapshot (R8)
            d = job_dict(r, db, ctx)
            if r["id"] in run_by_id:
                d["used"] = run_by_id[r["id"]]["used"]
            jobs.append(d)
        except Exception as e:  # noqa: BLE001
            gpu.warn(f"job {r['id']} left out of the snapshot: {e!r}")
    used_cores = set().union(*(store.parse_cpus(j["cpus"] or "") for j in running))
    return dict(now=now, me=whoami(db, ctx), config=config(db, ctx), gpus=cards, jobs=jobs,
                closed=sorted(sched.closed_gpus(db).get(ctx.uid, ())),
                bars=[bar_view(b, db, ctx) for b in bars],
                ended=dict(
                    count=db.execute("SELECT COUNT(*) FROM jobs WHERE end_ts > ?",
                                     (since,)).fetchone()[0],
                    failed_today=db.execute(
                        "SELECT COUNT(*) FROM jobs WHERE end_ts > ? AND state='FAILED' AND "
                        "uid=?", (now - 86400, ctx.uid)).fetchone()[0]),
                cores=dict(pool=len(cpool), used=len(used_cores & cpool),
                           free=len(cpool - used_cores)))


def view_rows(db, since, finished=VIEW_FINISHED, cancelled=True):
    """Rows for a view, read through indexes only (state, end_ts), never by a
    scan of the whole table: the live rows (bounded by max_queued per user)
    and the most recent finished ones that ended after `since`."""
    live = db.execute("SELECT * FROM jobs WHERE state IN ('PENDING','HELD','ADMITTED',"
                      "'STARTING','RUNNING')").fetchall()
    done = db.execute("SELECT * FROM jobs WHERE end_ts > ? "
                      + ("" if cancelled else "AND state!='CANCELLED' ")
                      + "ORDER BY end_ts DESC LIMIT ?", (since, finished)).fetchall()
    seen, out = set(), []
    for r in live + done:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def jobs(db, ctx, all=False, ids=None):
    """gq ls: queued, running and recent jobs (all=True: the last 5000 too);
    ids: these jobs only (gq wait)."""
    if ids is not None:
        rows = db.execute(f"SELECT * FROM jobs WHERE id IN ({','.join('?' * len(ids))}) "
                          "ORDER BY id", ids).fetchall()
    elif all:
        rows = db.execute("SELECT * FROM (SELECT * FROM jobs ORDER BY id DESC LIMIT 5000) "
                          "ORDER BY prio DESC, seq").fetchall()
    else:
        rows = sorted(view_rows(db, time.time() - 3600), key=lambda r: (-r["prio"], r["seq"]))
    return [job_dict(r, db, ctx) for r in rows]


def job_detail(db, ctx, id):
    r = get(db, id)
    d = job_dict(r, db, ctx)
    d["events"] = (store.events_text(db, job=int(id), n=50) if not d["hidden"] else [])
    if not d["hidden"]:
        spec = store.load_spec(int(id), r["uid"]) or {}
        d["out"], d["err"] = spec.get("out"), spec.get("err")
    return d


def events(db, ctx, n=30):
    """The event log: everything for admins, else your jobs and setting changes."""
    n = bounded(n, 1, 10000, "n")
    if ctx.admin or store.get_config(db, "details", "owner") == "all":
        return store.events_text(db, n=n)
    return store.events_text(db, n=n, uid=ctx.uid)
