"""One schema for every request (round 5): each operation lists its
fields; each field has a type and a maximum length or count; each request
has a maximum total size. Unknown fields are refused. Id lists lose their
duplicates. The same check runs for a request to the system daemon and for a
call in private mode, before any operation sees the data."""
import json
import math

from . import ops

KIB = 1024
MAX_PATH = 4096            # bytes of a path or other text field (PATH_MAX)
MAX_ARG = 128 * KIB        # bytes of one argument (Linux MAX_ARG_STRLEN)
MAX_ARGS = 4096            # arguments of one command
MAX_ENV = 4096             # variables of one environment
MAX_DEPS = 64              # ids in --after, and in --after-any
MAX_PLAN = 1000            # jobs in one plan (the queue cap is checked as well)
MAX_SUBMIT = 256 * KIB     # total size of one submit (its command and environment)
MAX_PLAN_BYTES = 1024 * KIB
MAX_OTHER = 64 * KIB       # total size of any other request


class Bad(ops.UserError):
    pass


# ---------------------------------------------------------------- field types
# Each type is a function (value, what) -> value (maybe normalised); None is
# always allowed for an optional field and means "not given".

def Int(lo, hi):
    def check(v, what):
        if type(v) is not int or not lo <= v <= hi:
            raise Bad(f"{what} must be a whole number from {lo} to {hi}")
        return v
    return check


def Num(lo, hi):
    def check(v, what):
        if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
            raise Bad(f"{what} must be a number from {lo} to {hi}")
        return v
    return check


def Bool(v, what):
    if type(v) is not bool:
        raise Bad(f"{what} must be true or false")
    return v


def Str(n):
    def check(v, what):
        try:  # strict UTF-8: a lone surrogate is refused (R7-2)
            ok = isinstance(v, str) and "\0" not in v and len(v.encode("utf-8")) <= n
        except UnicodeEncodeError:
            ok = False
        if not ok:
            raise Bad(f"{what} must be valid UTF-8 text of at most {n} bytes, without NUL")
        return v
    return check


def OsStr(n):
    """Text that the OS takes as bytes: argv, environment values, the folder
    (R9-4: gpuq takes what the shell takes). Bytes that are not
    UTF-8 arrive as surrogate escapes (PEP 383) and are carried as they are,
    to execve and chdir. The bound is on the byte length."""
    def check(v, what):
        try:
            ok = (isinstance(v, str) and "\0" not in v
                  and len(v.encode("utf-8", "surrogateescape")) <= n)
        except UnicodeEncodeError:  # a surrogate that no byte gives
            ok = False
        if not ok:
            raise Bad(f"{what} must be text or file-system bytes of at most {n} bytes, "
                      "without NUL")
        return v
    return check


def List(item, n, dedupe=False):
    def check(v, what):
        if not isinstance(v, list) or len(v) > n:
            raise Bad(f"{what} must be a list of at most {n} items")
        out = [item(x, what) for x in v]
        if dedupe:
            seen, uniq = set(), []
            for x in out:
                if x not in seen:
                    seen.add(x)
                    uniq.append(x)
            out = uniq
        return out
    return check


def Env(v, what):
    if not isinstance(v, dict) or len(v) > MAX_ENV:
        raise Bad(f"{what} must be a mapping of at most {MAX_ENV} variables")
    for k, x in v.items():
        Str(MAX_PATH)(k, f"{what} name")
        OsStr(MAX_ARG)(x, f"{what} value of {k[:40]}")
    return v


def Either(*types):
    def check(v, what):
        errors = []
        for t in types:
            try:
                return t(v, what)
            except Bad as e:
                errors.append(str(e))
        raise Bad(" or ".join(errors))
    return check


def Rlimits(v, what):
    if not isinstance(v, dict) or len(v) > 32:
        raise Bad(f"{what} must be a mapping of at most 32 limits")
    for k, x in v.items():
        Str(32)(k, f"{what} name")
        List(Int(-1, (1 << 63) - 1), 2)(x, f"{what} {k[:32]}")
    return v


def Caps(v, what):
    if not isinstance(v, dict) or set(v) - set(ops.CAPS):
        raise Bad(f"{what} must be a mapping of {', '.join(sorted(ops.CAPS))}")
    for k, x in v.items():
        Int(-(1 << 62), 1 << 62)(x, f"{what} {k}")
    return v


def PortAt(v, what):
    """[position, option]: a whole number, then text (R6-7: the position is
    never text)."""
    if not isinstance(v, list) or len(v) != 2:
        raise Bad(f"{what} must be [position, option]")
    return [Int(1, MAX_ARGS)(v[0], f"{what} position"), Str(64)(v[1], f"{what} option")]


ID = Int(1, (1 << 62))
TEXT = Str(MAX_PATH)
SHORT = Str(64)
DEP = Either(ID, Str(16))    # an id, or "@k" for job k of the same plan (submit_many)
SIZE = Either(Str(32), Num(0, 1 << 60))

JOB = {  # the per-job fields of submit (and of each job of submit_many)
    "cmd": List(OsStr(MAX_ARG), MAX_ARGS), "cwd": OsStr(MAX_PATH), "mem": SIZE, "gpus": Int(1, 64),
    "gpu_ids": Either(Str(256), List(Int(0, 1023), 64, dedupe=True)), "mode": SHORT,
    "require_idle": Bool, "cores": Int(0, 1024), "cores_flex": Bool,
    "prio": Int(-1000, 1000), "after": List(DEP, MAX_DEPS, dedupe=True),
    "after_any": List(DEP, MAX_DEPS, dedupe=True), "when_file": TEXT, "when_log": TEXT,
    "expect": TEXT, "est": SIZE, "name": TEXT, "log": TEXT, "hold": Bool, "env_set": Env,
    "mem_frac": Num(0, 1), "service": Bool, "port": Int(1, 65535), "proxy": Bool,
    "free_port": Either(PortAt, List(PortAt, 4)), "free_env": List(Str(32), 4, dedupe=True),
    "threads": Bool,
    "retry_oom": Bool, "fill_mem": Bool,
}
COMMON = {"env": Env, "umask": Int(0, 0o777), "rlimits": Rlimits, "nice": Int(-20, 19)}


def Jobs(v, what):
    if not isinstance(v, list) or not v or len(v) > MAX_PLAN:
        raise Bad(f"{what} must be a list of 1 to {MAX_PLAN} jobs")
    return [fields(JOB, x, f"{what}[{k}]") for k, x in enumerate(v)]


OPS = {
    "submit": (dict(JOB, **COMMON), MAX_SUBMIT),
    "submit_many": (dict(COMMON, jobs=Jobs), MAX_PLAN_BYTES),
    "set_job": ({"id": ID, "prio": Int(-1000, 1000),
                 "gpu_ids": Either(Str(256), List(Int(0, 1023), 64, dedupe=True)),
                 "mode": SHORT, "est": SIZE, "mem": SIZE, "cores": Int(0, 1024)}, MAX_OTHER),
    "move": ({"id": ID, "before": ID, "after": ID, "first": Bool, "last": Bool}, MAX_OTHER),
    "hold": ({"id": ID, "on": Bool}, MAX_OTHER),
    "cancel": ({"id": ID, "grace": Num(0, 60)}, MAX_OTHER),
    "retry": ({"id": ID}, MAX_OTHER),
    "requeue": ({"id": ID, "grace": Num(0, 60)}, MAX_OTHER),
    "free": ({"gpus": Str(256), "on": Bool}, MAX_OTHER),
    "signal": ({"id": ID, "sig": SHORT, "whom": SHORT}, MAX_OTHER),
    "status": ({"id": ID}, MAX_OTHER),
    "set_config": ({"gpus": Str(256), "cores": Str(1024), "reserve": Str(1024),
                    "headroom": Str(256), "details": SHORT, "caps": Caps}, MAX_OTHER),
    "config": ({}, MAX_OTHER), "whoami": ({}, MAX_OTHER),
    "snapshot": ({"days": Num(0, 366), "finished": Int(0, 1000), "cancelled": Bool}, MAX_OTHER), "jobs": ({"all": Bool,
              "ids": List(ID, 1000, dedupe=True)}, MAX_OTHER),
    "job_detail": ({"id": ID}, MAX_OTHER), "events": ({"n": Int(1, 10000)}, MAX_OTHER),
}


def fields(spec, args, what):
    if not isinstance(args, dict):
        raise Bad(f"{what}: the arguments must be a mapping")
    extra = set(args) - set(spec)
    if extra:
        raise Bad(f"{what}: unknown arguments {sorted(map(str, extra))[:10]}")
    return {k: (None if v is None else spec[k](v, f"{what}: {k}")) for k, v in args.items()}


def validate(op, args):
    """Check one request. Return the arguments to pass to ops (id lists
    without duplicates). Raise ops.UserError with a plain message."""
    if op not in OPS:
        raise Bad(f"unknown operation {op!r}")
    spec, top = OPS[op]
    size = len(json.dumps(args, separators=(",", ":")).encode()) if isinstance(args, dict) else 0
    if size > top:
        raise Bad(f"{op}: the request takes {size >> 10} KiB; the limit is {top >> 10} KiB. "
                  "Put large data in a file and pass its path")
    return {k: v for k, v in fields(spec, args, op).items() if v is not None}
