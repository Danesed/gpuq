"""The resource limits of /etc/security/limits.conf (and limits.d/*.conf), as
pam_limits would set them at a login of that user. The daemon does not open a
PAM session, so it reads these files itself (as root; they are root's files)
and the job's wrapper sets the limits before it drops to the user.

Rules, from limits.conf(5) and pam_limits(8):
- Files: limits.conf, then limits.d/*.conf in C-locale order, as if they were
  one file. A single file given by GPUQ_LIMITS_CONF replaces them (like the
  module's conf= option).
- Line: <domain> <type> <item> <value>; '#' starts a comment.
- Domains: user name, @group, '*', uid range min:max / :uid / min:, gid range
  @min:max / @:gid / @min:. '%' (maxlogins only) is ignored.
- "Individual limits have priority over group limits": a user name or an exact
  uid beats groups and ranges, which beat '*'. At the same level a later line
  wins. Group and '*' lines are not applied to root.
- Types: soft, hard, '-' (both). Values: a number, or -1 / unlimited / infinity
  (for nofile: /proc/sys/fs/nr_open).
- Units: KB for core, data, fsize, memlock, rss, stack, as; minutes for cpu;
  nice is 20 - value. "priority" is the nice value of the login's processes
  (-20..19): the wrapper sets it, as pam_limits does. Other items that are
  not rlimits (maxlogins, maxsyslogins, nonewprivs, chroot) are ignored.
"""
import glob
import os
import resource
import sys
import time

INF = resource.RLIM_INFINITY
ITEMS = {"core": "RLIMIT_CORE", "data": "RLIMIT_DATA", "fsize": "RLIMIT_FSIZE",
         "memlock": "RLIMIT_MEMLOCK", "nofile": "RLIMIT_NOFILE", "rss": "RLIMIT_RSS",
         "stack": "RLIMIT_STACK", "cpu": "RLIMIT_CPU", "nproc": "RLIMIT_NPROC",
         "as": "RLIMIT_AS", "locks": "RLIMIT_LOCKS", "sigpending": "RLIMIT_SIGPENDING",
         "msgqueue": "RLIMIT_MSGQUEUE", "nice": "RLIMIT_NICE", "rtprio": "RLIMIT_RTPRIO"}
KB = {"core", "data", "fsize", "memlock", "rss", "stack", "as"}
USER, GROUP, ALL = 0, 1, 2  # priority: lower wins
# Items of limits.conf that are not rlimits: valid, but not ours to apply.
OTHER = {"maxlogins", "maxsyslogins", "nonewprivs", "chroot"}
PRIORITY = "priority"
CACHE = {}   # "key": (path, mtime, size) of each file, "rules": parsed rules
GROUPS = {}  # group name -> gid (or None), cleared with CACHE and every 5 min


def warn(text):
    print(f"[gpuq] limits: {text}", file=sys.stderr, flush=True)


def files():
    one = os.environ.get("GPUQ_LIMITS_CONF")
    if one:
        return [one]
    return ["/etc/security/limits.conf"] + sorted(glob.glob("/etc/security/limits.d/*.conf"))


def parse_text(text, path="limits.conf"):
    """Lines -> [(domain, type, item, value)]. A bad line is skipped with a
    warning (pam_limits also skips it); it never stops the other lines."""
    out = []
    for n, raw in enumerate(text.splitlines(), 1):
        ln = raw.split("#", 1)[0].split()
        if not ln:
            continue
        if len(ln) == 4 and ln[1] in ("soft", "hard", "-") and ln[2] in OTHER:
            continue
        if (len(ln) == 4 and ln[1] in ("soft", "hard", "-")
                and (ln[2] in ITEMS or ln[2] == PRIORITY)
                and value(ln[2], ln[3], 1) is not None):
            out.append(tuple(ln))
        else:
            warn(f"{path} line {n}: skipped, not '<domain> soft|hard|- <item> <value>': "
                 f"{raw.strip()[:80]!r}")
    return out


def read_rules():
    """The rules of all files, read again only when a file changes (its
    modification time or size). Files are read as bytes (any encoding: like
    pam_limits). A file that cannot be read is reported, never silent."""
    paths, key = files(), []
    for path in paths:
        try:
            st = os.stat(path)
            key.append((path, st.st_mtime_ns, st.st_size))
        except OSError:
            key.append((path, None, None))
    key = tuple(key)
    if CACHE.get("key") == key:
        return CACHE["rules"]
    rules = []
    for path, mtime, _ in key:
        try:
            with open(path, "rb") as f:
                rules += parse_text(f.read(1 << 20).decode("latin-1"), path)
        except FileNotFoundError:
            if path != "/etc/security/limits.conf" or os.environ.get("GPUQ_LIMITS_CONF"):
                warn(f"{path}: not found")
        except OSError as e:
            warn(f"{path}: cannot be read ({e.strerror or e}); its limits are not applied")
    CACHE.update(key=key, rules=rules)
    GROUPS.clear()
    return rules


def gid_of(name):
    """gid of a group name, cached (a slow NSS backend must not stall the loop)."""
    now = time.monotonic()
    if now - GROUPS.get("", now) > 300:
        GROUPS.clear()
    GROUPS.setdefault("", now)
    if name not in GROUPS:
        import grp
        try:
            GROUPS[name] = grp.getgrnam(name).gr_gid
        except KeyError:
            GROUPS[name] = None
    return GROUPS[name]


def _range(text):
    lo, _, hi = text.partition(":")
    lo = int(lo) if lo else None
    hi = int(hi) if hi else None
    if lo is None:
        return hi, hi           # ':123' = exactly 123
    return lo, hi               # 'min:' = min and above


def level(domain, user, uid, gid, groups):
    """The priority of a domain for this user, or None if it does not apply."""
    try:
        if domain == user:
            return USER
        if domain.startswith("%"):
            return None
        if domain == "*":
            return None if uid == 0 else ALL
        if domain.startswith("@"):
            if uid == 0:
                return None
            name = domain[1:]
            if ":" in name:
                lo, hi = _range(name)
                if domain[1] == ":":                      # exact gid: all groups count
                    return GROUP if hi in groups else None
                return GROUP if gid >= lo and (hi is None or gid <= hi) else None
            g = gid_of(name)
            return GROUP if g is not None and g in groups else None
        if ":" in domain:
            lo, hi = _range(domain)
            if domain.startswith(":"):
                return USER if uid == hi else None
            ok = uid >= lo and (hi is None or uid <= hi)
            return GROUP if ok and uid != 0 else None
    except ValueError:
        return None
    return None


def value(item, text, nr_open):
    if item == PRIORITY:
        try:
            return max(-20, min(19, int(text)))
        except ValueError:
            return None
    if text.lower() in ("-1", "unlimited", "infinity"):
        if item in ("nice",):
            return None
        return nr_open if item == "nofile" else INF
    try:
        v = int(text)
    except ValueError:
        return None
    if item in KB:
        return v * 1024
    if item == "cpu":
        return v * 60
    if item == "nice":
        return max(0, min(40, 20 - v))
    return v if v >= 0 else None


def for_user(rules, user, uid, gid, groups, nr_open=None):
    """{item: (soft, hard)} for this user; a side that no line sets is None
    and is kept as it is (see wrap.apply_limits)."""
    if nr_open is None:
        try:
            from . import osread
            nr_open = int(osread.read_bytes("/proc/sys/fs/nr_open"))
        except (OSError, ValueError):
            nr_open = 1048576
    best = {}  # (item, side) -> (level, value)
    for domain, typ, item, val in rules:
        lv = level(domain, user, uid, gid, set(groups))
        v = value(item, val, nr_open)
        if lv is None or v is None:
            continue
        for side in (("soft", "hard") if typ == "-" else (typ,)):
            old = best.get((item, side))
            if old is None or lv <= old[0]:
                best[(item, side)] = (lv, v)
    out = {}
    for (item, side), (_, v) in best.items():
        soft, hard = out.get(item, (None, None))
        out[item] = (v, hard) if side == "soft" else (soft, v)
    return out
