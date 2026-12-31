"""State on disk: SQLite database (jobs, config, events), paths, users, units.

System mode (several users): the root daemon keeps its state in /var/lib/gpuq
(GPUQ_HOME, mode 0700). Users reach it only through the socket.
Private mode (one user, no root): the state is in ~/.gpuq (or GPUQ_HOME). It
must be owned by the user and closed to everybody else (0700). gpuq refuses
a state folder that other users can write.
"""
import getpass
import hashlib
import json
import os
import pwd
import re
import sqlite3
import stat
import time
import unicodedata

TERMINAL = ("DONE", "FAILED", "CANCELLED")
ACTIVE = ("ADMITTED", "STARTING", "RUNNING")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  uid INTEGER NOT NULL, user TEXT NOT NULL,
  name TEXT NOT NULL, key TEXT, cmd TEXT NOT NULL, cwd TEXT NOT NULL,
  mem_mb INTEGER NOT NULL, learn INTEGER NOT NULL DEFAULT 0, ngpus INTEGER NOT NULL,
  mode TEXT NOT NULL DEFAULT 'shareable', require_idle INTEGER NOT NULL DEFAULT 0,
  gpu_ids TEXT, cores INTEGER NOT NULL DEFAULT 4, cores_flex INTEGER NOT NULL DEFAULT 0,
  prio INTEGER NOT NULL, seq REAL NOT NULL,
  state TEXT NOT NULL, est_s REAL,
  after_ok TEXT NOT NULL, after_any TEXT NOT NULL, when_file TEXT, when_log TEXT,
  trig_ok INTEGER NOT NULL DEFAULT 0, expect TEXT, log TEXT NOT NULL,
  submit_ts REAL NOT NULL, admit_ts REAL, start_ts REAL, end_ts REAL,
  gpus TEXT, cpus TEXT, pid INTEGER, pgid INTEGER, pstart TEXT, exitf TEXT,
  attempt INTEGER NOT NULL DEFAULT 0, avoid TEXT NOT NULL DEFAULT '',
  peak_mb INTEGER, cpu_s REAL, exit_code INTEGER, reason TEXT,
  service INTEGER NOT NULL DEFAULT 0, port INTEGER, proxy INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);
CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(
  n INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL,
  job INTEGER, user TEXT NOT NULL, detail TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_job ON events(job);
CREATE INDEX IF NOT EXISTS jobs_uid ON jobs(uid, state);
CREATE INDEX IF NOT EXISTS jobs_end ON jobs(end_ts);
CREATE TABLE IF NOT EXISTS barriers(uid INTEGER NOT NULL, key TEXT NOT NULL, start REAL NOT NULL,
  PRIMARY KEY(uid, key));
CREATE INDEX IF NOT EXISTS jobs_learn ON jobs(uid, key, state);
"""

# The bound of every stored column (R6-2): text and blob columns in bytes,
# number columns by type ("num": an integer, a real or NULL, nothing else).
# connect() puts one trigger per column and table on the database, so a write
# over the bound is refused by SQLite itself, whatever code path makes it. The
# code cuts or refuses long values before they get here (clip, ops.submit).
B = 4096  # PATH_MAX: paths and other text fields
BOUNDS = {
    "jobs": {
        "user": 256, "name": 512, "key": 255, "cmd": 8192, "cwd": B, "mode": 16,
        "gpu_ids": 1024, "state": 16, "after_ok": 2048, "after_any": 2048,
        "when_file": B, "when_log": B, "expect": B, "log": B, "gpus": 1024, "cpus": 8192,
        "pstart": 64, "exitf": B, "avoid": 1024, "reason": B, "pubname": 512,
        "boxes": 1024,
    },
    "config": {"key": 64, "value": B},
    "events": {"kind": 32, "user": 256, "detail": 1024},
    "barriers": {"key": 255},
}
EVENTS_PER_UID = 10000  # events kept per user (R6-3); config key max_events


class StateError(Exception):
    """The state folder is unsafe or unusable. The message says what to do."""


MULTI_USER_HELP = ("multi-user needs system mode: an admin installs it once with "
                   "sudo ./install.sh (see the README)")


def home():
    """The state folder: /var/lib/gpuq (system daemon) or the user's private ~/.gpuq.

    A private folder must be owned by us and closed to group and others: gpuq
    keeps job commands and environments there, and it runs what it finds there.
    """
    if os.environ.get("GPUQ_SHARED"):
        raise StateError("GPUQ_SHARED is no longer supported: " + MULTI_USER_HELP +
                         ". Unset GPUQ_SHARED to use your private queue.")
    h = os.environ.get("GPUQ_HOME") or os.path.expanduser("~/.gpuq")
    try:
        os.makedirs(h, mode=0o700, exist_ok=True)
        st = os.lstat(h)
    except OSError as e:
        raise StateError(f"cannot use the state folder {h}: {e}")
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise StateError(f"the state folder {h} is not a folder owned by you. "
                         "Remove it, or set GPUQ_HOME to a folder of your own.")
    if st.st_mode & 0o077:
        raise StateError(f"the state folder {h} is open to other users "
                         f"(mode {stat.S_IMODE(st.st_mode):o}). Run: chmod 700 {h}. "
                         + MULTI_USER_HELP + ".")
    bad = unsafe_parent(h)
    if bad:
        raise StateError(f"the state folder {h} is inside {bad}, which another user can "
                         "change (it is not yours or root's, or others may write in it "
                         "without the sticky bit): they could swap your folder. Set "
                         "GPUQ_HOME to a folder below one only you and root control")
    return h


def unsafe_parent(path):
    """The first folder above path that someone other than us and root could
    use to rename or replace path, else None. Each folder above must belong
    to us or root, and if group or others may write in it, the sticky bit
    must be set (as on /tmp: then only the owner of an entry may rename it)."""
    me = os.getuid()
    p = os.path.dirname(os.path.realpath(path))
    while True:
        try:
            st = os.stat(p)
        except OSError:
            return p
        if st.st_uid not in (0, me):
            return p
        if st.st_mode & 0o022 and not st.st_mode & stat.S_ISVTX:
            return p
        up = os.path.dirname(p)
        if up == p:
            return None
        p = up


def my_uid():
    return os.getuid()


def my_user():
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        try:
            return getpass.getuser()
        except Exception:
            return str(os.getuid())


def prefs_path():
    """~/.config/gpuq/prefs.json of the user who runs this process. Only the
    user's own processes read it (the root daemon never does). One place for
    the client and for the notify helper: XDG_CONFIG_HOME is not used (the
    helper does not get the client's environment)."""
    return os.path.join(os.path.expanduser("~"), ".config", "gpuq", "prefs.json")


def system_mode():
    """System mode: one root daemon (GPUQ_SYSTEM=1 is set in its systemd unit)."""
    return os.environ.get("GPUQ_SYSTEM") == "1"


def user_home(uid):
    """Home folder of uid from the password database (the admin's data, not the
    user's). Our own home may come from $HOME (tests set it)."""
    if uid == os.getuid():
        return os.path.expanduser("~")
    return pwd.getpwuid(uid).pw_dir


def user_base(uid):
    """The user's own gpuq folder for logs and exit files. Only the job wrapper
    and helpers that run AS the user create or read files here, never root."""
    tag = hashlib.sha1(os.path.realpath(home()).encode()).hexdigest()[:8]
    return os.path.join(user_home(uid), ".gpuq", tag)


def spec_path(jid):
    return os.path.join(home(), "specs", f"{int(jid)}.json")


def save_spec(jid, uid, spec):
    """The private part of a job (argv, environment, paths) in the state folder
    (root-only in system mode, the user's 0700 folder in private mode)."""
    path = spec_path(jid)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(dict(spec, uid=uid), f)
    os.replace(path + ".tmp", path)


def load_spec(jid, uid):
    try:
        with open(spec_path(jid), "rb") as f:
            spec = json.loads(f.read())
    except (OSError, ValueError):
        return None
    return spec if isinstance(spec, dict) and spec.get("uid") == uid else None


def drop_spec(jid):
    try:
        os.remove(spec_path(jid))
    except OSError:
        pass


def load_prefs():
    try:
        with open(prefs_path(), "rb") as f:
            p = json.loads(f.read())
    except (OSError, ValueError):
        return {}
    return p if isinstance(p, dict) else {}


def save_prefs(**kv):
    prefs = load_prefs()
    prefs.update({k: v for k, v in kv.items() if v is not None})
    path = prefs_path()
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(prefs, f, indent=1)
    os.replace(path + ".tmp", path)
    return prefs


def connect():
    db = sqlite3.connect(os.path.join(home(), "gpuq.db"), timeout=60,
                         isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=60000")
    db.executescript(SCHEMA)
    cols = {r[1] for r in db.execute("PRAGMA table_info(jobs)")}
    for col, decl in (("service", "INTEGER NOT NULL DEFAULT 0"), ("port", "INTEGER"),
                      ("proxy", "INTEGER NOT NULL DEFAULT 0"), ("pubname", "TEXT"),
                      ("spec_b", "INTEGER NOT NULL DEFAULT 0"),
                      ("oom_retried", "INTEGER NOT NULL DEFAULT 0"),
                      ("retry_oom", "INTEGER NOT NULL DEFAULT 0"), ("boxes", "TEXT"),
                      ("fill_mem", "INTEGER NOT NULL DEFAULT 0"),
                      ("killed", "INTEGER NOT NULL DEFAULT 0"),
                      ("relaunched", "INTEGER NOT NULL DEFAULT 0")):
        if col not in cols:
            db.execute(f"ALTER TABLE jobs ADD COLUMN {col} {decl}")
    if "uid" not in {r[1] for r in db.execute("PRAGMA table_info(events)")}:
        db.execute("ALTER TABLE events ADD COLUMN uid INTEGER")
        db.execute("UPDATE events SET uid=(SELECT uid FROM jobs WHERE jobs.id=events.job) "
                   "WHERE job > 0")
    db.execute("CREATE INDEX IF NOT EXISTS events_uid ON events(uid, n)")
    bound_triggers(db)
    return db


def bound_triggers(db):
    """One BEFORE INSERT and one BEFORE UPDATE OF trigger per column: a text
    or blob value longer than its bound, or a non-number in a number column,
    makes SQLite refuse the write (R6-2). A column with no bound in BOUNDS
    gets none and test_r6_2 fails: every stored column has a bound."""
    want = {}
    for table in BOUNDS:
        for _, col, decl, *_ in db.execute(f"PRAGMA table_info({table})"):
            n = BOUNDS[table].get(col)
            if decl.upper() in ("TEXT", "BLOB", ""):
                if n is None:
                    continue
                bad = f"length(CAST(NEW.{col} AS BLOB)) > {int(n)}"
                tag = str(int(n))
            else:
                bad = f"typeof(NEW.{col}) NOT IN ('integer','real','null')"
                tag = "num"
            for when, on in (("i", "INSERT"), ("u", f"UPDATE OF {col}")):
                name = f"bound_{table}_{col}_{tag}_{when}"
                want[name] = (f"CREATE TRIGGER {name} BEFORE {on} ON {table} WHEN {bad} "
                              f"BEGIN SELECT RAISE(ABORT, 'gpuq: {table}.{col} is over its "
                              f"bound ({tag})'); END")
    have = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='trigger' "
                                     "AND name LIKE 'bound\\_%' ESCAPE '\\'")}
    if have == set(want):
        return
    for name in have - set(want):
        db.execute(f"DROP TRIGGER IF EXISTS {name}")
    for name in set(want) - have:
        try:
            db.execute(want[name])
        except sqlite3.OperationalError as e:  # made by a parallel connect
            if "already exists" not in str(e):
                raise


def clip(text, n):
    """text as valid UTF-8 (a lone surrogate becomes '?', R7-1), cut to at
    most n bytes on a character boundary. Always safe to store."""
    b = str(text).encode("utf-8", "replace")[:n]
    return b.decode("utf-8", "ignore")


def valid_text(text, n):
    """True if text is a str that SQLite and JSON take as it is: valid UTF-8
    (no lone surrogate), no NUL, at most n bytes (R7-1, R7-2)."""
    if not isinstance(text, str) or "\0" in text:
        return False
    try:
        return len(text.encode("utf-8")) <= n
    except UnicodeEncodeError:
        return False


def check_row(table, row):
    """Check the values of one row against BOUNDS before any write (R7-2):
    each text valid (valid_text) and within its bound. Raise ValueError
    naming the column."""
    for col, v in row.items():
        n = BOUNDS.get(table, {}).get(col)
        if isinstance(v, str) and not valid_text(v, n if n is not None else 1 << 20):
            raise ValueError(f"{col}: text that is not valid UTF-8, has NUL, or is too long")


def get_config(db, key, default=None):
    r = db.execute("SELECT value FROM config WHERE key=?", (key,)).fetchone()
    return r[0] if r else default


def set_config(db, key, value):
    db.execute("INSERT INTO config(key,value) VALUES(?,?) "
               "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


def unit_tag(db):
    """A random tag of this installation (8 hex digits), part of every job's
    unit name: a unit of an earlier install (whose job ids start again at 1)
    is never taken for one of ours (R5-6). Made once, at first use."""
    tag = get_config(db, "unit_tag")
    if not (tag and re.fullmatch(r"[0-9a-f]{8}", tag)):
        db.execute("INSERT OR IGNORE INTO config(key,value) VALUES('unit_tag', ?)",
                   (os.urandom(4).hex(),))
        tag = get_config(db, "unit_tag")
    return tag


def event(db, kind, job_id, by=None, uid=None, **kv):
    """Add one event row: time, kind, job, acting user, key=value pairs.
    uid: whose share of the event log it uses (R6-3): the caller of a
    request (by), else the job's owner (the daemon's own steps of a job),
    else the daemon. Each uid keeps its last max_events events; a write of
    one uid never removes another uid's events. CONFIG events (the
    operators' audit trail) are never removed this way."""
    detail = clip(" ".join(f"{k}={v}" for k, v in kv.items() if v is not None), 1024)
    if uid is None and job_id:
        r = db.execute("SELECT uid FROM jobs WHERE id=?", (job_id,)).fetchone()
        uid = r[0] if r else None
    if uid is None:
        uid = os.getuid()
    n = db.execute("INSERT INTO events(ts, kind, job, user, detail, uid) VALUES(?,?,?,?,?,?)",
                   (time.time(), clip(kind, 32), job_id, clip(by or my_user(), 256), detail,
                    uid)).lastrowid
    if n % 64 == 0:  # amortised: a uid writing many events meets it often (and prune)
        trim_events(db, uid)


def trim_events(db, uid):
    """Keep the last max_events events of uid (CONFIG events apart)."""
    try:
        top = int(get_config(db, "max_events", str(EVENTS_PER_UID)))
    except ValueError:
        top = EVENTS_PER_UID
    db.execute("DELETE FROM events WHERE uid=? AND kind!='CONFIG' AND n <= (SELECT n FROM "
               "events WHERE uid=? AND kind!='CONFIG' ORDER BY n DESC LIMIT 1 OFFSET ?)",
               (uid, uid, max(1, top)))


def events_text(db, job=None, n=30, uid=None):
    """The last n events (of one job; or only of uid's jobs plus setting changes)."""
    if uid is not None:
        rows = db.execute("SELECT * FROM events WHERE job=0 AND (kind!='FREE' OR uid=?) OR job "
                          "IN (SELECT id FROM jobs WHERE uid=?) ORDER BY n DESC LIMIT ?",
                          (uid, uid, n)).fetchall()
    else:
        q = "SELECT * FROM events" + (" WHERE job=?" if job else "") + " ORDER BY n DESC LIMIT ?"
        rows = db.execute(q, ((job, n) if job else (n,))).fetchall()
    return [f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r['ts']))} {r['kind']} "
            f"id={r['job']} by={r['user']} {r['detail']}".rstrip() for r in reversed(rows)]


def jlist(text):
    """A JSON list of job ids from the database. Anything else gives []."""
    if text == "[]":  # nearly every row, thousands of times per snapshot
        return []
    try:
        v = json.loads(text) if text else []
    except ValueError:
        return []
    return [int(x) for x in v if isinstance(x, int)] if isinstance(v, list) else []


def ints(text):
    """'1,2,3' -> [1, 2, 3]; '' or None -> []."""
    return [int(x) for x in str(text or "").split(",") if x.strip()]


CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(text):
    """Text from the database, safe to print on one line of a terminal: control
    characters (escape sequences, line breaks, tabs) and Unicode format
    characters (bidi overrides such as U+202E, zero-width marks) become '?'."""
    text = CTRL.sub("?", str(text))
    if text.isascii():
        return text
    return "".join("?" if unicodedata.category(c) == "Cf" else c for c in text)


def parse_mem(text):
    """'40G' -> MiB. A plain number is MiB."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*", str(text), re.I)
    if not m:
        raise ValueError(f"bad memory size: {text!r}")
    scale = {"": 1, "k": 1 / 1024, "m": 1, "g": 1024, "t": 1024 * 1024}
    mb = float(m.group(1)) * scale[m.group(2).lower()]
    if not mb < 1 << 40:
        raise ValueError(f"memory size too large: {str(text)[:20]!r}...")
    return int(mb)


def parse_dur(text):
    """'90' (s), '30m', '2h', '1d', '1h30m' -> seconds."""
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*([smhd]?)", str(text).strip().lower())
    if not parts or "".join(a + b for a, b in parts) != re.sub(r"\s", "", str(text).lower()):
        raise ValueError(f"bad duration: {text!r}")
    mult = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
    return sum(float(a) * mult[b] for a, b in parts)


def parse_cpus(text):
    """'48-51,60' -> {48, 49, 50, 51, 60}."""
    out = set()
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            if int(a) > int(b):
                raise ValueError(f"reversed range {part}")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out


def fmt_mem(mb):
    return f"{mb / 1024:.1f}G" if mb >= 1024 else f"{mb}M"


def fmt_dur(s):
    s = int(max(0, s))
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"
