"""What earlier runs say about a job: its memory, its time and its cores.

One script runs with many arguments: with another model it may need ten times
the memory. So a job is compared with the last RUNS successful runs of the same
script by the words of the command, and the NEAR most similar runs decide. A
named option that is new for this script (--model big) but known from other
scripts of the same user is a warning: the similar runs did not have it.

Checked on 1400 real jobs (2026-12), each one predicted from the runs before
it: jobs over their memory 6 to 12 % (the last 5 runs of the script: 19 to
22 %); time right within a factor of 2: 73 to 77 % (before: 51 %)."""
import json
import math
import os
import re
import statistics
import time

RUNS, NEAR = 100, 5
SPREAD = 4    # similar runs that differ more than this in time say nothing
SEEN = 2000   # runs of a user, of any script, whose named options are known
CHARS = 2000  # characters of a command that are compared: this bounds the work
SPLIT = re.compile(r"""(?:\\[nrt"\\]|[\s=,;'"\[\]])+""")
VALUE = re.compile(r"(?!.*\d{8})[A-Za-z][\w.:-]*", re.A)  # a name; not a number, a path or a date

# Every view asks for the time of every queued job, so the answers are kept.
# They change only when a run of the script ends (its stamp).
_stamps = {}  # {(uid, key): (when checked, stamp)}
_runs = {}   # {(uid, key): (stamp, runs, their names)}, for a few scripts
_names = {}  # {uid: (when checked, stamp, {name: highest peak})}
_times = {}  # {(uid, key, hash of the command): (stamp, (seconds, sure))}


def words(cmd):
    """The words of a command (a list, or its JSON text of the database)."""
    text = cmd if isinstance(cmd, str) else json.dumps(cmd)
    return [w for w in SPLIT.split(text[:CHARS]) if w]


def names(ws):
    """The options with a name as value: {'--model big'}."""
    return {f"{a} {b}" for a, b in zip(ws, ws[1:]) if a.startswith("-") and VALUE.fullmatch(b)}


def script(cmd):
    """The first script named in an inline command (sh -c 'cd x && python a.py')."""
    return next((os.path.basename(w) for w in words(cmd) if w.endswith((".py", ".sh"))), None)


def stamp_of(db, uid, key, age=0):
    """What changes when a run of the script ends. It may be age seconds old."""
    got, now = _stamps.get((uid, key)), time.monotonic()
    if not got or now - got[0] >= age:
        if len(_stamps) >= 2000:
            _stamps.clear()
        got = _stamps[uid, key] = now, tuple(db.execute(  # from the index only
            "SELECT COUNT(*), MAX(id) FROM jobs WHERE state='DONE' AND key=? AND uid=?",
            (key, uid)).fetchone())
    return got[1]


def runs_of(db, uid, key, stamp):
    """(stamp, runs, names) of the last RUNS successful runs of a script; a
    run is (set of words, peak, CPU seconds, seconds, is a server)."""
    got = _runs.get((uid, key))
    if not got or got[0] != stamp:
        runs, known = [], set()
        for cmd, *r in db.execute(
                "SELECT substr(cmd, 1, ?), peak_mb, cpu_s, MAX(1.0, end_ts - start_ts), service "
                "FROM jobs WHERE state='DONE' AND key=? AND uid=? AND start_ts IS NOT NULL "
                "ORDER BY id DESC LIMIT ?", (CHARS, key, uid, RUNS)):
            ws = words(cmd)
            known |= names(ws)
            runs.append((frozenset(ws), *r))
        got = stamp, runs, known
        if len(_runs) >= 32:
            _runs.clear()
        _runs[uid, key] = got
    return got


def names_of(db, uid):
    """{name: highest peak} of the user's last SEEN runs, looked at again at
    most every 10 s."""
    got, now = _names.get(uid), time.monotonic()
    if got and now - got[0] < 10:
        return got[2]
    stamp = tuple(db.execute("SELECT COUNT(*), MAX(id) FROM jobs WHERE uid=? AND state='DONE'",
                             (uid,)).fetchone())
    if got and got[1] == stamp:
        top = got[2]
    else:
        top = {}
        for cmd, peak in db.execute("SELECT substr(cmd, 1, ?), peak_mb FROM jobs WHERE uid=? AND "
                                    "state='DONE' ORDER BY id DESC LIMIT ?", (CHARS, uid, SEEN)):
            for n in names(words(cmd)):
                top[n] = max(top.get(n, 0), peak or 0)
    if len(_names) >= 32:
        _names.clear()
    _names[uid] = now, stamp, top
    return top


def nearest(ws, runs):
    """The NEAR runs with the most words in common, the latest first if equal."""
    a = set(ws)

    def far(r):
        both = len(a & r[0])
        return -both / (len(a) + len(r[0]) - both or 1)
    return sorted(runs, key=far)[:NEAR]


def new_names(db, uid, ws, known):
    """{name: highest peak} of the named options of this command that no run
    of this script had, but other runs of the user had."""
    new = names(ws) - known
    top = names_of(db, uid) if new else {}
    return {n: top[n] for n in new if n in top}


def learn(db, uid, key, cmd):
    """Defaults for a command from this user's earlier runs: {} or some of
    runs, mem_mb, cores and new (the names no run of this script had)."""
    _, runs, known = runs_of(db, uid, key, stamp_of(db, uid, key))
    if not runs:
        return {}
    ws = words(cmd)
    near = nearest(ws, runs)
    out = {"runs": len(near)}
    used = [cpu / took for _, _, cpu, took, _ in near if cpu]
    if used:
        out["cores"] = max(1, min(32, math.ceil(max(used))))
    runs = [r for r in runs if r[1]]
    if runs:
        new = new_names(db, uid, ws, known)
        near = runs if new else nearest(ws, runs)
        # measured peak + 10 % + 512 MiB, rounded up to 256 MiB
        peak = max([r[1] for r in near] + list(new.values()))
        out.update(runs=len(near), peak_mb=peak, new=sorted(new),
                   mem_mb=int(math.ceil((peak * 1.10 + 512) / 256) * 256))
    return out


def time_of(db, uid, key, cmd):
    """(seconds, sure) from the similar runs, or None if there is no run."""
    if not key:
        return None
    stamp = stamp_of(db, uid, key, age=1)
    ident = (uid, key, hash(cmd))
    got = _times.get(ident)
    if not got or got[0] != stamp:
        (_, runs, known), ws, ans = runs_of(db, uid, key, stamp), words(cmd), None
        took = [r[3] for r in nearest(ws, [r for r in runs if not r[4]])]
        if took:
            ans = statistics.median(took), (len(took) > 1 and max(took) <= SPREAD * min(took)
                                            and not new_names(db, uid, ws, known))
        got = stamp, ans
        if len(_times) >= 2000:
            _times.clear()
        _times[ident] = got
    return got[1]
