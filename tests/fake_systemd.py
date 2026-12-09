#!/usr/bin/env python3
"""Test helper (not a test): a fake systemd-run and systemctl, for the
system-mode tests (no root, no real unit).

systemd-run --unit=U --slice=S ... -p StandardInput=file:PATH -- CMD...
    starts CMD as a "service main process": a new session (setsid, like the
    real service manager), stdin from PATH, stdout and stderr to /dev/null,
    not a child of the caller. Like --service-type=exec it returns once CMD
    has been executed (exit 1 if it could not be). The start is done by a
    detached "manager" process, so killing systemd-run does not cancel it
    (as with PID 1's start job).
    --wait: like the real option, systemd-run returns when the unit has
    ended; then the manager stays the main process's parent and, when it ends
    or after RuntimeMaxSec, SIGKILLs every process left in its session (the
    real manager kills the unit's whole cgroup, KillMode=control-group).
    StandardOutput=truncate:PATH or file:PATH: the main process's stdout.
systemctl show --property=... U1 U2 ...  LoadState, ActiveState, MainPID, Slice
                                   of each unit, blocks separated by an empty line
systemctl kill --signal=SIG U      every process of the main process's session
systemctl stop [--no-block] U1 ... cancel a pending start, SIGTERM the unit
systemctl list-units ... PATTERN   the loaded units (running or starting)
    "The unit's cgroup" is emulated by the main process's session.

State: a folder "sd" next to the folder of this program's link (the daemon
starts it with a fixed environment, so it cannot get a variable). Every call
is appended to sd/calls as one JSON line {"argv": [...], "env": {...}}.
Controls (files in sd): "delay" (seconds before a unit starts), "show_fail"
(systemctl show exits 1), "run_fail" (systemd-run prints its text and exits 1),
"list_delay" (seconds before list-units answers), "ctl_delay" (seconds
before show and stop answer).
"""
import fnmatch
import json
import os
import signal
import sys
import time


def state_dir():
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[0]))), "sd")
    os.makedirs(d, exist_ok=True)
    return d


def stat(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            rest = f.read().rsplit(")", 1)[1].split()
        return rest[0], int(rest[3]), rest[19]
    except (OSError, IndexError, ValueError):
        return None


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def unit_info(d, unit):
    """(load, active, pid, slice)."""
    rec = read(os.path.join(d, unit + ".unit"))
    if os.path.exists(os.path.join(d, unit + ".pending")):
        return "loaded", "activating", 0, rec.split()[2] if rec else ""
    if not rec:
        return "not-found", "inactive", 0, ""
    pid, start, slc = rec.split()
    st = stat(int(pid))
    if st and st[0] not in "ZX" and st[2] == start:
        return "loaded", "active", int(pid), slc
    return "not-found", "inactive", 0, ""  # --collect: gone once it ended


def session_pids(sid):
    out = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            st = stat(int(name))
            if st and st[1] == sid and st[0] not in "ZX":
                out.append(int(name))
    return out


def start_unit(d, unit, slc, stdin_path, cmd, w, stdout_path=None, wait=False, max_s=None):
    """In the detached manager: open stdin, exec CMD in a new session."""
    pending = os.path.join(d, unit + ".pending")
    delay = float(read(os.path.join(d, "delay"), "0") or 0)
    if delay:
        with open(pending, "w") as f:
            f.write("")
        time.sleep(delay)
        if not os.path.exists(pending):  # stopped before it started
            os._exit(1)
    r2, w2 = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        try:
            os.setsid()
            fd = os.open(stdin_path or os.devnull, os.O_RDONLY)
            os.dup2(fd, 0)
            null = os.open(os.devnull, os.O_WRONLY)
            out = os.open(stdout_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600) \
                if stdout_path else null
            os.dup2(out, 1)
            os.dup2(null, 2)
            os.execv(cmd[0], cmd)
        except OSError as e:
            os.write(w2, str(e).encode())
        os._exit(127)
    os.close(w2)
    err = os.read(r2, 4096)
    try:
        os.remove(pending)
    except OSError:
        pass
    if not err:
        st = stat(pid)
        with open(os.path.join(d, unit + ".unit"), "w") as f:
            f.write(f"{pid} {st[2] if st else '0'} {slc}")
    try:
        os.write(w, err or b"ok")
    except OSError:
        pass
    if wait and not err:  # the unit's life: main process, then the whole "cgroup"
        end = time.monotonic() + max_s if max_s else None
        while True:
            done, _ = os.waitpid(pid, os.WNOHANG)
            if done or (end and time.monotonic() > end):
                break
            time.sleep(0.05)
        for p in session_pids(pid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass
        try:
            os.remove(os.path.join(d, unit + ".unit"))
        except OSError:
            pass
    os._exit(0)


def run(d, args):
    unit, slc, props, i, wait = None, "", {}, 0, False
    while args[i] != "--":
        a = args[i]
        if a == "--wait":
            wait = True
        elif a.startswith("--unit="):
            unit = a.split("=", 1)[1]
        elif a.startswith("--slice="):
            slc = a.split("=", 1)[1]
        elif a == "-p":
            i += 1
            k, _, v = args[i].partition("=")
            props[k] = v
        i += 1
    cmd = args[i + 1:]
    fail = read(os.path.join(d, "run_fail"))
    if fail:
        print(fail, file=sys.stderr)
        return 1
    src = props.get("StandardInput", "")
    dst = props.get("StandardOutput", "")
    dst = dst.split(":", 1)[1] if dst.startswith(("truncate:", "file:")) else None
    max_s = float(props["RuntimeMaxSec"]) if "RuntimeMaxSec" in props else None
    if os.path.exists(os.path.join(d, unit + ".unit")) and \
            unit_info(d, unit)[0] == "loaded":
        print(f"Failed to start transient service unit: Unit {unit} was already loaded or "
              "has a fragment file.", file=sys.stderr)
        return 1
    r, w = os.pipe()
    if os.fork() == 0:  # the "manager": detached, not cancelled with us
        os.close(r)
        os.setsid()
        if os.fork():
            os._exit(0)
        start_unit(d, unit, slc, src[5:] if src.startswith("file:") else None, cmd, w,
                   dst, wait, max_s)
    os.close(w)
    ans = b""
    while True:
        chunk = os.read(r, 4096)
        if not chunk:
            break
        ans += chunk
    if ans != b"ok":
        print(f"Failed to start transient service unit: {ans.decode()}", file=sys.stderr)
        return 1
    while wait and unit_info(d, unit)[0] == "loaded":
        time.sleep(0.05)
    return 0


def ctl(d, args):
    units = [a for a in args[1:] if not a.startswith("-")]
    if args[0] in ("show", "stop") and len(units) > 1:  # each unit, as systemctl does
        rc = 0
        for k, u in enumerate(units):
            if k and args[0] == "show":
                print()
            sys.stdout.flush()
            rc |= ctl(d, [args[0]] + [a for a in args[1:] if a.startswith("-")] + [u])
        return rc
    unit = args[-1]
    if args[0] == "list-units":
        time.sleep(float(read(os.path.join(d, "list_delay"), "0") or 0))
        for name in sorted(os.listdir(d)):
            for ext in (".unit", ".pending"):
                u = name[:-len(ext)]
                if name.endswith(ext) and fnmatch.fnmatch(u, unit) and \
                        unit_info(d, u)[0] == "loaded":
                    print(f"{u} loaded active running fake")
        return 0
    if args[0] in ("show", "stop"):  # a slow service manager (D6-1)
        time.sleep(float(read(os.path.join(d, "ctl_delay"), "0") or 0))
    load, active, pid, slc = unit_info(d, unit)
    if args[0] == "show":
        if os.path.exists(os.path.join(d, "show_fail")):
            return 1
        print(f"LoadState={load}\nActiveState={active}\nMainPID={pid}\nSlice={slc}")
        return 0
    if args[0] in ("kill", "stop"):
        try:
            os.remove(os.path.join(d, unit + ".pending"))
        except OSError:
            pass
        if not pid:
            if args[0] == "stop":
                return 0
            print(f"Failed to kill unit {unit}: Unit {unit} not loaded.", file=sys.stderr)
            return 1
        sigs = [a for a in args if a.startswith("--signal=")]
        sig = getattr(signal, sigs[0].split("=")[1]) if sigs else signal.SIGTERM
        for name in os.listdir("/proc"):
            if name.isdigit():
                st = stat(int(name))
                if st and st[1] == pid and st[0] not in "ZX":
                    try:
                        os.kill(int(name), sig)
                    except OSError:
                        pass
        return 0
    return 1


def main():
    d = state_dir()
    with open(os.path.join(d, "calls"), "a") as f:
        f.write(json.dumps({"argv": sys.argv, "env": dict(os.environ)}) + "\n")
    if os.path.basename(sys.argv[0]) == "systemd-run":
        return run(d, sys.argv[1:])
    return ctl(d, sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
