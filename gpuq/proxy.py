"""`gpuq CMD ...`: run CMD through the queue, but behave like CMD itself.

    nohup python3 train.py > train.log 2>&1 &          before
    gpuq nohup python3 train.py > train.log 2>&1 &     after: same, but queued

This process stays alive as the job's stand-in:
- it copies the job's stdout and stderr, byte for byte, to its own stdout and
  stderr, so shell redirects and pipes work as before;
- it exits with the job's exit code (128 + N if a signal N ended the job),
  when the command ends, as `wait $!` returns (processes the command left
  behind keep the job running under the scheduler);
- it forwards SIGINT, SIGTERM, SIGHUP (ignored after nohup), SIGQUIT, SIGUSR1
  and SIGUSR2 to the job as a shell would: a signal from the terminal (Ctrl-C,
  sent by the kernel to the foreground group) goes to the command's process
  group; a signal from `kill` (`kill -USR1 $!`) goes to the command's process
  only. A queued job is cancelled instead;
- if this process dies, the job goes on under the scheduler, and its output
  stays in its files (gq logs ID).
Its own messages go to stderr, never to stdout; GPUQ_QUIET=1 silences them.
"""
import errno
import json
import os
import select
import signal
import stat
import sys
import threading
import time

from . import adapters, api, sched, store
from .ops import UserError

FORWARD = ("INT", "TERM", "HUP", "QUIT", "USR1", "USR2")
SI_KERNEL = 0x80  # si_code of a signal the kernel sent (a terminal's Ctrl-C, hangup)


def whom(si_code):
    """Where a shell's job gets this signal: from the terminal (the kernel)
    the whole foreground process group, from kill(2) one process."""
    return "group" if si_code == SI_KERNEL else "leader"


class Proxy:
    def __init__(self, quiet):
        self.quiet, self.pending, self.sent, self.ran = quiet, [], None, False
        self.pos, self.closed, self.stalled = {1: 0, 2: 0}, set(), False

    def say(self, text):
        if not self.quiet:
            try:
                os.write(2, f"gpuq: {text}\n".encode())
            except OSError:
                pass

    def on_signal(self, signum, _frame):
        self.pending.append((signal.Signals(signum).name[3:], "leader"))

    def wait_signals(self, sigs):
        """Take the signals with their origin (sigwaitinfo gives si_code; a
        Python handler does not). The other threads block them."""
        while True:
            info = signal.sigwaitinfo(sigs)
            self.pending.append((signal.Signals(info.si_signo).name[3:], whom(info.si_code)))

    def copy(self, path, fd):
        """Copy new bytes of path to fd. Return False if the reader is gone.
        It never blocks on a full pipe (a reader that stops reading): fd is
        non-blocking while it writes (D9-2), and EAGAIN returns at once, so
        the loop still forwards signals, and goes on later."""
        self.stalled = False
        if fd in self.closed or not path:
            return True
        try:
            src = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return True
        try:
            blocking = os.get_blocking(fd)
            if blocking:
                os.set_blocking(fd, False)
        except OSError:
            blocking = False
        try:
            while True:
                chunk = os.pread(src, 1 << 16, self.pos[fd])
                if not chunk:
                    return True
                view = memoryview(chunk)
                while view:
                    if not writable(fd):
                        self.stalled = True
                        return True
                    try:
                        n = os.write(fd, view[:PIPE_BUF] if small_writes(fd) else view)
                    except BrokenPipeError:
                        self.closed.add(fd)
                        return False
                    except OSError as e:
                        if e.errno == errno.EAGAIN:  # full: back to the loop
                            self.stalled = True
                            return True
                        self.closed.add(fd)
                        return False
                    view = view[n:]
                    self.pos[fd] += n
        finally:
            os.close(src)
            if blocking:
                try:
                    os.set_blocking(fd, True)
                except OSError:
                    pass

    def forward(self, jid, sig, to="leader"):
        self.sent = sig
        try:
            r = api.call("signal", id=jid, sig=sig, whom=to)
        except UserError as e:
            self.say(f"could not forward SIG{sig} to job {jid}: {e}")
            return
        if r["state"] == "CANCELLED":
            self.say(f"#{jid} cancelled (SIG{sig} while queued)")
        elif r.get("sent") is False and r["state"] in ("ADMITTED", "STARTING", "RUNNING"):
            # The job is starting (its wrapper may not run as the user yet):
            # send it again shortly. A job that has ended stops the retries.
            self.pending.append((sig, to))
            time.sleep(0.2)


PIPE_BUF = 4096


def writable(fd):
    p = select.poll()
    p.register(fd, select.POLLOUT)
    return bool(p.poll(0))


def small_writes(fd):
    """Pipes and sockets: write at most PIPE_BUF bytes after POLLOUT, so the
    write never blocks."""
    try:
        mode = os.fstat(fd).st_mode
    except OSError:
        return True
    return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)


def nohup_streams():
    """What GNU nohup does (coreutils src/nohup.c), messages included: ignore
    SIGHUP; a terminal on stdin is replaced by /dev/null; output to a terminal
    goes to ./nohup.out, else $HOME/nohup.out (mode 0600); a terminal on
    stderr gets stdout. If no nohup.out can be opened: exit 125."""
    say = lambda text: os.write(2, f"nohup: {text}\n".encode())  # noqa: E731
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    ign, out, err = os.isatty(0), os.isatty(1), os.isatty(2)
    if ign:
        fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(fd, 0)
        os.close(fd)
        if not out and not err:
            say("ignoring input")
    if out:
        name, fd, old = "nohup.out", None, os.umask(0)
        try:
            try:
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            except OSError as e:
                errs = [f"failed to open '{name}': {e.strerror}"]
                home = os.environ.get("HOME")
                if home:
                    name = os.path.join(home, "nohup.out")
                    try:
                        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                    except OSError as e2:
                        errs.append(f"failed to open '{name}': {e2.strerror}")
                if fd is None:
                    for text in errs:
                        say(text)
                    raise SystemExit(125)
        finally:
            os.umask(old)
        os.dup2(fd, 1)
        os.close(fd)
        say(f"{'ignoring input and ' if ign else ''}appending output to '{name}'")
    if err:
        if not out:
            say(f"{'ignoring input and ' if ign else ''}redirecting stderr to stdout")
        os.dup2(1, 2)


def leader_exit(st):
    """The command's exit code if it ended while processes it started still
    run (the wrapper's exitf.cmd record, read with our own rights), else None."""
    if st.get("state") != "RUNNING" or not st.get("exitf"):
        return None
    try:
        with open(st["exitf"] + ".cmd", "rb") as f:
            rc = json.loads(f.read(4096)).get("rc")
    except (OSError, ValueError, AttributeError):
        return None
    return rc if type(rc) is int and -255 <= rc <= 255 else None


def exit_code(st, sent):
    if st["state"] == "DONE":
        return 0
    rc = st.get("exit_code")
    if isinstance(rc, int):
        return rc if rc >= 0 else 128 - rc
    if st["state"] == "CANCELLED":
        return 128 + int(getattr(signal, "SIG" + (sent or "TERM")))
    return 1


def main(argv, run_kw, quiet=None):
    """Submit argv (with the user's prefixes) and stand in for it until it ends."""
    quiet = os.environ.get("GPUQ_QUIET") == "1" if quiet is None else quiet
    try:
        cmd, info = adapters.peel(argv)
    except adapters.AdapterError as e:
        raise UserError(str(e))
    env = dict(os.environ)
    for op in info["ops"]:  # in the order the env words apply them (R8-D1)
        if op[0] == "clear":
            env.clear()
        elif op[0] == "unset":
            env.pop(op[1], None)
        else:
            env[op[1]] = op[2]
    if info["cwd"]:
        run_kw["cwd"] = os.path.abspath(info["cwd"])
    p = Proxy(quiet)
    if info["nohup"]:
        nohup_streams()
    sigs = {getattr(signal, "SIG" + n) for n in FORWARD if not (n == "HUP" and info["nohup"])}
    for s in sigs:
        signal.signal(s, p.on_signal)
    res = api.submit(cmd, env=env, proxy=True, **run_kw)
    jid = res["id"]
    api.ensure_agent(quiet=True)
    # From now on no process is started here (a blocked mask would be
    # inherited): block the signals and read them with their origin.
    signal.pthread_sigmask(signal.SIG_BLOCK, sigs)
    threading.Thread(target=p.wait_signals, args=(sigs,), daemon=True).start()
    for n in res["notes"]:
        p.say(f"#{jid}: {n}")
    last, fails, st, next_poll = None, 0, None, 0.0
    while True:
        for item in p.pending[:]:
            p.pending.remove(item)
            p.forward(jid, *item)
            next_poll = 0.0
        if time.monotonic() >= next_poll:
            try:
                st = api.call("status", id=jid)
                fails = 0
            except UserError as e:
                fails += 1
                if fails == 1:
                    p.say(f"lost contact with the scheduler ({e}); job #{jid} goes on. "
                          "Retrying...")
                time.sleep(2)
                continue
            next_poll = time.monotonic() + (1.0 if st["state"] == "RUNNING" else 0.5)
        if (st["state"], st["reason"]) != last:
            first, last = last is None, (st["state"], st["reason"])
            if st["state"] in ("PENDING", "HELD"):
                why = st["reason"] or ("held: gq release " + str(jid)
                                       if st["state"] == "HELD" else "waiting")
                p.say(f"queued as #{jid} ({why})")
            elif first and st["state"] in ("ADMITTED", "STARTING"):
                p.say(f"queued as #{jid} (starting)")
            elif st["state"] == "RUNNING" or (st["state"] in store.TERMINAL and st["gpus"]
                                              and not p.ran):
                p.say(f"#{jid} {'running' if st['state'] == 'RUNNING' else 'ran'} on GPU "
                      f"{st['gpus']}"
                      + (f", {len(st['cpus'].split(','))} cores" if st["cpus"] else ""))
            p.ran = p.ran or st["state"] == "RUNNING" or st["state"] in store.TERMINAL
        ok = p.copy(res["out"], 1) & p.copy(res["err"], 2)
        rc = leader_exit(st)
        if rc is not None:
            new = api.call("status", id=jid)
            if new["reason"] == sched.REQUEUE_MARK or new["attempt"] != st["attempt"]:
                rc = None  # stopped to run again (gq requeue): wait for that run
        if rc is not None:  # the command ended; what it left behind runs on
            p.copy(res["out"], 1)
            p.copy(res["err"], 2)
            p.say(f"#{jid}: the command ended (exit {rc}); processes it started keep running "
                  f"as job #{jid} (gq cancel {jid} stops them)")
            return rc if rc >= 0 else 128 - rc
        if not ok and p.sent != "PIPE":
            p.forward(jid, "PIPE")  # the reader went away: like a real SIGPIPE
        if st["state"] in store.TERMINAL:
            while True:  # the rest of the output; a signal now ends us, as it
                p.copy(res["out"], 1)  # would end a command blocked in write()
                stalled = p.stalled
                p.copy(res["err"], 2)
                if not (stalled or p.stalled):
                    break
                if p.pending:
                    return 128 + int(getattr(signal, "SIG" + p.pending[0][0]))
                time.sleep(0.05)
            code = exit_code(st, p.sent)
            if st["state"] == "FAILED" and not isinstance(st.get("exit_code"), int):
                p.say(f"#{jid} failed: {st['reason']}")
            return code
        time.sleep(0.2)


def run(argv, run_kw, quiet=None):
    code = main(argv, run_kw, quiet)
    sys.stdout.flush()
    os._exit(code)
