"""Regression tests for the round-1 security review. Each test replays the
reviewer's proof of concept (poc_*.py) in a small form; on the code
before the fixes each one failed. All run as the test user, with a fake
nvidia-smi; no real GPU, no root."""
import json
import os
import pwd
import re
import resource
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from gpuq import api, cli, gpu, ops, sched, store, web, wrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ME = ops.Caller(os.getuid(), pwd.getpwuid(os.getuid()).pw_name, False)


def running(env, s, cmd=("sleep", "30"), **kw):
    j = env.submit("--mem", "1G", "--cores", "0", *sum(([f"--{k}", v] for k, v in kw.items()),
                                                         []), "--", *cmd)
    return env.wait_state(s, j, "RUNNING")


# ---------------------------------------------------------------- H1

@pytest.mark.parametrize("bad", ["[1]", '"x"', "7", '{"rc": {"a": 1}}', '{"rc": 0, "error": {}}',
                                 "[" * 100000, "not json", '{"rc": 1e999}'])
def test_h1_bad_exit_file_fails_only_that_job(env, bad):
    """poc_halt.py: a user-written exit file stopped every later tick."""
    s = env.sched()
    a = running(env, s)
    exitf = os.path.join(store.user_base(a["uid"]), "run", f"{a['id']}.0.exit")
    os.kill(a["pid"], signal.SIGSTOP)  # the wrapper must not write the real record
    os.makedirs(os.path.dirname(exitf), mode=0o700, exist_ok=True)
    with open(exitf, "w") as f:
        f.write(bad)
    sched.kill_session(a["pid"], grace=0)  # the whole job (its session)
    v = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    assert env.wait_state(s, a["id"], "FAILED")["state"] == "FAILED"
    assert env.wait_state(s, v, "DONE")["state"] == "DONE"   # the loop goes on


def test_h1_exception_in_one_job_fails_only_that_job(env, monkeypatch):
    s = env.sched()
    bad = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    good = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    real = store.load_spec

    def broken(jid, uid):
        if jid == bad:
            raise RecursionError("crafted input")
        return real(jid, uid)
    monkeypatch.setattr(store, "load_spec", broken)
    assert "launch error" in env.wait_state(s, bad, "FAILED")["reason"]
    assert env.wait_state(s, good, "DONE")["state"] == "DONE"


def test_h1_exit_record_is_validated():
    assert wrap.parse_exit('{"rc": 0, "oom": "yes", "expect_ok": 1}') == {
        "rc": 0, "oom": False, "expect_ok": False, "error": None}
    assert wrap.parse_exit('{"rc": 999}')["rc"] is None
    assert wrap.parse_exit("[" * 100000)["error"] == "bad exit record"  # round 7 wording


# ---------------------------------------------------------------- H2

def test_h2_unknown_liveness_keeps_the_job_running(env, monkeypatch):
    """poc_fdflood.py: with no free fd, /proc could not be read, and the job
    was marked 'process vanished' while it still ran."""
    s = env.sched()
    a = running(env, s)
    s.pidfds.clear()                                   # no pidfd: only /proc is left

    def emfile(pid):
        raise gpu.Unknown("Too many open files")
    monkeypatch.setattr(gpu, "proc_stat", emfile)
    for _ in range(5):
        s.tick()
    r = env.job(a["id"])
    assert r["state"] == "RUNNING" and r["gpus"]       # reservation still held
    monkeypatch.undo()
    sched.kill_group(a["pgid"], grace=2)


def test_h2_pidfd_decides_life_not_proc(env, monkeypatch):
    s = env.sched()
    a = running(env, s)
    assert a["pid"] in s.pidfds
    monkeypatch.setattr(gpu, "liveness", lambda pid, start: "dead")   # /proc lies
    for _ in range(3):
        s.tick()
    assert env.job(a["id"])["state"] == "RUNNING"
    monkeypatch.undo()
    sched.kill_group(a["pgid"], grace=2)


@pytest.fixture
def small_daemon(env, monkeypatch):
    """System-mode daemon with only 64 file descriptors, as in poc_fdflood.py."""
    sock = env.tmp / "gpuq.sock"
    monkeypatch.setenv("GPUQ_SOCKET", str(sock))
    e = dict(os.environ, GPUQ_SYSTEM="1", PYTHONPATH=ROOT, GPUQ_TICK_BUSY="0.3",
             GPUQ_TICK_RUN="0.3", GPUQ_TICK_IDLE="0.3")
    d = subprocess.Popen([sys.executable, "-m", "gpuq", "serve"], env=e, cwd="/",
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True,
                         preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NOFILE,
                                                               (64, 64)))
    end = time.time() + 10
    while not sock.exists() and time.time() < end:
        time.sleep(0.05)
    yield str(sock)
    os.kill(d.pid, signal.SIGTERM)
    d.wait(10)


def test_h2_socket_flood_is_capped_and_jobs_survive(env, small_daemon):
    a = api.submit(["sleep", "40"], mem="1G", cores=0, name="victim-train",
                   cwd=str(env.tmp), infer=False)["id"]
    b = api.submit(["true"], mem="1G", cores=0, when_file=str(env.tmp / "go.flag"),
                   cwd=str(env.tmp), infer=False)["id"]
    end = time.time() + 10
    while api.call("status", id=a)["state"] != "RUNNING" and time.time() < end:
        time.sleep(0.1)
    flood, refused = [], 0
    for _ in range(100):
        c = socket.socket(socket.AF_UNIX)
        c.connect(small_daemon)
        c.sendall(b"{")
        flood.append(c)
    time.sleep(0.5)
    for c in flood:
        c.settimeout(0.05)
        try:
            if b"busy" in c.recv(200):
                refused += 1
        except OSError:
            pass
    assert refused >= 100 - api.MAX_CONN_PER_UID
    (env.tmp / "go.flag").write_text("")
    time.sleep(api.REQ_DEADLINE + 1)                   # slow clients are dropped
    pid = api.call("job_detail", id=a)["pid"]
    st = api.call("status", id=a)
    assert st["state"] == "RUNNING" and os.path.exists(f"/proc/{pid}")
    end = time.time() + 10
    while api.call("status", id=b)["state"] != "DONE" and time.time() < end:
        time.sleep(0.2)
    assert api.call("status", id=b)["state"] == "DONE"
    for c in flood:
        c.close()
    api.call("cancel", id=a, grace=1)


def test_h2_one_slow_request_has_one_deadline():
    a, b = socket.socketpair()
    def drip():
        try:
            for _ in range(20):
                b.send(b" ")
                time.sleep(0.5)
        except OSError:
            pass
    threading.Thread(target=drip, daemon=True).start()
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        api.read_request(a, time.monotonic() + 1.5)
    assert time.monotonic() - t0 < 2.5
    a.close()
    b.close()


def test_h2_daemon_raises_its_fd_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    r = subprocess.run([sys.executable, "-c", "import resource; from gpuq import sched; "
                        "sched.raise_nofile(); print(resource.getrlimit(resource.RLIMIT_NOFILE)[0])"],
                       cwd=ROOT, capture_output=True, text=True,
                       preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NOFILE,
                                                             (64, hard)))
    assert int(r.stdout) > 64


# ---------------------------------------------------------------- H6, L11

def test_h6_page_never_builds_html_from_data():
    js = web.read_web("app.js")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|"
                         r"new Function|setAttribute\(\s*['\"]on", js)
    page = web.page_html()
    assert not re.search(r"<script(?![^>]*\bsrc=)", page)     # no inline script
    assert not re.search(r"\son\w+\s*=", page)                  # no inline handlers
    assert not re.search(r"\sstyle\s*=", page) and "<style" not in page


def test_h6_strict_csp_header(env):
    srv, u = web.make_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        for path in ("/", "/app.js", "/app.css"):
            r = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                       headers={"Host": f"localhost:{port}"})
            with urllib.request.urlopen(r) as f:
                csp = f.headers["Content-Security-Policy"]
                assert f.status == 200
        assert "script-src 'self'" in csp and "unsafe-inline" not in csp
        assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    finally:
        srv.shutdown()


def test_l11_static_page_escapes_every_lt():
    evil = "</script><script>alert(1)</script><!--<script>"
    snap = {"x": evil}
    html = web.static_page(snap)
    assert evil not in html and "alert(1)</script>" not in html
    boot = re.search(r"<script>(window\.GQ_STATIC = .*?;)</script>", html).group(1)
    assert "<" not in boot and json.loads(boot[len("window.GQ_STATIC = "):-1]) == snap
    csp = re.search(r'Content-Security-Policy" content="([^"]+)"', html).group(1)
    assert "'sha256-" in csp and "unsafe-inline" not in csp


# ---------------------------------------------------------------- M2, L9

def test_m2_notify_reads_prefs_as_the_user_and_not_through_links(env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    cfg = tmp_path / "h" / ".config"  # the one prefs place (round 3, D3-5)
    (cfg / "gpuq").mkdir(parents=True)
    mark = tmp_path / "ran"
    other = tmp_path / "someone_elses.json"
    other.write_text(json.dumps({"notify_cmd": f"touch {mark}"}))
    (cfg / "gpuq" / "prefs.json").symlink_to(other)
    wrap.notify({"id": 1})
    assert not mark.exists()                          # the link is not followed
    (cfg / "gpuq" / "prefs.json").unlink()
    (cfg / "gpuq" / "prefs.json").write_text(other.read_text())
    wrap.notify({"id": 1})
    assert mark.exists()


def test_l9_helpers_get_a_clean_environment(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s3cr3t")
    monkeypatch.setenv("LD_PRELOAD", "/x.so")
    assert set(sched.FIXED_ENV) == {"PATH", "LANG"}   # helpers start with this only
    d = sched.drop_info(pwd.getpwnam("nobody").pw_uid)  # and get these after the drop
    assert d["user"] == "nobody" and d["home"] == pwd.getpwnam("nobody").pw_dir


# ---------------------------------------------------------------- M3 (fake systemd-run)

def fake_systemd_runs(tmp_path):
    calls = tmp_path / "sd" / "calls"
    if not calls.exists():
        return []
    return [c["argv"] for c in map(json.loads, calls.read_text().splitlines())
            if c["argv"][0].endswith("systemd-run")]


def test_m3_each_job_gets_its_own_unit(env, tmp_path):
    """Round 4: in system mode each job is its own transient service in
    the owner's slice (tests/fake_systemd.py records the call)."""
    j = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    s = sched.Scheduler(system=True)
    env.wait_state(s, j, "DONE")
    args = [a for a in fake_systemd_runs(tmp_path) if f"--job={j}.0" in a][-1]
    uid = os.getuid()
    tag = store.get_config(store.connect(), "unit_tag")
    assert {f"--slice=gpuq-u{uid}.slice", f"--unit=gpuq-{tag}-{j}-0.service"} <= set(args)
    assert "--scope" not in args
    # No --uid: systemd-run runs as root with the fixed environment, and the
    # wrapper switches to the user inside the unit (round 2, N1).
    assert not [a for a in args if a.startswith(("--uid", "--gid"))]


def test_m3_private_mode_never_uses_systemd(env, tmp_path):
    j = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    env.wait_state(env.sched(), j, "DONE")
    assert not fake_systemd_runs(tmp_path)


# ---------------------------------------------------------------- low findings

@pytest.mark.parametrize("env_vars,cmd", [({"A=B": "1"}, ["true"]), ({"A": "x\0y"}, ["true"]),
                                          ({}, ["tr\0ue"]), ({1: "x"}, ["true"])])
def test_l1_bad_env_or_argv_is_refused_before_any_row(env, env_vars, cmd):
    db = store.connect()
    with pytest.raises(ops.UserError):
        ops.submit(db, ME, cmd, env_vars, str(env.tmp), mem="1G")
    with pytest.raises(ops.UserError):
        ops.submit(db, ME, ["true"], {}, str(env.tmp), env_set=["x"], hold=True)
    assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
    db.close()


def test_l2_huge_numbers_are_refused(env):
    db = store.connect()
    for kw in ({"est": "9" * 400}, {"mem": "9" * 400 + "G"}, {"prio": 10 ** 30},
               {"cores": 10 ** 9}):
        with pytest.raises(ops.UserError):
            ops.submit(db, ME, ["true"], {}, str(env.tmp), **dict({"mem": "1G"}, **kw))
    db.close()
    json.dumps(api.call("snapshot"), allow_nan=False)


def test_l3_a_fifo_trigger_does_not_block_the_loop(env):
    os.mkfifo(env.tmp / "fifo.log")
    env.submit("--mem", "1G", "--when-log", f"{env.tmp}/fifo.log:done", "--", "true")
    s = env.sched()
    t0 = time.monotonic()
    for _ in range(3):
        s.tick()
    assert time.monotonic() - t0 < 2


def test_l4_control_characters_never_reach_the_terminal(env, capsys):
    name = "x\x1b]52;c;ZXZpbA==\x07\x1b[2J"
    env.submit("--mem", "1G", "--hold", "--name", name, "--", "true")
    out = env.gq("ls") + env.gq("show", "1") + env.gq("events")
    assert "\x1b" not in out and "\x07" not in out
    assert store.clean(name) == "x?]52;c;ZXZpbA==??[2J"


def test_l6_private_job_files_are_dropped(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    s = env.sched()
    env.wait_state(s, j, "DONE")
    assert store.load_spec(j, os.getuid())
    db = store.connect()
    db.execute("UPDATE jobs SET end_ts=? WHERE id=?", (time.time() - 8 * 86400, j))
    db.close()
    s.prune()
    assert store.load_spec(j, os.getuid()) is None


def test_l7_no_silent_fallback_on_a_system_install(env, monkeypatch, tmp_path):
    marker = tmp_path / "system"
    marker.write_text("")
    monkeypatch.setenv("GPUQ_SYSTEM_MARKER", str(marker))
    with pytest.raises(ops.UserError, match="does not answer"):
        api.mode()
    with pytest.raises(SystemExit, match="does not answer"):
        cli.main(["run", "true"])


def test_l8_priority_is_clamped(env):
    j = env.submit("--mem", "1G", "--hold", "--prio", "1000", "--", "true")
    assert env.job(j)["prio"] == ops.MAX_PRIO
    with pytest.raises(SystemExit):
        env.submit("--mem", "1G", "--hold", "--prio", str(10 ** 12), "--", "true")


def test_l10_cmdline_of_gpu_processes_is_never_read(monkeypatch):
    opened = []
    real = open

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)
    monkeypatch.setattr("builtins.open", spy)
    assert set(gpu.proc_owner(os.getpid())) == {"user"}
    assert not any("cmdline" in p for p in opened)
