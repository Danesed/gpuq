"""What a view asks for, and what a request costs."""
import gzip
import http.client
import json
import os
import sqlite3
import threading

import pytest

from gpuq import api, store, tui, view, web
from test_security_r2 import dry_run, make_tree


def finished(env, n):
    db = store.connect()
    now = __import__("time").time()
    db.execute("BEGIN")
    for i in range(n):
        db.execute("INSERT INTO jobs(uid, user, name, cmd, cwd, mem_mb, ngpus, prio, seq, state, "
                   "after_ok, after_any, log, submit_ts, start_ts, end_ts, gpus) VALUES "
                   "(?,?,?,'[]','/',1,1,0,?,?,'[]','[]','',?,?,?,'0')",
                   (os.getuid(), store.my_user(), f"old{i}", i, "FAILED" if i % 10 == 0 else "DONE",
                    now - 100 - i, now - 90 - i, now - 50 - i))
    db.execute("COMMIT")
    db.close()


def test_a_snapshot_has_only_the_finished_jobs_a_view_shows(env):
    finished(env, 60)
    live = env.submit("--hold", "true")
    s = api.call("snapshot", finished=0)
    assert [j["id"] for j in s["jobs"]] == [b["id"] for b in s["bars"]] == [live]
    assert s["ended"] == {"count": 60, "failed_today": 6}
    text = "\n".join(tui.frame(s, width=120, height=40)[0])
    assert "60 finished jobs hidden · 6 of yours failed today" in text
    s = api.call("snapshot", finished=30)
    assert {j["name"] for j in s["jobs"]} == {f"old{i}" for i in range(30)} | {"true"}
    assert "and 55 more finished jobs" in view.home(s) or "55 more finished jobs" in view.home(s)
    assert len(api.call("snapshot")["jobs"]) == 61


def test_gq_shows_the_last_results_after_a_large_cancel(env):
    finished(env, 45)
    db = store.connect()
    db.execute("UPDATE jobs SET state='CANCELLED' WHERE id<=40")  # the newest ones
    assert "old40" in env.gq("status") and "old39" not in env.gq("status")
    db.execute("UPDATE jobs SET state='CANCELLED'")
    assert "No jobs yet" not in env.gq("status")


def test_a_worker_thread_keeps_its_connection(env, monkeypatch):
    opened, real = [], store.connect
    monkeypatch.setattr(api.store, "connect", lambda: opened.append(real()) or opened[-1])

    def ask(op, **args):
        return json.loads(api.handle_request(
            json.dumps({"op": op, "args": args}).encode() + b"\n", os.getuid()))
    api._LOCAL.db = None
    for _ in range(3):
        assert ask("jobs")["ok"]
    assert len(opened) == 1
    assert not ask("job_detail", id=99)["ok"]  # a refusal: a fresh one next time
    assert ask("jobs")["ok"] and len(opened) == 2
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")
    with api.thread_db() as db:  # a transaction left open never reaches the next request
        db.execute("BEGIN IMMEDIATE")
    with api.thread_db() as other:
        assert other is not db and not other.in_transaction
    seen = []
    t = threading.Thread(target=lambda: (ask("jobs"), seen.append(len(opened))))
    t.start()
    t.join()
    assert seen == [4]  # another thread: its own
    api._LOCAL.db.close()
    api._LOCAL.db = None


def test_the_page_gets_its_data_compressed(env):
    finished(env, 60)
    ui = web.UI()
    srv = web.ThreadingHTTPServer(("127.0.0.1", 0), None)
    srv.RequestHandlerClass = web.make_handler(ui, srv.server_port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        def get(**headers):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port)
            c.request("GET", "/api/state", headers=dict(headers, **{"X-Gq-Token": ui.token,
                                                               "Host": f"localhost:{srv.server_port}"}))
            r = c.getresponse()
            return r, r.read()
        plain, a = get()
        zipped, b = get(**{"Accept-Encoding": "gzip, deflate"})
        assert plain.status == zipped.status == 200, (a, b)
        assert plain.getheader("Content-Encoding") is None
        assert zipped.getheader("Content-Encoding") == "gzip" and len(b) < len(a) / 5
        assert json.loads(gzip.decompress(b))["ended"]["count"] == 60
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_install_compiles_the_code_for_every_user(tmp_path):
    """The daemon's own bytecode is for root only (UMask=0077): without this
    step every gq command compiled all of gpuq again."""
    steps = [ln for ln in dry_run(make_tree(tmp_path), tmp_path).stdout.splitlines() if ln[:2] == "+ "]
    at = next(i for i, ln in enumerate(steps) if ln.endswith("-m compileall -q /opt/gpuq/gpuq"))
    copies = [i for i, ln in enumerate(steps) if ln.endswith("/opt/gpuq/gpuq/")]
    assert copies and max(copies) < at < steps.index("+ systemctl restart gpuq.service")
