"""Zero-friction workflow: learned defaults, plans, web API, wizard, TUI, notify."""
import html.parser
import json
import re
import os
import signal
import sys
import threading
import time
import types
import urllib.request

import pytest

from gpuq import api, cli, gpu, looks, store, tui, web


def test_no_flags_learns_memory_cores_and_duration(env):
    env.gq("gpus", "0")
    gate = env.tmp / "go"
    cmd = ["python3", "-c", f"import os,time\nwhile not os.path.exists('{gate}'): time.sleep(0.05)",
           "train.py"]
    first = env.submit(*cmd)
    r = env.job(first)
    # Inline code (python -c): the name starts with the interpreter, not with
    # an argument after the code (round 3, R3-5).
    assert r["learn"] == 1 and r["mem_mb"] == 0 and r["name"].startswith("python3 -c")
    s = env.sched()
    s.tick()
    r = env.job(first)
    assert r["state"] == "RUNNING" and r["mem_mb"] == 95000   # whole free GPU while learning
    other = env.submit("--mem", "1G", "--", "true")
    s.tick()
    assert env.job(other)["state"] == "PENDING"                # nothing squeezes in
    env.set_app(0, r["pid"], 30000)                             # measured peak
    s.tick()
    gate.write_text("")
    env.wait_state(s, first, "DONE")
    assert env.job(first)["peak_mb"] == 30000
    out = cli_out(env, "run", *cmd)
    nxt = int(out[0])
    r = env.job(nxt)
    assert r["learn"] == 0 and r["mem_mb"] == 33536             # 30000*1.1+512, 256 MiB steps
    assert "peak of 1 earlier runs" in out[1]
    import gpuq.sched as sch
    assert sch.duration(store.connect(), r)[1] is True          # estimate from history


def cli_out(env, *args):
    import contextlib
    import io
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        cli.main(list(args))
    return o.getvalue().strip(), e.getvalue()


def test_plan_toml_chain(env):
    (env.tmp / "plan.toml").write_text('''
[defaults]
mem = "1G"
cores = 0
[[job]]
name = "train"
cmd = "sh -c 'echo model > model.txt'"
[[job]]
name = "eval"
cmd = "sh -c 'cat model.txt > metrics.txt'"
after = ["train"]
expect = "metrics.txt"
[[job]]
name = "summary"
cmd = ["sh", "-c", "cat metrics.txt > summary.txt"]
after = ["eval"]
''')
    ids = [int(line.split()[0]) for line in env.gq("plan", "plan.toml").splitlines()]
    assert env.job(ids[2])["after_ok"] == json.dumps([ids[1]])
    s = env.sched()
    env.wait_state(s, ids[2], "DONE")
    assert (env.tmp / "summary.txt").read_text().strip() == "model"


def test_plan_text_with_chain_and_yaml(env):
    (env.tmp / "cmds.txt").write_text("# a sweep\ntrue --lr 1\ntrue --lr 2\n")
    ids = [int(x.split()[0]) for x in env.gq("plan", "--chain", "cmds.txt").splitlines()]
    assert env.job(ids[1])["after_ok"] == json.dumps([ids[0]])
    pytest.importorskip("yaml")
    (env.tmp / "p.yaml").write_text("jobs:\n - {name: a, cmd: 'true', mem: 1G}\n"
                                    " - {name: b, cmd: 'true', mem: 1G, after: [a]}\n")
    y = [int(x.split()[0]) for x in env.gq("plan", "p.yaml").splitlines()]
    assert env.job(y[1])["after_ok"] == json.dumps([y[0]])


def test_plan_unknown_name_says_what_to_do(env):
    (env.tmp / "bad.toml").write_text('[[job]]\ncmd = "true"\nafter = ["nope"]\n')
    with pytest.raises(SystemExit, match="unknown job 'nope'"):
        env.gq("plan", "bad.toml")


def test_shell_only_when_asked(env):
    j = env.submit("--mem", "1G", "--", "echo", "a;", "touch", "x")
    assert json.loads(env.job(j)["cmd"]) == ["echo", "a;", "touch", "x"]
    k = env.submit("--mem", "1G", "--shell", "echo hi && touch y")
    assert json.loads(env.job(k)["cmd"])[:2] == ["/bin/sh", "-c"]
    env.wait_state(env.sched(), j, "DONE")
    assert not (env.tmp / "x").exists()


@pytest.fixture
def ui(env):
    srv, u = web.make_server(0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]

    def req(path, body=None, token=u.token, host=f"localhost:{port}"):
        r = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                   data=json.dumps(body).encode() if body is not None else None,
                                   headers={"X-Gq-Token": token, "Host": host,
                                            "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r) as f:
                return f.status, json.loads(f.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    req.port = port
    yield req
    srv.shutdown()


def test_ui_api_and_actions(env, ui):
    a = env.submit("--mem", "1G", "--hold", "--name", "a", "--", "true")
    b = env.submit("--mem", "1G", "--hold", "--name", "b", "--", "true")
    code, st = ui("/api/state")
    assert code == 200 and {j["id"] for j in st["jobs"]} == {a, b}
    assert st["me"]["user"] and len(st["gpus"]) == 4 and "bars" in st
    assert ui("/api/state", token="wrong")[0] == 403
    assert ui("/api/state", host="evil.example:80")[0] == 403
    assert ui(f"/api/job/{b}/move", {"before": a})[0] == 200
    assert env.job(b)["seq"] < env.job(a)["seq"]
    assert ui(f"/api/job/{a}/set", {"prio": 5, "gpu_ids": "2", "mode": "reserved"})[0] == 200
    r = env.job(a)
    assert (r["prio"], r["gpu_ids"], r["mode"]) == (5, "2", "reserved")
    assert ui(f"/api/job/{a}/release", {})[0] == 200 and env.job(a)["state"] == "PENDING"
    assert ui(f"/api/job/{a}/hold", {})[0] == 200 and env.job(a)["state"] == "HELD"
    code, err = ui(f"/api/job/{a}/cancel", {})
    assert code == 400 and "confirm" in err["error"]           # confirmation step
    assert ui(f"/api/job/{a}/cancel", {"confirm": True})[0] == 200
    code, res = ui(f"/api/job/{a}/retry", {})
    assert code == 200 and env.job(res["result"]["id"])["name"] == "a", res
    assert ui("/api/config", {"gpus": "1,3", "cores": "176-183"})[0] == 200
    assert ui("/api/state")[1]["config"]["gpus"] == "1,3"
    code, d = ui(f"/api/job/{b}")
    assert code == 200 and "log_tail" in d and any("SUBMIT" in e for e in d["events"])
    assert ui("/api/prefs", {"tour_seen": True})[0] == 200
    assert ui("/api/state")[1]["prefs"]["tour_seen"] is True


def test_ui_changes_many_jobs_at_once(env, ui):
    a, b, c = (env.submit("--mem", "1G", "--hold", "--name", n, "--", "true") for n in "abc")
    assert ui("/api/jobs/set", {"ids": [b, c], "gpu_ids": "2", "prio": 4, "mem": "3G"})[0] == 200
    assert [(env.job(j)["gpu_ids"], env.job(j)["prio"], env.job(j)["mem_mb"]) for j in (a, b, c)] \
        == [(None, 0, 1024), ("2", 4, 3072), ("2", 4, 3072)]
    assert ui("/api/jobs/move", {"ids": [a, c], "first": True})[0] == 200
    assert [j["id"] for j in sorted(ui("/api/state")[1]["jobs"],
                                    key=lambda j: (-j["prio"], j["seq"]))] == [a, c, b]
    code, err = ui("/api/jobs/set", {"ids": [99, a], "prio": 1})   # one refusal, the other done
    assert code == 400 and "no job 99" in err["error"] and env.job(a)["prio"] == 1
    assert "confirm" in ui("/api/jobs/cancel", {"ids": [a, b]})[1]["error"]
    assert ui("/api/jobs/cancel", {"ids": [a, b], "confirm": True})[0] == 200
    assert env.job(a)["state"] == env.job(b)["state"] == "CANCELLED"
    for bad in ("1", ["1"], [True], [-1], None):
        assert "list of job ids" in ui("/api/jobs/hold", {"ids": bad})[1]["error"]


def test_ui_page_is_self_contained(env, ui):
    page = web.page_html()
    assert "http://" not in page and "https://" not in page
    assert re.findall(r'(?:src|href)="([^"]*)"', page) == ["/app.css", "/app.js"]
    js = web.read_web("app.js")
    assert "fetch(" in js and not re.search(r"fetch\(\s*['\"`]https?:", js)


class _Check(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        for k, v in attrs:
            assert not (k in ("src", "href") and v and "//" in v), (k, v)


def test_static_gantt_html(env):
    env.submit("--mem", "1G", "--est", "1h", "--name", "x</script><b>", "--", "true")
    path = env.tmp / "g.html"
    env.gq("gantt", "--html", str(path))
    text = path.read_text()
    p = _Check()
    p.feed(text)
    assert "svg" in p.tags and "script" in p.tags and "GQ_STATIC" in text
    assert "x</script><b>" not in text     # escaped inside the data block


def test_examples_and_init_noninteractive(env, monkeypatch, tmp_path):
    out = env.gq("examples")
    for word in ("gq run python train.py", "--after", "sweep", "--mode reserved", "--when-file"):
        assert word in out
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    out = env.gq("init", "--yes", "--gpus", "1,2", "--mode", "shareable",
                 "--notify-cmd", "echo done", "--theme", "dark")
    p = store.load_prefs()
    assert p["default_gpus"] == "1,2" and p["notify_cmd"] == "echo done"
    assert p["theme"] == "dark" and p["tour_seen"] is False
    assert "demo" in out and "gq run" in out and "gq top" in out
    demo = max(r["id"] for r in api.call("jobs", all=True))
    assert env.job(demo)["name"] == "demo" and env.job(demo)["gpu_ids"] == "1,2"


def test_notify_hook_runs_on_end(env, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    flag = tmp_path / "notified"
    env.gq("notify", "--cmd", f'echo "$GPUQ_JOB_ID $GPUQ_JOB_STATE" > {flag}')
    j = env.submit("--mem", "1G", "--", "false")
    env.wait_state(env.sched(), j, "FAILED")
    end = time.time() + 10
    while not flag.exists() and time.time() < end:
        time.sleep(0.05)
    assert flag.read_text().split() == [str(j), "FAILED"]


def test_run_autostarts_the_agent(env, monkeypatch):
    monkeypatch.delenv("GPUQ_NO_AUTOSTART")
    j = env.submit("--mem", "1G", "--", "true")
    pid = api.agent_pid()
    assert pid and pid > 1  # before the try: kill(-1) would end every process of the user
    try:
        end = time.time() + 15
        while env.job(j)["state"] != "DONE" and time.time() < end:
            time.sleep(0.1)
        assert env.job(j)["state"] == "DONE"
    finally:
        os.kill(pid, signal.SIGTERM)


def test_tui_frames(env):
    snap = api.call("snapshot")
    lines, ids = tui.frame(snap, width=100, height=30)
    assert ids == [] and len(lines) == 30 and "GPUQ TOP" in lines[0]
    assert "Nothing runs or waits" in "\n".join(lines) and "q quit" in lines[-1]
    env.gq("caps", "--max-queued", "1000")  # 120 waiting jobs: above the default 100
    for i in range(120):
        env.submit("--mem", "1G", "--hold", "--name", f"job{i}" * 5, "--", "true")
    snap = api.call("snapshot")
    lines, ids = tui.frame(snap, sel=110, width=60, height=24, folded=False)
    assert len(ids) == 120 and len(lines) == 24
    assert tui.frame(snap, width=100, height=30)[1] == ids[:1]  # alike: one line
    mark = [t for t in lines if t.startswith("▸ ")]
    assert len(mark) == 1 and mark[0].split()[2] == f"#{ids[110]}"  # selection stays visible
    assert all(len(t) < 60 for t in lines)
    assert any("above" in t and "below" in t for t in lines)
    assert "\x1b[" not in "\n".join(lines)                           # no colour unless asked
    colored, _ = tui.frame(snap, sel=3, width=120, height=40, color=True)
    assert "\x1b[" in colored[0] and len(colored) == 40
    assert lines[0].startswith(" GPUQ TOP ")
    assert any(t.startswith("  GPU 0  LOAD ") and "░" in t for t in lines)
    assert any(t.startswith("┼ QUEUE ") and t.endswith("─┼") for t in lines)
    lines, _ = tui.page("keys", "", tui.help_lines(looks.Look()), 0, 100, 40, looks.Look())
    assert any("pin it to GPUs" in t for t in lines) and len(lines) == 40
    lines, _ = tui.frame(snap, width=130, height=30, query="job7job7", mine_only=True)
    assert "search: job7job7" in lines[0] and "my jobs only" in lines[0]
    out = env.gq("top", "--once", "--width", "100", "--height", "30")
    assert "GPU 0" in out and "GPUQ TOP" in out
    done = env.submit("--mem", "1G", "--hold", "--", "true")
    env.gq("cancel", str(done))
    snap = api.call("snapshot")
    lines, ids = tui.frame(snap, width=100, height=30)                # finished: hidden, counted
    assert done not in ids and any("f: 1 finished" in t for t in lines)
    lines, ids = tui.frame(snap, width=100, height=30, finished=True)
    assert done in ids and not any("f: 1 finished" in t for t in lines)


def test_top_gpu_tree_and_sparkline():
    """gq top: each GPU with its load and memory on a line, its jobs as a tree under it;
    the 6 main colours print as plain 8-colour ANSI codes."""
    job = dict(id=6, user="alice", uid=1, name="train", state="RUNNING", mem_mb=40960,
               mode="shareable", start_ts=1_800_000_000 - 4500, end_ts=None, used={0: 32768},
               gpus="0", gpu_ids=None, ngpus=1, prio=0, reason=None, seq=1, cores=0)
    card = dict(index=0, total=96000, free=40000, util=85, allowed=True, ours_used=32768,
                foreign_used=3000, reserved=0, avail=38000, jobs=[6], reserved_by=[],
                foreign=[dict(pid=4242, mem=3000, user="bob")])
    snap = dict(now=1_800_000_000, me=dict(user="alice", uid=1), gpus=[card], jobs=[job],
                ended=dict(count=0, failed_today=0),
                bars=[], cores=dict(pool=32, used=8, free=24), config=dict(gpus="all"))
    lines, _ = tui.frame(snap, width=120, height=40, hist={0: [0, 50, 100]}, timeline=False)
    gpu = next(t for t in lines if t.startswith("  GPU 0"))
    dots = " " * 10 + "\u2800\u28fc"                                    # two samples a cell, fixed width 12
    assert f"LOAD  85% {dots}   MEM ██████░░░░ 55/94G   37G free" in gpu
    job_ln, proc_ln = lines[lines.index(gpu) + 1], lines[lines.index(gpu) + 2]
    assert job_ln.startswith("▸   ├─ ") and job_ln.split()[2:] == \
        ["#6", "alice", "train", "32.0/40.0G", "1h15m"]
    assert proc_ln.startswith("    └─ ") and proc_ln.split()[1:] == \
        ["pid", "4242", "bob", "not", "gpuq", "2.9G"]
    colored, _ = tui.frame(snap, width=120, height=40, color=True)
    assert "\x1b[0;32m" in "\n".join(colored) and "\x1b[0;1;32m" in colored[0]


def test_compact_ages():
    from gpuq.gantt import dur
    assert [dur(s) for s in (20, 420, 4 * 3600, 4 * 3600 + 720, 3 * 86400 + 5 * 3600)] == \
        ["<1m", "7m", "4h", "4h12m", "3d5h"]


class FakeNvml:
    """The calls of libnvidia-ml that gpuq uses, filling the same C structures."""
    def nvmlDeviceGetCount_v2(self, n):
        n._obj.value = 2
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, i, h):
        h._obj.value = i + 1
        return 0 if i == 0 else 15  # GPU 1 is lost

    def nvmlDeviceGetMemoryInfo(self, h, m):
        m._obj.total, m._obj.free = 80 << 30, 60 << 30
        return 0

    def nvmlDeviceGetUUID(self, h, buf, size):
        buf.value = b"GPU-x"
        return 0

    def nvmlDeviceGetUtilizationRates(self, h, u):
        u._obj.gpu = 37
        return 0

    def nvmlDeviceGetComputeRunningProcesses_v3(self, h, n, buf):
        if n._obj.value < 300:
            return gpu.INSUFFICIENT_SIZE
        buf[0].pid, buf[0].used = 7, 2 << 30
        buf[1].pid, buf[1].used = 8, gpu.NO_VALUE
        n._obj.value = 2
        return 0


def test_nvml_reader(monkeypatch):
    monkeypatch.delenv("GPUQ_NVSMI", raising=False)
    monkeypatch.setattr(gpu, "_NVML", FakeNvml())
    assert gpu.read_gpus() == {0: dict(index=0, uuid="GPU-x", total=81920, free=61440, util=37,
                                       apps=[(7, 2048), (8, 0)])}


def test_nvml_failure_falls_back_to_nvidia_smi(env, monkeypatch):
    class Old(FakeNvml):
        nvmlDeviceGetComputeRunningProcesses_v3 = property()  # AttributeError: an old driver
    smi = os.environ["GPUQ_NVSMI"]
    monkeypatch.delenv("GPUQ_NVSMI")
    monkeypatch.setattr(gpu, "nvsmi", lambda: smi)
    monkeypatch.setattr(gpu, "_NVML", Old())
    assert len(gpu.read_gpus()) == 4 and gpu._NVML is None  # the next read tries NVML again


def test_doctor_reports_mode(env):
    out = env.gq("doctor")
    assert "private mode" in out and "4 GPUs" in out


def test_clear_error_messages(env):
    with pytest.raises(SystemExit, match="no command given"):
        env.gq("run")
    with pytest.raises(SystemExit, match="there is no job 99"):
        env.gq("cancel", "99")
    with pytest.raises(SystemExit, match="bad memory size"):
        env.gq("run", "--mem", "lots", "true")



def test_ui_serves_the_page(env, ui):
    r = urllib.request.Request(f"http://127.0.0.1:{ui.port}/",
                               headers={"Host": f"localhost:{ui.port}"})
    with urllib.request.urlopen(r) as f:
        body = f.read().decode()
        assert f.headers["Content-Type"].startswith("text/html")
    assert body.startswith("<!DOCTYPE html>") and "window.GQ_STATIC = {" not in body


def test_init_offers_shell_lines_and_asks_first(env, tmp_path, monkeypatch, capsys):
    from gpuq import onboard
    rc = tmp_path / "bashrc"
    rc.write_text("export A=1\n")
    monkeypatch.setattr(onboard.shutil, "which", lambda name: None)  # gq not on PATH
    assert onboard.shell_setup("ask", lambda q: "n", rc=str(rc)) is False
    out = capsys.readouterr().out
    assert "+alias gq=" in out and "+alias gpuq=" in out          # the diff is shown
    assert rc.read_text() == "export A=1\n"                        # nothing changed on "n"
    assert onboard.shell_setup("ask", lambda q: "y", rc=str(rc)) is True
    text = rc.read_text()
    assert text.startswith("export A=1\n") and text.count(onboard.BEGIN) == 1
    assert onboard.shell_setup("ask", lambda q: "y", rc=str(rc)) is False   # idempotent
    assert onboard.shell_setup("no", lambda q: "y", rc=str(tmp_path / "other")) is False


def test_ui_builder_flattens_nested_children():
    """The job detail passes [[dt, dd], ...] to h(): one-level flat() turned
    each pair into the text "[object HTMLElement],[object HTMLElement]"."""
    src = (web.WEB + "/app.js")
    with open(src, encoding="utf-8") as f:
        assert "kids.flat(Infinity)" in f.read()
