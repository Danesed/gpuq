"""Dependencies and triggers."""


def test_after_ok_chain_and_failure_cascade(env):
    a = env.submit("--mem", "1G", "--cores", "0", "--", "true")
    b = env.submit("--mem", "1G", "--cores", "0", "--after", a, "--", "true")
    bad = env.submit("--mem", "1G", "--cores", "0", "--", "false")
    c = env.submit("--mem", "1G", "--cores", "0", "--after", bad, "--", "true")
    d = env.submit("--mem", "1G", "--cores", "0", "--after-any", bad, "--", "true")
    s = env.sched()
    s.tick()
    assert env.job(b)["state"] == "PENDING" and env.job(b)["reason"] == f"wait: after {a}"
    assert env.wait_state(s, b, "DONE")["start_ts"] >= env.job(a)["end_ts"]
    assert env.wait_state(s, c, "FAILED")["reason"] == f"dependency {bad} failed"
    assert env.wait_state(s, d, "DONE")


def test_file_trigger(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--when-file", "ready.flag", "--", "true")
    s = env.sched()
    s.tick()
    assert env.job(j)["reason"] == "trigger: file"
    (env.tmp / "ready.flag").write_text("")
    env.wait_state(s, j, "DONE")


def test_log_trigger(env):
    log = env.tmp / "status.log"
    log.write_text("step 1 ok\n")
    j = env.submit("--mem", "1G", "--cores", "0", "--when-log", "status.log:^ALL_DONE$",
                   "--", "true")
    s = env.sched()
    s.tick()
    assert env.job(j)["reason"] == "trigger: log"
    log.write_text("step 1 ok\nALL_DONE_NOT\n")
    s.tick()
    assert env.job(j)["state"] == "PENDING"
    log.write_text("step 1 ok\nALL_DONE\n")
    env.wait_state(s, j, "DONE")


def test_hold_and_release(env):
    j = env.submit("--mem", "1G", "--cores", "0", "--hold", "--", "true")
    s = env.sched()
    s.tick()
    assert env.job(j)["state"] == "HELD"
    env.gq("release", j)
    env.wait_state(s, j, "DONE")


def test_priority_then_fifo(env):
    env.gq("gpus", "0")
    env.set_base(0, 94000)
    low = env.submit("--mem", "10G", "--cores", "0", "--", "sleep", "30")
    high = env.submit("--mem", "10G", "--cores", "0", "--prio", "5", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    env.set_base(0, 75000)  # room for one job only
    s.tick()
    assert env.job(high)["state"] == "RUNNING" and env.job(low)["state"] == "PENDING"
