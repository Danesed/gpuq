"""Admission: packing, reservations, GPU set, multi-GPU, shareable vs reserved."""
import pytest

from gpuq import store


def test_best_fit_packs_one_gpu_first(env):
    env.gq("gpus", "0,1")
    ids = [env.submit("--mem", "30G", "--cores", "0", "--", "sleep", "30") for _ in range(4)]
    s = env.sched()
    s.tick()
    assert [env.job(i)["gpus"] for i in ids] == ["0", "0", "0", "1"]


def test_reservation_blocks_over_admission(env):
    env.gq("gpus", "0")
    a = env.submit("--mem", "60G", "--cores", "0", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    ja = env.job(a)
    assert ja["state"] == "RUNNING"
    env.set_app(0, ja["pid"], 10000)  # job A ramps: uses 10 GB of its 60 GB peak
    b = env.submit("--mem", "40G", "--cores", "0", "--", "sleep", "30")
    s.tick()
    # nvidia-smi free = 85000 MiB, but A still needs 61440 - 10000 = 51440 MiB.
    assert env.job(b)["state"] == "PENDING"
    assert env.job(b)["reason"] == "wait: GPU memory"
    assert "RESERVED" in env.gq("status", "-v")
    env.gq("cancel", a, "--grace", "2")
    env.set_app(0, ja["pid"], 0)
    assert env.wait_state(s, b, "RUNNING")["gpus"] == "0"


def test_multi_gpu_needs_all_at_once(env):
    env.gq("gpus", "0,1")
    env.set_base(1, 90000)  # GPU 1 is almost full (foreign memory)
    j = env.submit("--mem", "20G", "--gpus", "2", "--cores", "0", "--",
                   "sh", "-c", "echo $CUDA_VISIBLE_DEVICES > cvd.txt; sleep 30")
    s = env.sched()
    s.tick()
    assert env.job(j)["state"] == "PENDING"
    env.set_base(1, 0)
    assert env.wait_state(s, j, "RUNNING")["gpus"] == "0,1"
    env.run_until(s, lambda: (env.tmp / "cvd.txt").exists())
    assert (env.tmp / "cvd.txt").read_text().strip() == "0,1"


def test_gpu_set_change_at_runtime(env):
    env.gq("gpus", "0")
    env.set_base(0, 94000)
    j = env.submit("--mem", "10G", "--cores", "0", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert env.job(j)["state"] == "PENDING"
    env.gq("gpus", "2,3")       # no restart; GPU 0 and 1 are now excluded
    s.tick()
    assert env.job(j)["gpus"] in ("2", "3")
    # excluded GPUs are never used, even when they have the most free memory
    env.set_base(2, 80000)
    env.set_base(3, 80000)
    k = env.submit("--mem", "20G", "--cores", "0", "--", "sleep", "30")
    s.tick()
    assert env.job(k)["state"] == "PENDING"


def test_headroom(env):
    env.gq("gpus", "0")
    env.gq("headroom", "10G")
    with pytest.raises(SystemExit, match="never fit"):   # refused at submit (N5)
        env.submit("--mem", "90G", "--cores", "0", "--", "sleep", "30")
    env.gq("headroom", "")
    j = env.submit("--mem", "90G", "--cores", "0", "--", "sleep", "30")
    env.gq("headroom", "10G")                  # the settings changed after the submit
    s = env.sched()
    s.tick()
    assert env.job(j)["reason"] == "never fits on allowed GPUs"


def test_pinned_gpu_ids(env):
    j = env.submit("--mem", "1G", "--gpu-ids", "3", "--cores", "0", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert env.job(j)["gpus"] == "3"


def test_shareable_jobs_share_a_gpu(env):
    env.gq("gpus", "0")
    a = env.submit("--mem", "10G", "--cores", "0", "--", "sleep", "30")
    b = env.submit("--mem", "10G", "--cores", "0", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert env.job(a)["gpus"] == env.job(b)["gpus"] == "0"


def test_reserved_waits_for_our_jobs_and_blocks_others(env):
    env.gq("gpus", "0")
    a = env.submit("--mem", "10G", "--cores", "0", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    r = env.submit("--mode", "reserved", "--cores", "0", "--", "sleep", "30")
    s.tick()
    assert env.job(r)["state"] == "PENDING" and env.job(r)["reason"] == "wait: GPU free"
    env.gq("cancel", a, "--grace", "2")
    assert env.wait_state(s, r, "RUNNING")["mode"] == "reserved"
    b = env.submit("--mem", "1G", "--cores", "0", "--", "sleep", "30")
    s.tick()
    assert env.job(b)["state"] == "PENDING"   # GPU 0 is reserved by r


def test_exclusive_is_alias_of_reserved(env):
    j = env.submit("--exclusive", "--cores", "0", "--", "true")
    assert env.job(j)["mode"] == "reserved"


def test_require_idle_waits_for_foreign_process(env):
    env.gq("gpus", "0")
    env.set_app(0, 999999, 2000)  # foreign process (not one of our groups)
    plain = env.submit("--mode", "reserved", "--cores", "0", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert env.job(plain)["state"] == "RUNNING"   # foreign process allowed by default
    assert "foreign: pid 999999" in env.gq("status", "-v")
    assert "foreign: pid 999999" in env.gq("status")
    env.gq("cancel", plain, "--grace", "2")
    idle = env.submit("--mode", "reserved", "--require-idle", "--cores", "0", "--",
                      "sleep", "30")
    s.tick()
    assert env.job(idle)["state"] == "PENDING"
    env.set_app(0, 999999, 0)
    env.wait_state(s, idle, "RUNNING")


def test_parse_units():
    assert store.parse_mem("40G") == 40960
    assert store.parse_mem("512") == 512
    assert store.parse_dur("1h30m") == 5400
    assert store.parse_cpus("1-3,7") == {1, 2, 3, 7}
