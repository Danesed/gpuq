"""CPU core partitioning: disjoint sets, NUMA preference, flex, release, re-adoption."""
import os

from gpuq import store

POOL = "176-187"  # inside the taskset range the tests run in


def cpus(env, jid):
    return store.parse_cpus(env.job(jid)["cpus"])


def test_disjoint_sets_and_wait_when_short(env):
    env.gq("cores", POOL)
    ids = [env.submit("--mem", "1G", "--cores", "3", "--threads", "--", "sh", "-c",
                      "echo $OMP_NUM_THREADS $MKL_NUM_THREADS > omp_$GPUQ_JOB_ID; sleep 30")
           for _ in range(5)]
    s = env.sched()
    s.tick()
    sets = [cpus(env, i) for i in ids[:4]]
    assert all(len(x) == 3 for x in sets)
    assert len(set().union(*sets)) == 12            # pairwise disjoint
    assert env.job(ids[4])["reason"] == "wait: CPU cores"
    r = env.job(ids[0])
    env.run_until(s, lambda: (env.tmp / f"omp_{ids[0]}").exists())
    assert (env.tmp / f"omp_{ids[0]}").read_text().split() == ["3", "3"]
    assert os.sched_getaffinity(r["pid"]) == sets[0]   # applied to the real process


def test_user_thread_env_wins(env):
    j = env.submit("--mem", "1G", "--cores", "2", "--threads", "--env", "OMP_NUM_THREADS=1", "--",
                   "sh", "-c", "echo $OMP_NUM_THREADS > omp.txt")
    env.wait_state(env.sched(), j, "DONE")
    assert (env.tmp / "omp.txt").read_text().strip() == "1"


def test_numa_preference(env, monkeypatch):
    nodes = env.tmp / "nodes"
    for n, first in ((0, 176), (1, 177)):
        (nodes / f"node{n}").mkdir(parents=True)
        (nodes / f"node{n}" / "cpulist").write_text(
            ",".join(str(c) for c in range(first, 192, 2)))
    monkeypatch.setenv("GPUQ_SYS_NODE", str(nodes))
    env.set_gpus(4, numa=[0, 0, 1, 1])
    env.gq("cores", "176-191")
    a = env.submit("--mem", "1G", "--gpu-ids", "2", "--cores", "3", "--", "sleep", "30")
    b = env.submit("--mem", "1G", "--gpu-ids", "0", "--cores", "3", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert all(c % 2 == 1 for c in cpus(env, a))   # GPU 2 -> node 1 -> odd cores
    assert all(c % 2 == 0 for c in cpus(env, b))   # GPU 0 -> node 0 -> even cores


def test_numa_fallback_without_topology(env):
    j = env.submit("--mem", "1G", "--cores", "2", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert len(cpus(env, j)) == 2


def test_cores_flex(env):
    env.gq("cores", "176-179")
    a = env.submit("--mem", "1G", "--cores", "3", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    flex = env.submit("--mem", "1G", "--cores", "4", "--cores-flex", "--", "sleep", "30")
    rigid = env.submit("--mem", "1G", "--cores", "2", "--", "sleep", "30")
    s.tick()
    assert len(cpus(env, flex)) == 1 and not cpus(env, flex) & cpus(env, a)
    assert env.job(rigid)["state"] == "PENDING"


def test_release_on_end_and_readopt_after_restart(env):
    env.gq("cores", "176-179")
    gate = env.tmp / "go"
    a = env.submit("--mem", "1G", "--cores", "4", "--", "sh", "-c",
                   f"while [ ! -e {gate} ]; do sleep 0.1; done")
    s = env.sched()
    s.tick()
    assert len(cpus(env, a)) == 4
    s2 = env.sched()                                 # a restarted daemon
    b = env.submit("--mem", "1G", "--cores", "2", "--", "true")
    s2.tick()
    assert env.job(b)["reason"] == "wait: CPU cores"  # a's cores are still in use
    assert f"ADOPT id={a}" in env.events()
    gate.write_text("")
    env.wait_state(s2, a, "DONE")
    env.wait_state(s2, b, "DONE")                    # cores came back


def test_core_reserve(env):
    env.gq("cores", "176-179", "--reserve", "176-177")
    j = env.submit("--mem", "1G", "--cores", "2", "--", "sleep", "30")
    s = env.sched()
    s.tick()
    assert cpus(env, j) == {178, 179}


def test_avoid_cores_busy_with_foreign_load(env, monkeypatch):
    stat = env.tmp / "stat"

    def write(busy176):
        lines = ["cpu 0 0 0 0"]
        for c in range(176, 180):
            b = busy176 if c == 176 else 0
            lines.append(f"cpu{c} {b} 0 0 {1000 - b} 0")
        stat.write_text("\n".join(lines) + "\n")

    monkeypatch.setenv("GPUQ_PROC_STAT", str(stat))
    monkeypatch.setenv("GPUQ_BUSY_CORE", "0.5")
    env.gq("cores", "176-179")
    write(0)
    s = env.sched()
    s.tick()                     # first sample
    stat.write_text(stat.read_text().replace("cpu176 0 0 0 1000", "cpu176 900 0 0 1100"))
    j = env.submit("--mem", "1G", "--cores", "3", "--", "sleep", "30")
    s.tick()
    assert cpus(env, j) == {177, 178, 179}
