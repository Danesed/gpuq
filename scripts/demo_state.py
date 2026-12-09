#!/usr/bin/env python3
"""Build a demo queue with fake GPUs, for screenshots and for trying the UI.

No real GPU is used: a fake nvidia-smi reports 4 GPUs, and the jobs are
`sleep`. Other users are simulated by relabelling some rows.

Usage:
  python scripts/demo_state.py DIR          build it (prints the env to export)
  eval "$(python scripts/demo_state.py DIR --env)"; gq ui     look at it
  python scripts/demo_state.py DIR --stop   kill the demo processes
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(ROOT, "tests", "fake_nvidia_smi.py")


def envvars(d):
    return {"GPUQ_HOME": f"{d}/state", "HOME": f"{d}/home", "GPUQ_NVSMI": FAKE,
            "GPUQ_FAKE_STATE": f"{d}/smi.json", "GPUQ_NO_AUTOSTART": "1",
            "GPUQ_SOCKET": f"{d}/none.sock", "GPUQ_SYS_NODE": f"{d}/nodes",
            "PYTHONPATH": ROOT}


def main():
    d = os.path.abspath(sys.argv[1])
    if "--env" in sys.argv:
        print("\n".join(f"export {k}={v}" for k, v in envvars(d).items()))
        return
    if "--stop" in sys.argv:
        with open(f"{d}/pids.json") as f:
            for pid in json.load(f):
                try:
                    os.killpg(pid, 15)
                except OSError:
                    pass
        return
    os.makedirs(f"{d}/state", mode=0o700, exist_ok=True)
    os.makedirs(f"{d}/home", exist_ok=True)
    os.makedirs(f"{d}/work", exist_ok=True)
    for n, first in ((0, 0), (1, 1)):
        os.makedirs(f"{d}/nodes/node{n}", exist_ok=True)
        with open(f"{d}/nodes/node{n}/cpulist", "w") as f:
            f.write(",".join(str(c) for c in range(first, 192, 2)))
    os.environ.update(envvars(d))
    sys.path.insert(0, ROOT)
    from gpuq import api, sched, store
    smi = {"gpus": [{"total": 95830, "base": 0, "util": u} for u in (64, 91, 12, 0)],
           "apps": [], "numa": [0, 0, 1, 1]}

    def save():
        with open(f"{d}/smi.json", "w") as f:
            json.dump(smi, f)
    save()
    db = store.connect()
    store.set_config(db, "daemon_core", "none")
    store.set_config(db, "cores", "48-191")
    store.set_config(db, "core_reserve", "48-49")
    store.set_config(db, "gpus", "0,1,2,3")
    store.save_prefs(tour_seen=True)
    cwd = f"{d}/work"
    W = dict(cwd=cwd)
    now = time.time()
    # history (finished jobs, backdated)
    hist = [("prep-data --split train", "DONE", 9.5, 8.6, 1, 4000),
            ("train --lr 3e-4", "DONE", 8.5, 4.2, 0, 41000),
            ("train --lr 1e-3", "FAILED", 8.4, 7.9, 2, 88000),
            ("eval --ckpt best.pt", "DONE", 4.1, 3.4, 0, 12000),
            ("bench --batch 64", "DONE", 3.3, 2.6, 3, 70000)]
    for name, state, a, b, g, peak in hist:
        jid = api.submit(["true"], name=name, mem=f"{peak // 1024 + 2}G", cores=8, **W)["id"]
        db.execute("UPDATE jobs SET state=?, start_ts=?, end_ts=?, gpus=?, cpus=?, peak_mb=?, "
                   "exit_code=?, reason=? WHERE id=?",
                   (state, now - a * 3600, now - b * 3600, str(g), "50,52,54,56,58,60,62,64", peak,
                    0 if state == "DONE" else 1,
                    None if state == "DONE" else "exit 1 (OOM after retry)", jid))
    s = sched.Scheduler(system=False)
    s.topo = (sched.numa_of_gpus(), sched.node_cpus())
    run = [("train --lr 1e-4 --epochs 50", "40G", "3h", 8, "0"),
           ("finetune --model vit-l", "30G", "5h", 16, "0"),
           ("train --lr 3e-5 --epochs 80", "60G", "6h", 8, "1"),
           ("sweep lr=0.01", "18G", "2h", 4, "2"),
           ("sweep lr=0.003", "18G", "2h", 4, "2")]
    ids = []
    for name, mem, est, cores, g in run:
        ids.append(api.submit(["sleep", "36000"], name=name, mem=mem, est=est, cores=cores,
                              gpu_ids=g, **W)["id"])
    s.tick()
    ago = [1.2, 0.6, 2.5, 0.4, 0.3]
    pids = []
    for jid, h, (_, mem, _, _, g) in zip(ids, ago, run):
        r = db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        db.execute("UPDATE jobs SET start_ts=? WHERE id=?", (now - h * 3600, jid))
        smi["apps"].append({"gpu": int(g), "pid": r["pid"],
                            "mem": int(store.parse_mem(mem) * 0.8)})
        pids.append(r["pgid"])
    foreign = subprocess.Popen(["bash", "-c", 'exec -a "python finetune_llm.py --rank 0" '
                                "sleep 36000"], start_new_session=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pids.append(foreign.pid)
    smi["apps"].append({"gpu": 3, "pid": foreign.pid, "mem": 21000})
    save()
    # queued work
    T = api.submit(["python", "train.py", "--epochs", "100"], mem="80G", est="4h", cores=8,
                   **W)["id"]
    E = api.submit(["python", "eval.py", "--ckpt", "model.pt"], mem="12G", est="40m",
                   after=[T], expect="metrics.json", **W)["id"]
    api.submit(["python", "summary.py"], mem="1G", est="5m", cores=1, after=[E], **W)
    api.submit(["python", "bench.py", "--batch", "128"], mode="reserved", require_idle=True,
               est="1h", cores=16, name="bench --batch 128 (timing)", **W)
    api.submit(["python", "train.py", "--lr", "1e-5"], mem="85G", est="8h", cores=8, prio=-1,
               **W)
    api.submit(["python", "export.py"], mem="8G", est="20m", hold=True, **W)
    api.submit(["python", "report.py"], mem="2G", est="10m", when_file=f"{cwd}/ready.flag",
               **W)
    s.tick()
    # other users (labels only)
    for jid, (uid, user) in zip([ids[1], ids[3], ids[4]], [(5001, "bob"), (5002, "carol"),
                                                           (5002, "carol")]):
        db.execute("UPDATE jobs SET uid=?, user=? WHERE id=?", (uid, user, jid))
    for jid, (uid, user) in [(2, (5001, "bob")), (5, (5002, "carol"))]:
        db.execute("UPDATE jobs SET uid=?, user=? WHERE id=?", (uid, user, jid))
    with open(f"{d}/pids.json", "w") as f:
        json.dump(pids, f)
    print(f"demo ready in {d}. Look at it:\n  eval \"$(python {sys.argv[0]} {d} --env)\"; "
          f"gq ui\nStop it: python {sys.argv[0]} {d} --stop")


if __name__ == "__main__":
    main()
