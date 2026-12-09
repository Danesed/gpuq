#!/usr/bin/env python3
"""Fake nvidia-smi for tests. It reads the JSON file named by $GPUQ_FAKE_STATE:
{"gpus": [{"total": MiB, "base": MiB used by nobody we know}],
 "apps": [{"gpu": i, "pid": p, "mem": MiB}], "numa": [node of GPU0, ...]}
It touches no GPU.
"""
import json
import os
import sys

st = json.load(open(os.environ["GPUQ_FAKE_STATE"]))
args = sys.argv[1:]
if args[:1] == ["topo"]:
    n = len(st["gpus"])
    print("\t\x1b[4m" + "\t".join(f"GPU{i}" for i in range(n))
          + "\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m")
    for i in range(n):
        numa = st.get("numa", ["N/A"] * n)[i]
        cells = [" X " if k == i else "SYS" for k in range(n)]
        print(f"GPU{i}\t" + "\t".join(cells) + f"\t0-1\t{numa}\t\tN/A")
elif args[0].startswith("--query-gpu"):
    for i, g in enumerate(st["gpus"]):
        used = g.get("base", 0) + sum(a["mem"] for a in st.get("apps", []) if a["gpu"] == i)
        print(f"{i}, GPU-fake-{i}, {g['total']}, {g['total'] - used}, {g.get('util', 0)}")
elif args[0].startswith("--query-compute-apps"):
    for a in st.get("apps", []):
        print(f"GPU-fake-{a['gpu']}, {a['pid']}, {a['mem']}")
else:
    sys.exit(f"fake nvidia-smi: unsupported {args}")
if args[0].startswith("--query") and st.get("garbage"):  # rows a broken driver may print
    sys.stdout.flush()
    for g in st["garbage"]:
        sys.stdout.buffer.write(bytes.fromhex(g) + b"\n")
