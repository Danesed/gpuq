"""`gq init` (per-user setup wizard) and `gq examples` (recipes)."""
import difflib
import os
import shutil
import sys
import time

from . import api, osread, sched, store
from .store import fmt_mem

EXAMPLES = """\
gpuq recipes (copy, paste, change the script names)

0. Your usual command, with gpuq in front. It waits in the queue, runs on a
   free GPU and behaves like the command (output, exit code, Ctrl-C, kill).
     gpuq nohup python train.py --lr 1e-4 > train.log 2>&1 &
     gpuq torchrun --nproc-per-node 2 train.py      (2 GPUs, a free port)
     gpuq vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2 --port 8001

1. One run. No flags: memory, cores and duration are learned from earlier runs.
     gq run python train.py --lr 1e-4

2. A chain: train, then eval, then a summary. Each step starts only if the one
   before it succeeded.
     T=$(gq run -q python train.py --epochs 50)
     E=$(gq run -q --after $T --expect metrics.json python eval.py)
     gq run --after $E python summary.py
   Or as one plan file (plan.toml):
     [[job]]
     name = "train"
     cmd = "python train.py --epochs 50"
     [[job]]
     name = "eval"
     cmd = "python eval.py"
     after = ["train"]
     expect = "metrics.json"
     [[job]]
     name = "summary"
     cmd = "python summary.py"
     after = ["eval"]
   then: gq plan plan.toml

3. A sweep: one job per learning rate, all queued at once.
     for lr in 1e-3 3e-4 1e-4; do gq run -q python train.py --lr $lr; done
   Or put one command per line in sweep.txt and run: gq plan sweep.txt

4. A timing run: the GPU is reserved for it alone, and it waits until no
   other process (also outside gpuq) is on the GPU.
     gq run --mode reserved --require-idle python bench.py

5. Start when a file appears (for example, when another pipeline is done).
     gq run --when-file /data/ready.flag python train.py
   Or when a status log has a matching line:
     gq run --when-log logs/status.log:^ALL_DONE$ python report.py

Look at it:  gq top   ·   gq ui   ·   gq ls   ·   gq logs ID
"""

THREE = """the 3 commands to remember:
  gpuq python train.py        run it through the queue (or gq run: return at once)
  gq top                      live view (or gq ui for the web page)
  gq ls / gq logs ID          your jobs and their logs
more recipes: gq examples"""


def ranges(cpus):
    """{0,1,2,5} -> '0-2,5'."""
    out, run = [], []
    for c in sorted(cpus):
        if run and c != run[-1] + 1:
            out.append(run)
            run = []
        run.append(c)
    if run:
        out.append(run)
    return ",".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in out)


def busy_cores(seconds=1.0):
    a = sched.cpu_times()
    time.sleep(seconds)
    return sched.busy_cpus(a, sched.cpu_times())


def suggest_gpus(snap):
    """Allowed GPUs with little foreign memory and low utilisation."""
    good = [c["index"] for c in snap["gpus"] if c["allowed"]
            and c["foreign_used"] < 0.1 * c["total"] and c["util"] < 50]
    return ",".join(map(str, good)) or "any"


BEGIN, END = "# >>> gpuq >>>", "# <<< gpuq <<<"


def shell_block():
    """Lines for ~/.bashrc: aliases to this install, if gq is not on PATH."""
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
    lines = []
    for name in ("gq", "gpuq"):
        path = os.path.join(here, name)
        if shutil.which(name) is None and os.access(path, os.X_OK):
            lines.append(f"alias {name}='{path}'")
    return [BEGIN, *lines, END] if lines else []


def with_block(text, block):
    """text with the gpuq block replaced (or added at the end)."""
    lines = text.splitlines()
    if BEGIN in lines and END in lines[lines.index(BEGIN):]:
        a = lines.index(BEGIN)
        z = lines.index(END, a)
        lines[a:z + 1] = block
    else:
        lines += ([""] if lines and lines[-1] else []) + block
    return "\n".join(lines) + "\n"


def shell_setup(choice, ask, rc=None):
    """Offer the gpuq aliases in ~/.bashrc. Show the change; edit only on 'y'."""
    rc = rc or os.path.join(os.path.expanduser("~"), ".bashrc")
    block = shell_block()
    if not block:
        print("Shell: gq and gpuq are already on your PATH. Nothing to add.")
        return False
    try:
        old = osread.read_text(rc)  # any bytes of the user's file survive
    except FileNotFoundError:
        old = ""
    new = with_block(old, block)
    if new == old:
        print(f"Shell: {rc} already has the gpuq lines.")
        return False
    print(f"\nShell setup: this change to {rc} makes the commands gq and gpuq work in "
          "new terminals:")
    sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                               rc, rc + " (new)"))
    if choice == "no" or (choice == "ask" and ask("Apply this change? (y/n) [n]: ")
                          .strip().lower() not in ("y", "yes")):
        print("Not changed. You can paste the lines yourself.")
        return False
    tmp = rc + ".gpuq.tmp"
    with open(tmp, "wb") as f:
        f.write(new.encode(osread.ENC, osread.ERR))
    if os.path.exists(rc):
        shutil.copymode(rc, tmp)
    os.replace(tmp, rc)
    print(f"Changed {rc}. Open a new terminal, or run: source {rc}")
    return True


def wizard(a, ask=input):
    interactive = sys.stdin.isatty() and not a.yes and not any(
        [a.gpus, a.cores, a.mode, a.notify_cmd, a.notify_url, a.theme])

    def q(text, default):
        if not interactive:
            return default
        ans = ask(f"{text} [{default}]: ").strip()
        return ans or default

    user, mode = store.my_user(), api.mode()
    print(f"Welcome to gpuq, {user}. Mode: {mode}.")
    if mode == "private":
        print(f"Private mode: only your jobs, state in {store.home()}. "
              + store.MULTI_USER_HELP)
    snap = api.call("snapshot")
    numa = sched.numa_of_gpus()
    print("\nGPUs on this machine:")
    for c in snap["gpus"]:
        fr = ", ".join(f"{f['user']} pid {f['pid']} {fmt_mem(f['mem'])}" for f in c["foreign"])
        print(f"  GPU {c['index']}: {fmt_mem(c['free'])} free of {fmt_mem(c['total'])}, util "
              f"{c['util']}%, NUMA node {numa.get(c['index'], '?')}"
              + ("" if c["allowed"] else ", not in the shared set")
              + (f", other processes: {fr}" if fr else ""))
    gpus = a.gpus or q("Your default GPUs ('any' = all allowed ones)", suggest_gpus(snap))
    if snap["me"]["admin"] and interactive and snap["config"]["gpus"] == "all" and gpus != "any":
        if q(f"Also limit the shared GPU set to {gpus} for everyone? (y/n)", "n") == "y":
            api.call("set_config", gpus=gpus)
    if a.cores and snap["me"]["admin"]:
        api.call("set_config", cores=a.cores)
    elif snap["me"]["admin"] and interactive:
        pool = sched.base_pool(api_db()) if mode == "private" else set(os.sched_getaffinity(0))
        busy = busy_cores()
        sug = ranges(pool - busy)
        print(f"{len(busy)} cores are busy now ({ranges(busy) or 'none'}).")
        v = q("Shared CPU core pool for jobs", snap["config"]["cores"]
              if snap["config"]["cores"] != "all" else sug)
        if v and v != snap["config"]["cores"]:
            api.call("set_config", cores=v)
    mode_pref = a.mode or q("Default mode for your jobs (shareable/reserved)", "shareable")
    ncmd = a.notify_cmd if a.notify_cmd is not None else q(
        "Command to run when one of your jobs ends (empty = none)", "")
    nurl = a.notify_url if a.notify_url is not None else q("Webhook URL (empty = none)", "")
    theme = a.theme or q("Web UI theme (auto/light/dark)", "auto")
    store.save_prefs(default_gpus=None if gpus == "any" else gpus, default_mode=mode_pref,
                     notify_cmd=ncmd, notify_url=nurl, theme=theme, tour_seen=False)
    print(f"Saved your preferences in {store.prefs_path()}")
    shell_setup("no" if not interactive and a.shell_setup == "ask" else a.shell_setup, ask)
    if not a.no_demo:
        res = api.submit([sys.executable, "-c",
                          "import time\nfor i in range(20):\n print('demo', i, flush=True)\n"
                          " time.sleep(1)"], name="demo", mem="256M", cores=1, est="20s")
        api.ensure_agent(quiet=True)
        print(f"Started a 20 s demo job (#{res['id']}). Watch it: gq top  (or gq ui)")
    print("\n" + THREE)


def api_db():
    return store.connect()
