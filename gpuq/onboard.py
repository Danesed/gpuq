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
     gq run --array 1e-3,3e-4,1e-4 python train.py --lr {i}
   Shards of one evaluation, then a job after all of them:
     J=$(gq run -q --array 0-3 python eval.py --shard {i} --nshards {n})
     gq run --after $J python merge.py
   Or put one command per line in sweep.txt and run: gq plan sweep.txt

4. A timing run: the GPU is reserved for it alone, and it waits until no
   other process (also outside gpuq) is on the GPU.
     gq run --mode reserved --require-idle python bench.py

5. Start when a file appears (for example, when another pipeline is done).
     gq run --when-file /data/ready.flag python train.py
   Or when a status log has a matching line:
     gq run --when-log logs/status.log:^ALL_DONE$ python report.py

6. In a container. Name it: gpuq then counts its memory for the job, and
   gq cancel stops it too.
     gq run --shell 'docker run --rm --name train --gpus device=$CUDA_VISIBLE_DEVICES IMAGE python train.py'

7. Go on when jobs ended, if all of them succeeded.
     gq wait 14-17 && ./publish.sh

Look at it:  gq   ·   gq gantt   ·   gq top   ·   gq ui   ·   gq logs ID
"""

AGENTS = """\
# gpuq for AI agents and scripts

gpuq is the GPU job queue of this server. Use it for every GPU process.

## Rules

1. Never start a GPU process directly. Start it with `gpuq CMD` or `gq run CMD`.
2. Do not set `CUDA_VISIBLE_DEVICES`. gpuq picks the GPU and sets it for the job.
3. Read state with `--json`. Do not parse the tables: they are for people.
4. Stop a job with `gq cancel ID`. Do not kill its processes by PID.
5. A `gq` or `gpuq` command line without a real command is refused, never queued.

## Start a job

    gq run -q CMD ...       queue CMD, return at once; stdout is the job id only
    gpuq CMD ...            wait for a GPU, run CMD, wait for its end; same output,
                            same exit code as CMD (use it under nohup, or for short jobs)

In Docker, name the container: `docker run --rm --name NAME --gpus device=$CUDA_VISIBLE_DEVICES ...`
(with `--shell`); gpuq then counts its memory and `gq cancel` stops it. Not `docker run -d`.

CMD runs without a shell. For pipes, `&&` or `>` inside the job: `gq run -q --shell 'a && b > out'`.

Useful options (all optional; the defaults are learned from the most similar earlier runs):

    --name NAME     a name you can find again
    --mem 20G       peak GPU memory per GPU (or auto: learned)
    --gpus 2        number of GPUs
    --est 3h        expected duration (for the forecast only)
    --after ID      start only after job ID succeeded (a chain)
    --expect FILE   the job fails if FILE is missing at the end
    --mode reserved a GPU alone (timing runs)
    --exclusive --fill-mem   also occupy the whole GPU (or --mem: real peak + 3G) while the job
                    runs, against programs outside gpuq (one PyTorch process at a time)

Many runs of one command: `{i}` is the item, `{n}` their number. It prints the range of ids:

    J=$(gq run -q --array 0-3 python eval.py --shard {i} --nshards {n})    # e.g. 14-17
    gq run -q --array 1e-4,3e-4 --name lr_{i} python train.py --lr {i}
    gq run -q --after $J python merge.py

Example of a chain:

    T=$(gq run -q --name train python train.py)
    gq run -q --name eval --after $T --expect metrics.json python eval.py

## Read state

    gq ls --json            jobs (active and last hour; -a: all). Fields: id, state, name,
                            user, gpus, mem_mb, peak_mb, start_ts, end_ts, exit_code, reason
    gq show ID --json       one job, with cmd, cwd, log (path of its log file) and events
    gq status --json        gpus[].avail = MiB a new job can get; gpus[].foreign = processes
                            that do not use gpuq
    gq logs ID -n 50        the last 50 lines of the job's log
    gq stats --json         kinds[]: memory and time asked and used, and an advice

States: PENDING (queued; `reason` says what it waits for), HELD, ADMITTED, STARTING,
RUNNING, then DONE (exit 0), FAILED (`exit_code`, `reason`) or CANCELLED. `killed`: 1 with
FAILED means that somebody killed it from outside: not an error of the job. HELD with a
`reason` "held: ...": three runs of the script failed at once; read the log, then gq release.

Wait for jobs without tokens: one command, in the background, not a chat loop.

    gq wait $T && echo ok   returns when the jobs ended, with one line for each. Exit code 0:
                            all succeeded; 1: not all; 124: --timeout 2h is over. Several
                            ids or a range (14-18) are fine; --any: return at the first end.
                            A job that gpuq put on hold counts as ended, not succeeded

## Change

    gq cancel ID ...        stop jobs (only yours). ID: 14, a range 14-18, or a name 'lr_*'
                            (a name also needs --yes)
    gq hold ID / gq release ID
    gq retry ID             queue a copy of a finished job; prints the new id
    gq requeue ID           stop a running job, or take an ended one, and queue it again with the
                            same id (it starts from zero; jobs after it wait again)
    gq free 0               keep your jobs off GPU 0 until gq free 0 --undo (add --yes to stop
                            and requeue those that run there, --wait to let them finish)
    gq set ID --gpu 2 --prio 5   change queued jobs (--gpu any: no limit; higher runs first)
    gq move ID --first      ahead of your other queued jobs (or --last, --before ID, --after ID)

## Errors

A refused command prints one line `gq: reason` on stderr and exits with 1.
"the gpuq system daemon does not answer": it may be restarting (an upgrade takes seconds, and
no job is lost). Try again after 10 s, then tell the user. Never start the job without gpuq.
`gq doctor` checks the setup. `gq help` lists the commands; `gq help CMD` its options.
"""

THREE = """the 3 commands to remember:
  gpuq python train.py        run it through the queue (or gq run: return at once)
  gq                          GPUs and your jobs at a glance (live: gq top, gq ui)
  gq logs ID                  the log of a job
all commands: gq help   ·   recipes: gq examples"""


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
    snap = api.call("snapshot", finished=0)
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
