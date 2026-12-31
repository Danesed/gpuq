# gpuq — a small GPU job queue for one server

> **gpuq only decides when and where; your command runs exactly as you typed it.**
> When: the queue order. Where: the GPUs and the CPU cores. Everything else (arguments,
> environment, folder, umask, limits) is what your shell would give it: see
> [What gpuq changes in a job](#what-gpuq-changes-in-a-job).

Put `gpuq` in front of the command you already use:

```sh
nohup python3 train.py --lr 1e-4 > train.log 2>&1 &        # before
gpuq nohup python3 train.py --lr 1e-4 > train.log 2>&1 &   # after
```

The command behaves the same: the same output in `train.log`, the same exit code, and
Ctrl-C or `kill $!` stop it. The only difference: it waits in the queue and then runs on a
GPU that has room for it.

gpuq runs your experiments on a multi-GPU Linux server as soon as GPUs are free.
You give it a command. It picks a GPU and CPU cores, starts the command, watches it
and keeps its log. You think about experiments, not about queues.

- No limits and no quotas. Priority, then first come, first served.
- It reads the real free GPU memory, so it respects processes that do not use gpuq.
- It packs several jobs on one GPU by memory, and it learns how much memory each command needs.
- It chains experiments: train → eval → summary, or "start when this file appears".
- You change your mind later: the GPU, the priority and the place of queued jobs, one or many.
- It follows jobs into Docker containers: their memory, and `gq cancel`.
- Live views: `gq top` in the terminal and `gq ui` in the browser.
- Light: 23 to 30 MB of memory and almost no CPU (see [Footprint](#footprint)).
- Python 3.9 or newer, standard library only (the whole test suite runs on 3.9 and 3.12). One
  optional extra each: `matplotlib`, `pyyaml`; TOML plans need Python 3.11, or
  `tomli` on 3.9 and 3.10.

![web dashboard](docs/img/ui-light.png)

Contents: [Quick start](#quick-start) · [Recipes](#recipes) · [Views](#views) ·
[The gpuq prefix](#the-gpuq-prefix) · [How it works](#how-it-works) · [Install](#install-system-mode) · [Upgrade](#upgrade) · [Private mode](#private-mode-one-user-no-root) ·
[Footprint](#footprint) · [Reference](#reference) · [Comparison](#comparison) · [Limits](#limits) · [Security](docs/SECURITY.md) ·
[Italiano](docs/COME_FUNZIONA.md)

## Quick start

Once per user:

```sh
gq init          # 1 minute: shows the GPUs, asks a few questions, runs a 20 s demo job
```

Then, every day:

```sh
gpuq python train.py --lr 1e-4      # run it through the queue; behaves like the command
gq run python train.py --lr 1e-4    # or: queue it and return at once (prints the job id)
gq                                  # the GPUs and the jobs at a glance
gq logs 12   /  gq show 12          # the log of job 12, and everything about it
gq top                              # live view (or: gq ui for the web page)
gq help                             # the commands, by task
gq run --shell 'make data && python train.py > out.txt'   # pipes, &&, globs: say --shell
```

A command runs **without a shell** (like `exec`): `&&`, `|`, `*` and `>` inside the gpuq
command need `--shell '...'`. Redirections outside it (`gpuq python x.py > log`) are done by
your own shell, as usual.

`gq run` needs no flags. gpuq fills in the rest:

| What | Where it comes from |
|---|---|
| GPU memory | The measured peak of your earlier runs of the same script (+10 %). First run: see [Learning](#learning-the-memory-of-a-new-command). |
| CPU cores | Your earlier runs of the same script, else 4. |
| Duration | Your earlier runs (median), for the forecast only. |
| Name | The script and its arguments: `train --lr 1e-4`. Other users see only `train.py` (arguments may hold a token), and for inline code only the interpreter and the first program (`bash -c python`); `--name` sets a name everyone sees. |
| Log | `~/.gpuq/<id>/logs/<job>-<name>.log`. `gq logs ID` prints it. |
| GPUs | Any allowed GPU, or your default from `gq init`. |

Flags only override these defaults: `gq run --mem 40G --cores 8 --gpus 2 python train.py`.

The scheduler starts by itself. You never start or stop a daemon by hand.

## The gpuq prefix

`gpuq CMD …` queues `CMD` and then stands in for it until it ends. The management commands are
under `gq` (`gq ls`, `gq top`, …). A gq command typed after `gpuq` is never queued: `gpuq top`
answers "did you mean: gq top" (R8-D2). To queue a program that has such a name, write `--`
first: `gpuq -- ls -l`. `gq CMD …` with a word that is no gq command also queues `CMD`.

A program that does not exist is refused at once, before the queue, by both names.

- **Output.** The job's stdout and stderr are copied, byte for byte, to the stdout and stderr
  of `gpuq`. So `> log 2>&1`, `2> err`, `| tee`, `| grep` work as before. gpuq's own lines
  (`gpuq: queued as #42 (wait: GPU memory)`, `gpuq: #42 running on GPU 2`) go to stderr only.
  `GPUQ_QUIET=1` turns them off.
- **Exit code.** `gpuq` exits with the job's exit code, or 128 + N if signal N ended the job
  (like a shell).
- **Signals.** Ctrl-C (SIGINT), SIGTERM, SIGQUIT, SIGUSR1 and SIGUSR2 reach the job; so does
  SIGHUP, unless you used `nohup`. They go where bash sends them: `kill -USR1 $!` reaches
  the command's own process only (its children are not touched, so a checkpoint signal does
  not kill the workers); Ctrl-C or a hangup at the terminal reaches the job's whole process
  group, as for a foreground job. While the job is still queued, a signal cancels it. If the
  reader of a pipe goes away (`| head`), the job gets SIGPIPE, as it would without gpuq.
- **When it returns.** `gpuq` returns when the command's own process ends, as `wait $!` does.
  Processes that the command left behind (`sh -c 'server & exit 0'`) keep running; the job
  (and its GPUs and cores) ends when they end, or with `gq cancel`.
- **Prefixes.** gpuq removes a leading `nohup`, `setsid` or `env K=V …` and does the same
  itself (the job always runs in its own session). `env` is applied as GNU env applies it:
  its options (`-i`, `-u NAME`, `-C DIR`, up to `--`) first, then its `NAME=VALUE` words in
  order, and nested `env` words one after the other. After the first `NAME=VALUE`, a word
  that starts with `-` is the command, as in the shell. `stdbuf`, `nice`, `ionice`, `time`,
  `taskset` and `numactl` stay in the command.
- **Your settings are kept:** folder, full environment, umask and limits (`ulimit`). Stdin is
  `/dev/null`. See [What gpuq changes in a job](#what-gpuq-changes-in-a-job).
  - `CUDA_VISIBLE_DEVICES=2,3 gpuq …` (or GPU UUIDs) pins the job to GPUs 2 and 3.
  - `taskset` or `numactl` in the command means that you choose the cores: gpuq gives none.
- **If `gpuq` itself dies** (the terminal closes, `kill -9`), the job goes on. Its output stays
  in its files: `gq logs ID`. The job log says so.
- **A reader that stops reading** (a full pipe) does not stop `gpuq` from forwarding signals:
  it never blocks in a write, so Ctrl-C and `kill` still reach the job.
- **`nohup`** behaves like GNU nohup, messages included: output to a terminal goes to
  `./nohup.out`, else `$HOME/nohup.out` (mode 0600); if neither can be opened, `gpuq` exits
  125 before it queues the job.
- **Exactly as typed:** the prefix has no `--shell` (your shell has already parsed the line).

gpuq knows these launchers and reads their options (sources: [docs/ADAPTERS.md](docs/ADAPTERS.md)):

| Launcher | GPUs from | Memory | Port |
|---|---|---|---|
| `torchrun`, `python -m torch.distributed.run` | `--nproc-per-node` (`cpu`/`xpu` refused) | learned | adds a free `--master_port` if you gave none |
| `accelerate launch` | `--num_processes`, `--gpu_ids` (`--cpu` refused) | learned | adds a free `--main_process_port` |
| `deepspeed` | `--num_gpus`, `--include localhost:…` | learned | adds a free `--master_port` |
| `vllm serve` | TP × PP × PCP × DP (or `-dpl`); `--device-ids` refused (use `--gpu-ids`) | `--gpu-memory-utilization` × memory of the largest GPU it may get, else whole GPUs | `--port` (default 8000) must be free |
| SGLang (`python -m sglang.launch_server`) | `--tp-size`/`--tp` × `--pp-size` × `--dp-size`/`--dp`; `--base-gpu-id`, `--gpu-id-step`, `--nnodes` > 1 refused | `--mem-fraction-static`, else whole GPUs | `--port` (default 30000) |
| TGI (`text-generation-launcher`) | `--num-shard`, else 1 (upstream would take every visible GPU) | `--cuda-memory-fraction` (default 1.0) | `--port` (default 3000); sets, in the environment (argv stays as typed), a free `PROMETHEUS_PORT` (default 9000), a fresh `SHARD_UDS_PATH` (default `/tmp/text-generation-server`) and, with more than 1 shard, a free `MASTER_PORT` |
| anything else (`python train.py`) | 1 | learned from earlier runs | — |

An inference server is a **service**: it has no end, so the Gantt shows an open bar and
its run time is not learned. If its port is already taken, gpuq says so before it queues the
job. Every inferred value is only a default: `gpuq --gpus 2 --mem 30G CMD` wins.

`gq init` can add `gq` and `gpuq` to your `~/.bashrc` (it shows the change and asks first).

## Recipes

`gq examples` prints these, ready to copy.

**A chain.** Each step starts only if the one before it succeeded:

```sh
T=$(gq run -q python train.py --epochs 50)
E=$(gq run -q --after $T --expect metrics.json python eval.py)
gq run --after $E python summary.py
```

**The same chain as a plan file** ([examples/chain.toml](examples/chain.toml)), one command: `gq plan examples/chain.toml`

```toml
[[job]]
name = "train"
cmd = "python train.py --epochs 50"

[[job]]
name = "eval"
cmd = "python eval.py --ckpt model.pt"
after = ["train"]
expect = "metrics.json"     # exit 0 without this file counts as a failure

[[job]]
name = "summary"
cmd = "python summary.py metrics.json"
after = ["eval"]
```

A plan can also be YAML (with PyYAML), or a text file with one command per line
([examples/sweep.txt](examples/sweep.txt)). `gq plan --chain FILE` runs the lines one after another.
A plan is queued all at once or not at all: if it would take you over the cap of 1000 waiting
jobs, nothing is queued and `gq plan` says so.

**A sweep, or the shards of one evaluation:** `{i}` is the item, `{n}` how many there are. All
the jobs are queued, or none, and the range of their ids is printed:

```sh
gq run --array 1e-3,3e-4,1e-4 --name lr_{i} python train.py --lr {i}
J=$(gq run -q --array 0-3 python eval.py --shard {i} --nshards {n})   # e.g. 14-17
gq run --after $J python merge.py                                     # when all four succeeded
```

**Wait in a script:** `gq wait 14-17 && ./publish.sh`. It prints one line for each job that ends;
the exit code is 0 if all succeeded, 1 if not, 124 after `--timeout 2h`. `--any` returns at the
first end. It goes on through a restart or an upgrade of the scheduler.

**What did my jobs really use?** `gq stats`: GPU hours, waits, failures, and for each kind of job
the memory and the time asked and used, with the `--mem` to give next time:

```
RUNS  FAILED  GPU HOURS  ASKED   USED   TIME  NAME          NEXT TIME
  30       -       79.4  22.0G   7.1G     3h  eval.py       --mem 9G is enough
   3       -        5.9  24.0G  29.0G  2h46m  train.py      --mem 33G: it used more than it asked
   5       2        5.2  64.0G  56.9G  1h38m  features.py   takes 1h38m, not 6h
```

**A timing run** that must be alone on its GPU: `gq run --mode reserved --require-idle python bench.py`

**Start when a file appears:** `gq run --when-file /data/ready.flag python train.py`
or when a log line appears: `gq run --when-log logs/status.log:^ALL_DONE$ python report.py`

**Change your mind later** (queued jobs only; running jobs are never moved):

```sh
gq set 14 --gpu 2 --prio 5      # on GPU 2, and earlier (also --mem, --cores, --mode, --est)
gq set 14 --gpu any             # on any GPU again
gq move 14 --first              # ahead of your other jobs (or --last, --before 11, --after 11)
gq set 14-18 --mem auto         # the memory that similar earlier runs used
gq hold 14 / gq release 14 / gq cancel 14 / gq retry 14   # a retry with --log writes LOG.NEWID
gq requeue 14                   # stop it (or take an ended one) and queue it again: same id
```

`gq requeue` starts the job from zero under its old id, so a script that waits for it, and the jobs
`--after` it, just wait longer. `gq retry` makes a copy with a new id.

**Leave a GPU to somebody:** `gq free 0`. Your queued and new jobs use the other GPUs, also those
with `--gpu-ids any` or only GPU 0. It asks if your jobs that run there must stop and start again
from zero elsewhere (`--yes`; `--wait` lets them finish). `gq free 0 --undo` brings everything
back: what each job asked for was never changed. Other users are not affected.

Each of them takes several jobs: ids (`14 15`), a range (`14-18`) or a name (`'lr_*'`). A
range or a name means only your own jobs; `gq cancel` with a name lists them and asks first
(`--yes` in a script). `gq set` and `gq move` print what changed and the new planned start:

```
$ gq set 'ab_lr*' --gpu 2 --prio 5
#14 ab_lr1  priority 0 → 5 · GPU any → [2] · place 4 → 1 · starts ~14:32 (in 2h10m)
#15 ab_lr2  priority 0 → 5 · GPU any → [2] · place 5 → 2 · starts ~17:32 (in 5h10m)
```

A job that moves next to another takes its priority, because priority comes before position.
The same changes are in `gq top` (Enter on a job) and in `gq ui` (in the row of the job).

**Be told when a job ends:** `gq notify --cmd 'notify-send "gpuq $GPUQ_JOB_ID $GPUQ_JOB_STATE"'`
or `gq notify --url https://hooks.example/...` (a JSON POST). In system mode the hook runs as
you, in a short transient service of its own in your slice (`gpuq-TAG-notify-UID.service`,
at most 90 s, one at a time): what it starts in the background is stopped when it ends.

## Views

**`gq`** — the GPUs and the jobs at a glance: the memory a new job can get on each GPU, the
running and queued jobs with their expected start or end, the newest finished ones, and what
to type next. `gq ls` is the job list alone, `gq show ID` is one job, `gq help` lists the
commands by task.

Three or more queued jobs next to each other that differ only in the name (a sweep) share one
line: `14-17  ◌ 4 queued  ev_s*of4`. `gq ls -a` shows each of them. In `gq top` and `gq ui` a
key or a control on that line acts on all of them; `x`, or a click on "4 jobs", opens it.

![gq](docs/img/cli-home.png)

AI agents and scripts: read [AGENTS.md](AGENTS.md) (the same text as `gq help agents`). The
tables are for people; `gq ls --json`, `gq show ID --json` and `gq status --json` are for programs.

**`gq top`** — a live terminal view. From the top: each GPU
with its load, its memory and what runs on it, with name, memory and end (two jobs on a line if the
window is low); a few rows of the queue, which scroll, with the planned start and what each job waits for;
the timeline, 2 hours back and 10 ahead, with a bar for each job; the job under the cursor, with its command
or the last line of its log. The bar of that job is lit. `+3` beside a GPU of the timeline counts the jobs
with no room: `t` shows them all. Memory over what a job asked is red, with a `!`. The timeline needs about
28 lines and 80 columns.

Each user has one colour on the whole screen (you: blue), and the others stand before the names of their
jobs on the timeline (with more than 5 other users the colours repeat). If the timeline has no room for
every job, those that run come first, then yours. `u` leaves only your jobs in the queue.

Arrow keys, PgUp, PgDn, Home and End move the cursor; the bottom of the screen names the keys that work
on that job (in a narrow window on two lines).
**Enter** opens the card of a queued job: GPU, priority, memory, mode and place, changed with the arrows
or by typing; Enter saves, Esc closes. **Space** marks several jobs, and the card and the keys then act on
all of them. `l` shows the log live (scroll up to stop, End to follow again), `h` hold/release, `c` cancel,
`R` requeue (same id), `r` retry (a copy), `F` closes a GPU to your jobs or opens it again (`gq free`),
`/` search, `f` the finished jobs, `x` one line for each job of a sweep, `t` the whole timeline, `?` every
key, `q` quits.

![gq top](docs/img/top.png)

`m` opens the **setup**, as in htop: each user chooses their own look, and the screen shows every change at
once. ↑ ↓ choose a field, ← → change it, Tab turns the page, Enter saves, Esc brings back what was.

| Page | What you choose |
|---|---|
| theme | 20 themes: `classic` (the default), `indigo`, `orange`, `lime`, `amber`, `matrix`, `mono`, `synthwave`, `dracula`, `nord`, `gruvbox`, `monokai`, `tokyo`, `catppuccin`, `rose-pine`, `everforest`, `solarized`, `colorblind`, and the light ones `paper` and `latte`; the background; the other users in colours or grey; back to the defaults |
| bars | the memory bar (14 styles; `jobs` shows the part of each job), its length and colour; the load as dots, blocks or a bar; the bars of the timeline |
| marks | the titles, the branches between a GPU and its jobs, the cursor, the hour lines, the line of now |
| layout | the timeline below or above the queue, or none; its hours (6 to 48); the rows of the queue; air between the GPUs; the lines about the job under the cursor; the refresh |
| colours | any colour of the theme, from a palette or typed (`ff6220`) |

The choice is in `~/.config/gpuq/prefs.json` of the user, under `top`. A light theme brings its own
background; the others keep that of the terminal.

![the setup of gq top, here with the theme orange](docs/img/setup.png)

**`gq ui`** — the web dashboard. It runs only while the command runs, as you. It listens on a
Unix socket in a new private folder (mode 0700), so only you can connect: the kernel names
each peer (`SO_PEERCRED`), and a connection of another user is closed at once.
It prints the exact tunnel command for your laptop (OpenSSH 6.7 or later forwards a local
port to a remote Unix socket):

```
gpuq dashboard for alice, on a private socket: /run/user/1000/gpuq-ui-k2x9/ui.sock
From your laptop, open a tunnel:
  ssh -N -L 8765:/run/user/1000/gpuq-ui-k2x9/ui.sock alice@server
then open http://localhost:8765/?t=Jx3...
```

`--port N` changes the laptop port (8765). `gq ui --tcp` listens on TCP 127.0.0.1 instead (and
`--open` opens a browser on this machine, which implies `--tcp`): any local user can then
connect, and only the token keeps them out.

The page shows one card per GPU (memory used by our jobs, kept for growing jobs, used by
other processes; utilisation; jobs; foreign processes), the timeline, and the job table
with search and a "my jobs" filter.

The timeline has one lane per GPU. On top of each lane, a strip shows the GPU memory over
time, stacked by job (full height = the GPU's memory; hatched red = memory of processes
outside gpuq). Below it are the jobs, in sub-lanes when they share the GPU, coloured by user
(or by state). A running job is solid up to now and pale for the forecast rest; its label
says when it ends and how far it is. Queued jobs are dashed bars at their forecast start.
Dashed empty boxes mark idle time on a GPU. The CPU lane shows the cores in use against the
core pool; the last lane lists the jobs with no forecast (held, waiting for a trigger or a
failed dependency). The red line is now. Hover a bar for its details (its dependencies
light up); click it to open the job. Windows: 1h, 6h, 24h, 3d, or fit; drag to pan,
ctrl + wheel to zoom. Click a job for its details, live log, history and
actions. In the row of your queued jobs, choose the GPU and the priority; drag a job by its handle to
another place; tick several jobs to change them together. Other users' jobs are read-only
(the buttons are grey, and the tooltip says why). Light and dark themes. A short tour
runs the first time; the `?` button shows it again.

![job details](docs/img/ui-detail.png)
![dark theme and tour](docs/img/ui-dark-tour.png)

**`gq gantt`** — the timeline in the terminal, in colour (one colour per user; you are blue).
Finished and running jobs use real times; queued jobs use a forecast (see
[Forecast](#the-forecast)). The default window is 6 h back and 18 h ahead of now.

![gq gantt](docs/img/cli-gantt.png)

The same view as plain text (a pipe, or `--no-color`):

```
━━━ gpuq gantt ━━━  Thu 10 Dec 17:30  ·  15:30 → 23:30                            ● 5 running   ◌ 5 queued   ‖ 2 waiting
● alice (you)  ● bob  ● carol   ██ running  ▓▓ forecast rest  ▓▒░ end unknown  ╌╌ queued  ── finished  ✕ failed
Thu 10 Dec         16:00             now 17:30             19:00         20:00        21:00        22:00         23:00
             ──────┬───────────────────▼───────────────────┬─────────────┬────────────┬────────────┬─────────────┬──────

GPU 0  util ██████░░░░  64%   mem █████░░░░░ 56/94G
  mem        ··········▃▃▃▃▃▃▃▃▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▃▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
                       █#6 train --lr 1e-4 --epochs 50 · ends 19:15 · 1h14m                       ╌#15 tra…-5 · at 21:51
                               █#7 finetune --model vit-l · ends 21:51 · 38m · bob▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓

GPU 1  util █████████░  91%   mem █████░░░░░ 48/94G
  mem        ▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅▅█████████████·· idle from 21:55 ··
             █#8 train --lr 3e-5 --epochs 80 · ends 20:57 · 2h32m▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
                                       ┃                                              ╌▣#14 bench …ing) · at 20:57 · 1h
…
CPU 40/142   ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁

WAIT 2       ◇ #17 report (trigger: file)   ‖ #16 export (held)

━━━ jobs ━━━  5 running · 5 queued
ID  USER     NAME                         STATE    GPU  MEM         START   TIME   END            NOTE
8   ● alice  train --lr 3e-5 --epochs 80  running  1    48.0/60.0G  14:57   2h32m  20:57 (3h27m)
6   ● alice  train --lr 1e-4 --epochs 50  running  0    32.0/40.0G  16:15   1h14m  19:15 (1h45m)
7   ● bob    finetune --model vit-l       running  0    24.0/30.0G  16:51   38m    21:51 (4h21m)
9   ● carol  sweep lr=0.01                running  2    14.4/18.0G  17:03   26m    19:03 (1h33m)
```

How to read it:

- One lane per GPU. Its header line gives the GPU's load and memory used / total as bars
  (green, yellow from 30 %, red from 70 %), and the memory of processes outside gpuq. The first row is the memory over time (`▁` to `█` = 0 to
  the GPU's size, coloured by the user who holds the most); `·` = no job of ours (idle).
- One row per job that shares the GPU; labels never overlap (a long name is cut in the
  middle, so its tail stays visible). A running job is solid (`█`) up to now, then its
  forecast rest (`▓`). If its end is unknown (no `--est` and no similar runs that agree, or past
  its estimate), it fades (`▓▒░`) and says `ends ?`: gpuq never shows a made-up time. `~` marks an
  end estimated from earlier runs. Queued jobs are dashed (`╌`), with their forecast start
  (`at 16:25`); finished ones are a thin line (`─`), failed ones red with `✕`.
- The CPU lane is the cores in use against the core pool; WAIT lists the jobs with no
  forecast (held `‖`, waiting for a trigger `◇`, blocked).
- The table below lists the running jobs, the next 8 queued and 4 waiting, and the last 5
  finished jobs in the window: elapsed time, memory used / asked, end and ETA.

Options: `--window 1h|6h|24h|3d` (around now; default 24h), `--since 6h` / `--until 12h` (or
ISO times), `--all` (the whole history, and every job in the table), `--gpus 2`,
`--state running,queued`, `--watch [SEC]` (redraws in place every SEC seconds, default 5, like
`top`; Ctrl-C ends; one status call per redraw), `--width N` (default: the terminal's),
`--color auto|always|never` and `--no-color`. Colour is off when `NO_COLOR` is set, when
`TERM=dumb`, and when the output is not a terminal (a pipe or a file gets plain text).
The main colours are the 8 plain ANSI colours (your terminal's theme), grey is dim; other
shades are truecolor when `COLORTERM` says so, else the 256-colour palette. Other outputs:
`--png FILE` / `--pdf FILE` (needs matplotlib) and `--html FILE` (one self-contained page with
tooltips; `--watch N` keeps it fresh). The image and the dark theme of the page use the same
One Dark palette.

![gantt png](docs/img/gantt.png)

## How it works

### The parts

- **The scheduler** decides which job starts where. In system mode it is one daemon for
  everybody. In private mode it is a small process of your own.
- **The state** is one SQLite file (WAL mode): jobs, settings and an event log.
- **The wrapper** is a tiny program that runs each job. It runs as the job's user. It opens
  the log, pins the CPU cores, runs your command, and writes the exit code to a small file.
  So a job keeps running when the scheduler stops, and the scheduler finds it again
  (by PID and start time) when it comes back.

### Job states

`PENDING` (waiting) → `ADMITTED` (a GPU is chosen) → `RUNNING` → `DONE` or `FAILED`.
Also `HELD` (you paused it) and `CANCELLED`. `gq ls` shows why a job waits:
`wait: GPU memory`, `wait: CPU cores`, `wait: after 12`, `trigger: file`, and so on.

### GPU modes

- `shareable` (default): the job shares a GPU with other shareable jobs. They are packed by memory.
- `reserved`: the job is alone on its GPU (timing runs). It waits until no other gpuq job is
  on that GPU, and no new job goes there while it runs. Processes outside gpuq are allowed,
  unless you add `--require-idle`. `--exclusive` is the same as `--mode reserved`.

### How a job gets a GPU (admission)

For each allowed GPU, gpuq computes the memory it can still give:

```
available = free memory (read from the driver now)
          − headroom you keep free (optional)
          − reservations of running gpuq jobs
reservation of a running job = its declared peak − what it uses now (never below 0)
```

The reservation matters because jobs grow after they start. Without it, a new job would take
memory that a growing job will need a minute later, and one of them would run out of memory.

Then gpuq walks the queue: higher priority first, then oldest first. A job starts when it is
ready (dependencies and triggers) and it fits. For a job that needs N GPUs, all N must fit at
the same time. Among the GPUs that fit, gpuq takes the one with the **least** room left
(best fit). This keeps other GPUs empty for big jobs.

**Worked example.** GPU 2 has 94 GB. Job A (declared peak 40 GB) started a minute ago and uses
10 GB so far. Another program, outside gpuq, uses 24 GB. You keep 2 GB headroom.

```
free memory (driver)   = 94 − 10 − 24 = 60 GB
reservation of A       = 40 − 10       = 30 GB
available on GPU 2     = 60 − 2 − 30   = 28 GB
```

Job B asks for 32 GB: it does not fit on GPU 2. Job C asks for 20 GB: it fits. If GPU 3 had
50 GB available, C still goes to GPU 2 (28 GB is the tighter fit), and GPU 3 stays ready for a
larger job.

A job that waits more than 30 minutes for memory stops the jobs behind it from jumping ahead
on the GPUs it may use, so large jobs do not starve. Jobs go on starting on the other GPUs, and also
on those GPUs if they are small enough to surely not delay it: whichever of the running jobs end
first, the large one still fits. The others show the reason `wait: behind starving job N`. Three
rules keep this barrier from stopping the queue for nothing:

- It holds only if the job would fit once gpuq's own jobs end. A job that waits for memory
  held by other programs never stops the queue, and a server (vLLM, SGLang, TGI, or any
  `service` job) never counts as ending, because it runs until it is stopped.
- It holds for at most 4 hours (`GPUQ_BARRIER_MAX`, in seconds, in the daemon's
  environment). Then backfill goes on and the event log shows `BARRIER_RELEASED`. The
  4 hours count once per user: a `gq retry`, a new submit, or another command of the same
  user does not start them again (for a day, `GPUQ_BARRIER_COOLDOWN`).
- A priority above 100 (the cap `max_user_prio`, see `gq caps`) needs an operator, because a
  high-priority job can hold the barrier against everyone.

A job that can **never** fit (more memory per GPU than any allowed GPU has, minus the
headroom, or more GPUs than are allowed) is refused when you submit it, with the size that
would fit. If an operator changes the GPU set or the headroom later, a queued job that no
longer fits stays PENDING with the reason "never fits on allowed GPUs".

### What gpuq changes in a job

gpuq decides when the job starts, and on which GPUs and cores. It changes nothing else.
The job gets:

- the argv as you typed it (no shell, unless you use `--shell` with `gq run`);
- your environment as captured by `gq run` or `gpuq` (also `LD_*`, `PYTHON*`, conda and
  venv variables, and the variables you unset), your folder, your umask;
- your limits, as `ulimit` would allow them: the hard limit is the one from
  `/etc/security/limits.conf` (a job can only lower it), and the soft limit is yours, up to
  that hard limit;
- stdin from `/dev/null`, like a command started with `&` from a script;
- your nice value, and the `priority` of `limits.conf` when it applies, as at a login;
- a script without `#!` runs through `/bin/sh`, as bash runs it;
- the same user, primary group and supplementary groups as your login.

What gpuq adds or changes, and only this:

| What | Why | How to change it |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | the GPUs it chose (where) | `--gpu-ids` to pin |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | GPU numbers then match `nvidia-smi`. If you set your own order, gpuq keeps it and names the GPUs by UUID; if it cannot read a UUID, the job fails before it starts and says so | unset it, or set `PCI_BUS_ID` |
| CPU affinity | the cores it chose (where) | `--cores 0`: no pinning |
| `GPUQ_JOB_ID` | information only | — |
| `GPUQ_FILL_SOCK`, and a folder of gpuq first in `PYTHONPATH` | only with `--fill-mem`; jobs that are submitted from inside such a job do not get them | leave out `--fill-mem` |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | only with `--threads`, and never over a value you set | leave out `--threads` |
| a free `--master_port` (torchrun, DeepSpeed) or `--main_process_port` (accelerate), in argv; for TGI, the environment variables `MASTER_PORT`, `PROMETHEUS_PORT` and `SHARD_UDS_PATH` (argv unchanged). Only spellings that every supported version has (docs/ADAPTERS.md) | only when you gave none, so that two runs do not collide; the job log and the submit message say so | `--keep-argv` (argv); set the variable yourself (TGI) |

Differences that come from running under a scheduler, not from a choice:

- The job runs in its own session, with no controlling terminal (`setsid`). Its output goes
  to files (the `gpuq` prefix copies them back to your terminal).
- In system mode each job is its own transient systemd service, `gpuq-TAG-ID-ATTEMPT.service`
  (TAG: a random tag of this installation), in `gpuq-uUID.slice`: not in
  the slice of your login sessions, so that ending those (`loginctl kill-user`) does not end your
  jobs. It is started by the service manager, not by the daemon, so it
  does not inherit the daemon's sandbox, `NoNewPrivileges` or process limit (setuid programs
  such as `sudo` work as in your shell). In private mode the job is a child of your own
  scheduler, in its own session.
- A system-mode job is a service, not a login session: it has a new private session keyring
  (not your login's, so Kerberos `KEYRING:` credentials are missing; use a `FILE:` cache),
  no logind session (it is not in `loginctl`, and `/proc/self/loginuid` is unset), and its
  limits start from the service manager's defaults plus `limits.conf`, not from sshd's PAM
  stack. `XDG_RUNTIME_DIR` and `XDG_SESSION_ID` are copied from your shell and may point to
  a session that has ended.
- POSIX shared memory (`/dev/shm`, which the PyTorch DataLoader uses) and System V IPC of
  your user are removed by logind when your last login session ends, if `RemoveIPC=yes` in
  `/etc/systemd/logind.conf` (the default). A job that runs after you log out can then lose
  its shared memory, exactly as a `nohup` job of your shell would. An admin can set
  `RemoveIPC=no` ([logind.conf(5)](https://www.freedesktop.org/software/systemd/man/latest/logind.conf.html#RemoveIPC=)).
- The command is the leader of its own process group, as a job started by an interactive
  shell. A job is everything it started: if the command ends but leaves processes behind,
  the job keeps running, with its GPUs and cores, until they end, and `gq cancel` stops them
  all. The job's exit code is the command's. In system mode this is the unit's cgroup, so it
  also covers processes that make their own group or session (`timeout`, `setsid`). In private
  mode it is the job's session: a process that starts its own session leaves the job.

### Learning the memory of a new command

The first run of a command has no history. gpuq then gives it a GPU without other gpuq jobs,
and keeps all its free memory reserved. It measures the job's real peak every few seconds.
The next run of the same script (same user) asks for that peak + 10 % + 512 MB, so it packs
well. The same history gives the cores and the duration. Until a command has a history, its
GPU looks mostly reserved: that is this rule, not waste. Give `--mem` to skip it.

One script with another model may need ten times the memory. So gpuq compares the words of the
command with the last 100 runs of the script, and the 5 most similar decide. If a named option is
new for the script (`--model big`) but other scripts of yours used it, their peaks count too. On
1400 real jobs, 6 to 12 % went over a memory learned this way (19 to 22 % when only the last 5 runs
of the script counted). `--mem auto` asks for it by name, also in `gq set`.

A job that goes over the memory it asked for by more than 2 % is reported once: a notification
(`gq notify`), an `OVER_MEMORY` event and a note in `gq`. It is not stopped.

### Docker

A job may run its program in a container. Give the container a name:

```sh
gpuq --shell 'docker run --rm --name train --gpus device=$CUDA_VISIBLE_DEVICES IMAGE python train.py'
```

With the name, gpuq knows whose container a GPU process is in: its memory, its peak and
its CPU time count for the job, and `gq cancel` stops the container too (`docker kill`, if it
still runs after the grace time). Without it the container's memory counts as foreign, on top
of what the job reserved, and after a cancel the container may go on. A helper that runs as you
asks Docker; the daemon never does.

### CPU cores

gpuq splits the CPU cores so that jobs do not share them:

- `gq cores 48-191 --reserve 48-49` sets the shared pool and the cores kept for the system.
- Each job asks for `--cores N` (default: learned, else 4) and gets its own set.
- gpuq prefers cores on the NUMA node of the job's GPU. It reads the GPU's node from
  `nvidia-smi topo -m` and the cores of each node from `/sys/devices/system/node`. Without that
  information it still splits the cores, just without the preference.
- Cores that other programs keep busy (over 50 % in the last interval, from `/proc/stat`) are skipped.
- Not enough free cores: the job waits. With `--cores-flex` it starts with the free ones.
- With `--threads`, the job's `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are set to its core
  count, unless you set them yourself. Without `--threads` gpuq does not touch them.

**Example.** GPU 2 is on NUMA node 1, which has the odd cores. A job on GPU 2 with `--cores 8`
gets 8 free odd cores, for example `51,53,…,65` (and, with `--threads`, `OMP_NUM_THREADS=8`).

### Dependencies and triggers

- `--after ID` (repeatable, or `1,2,3`): start when these jobs succeeded. If one fails or is
  cancelled, this job fails too, with the reason `dependency N failed`. Only your own jobs,
  at most 64 (operators: any job).
- `--after-any ID`: start when these jobs ended, in any way.
- `--when-file PATH`: start when the path exists.
- `--when-log PATH:REGEX`: start when a line of the file matches.

Triggers are checked with your own permissions.

### Hold the memory for real: `--fill-mem`

    gq run --exclusive --fill-mem python train.py               # the whole GPU
    gq run --exclusive --mem 40G --fill-mem python train.py     # 40 GB of it

`--fill-mem` works only together with `--exclusive` (or `--mode reserved`); gpuq refuses it otherwise.
`--exclusive` alone works as before.

gpuq reserves the memory of a job in its own books. A program that somebody starts outside gpuq does
not read them: when your job is between two models it sees free memory, takes it, and your job fails
when it grows again. With `--fill-mem` the job really occupies what `--mem` says, from its start to
its end. Without `--mem` it occupies the whole GPU, less 1 GB, and waits for a GPU that no other
program uses:

- Before the first use of the GPU, and between two commands of a script, a small process of the job
  (the holder) has the memory.
- When a Python process of the job starts CUDA, the memory passes into PyTorch's own pool, in pieces of
  240 MB. The script finds it there as usual, and is not changed. `torch.cuda.empty_cache()` no longer
  gives it to others.
- When that process ends, the holder takes the memory back.

Know this before you use it:

- It is for jobs with one GPU in which **one process at a time** uses the GPU. A parent process that
  only asks for the GPU's name with `torch.cuda.get_device_name()` counts too: it gets all the memory,
  and its child processes find none. gpuq refuses the option for several GPUs, for servers such as vLLM
  and for `docker run`. Do not use it for a script that starts a container: the holder does not see the
  container's processes as part of the job.
- The memory is for PyTorch. If the same script also uses the GPU through another library (XGBoost,
  FAISS, CuPy), that library finds almost nothing when the job holds the whole GPU, and fails. Give
  `--mem` with PyTorch's part only: the rest of the GPU stays free for the library, but not protected.
- If you give `--mem`, declare the real peak plus 3 GB: 1.5 to 2.3 GB of 40 went to the start of CUDA in our tests.
- It needs PyTorch 2.1 or newer. For a process that does not take part, the holder gives all the memory
  free until that process ends, but this takes up to about a second: a program that asks for much
  memory at its start can fail. This holds for programs without PyTorch (JAX, C++), for `python -I`,
  and for a script that sets `PYTHONPATH` and drops the old value: write `PYTHONPATH=.:$PYTHONPATH`.
- Each Python process starts 0.5 to 1.6 s later (measured with 40 GB). `nvidia-smi` shows all that
  the job occupies, and so does `torch.cuda.memory_reserved()`: a script that chooses its batch size
  from it can choose another one. `torch.cuda.mem_get_info()` counts the free part of the pool as free.
- PyTorch's options `expandable_segments` and `max_split_size_mb` are set for the pool; your values of
  these two do not count. `set_per_process_memory_fraction` does not limit the pool.
- gpuq does not learn the memory of these jobs, unless the peak is above `--mem`.

The memory is **not** protected in these cases:

- After PyTorch gave its pool back to the GPU: an out-of-memory error that the script catches, or, when
  the pool has all of the GPU, memory for a second CUDA stream, for a CUDA graph, or for very many
  tensors under 1 MB (1.6 GB together in our test; less if CUDA libraries also take memory). The job's
  log says so at the end. `torch.cuda.empty_cache()` takes the memory again.
- When a process is killed with `kill -9` while another program asks for memory again and again.
- Against a program that takes every free megabyte many times per second.

If the holder cannot start, the job runs as without the option, and its log says so.

### Failures and retries

- **Out of GPU memory** is a failure, like any other error. With `--retry-oom` (opt-in), if
  the log shows a CUDA out-of-memory error, gpuq runs the command once more and changes
  exactly one thing: another GPU if one is allowed, else 25 % more reserved memory. A second
  OOM is a failure. Use it only for commands that can safely run twice. The retry counts in
  your 1000 waiting jobs: with a full queue the job fails instead ("not retried: your queue is
  full").
- **Any other non-zero exit** is a failure. No retry.
- **Killed from outside.** A job ended by a SIGTERM, SIGKILL or SIGHUP that did not come from gpuq is
  shown as `killed`, not `failed` (in JSON: `state` FAILED with `killed` 1). If all your running
  jobs, at least two, are killed within 15 seconds (a reboot, `kill -1`), gpuq queues them again
  once, with the same ids. If only some are killed it does nothing: `gq requeue ID` starts them again.
- **A script that always fails.** After 3 failures in a row, each within a minute, the queued jobs of
  the same script are put on hold and you are notified. Fix it, then `gq release`. For `sh -c` and
  `python -c` the first `.py` or `.sh` file they name counts; without one there is no pause. `gq wait`
  ends for a job on hold this way, with exit code 1.
- **Silent success.** With `--expect FILE`, exit 0 without that file is a failure.
- **Cancel** stops the whole job and nothing else: its systemd unit in system mode
  (`systemctl kill`), every process group of its session in private mode. SIGTERM, then
  SIGKILL after 10 s. gpuq never kills by name. A running job is marked CANCELLED only after
  the signal was sent; if it cannot be sent, `gq cancel` says so and changes nothing.
- **The system is short of processes or memory.** If the daemon cannot start a job (`fork`
  fails with EAGAIN, ENOMEM, EMFILE or ENFILE), the job goes back to the queue and is tried
  again after a growing pause (0.5 s, 1 s, 2 s … at most 60 s), for as long as it takes: a
  shortage never fails a job. In system mode, an error of `systemd-run` that is not a
  shortage (a refused property, a broken install) is tried 3 times, then the job fails with
  its message. A job that has
  ended is never failed because the daemon could not start the helper that reads its exit
  code: it simply reads it later.
- **Daemon restart.** A job that was starting is adopted if it runs (by its unit name in
  system mode, by its wrapper in private mode); else gpuq first
  reads its exit file (the job may have run and ended meanwhile) and queues it again only if
  there is none, with a new attempt number.
- **Running jobs are never moved or killed** unless you ask.

### The forecast

`gq gantt`, `gq top` and `gq ui` show when queued jobs will probably start. gpuq replays its
own admission rules (priority, order, memory packing, reservations, modes, cores, pins and
dependencies) on the current state, using each job's duration: the median of your 5 most
similar earlier runs if they agree (within a factor of 4), else `--est`. History comes first because
people ask for far more than a job takes: on 250 real jobs where both were known, `--est` was right within
a factor of 2 for 29 %, history for 79 %. If neither is known, gpuq says `?` and counts 1 hour (or what the few
earlier runs took) only to place the jobs behind it.
Jobs that wait for a trigger or are held cannot be forecast; they are shown apart. Every
change (`gq set`, `gq move`, a new job) shows up at once. Only the first 200 queued jobs are
simulated (each simulated end looks at the whole queue again, so the cost grows with the
square of the queue); later ones are listed as "not in the forecast".

### Lightweight by design

- The scheduler never imports torch and never creates a CUDA context. It reads the GPUs with
  the driver's own library (NVML, `libnvidia-ml`), else with `nvidia-smi`.
- It sleeps until something happens: a new job or a change wakes it at once, and so does a
  job's exit (pidfd). Otherwise it looks every 3 s while jobs wait, every 10 s while jobs run,
  and every 30 s when idle. When idle it does not even call the GPU driver.
- It uses about 0.4 % of one core when busy, so it runs at normal priority on all the cores
  it was started with: a niced or pinned loop could be starved by one busy process.
- Old finished jobs are deleted after 30 days (`keep_days`); the last 10 runs of each command
  are kept for learning, and a finished job that a queued job depends on is kept. Each user
  keeps at most 5000 rows (`gq caps --max-rows`); above that, the oldest finished ones go
  first. The event log keeps the last 10 000 events of each user (`gq caps --max-events`):
  one user's events never push out another user's, and operators' setting changes are kept.
- The web server runs only while `gq ui` runs, and the page asks for data at most every 2 s
  (compressed: it often comes through ssh).
- A view gets only the jobs it shows. With 1000 finished jobs in the last two days, `gq top` gets
  about 0.1 MB every 2 s, not 2 MB.

## Install (system mode)

System mode is the recommended setup: one daemon, run by systemd, for all users.

**Debian and Ubuntu: the package** (tested on Ubuntu 22.04 and 24.04 and on Debian 12):

```sh
curl -fLO https://github.com/Danesed/gpuq/releases/latest/download/gpuq_all.deb
sudo apt install ./gpuq_all.deb
sudo usermod -aG gpuq alice     # optional: alice may change the shared GPUs and cores
gq gpus 1,2,3                   # as root or an operator
```

The same two commands upgrade it later. `sudo apt remove gpuq` removes it: running jobs go on,
queued jobs are dropped, the history stays until `sudo apt purge gpuq`. The package also takes
over an install made by `install.sh`, with its queue. It puts the same files in the same places
as `install.sh`, except the commands (`/usr/bin`) and the unit (`/usr/lib/systemd/system`).
Each [release](https://github.com/Danesed/gpuq/releases) has its checksum in `SHA256SUMS`;
`packaging/build-deb.sh` builds the package from the source.

**Any distribution with systemd 248 or newer: `install.sh`.** The admin runs, once (the source
must be in a folder that only root can change, so clone it as root):

```sh
sudo git clone --depth 1 https://github.com/Danesed/gpuq /root/gpuq-src
sudo /root/gpuq-src/install.sh --dry-run     # shows every step, changes nothing
sudo /root/gpuq-src/install.sh
sudo usermod -aG gpuq alice     # optional: alice may change the shared GPUs and cores
gq gpus 1,2,3                   # as root or an operator
gq cores 48-191 --reserve 48-49
```

`install.sh` creates the group `gpuq`, copies the code to `/opt/gpuq`, installs
`/usr/local/bin/gq` and the unit [systemd/gpuq.service](systemd/gpuq.service), and starts it.
It writes the version and the git commit it installed to `/opt/gpuq/VERSION` (`gq version`
shows them). Later updates need no copy by hand: see [Upgrade](#upgrade).
State: `/var/lib/gpuq` (root only). Socket: `/run/gpuq/gpuq.sock`. `uninstall.sh` removes it
and the private job files (commands, environments); `--purge` also deletes the rest of the
state. Running jobs are never killed.

**What root is used for, and nothing more:** to start each job as the user who submitted it
(a fixed wrapper, started with a fixed environment, applies the user's `limits.conf` limits
and switches group list, group and user before it reads or runs anything of the user's), and
to stop a user's job when that user (or an operator) asks. Root never opens a file in a user's home: the exit-code
file, trigger files and your notification settings are read by small helpers that run as you.
The daemon learns who is calling from the kernel (`SO_PEERCRED`), never from a name in the
request. Jobs never run as root. All job files (log, exit code, outputs) are written by the
job itself, as the user. Details and the threat model: [docs/SECURITY.md](docs/SECURITY.md).

`install.sh` also writes `/etc/gpuq/system`. While it exists, `gq` never falls back to a
private queue when the daemon is down: it reports the problem instead. Install from a copy of
the source that only root can change: `install.sh` checks every file, folder and link of the
source and every parent folder, and refuses (also with `--dry-run`) if anything is not
root's or is writable by others. It prints the copy command to use.

Each job runs as a transient systemd service in `user-<uid>.slice`, started through
`systemd-run` (see [docs/SECURITY.md](docs/SECURITY.md)). Private mode needs no systemd.

`/proc` with `hidepid`: the daemon must see every job's processes. On a host that mounts
`/proc` with `hidepid=1` or `2`, use `hidepid=2,gid=GROUP` and add
`SupplementaryGroups=GROUP` to the unit; otherwise the daemon logs a warning at start (it
never refuses to start on this check) and `gq doctor` says why.

Caps that protect the daemon (operators: `gq caps`): `--max-queued 1000` jobs per user that
have not started yet (queued, held, or waiting for a trigger or a dependency; running jobs do
not count), `--max-rows 5000` rows per user, `--max-spec-mb 64` MiB of private job files per user, `--max-user-prio 100`
(higher priorities need an operator). The daemon also refuses new jobs while the state
folder's file system has less than `GPUQ_MIN_FREE_MB` (1024) MiB free.

Users need nothing else: `gpuq CMD`, or `gq run …`. `gq doctor` shows which mode is active.

## Upgrade

With the package: install the new one, as [above](#install-system-mode) (`gq upgrade` refuses
and says so). With `install.sh`: one command, as root, installs the newest version from GitHub:

```sh
gq version                      # what is installed, and whether GitHub has a newer commit
sudo gq upgrade --dry-run       # fetch it and show what would change; install nothing
sudo gq upgrade                 # the same, then asks, then installs it
```

What `sudo gq upgrade` does:

1. It fetches `https://github.com/Danesed/gpuq` at `main` (a shallow `git` fetch) into a new
   folder that only root can change. This is the folder that `install.sh` asks for, so its
   checks pass by construction.
2. It prints the installed commit and the new commit, and the installed files that change:

   ```
   installed: gpuq 0.1.0, commit 194d9e68b3  (/opt/gpuq)
   new:       commit 5c1f0a7e22  (https://github.com/Danesed/gpuq.git main)
     M gpuq/sched.py
     + gpuq/upgrade.py
     M gpuq/web/app.js
   install commit 5c1f0a7e22 now? The daemon restarts; running jobs go on. [y/N]
   ```

3. On `y` it runs the fetched copy's `install.sh`, then deletes the folder.

**No job is lost.** Both ways stop and start only the daemon. Each running job is a systemd
unit of its own, outside the daemon's unit, so it keeps running; the new daemon finds it
again at start (and reads the exit code of a job that ended in between). Queued and held jobs
keep their order, priority and dependencies, and wait a few seconds longer.

Options: `--ref TAG`, `--ref BRANCH` or `--ref FULL_COMMIT_HASH` (default `main`) installs
that version, also an older one (to go back); `--yes` does not ask (for scripts); `--force`
installs again the commit that is already installed; `--repo URL` fetches from another git
URL, for example your own reviewed fork. Without root, `gq upgrade --dry-run` still shows
the changes.

**What you trust.** The upgrade runs code from GitHub as root: whoever can change the
repository can run code as root on your server at the next upgrade. To install only code
you have read, review a commit and install exactly it: `sudo gq upgrade --ref FULL_HASH`.
Details: [docs/SECURITY.md](docs/SECURITY.md#upgrades-sudo-gq-upgrade).

`gq version` asks GitHub at most every 6 hours (cached in `~/.cache/gpuq`, 5 s timeout; no
network: one line says so, nothing fails). `gq version --offline` does not ask. No other
gq command uses the network.

## Private mode (one user, no root)

Install the commands for yourself, for example with
`uv tool install git+https://github.com/Danesed/gpuq` (or `pipx install …`). Not
`pip install gpuq`: on PyPI that name belongs to another project.

Without the system install, `gq` and `gpuq` work for **one user**: your own queue in
`~/.gpuq` (it must be yours, mode 0700), and your own small scheduler, which `gq run` and
`gpuq` start by themselves (or the user unit
[systemd/gpuq-agent.service](systemd/gpuq-agent.service), which also restarts it after a crash).
It sees other people's GPU processes as foreign memory, but it does not coordinate with their
queues. **Multi-user needs system mode (install.sh).** There is no shared-folder mode: a
folder that several users can write cannot be made safe.

What each user can do in system mode:

| | Own jobs | Other users' jobs | Shared GPU set and core pool |
|---|---|---|---|
| See | everything | owner, name, state, priority, GPUs, memory, cores and times (no command, folder or log) | yes |
| Cancel, hold, release | yes | operators only | — |
| Set, move (relative to your own jobs), retry, signal | yes | no | — |
| Change | — | — | root and the `gpuq` group (each change is logged with the user name) |

An operator can show the full details of all jobs to everyone: `gq details all`.

Per-user settings live in `~/.config/gpuq/prefs.json`: default GPUs (inside the shared set),
default mode, notification hook, UI theme, and whether you saw the tour. The learned history
is per user and per command.

## Footprint

Measured on 2026-12-22 with [scripts/footprint.py](scripts/footprint.py) (fake GPUs, `sleep` jobs,
60 s per phase, Python 3.12, pinned to 16 cores). CPU is the share of one core; "+ children" adds
the scheduler's child processes (`nvidia-smi`, helpers); memory is RSS:

| Phase | Private mode: CPU | + children | Memory | System mode: CPU | + children | Memory |
|---|---|---|---|---|---|---|
| Idle (no jobs) | under 0.01 % | under 0.01 % | 23.1 MB | 0.02 % | 0.05 % | 23.3 MB |
| Busy: 8 running + 50 queued jobs | 0.40 % | 2.28 % | 24.2 MB | 0.37 % | 2.08 % | 27.1 MB |
| Idle again: all of them cancelled | 0.02 % | 0.02 % | 24.3 MB | under 0.01 % | under 0.01 % | 29.9 MB |

One scheduling pass with 58 jobs takes about 63 ms (median; maximum 65 ms).
Raw numbers: [docs/footprint.json](docs/footprint.json).

The idle targets were: under 50 MB of memory and under 0.5 % of one core. The busy numbers
include two calls per pass of the fake `nvidia-smi` (a Python script, slower than the real
one), which is most of the pass time and of the child CPU. On a machine with the driver's
library (NVML), a GPU read is a library call instead of a new process.
System mode was measured without root, with a fake service manager: the cost of the real
systemd (a short unit for each helper) is not in the numbers.

## Reference

| Command | What it does |
|---|---|
| `gpuq [options] CMD…` | Queue a command and behave like it (output, exit code, signals). |
| `gq run [options] CMD…` | Queue a command (`gq submit` is the same). Prints the id. |
| `gq run --array ITEMS … {i}` | One job per item (`0-3`, or `1e-4,3e-4`). Prints the range of ids. |
| `gq wait ID… [--any] [--timeout T]` | Wait until the jobs ended; exit 0 if all succeeded. |
| `gq stats [--days N] [--json]` | What your jobs asked for and used: GPU hours, waits, memory, time. |
| `gq plan FILE [--chain]` | Queue all jobs of a `.toml`, `.yaml` or `.txt` plan. |
| `gq`, `gq status [-v] [--json]` | The GPUs and the jobs at a glance. `-v`: the full GPU memory table (free, reserved, headroom, available). |
| `gq help [COMMAND\|all\|agents]`, `gpuq help` | The commands by task; with COMMAND, its options; `all`: every command, one per line; `agents`: the guide for AI agents ([AGENTS.md](AGENTS.md)). A first word that is no gq command and no program on your PATH is refused, not queued. |
| `gq ls [-a] [-m] [--json]` (or `gq list`) | List jobs (all / only mine). |
| `gq show ID [-v] [--json]`, `gq logs ID [-n N]` | One job (`-v`: every stored field); the log. |
| `gq cancel`, `hold`, `release`, `retry` ID… | Act on your jobs. An ID is `14`, a range `14-18` or a name `'lr_*'` (also below). |
| `gq requeue ID…` | Stop a running job, or take an ended one, and queue it again with the same id. |
| `gq free [GPUS] [--undo] [--wait] [--yes]` | Keep your jobs off some GPUs; without GPUs: show which. |
| `gq set ID… [--gpu] [--prio] [--mem] [--cores] [--mode] [--est]` | Change queued jobs (`--est`: also running ones). |
| `gq move ID… --first`, `--last`, `--before ID`, `--after ID` | Reorder your queued jobs. |
| `gq gantt`, `gq top`, `gq ui`, `gq events` | Views. |
| `gq gpus [LIST]`, `gq cores [POOL] [--reserve SET]`, `gq headroom [SPEC]` | Shared settings. |
| `gq details [owner\|all]` | Who sees other users' commands and folders (operators change it). |
| `gq caps [--max-queued N] [--max-rows N] [--max-spec-mb N] [--max-user-prio N]` | Per-user caps that protect the daemon (operators change them). |
| `gq init`, `gq notify`, `gq examples`, `gq doctor` | Your setup and help. |
| `gq version [--offline]` | Installed version and commit; the newest commit on GitHub. |
| `sudo gq upgrade [--ref REF] [--dry-run] [--yes]` | Install another version from GitHub (see [Upgrade](#upgrade)). |
| `gq serve` | Run the scheduler in the foreground (normally not needed). |

`gq run` options: `--mem 40G` (peak per GPU), `--gpus N`, `--gpu-ids 2,3`,
`--mode shareable|reserved`, `--require-idle`, `--cores N`, `--cores-flex`, `--prio N`,
`--after ID`, `--after-any ID`, `--when-file PATH`, `--when-log PATH:REGEX`, `--expect FILE`,
`--est 3h`, `--name`, `--cwd`, `--log`, `--array ITEMS`, `--env K=V`, `--shell 'STRING'`, `--threads`,
`--keep-argv`, `--retry-oom`, `--fill-mem`, `--hold`, `-q`.
The command runs without a shell (exactly the words you typed) unless you use `--shell`.
The `gpuq` prefix takes the same options (except `--log`, `--array` and `--shell`), before the command.

Environment variables: `GPUQ_QUIET=1` (no status lines from the prefix), `GPUQ_HOME`
(private folder, default `~/.gpuq`), `GPUQ_SOCKET` (system socket), `GPUQ_SYSTEM_MARKER`
(default `/etc/gpuq/system`), `GPUQ_TICK_BUSY` / `_RUN` / `_IDLE`
(poll intervals, default 3 / 10 / 30 s), `GPUQ_STARVE` (default 1800 s), `GPUQ_DEFAULT_CORES`
(4), `GPUQ_DEFAULT_EST` (3600 s), `GPUQ_BUSY_CORE` (0.5), `GPUQ_NVSMI` (absolute path; forces
nvidia-smi), `GPUQ_BARRIER_MAX` (14400 s), `GPUQ_BARRIER_COOLDOWN` (86400 s),
`GPUQ_LAUNCH_BACKOFF` (0.5 s), `GPUQ_FORECAST_MAX` (200), `GPUQ_MIN_FREE_MB` (1024; daemon
only), `GPUQ_LOW_SPACE_USER_MB` (8; daemon only), `GPUQ_SYSTEMD_RUN`, `GPUQ_SYSTEMCTL`
(absolute paths; daemon only).

Tests: `pip install pytest` then `taskset -c 80-95 python -m pytest` (a fake `nvidia-smi`;
no GPU is touched; pin the tests to cores that no running experiment uses).

## Comparison

Checked against each tool's own documentation (December 2026).

| | gpuq | [Slurm](https://slurm.schedmd.com/) | [task-spooler (GPU fork)](https://github.com/justanhduc/task-spooler) | [simple_gpu_scheduler](https://github.com/ExpectationMax/simple_gpu_scheduler) |
|---|---|---|---|---|
| Target | one server, several users | clusters | one user's queue | one user's queue |
| Install | `.deb` package or `install.sh` (root); no root for one user (private mode) | admin; controller and node daemons | build from source | `pip install` |
| GPU choice | by real free memory, best fit | by GRES count ([gres](https://slurm.schedmd.com/gres.html)) | GPUs above a free-memory share (`--set_gpu_free_perc`, default 90 %) | from a fixed GPU id list (`--gpus`) |
| Several jobs on one GPU | yes, packed by memory, with reservations for growing jobs | yes, with Sharding or MPS; memory is not limited by default ([gres](https://slurm.schedmd.com/gres.html)) | not documented | not documented |
| Sees processes outside the scheduler | yes (driver memory) | not documented | uses free memory | no |
| Dependencies | after-ok, after-any, file and log triggers | after, afterany, afterok, afternotok, singleton ([sbatch](https://slurm.schedmd.com/sbatch.html)) | `-d`, `-D` (after end), `-W` (after success) | not documented |
| Priority / reorder | integer priority, FIFO, move before/after | `--nice`, `--priority` (admins) | `-u` (to the front), `-U` (swap) | submission order |
| CPU cores | disjoint sets, NUMA-aware | yes (cgroups, binding) | slots only | no |
| Learns memory / duration | yes | no | no | no |
| Retry on OOM | opt-in (`--retry-oom`), once, one changed condition | requeue options | no | no |
| Web / terminal UI | `gq ui`, `gq top`, Gantt with forecast | CLI tools | CLI | CLI |

Use Slurm for a cluster or when you need its accounting and fair share. Use gpuq for one
shared GPU server where people want to queue experiments with no setup.

## Limits

- One machine only. No network between machines.
- gpuq does not enforce memory limits on the GPU: a job that uses more than it declared can
  still take memory from others. The reservation and the learning make this rare;
  `--retry-oom` handles the rest for commands that may run twice. Against programs outside gpuq:
  `--fill-mem`.
- The forecast is a guess: it trusts the durations and assumes that foreign processes stay as
  they are.
- Triggers and held jobs are not forecast.
- `--require-idle` and the busy-core check see only the present, not what other programs will do.
- No quotas and no fair share (on purpose). Only caps that protect the daemon itself: at most
  256 KiB per submit request (command and environment), 64 KiB for any other request,
  4 KiB per text field (folder, log, name, triggers), 128 KiB per argument or variable,
  64 ids per `--after` list; per user 1000 jobs waiting to start (also those still starting),
  5000 rows, 10 000 events and 64 MiB of job files. Every request is checked against one
  schema (types, lengths, counts); unknown fields are refused. Every stored column has a
  bound that the database itself enforces (for example 255 bytes for the command name). Every
  text that comes from a user (requests, exit records, helper answers) must be valid UTF-8,
  with no lone surrogate and no NUL; a bad exit record ends its job as FAILED "bad exit
  record". The exceptions are the command's arguments, its environment values and its
  folder: gpuq takes any bytes the shell takes there (no NUL), carries them unchanged to the
  job, and shows bytes that are not UTF-8 as U+FFFD in its views. A relative `--log`,
  `--when-file` or `--when-log` in a folder whose name is not UTF-8 needs an absolute path. The whole of a plan is checked before the database write lock. A refused plan
  (for any reason) costs its jobs from a budget of 2000 per user (refilled at 10 per second). While the state
  folder's disk has less than 1 GiB free, only the users who hold state (8 MiB or more) are
  refused new jobs; the others go on (`gq caps`, `GPUQ_MIN_FREE_MB`). Files of finished jobs
  (kept 7 days for `gq retry`) give way to new jobs when the 64 MiB are reached, oldest first.
- Private mode is for one user. Several users without the system install each have their own
  queue, and see each other only as foreign GPU memory.
- The prefix polls the scheduler about once a second, so a very short job pays up to a second
  of extra latency.
- Tested with a fake `nvidia-smi` and a fake NVML library. The privilege switch to another user is
  checked for its order and refusals, and the rest of another user's path runs in the tests
  with a simulated second user; the real switch needs root to test. The footprint numbers
  come from a fake GPU; check them once on a loaded GPU host.
- GPU jobs only: a CPU-only launcher (`torchrun --nproc-per-node cpu`, `accelerate --cpu`) is
  refused; run it without gpuq.
- No terminal (pty): a job writes to files, so programs may drop colours and progress bars or
  buffer their output. stdout and stderr are copied separately, so their order between the
  two streams can differ from a direct run. stdin is `/dev/null`, and the job has no
  controlling terminal, so there is no shell job control: Ctrl-Z (SIGTSTP), `fg` and `bg` do
  not reach it. The `nohup` prefix opens `/dev/null` for writing as stdin,
  exactly as GNU nohup does ("to ensure any read evokes an error", coreutils `src/nohup.c`).
- A job that ended with no live process never stays RUNNING: gq cancel (owner or operator)
  marks it CANCELLED when nothing is left to signal, also after a daemon restart.
- GPUs are named by index (`nvidia-smi` order, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). A
  `CUDA_VISIBLE_DEVICES` in your shell is read as a pin: numbers (in that order) or this
  machine's GPU UUIDs. Numbers together with your own `CUDA_DEVICE_ORDER` are refused
  (they would mean other GPUs).
- The forecast simulates the first 200 queued jobs (`GPUQ_FORECAST_MAX`); later ones are shown
  without a start time ("not in the forecast").
- Preferences live in `~/.config/gpuq/prefs.json` (not `$XDG_CONFIG_HOME`): the notify helper
  runs without your environment and must find the same file.
- In private mode a process that starts its own session (`setsid`, a daemon) leaves the job:
  `gq cancel` does not stop it. System mode follows it (the unit's cgroup).
- Docker: the job is as long as its `docker` command. A container started with `docker run -d`,
  or left behind when its client is killed (`timeout 1h docker run ...`: put `timeout` inside
  the container instead), counts as foreign. A container does not get the job's cores by
  itself (`--cpuset-cpus`).
- Triggers are polled (every few seconds), not file events; `--when-log` searches the last
  4 MiB of the log only.
- Ports are checked as well as can be done from outside: the "port in use" test connects to
  `127.0.0.1` only (a server bound to another address only can be missed). A free port given
  to a launcher is chosen at random above 20000 and outside the kernel's ephemeral range, and
  checked on all addresses; another program could still take it before the launcher binds it.
- The memory peak is sampled every scheduler pass (a few seconds). A short spike between two
  samples is missed, so for jobs with spiky memory give `--mem` (and `--cores`) yourself.

## License

MIT. See [LICENSE](LICENSE).
