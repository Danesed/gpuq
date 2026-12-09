# Launcher adapters: what gpuq reads, and where each fact comes from

When you run `gpuq CMD` (or `gq run CMD`), gpuq reads the command line of a few known
launchers and fills in the number of GPUs, the GPU memory and a free port. Every value is only
a default: `--gpus`, `--gpu-ids`, `--mem` and `--mode` given to gpuq always win. The code is
[gpuq/adapters.py](../gpuq/adapters.py); the tests are
[tests/test_adapters.py](../tests/test_adapters.py).

Every flag name and default below was checked against the tool's own documentation or
source on 2026-12-08; vLLM, SGLang, TGI and systemd-run were checked again on 2026-12-09
(round 3: D3-2, D3-3 and D3-10). The links are the sources.

## Supported versions and what gpuq injects (round 7, R7-3)

gpuq adds an option to argv only if every version in the table has it, with that spelling.
Otherwise the value goes through the launcher's own environment variable (a launcher that does
not know the variable ignores it), or gpuq adds nothing. The sources are the launchers' own
argument parsers at the tags named.

| Launcher | Versions | What gpuq adds (only if you gave none) | Source |
|---|---|---|---|
| torchrun | PyTorch 1.10 to current `main` | `--master_port=<free>` in argv. The underscore spelling is in every version: 1.10 has only `--master_port`, and 2.0 to `main` have `--master-port` and `--master_port`. gpuq reads both. | [v1.10.0 run.py](https://raw.githubusercontent.com/pytorch/pytorch/v1.10.0/torch/distributed/run.py), [v2.0.0 run.py](https://raw.githubusercontent.com/pytorch/pytorch/v2.0.0/torch/distributed/run.py), [main run.py](https://raw.githubusercontent.com/pytorch/pytorch/main/torch/distributed/run.py) |
| Accelerate | 0.20 to current `main` | `--main_process_port=<free>` in argv. It is the only spelling in the parser in both. | [v0.20.0 launch.py](https://raw.githubusercontent.com/huggingface/accelerate/v0.20.0/src/accelerate/commands/launch.py), [main launch.py](https://raw.githubusercontent.com/huggingface/accelerate/main/src/accelerate/commands/launch.py) |
| DeepSpeed | 0.10 to current `master` | `--master_port=<free>` in argv. It is the only spelling in both. | [v0.10.0 runner.py](https://raw.githubusercontent.com/microsoft/DeepSpeed/v0.10.0/deepspeed/launcher/runner.py), [master runner.py](https://raw.githubusercontent.com/deepspeedai/DeepSpeed/master/deepspeed/launcher/runner.py) |
| TGI | 1.0 to 3.3 and later | nothing in argv. The environment gets `MASTER_PORT` (only with more than 1 shard), `PROMETHEUS_PORT` and `SHARD_UDS_PATH`. Each is the clap `env` of its option, `#[clap(default_value = ..., long, env)]`: `master_port` and `shard_uds_path` are there since v1.0.0, and `prometheus_port` only since v3.3.0. An older launcher ignores `PROMETHEUS_PORT`, whereas an unknown argv option would make it exit. | [v1.0.0 main.rs](https://raw.githubusercontent.com/huggingface/text-generation-inference/v1.0.0/launcher/src/main.rs), [v3.3.0 main.rs](https://raw.githubusercontent.com/huggingface/text-generation-inference/v3.3.0/launcher/src/main.rs) |
| vLLM, SGLang | current | nothing (their `--port` is yours, and is checked) | see their sections |

`--keep-argv` turns off what gpuq adds to argv. Environment values are never added over your
own: if you set `PROMETHEUS_PORT`, it stays.

Reading options (R7-D4): a word that starts with `--`, or with one dash and a letter (`-tp`,
`-pp`), is an option, never the value of the option before it. So in
`vllm serve m --disable-log-requests -tp 2`, `-tp 2` is read. A negative number (`-1`) is a
value.

A launcher option that gpuq does not read but that looks like a parallel size (for example
SGLang `--ep-size` or `--attn-cp-size`) gives a note at submit: "gpuq counts GPUs from tensor
x pipeline x data parallel sizes only, not from …: if it adds GPUs, pass --gpus N". Options
that move the GPUs away from the ones gpuq chose are refused with a message.

## Prefixes and wrappers

| Word | What gpuq does |
|---|---|
| `nohup` | Removed (only the system's own `nohup`, `setsid` and `env`: a bare name that `PATH` finds in `/usr/bin` or `/bin`, or that path; `./env` or `/opt/tools/nohup` is the command itself, round 9 N-2). The job ignores nothing, but it runs in its own session, so a logout never reaches it. The `gpuq` process itself ignores SIGHUP, and writes to `nohup.out` if its stdout is a terminal, as `nohup` does. |
| `setsid [-c] [-f] [-w]` | Removed (the job always gets its own session). |
| `env [-i] [-u NAME] [-C DIR] [--] K=V …` | Removed; its effect is applied to the job's environment and folder in GNU env's order (round 8, R8-D1): the options first, then the `K=V` words in order, nested `env` words one after another. After the first `K=V`, a word that starts with `-` is the command, as GNU env does (`env A=1 -u A x` runs `-u`). Other `env` options are refused with a message. |
| `stdbuf`, `nice`, `ionice`, `time` | Kept in the command; gpuq looks past them for the real program. |
| `taskset`, `numactl` | Kept; gpuq then assigns no cores (you chose them). |
| `CUDA_VISIBLE_DEVICES=2,3` in your environment | A pin: the job runs only on those GPUs, and needs as many GPUs as listed (unless a launcher says otherwise). GPU numbers or this machine's GPU UUIDs (numbers together with your own `CUDA_DEVICE_ORDER` are refused). |

## torchrun

Sources: <https://docs.pytorch.org/docs/2.15/elastic/run.html> and the argument parser
<https://raw.githubusercontent.com/pytorch/pytorch/main/torch/distributed/run.py>.

- Recognised as `torchrun …` or `python -m torch.distributed.run …` ("equivalent to invoking
  `python -m torch.distributed.run`").
- GPUs: `--nproc-per-node` / `--nproc_per_node` (help text: "supported values: [auto, cpu,
  gpu, xpu, int]"). For `gpu` or `auto`, gpuq uses the length of your `CUDA_VISIBLE_DEVICES`,
  or asks you for a number. `cpu` and `xpu` run without a CUDA GPU: gpuq refuses them with a
  message (it queues GPU jobs only; run them without gpuq).
- Port: `--master-port` / `--master_port` (parser default `None`, help text "Defaults to
  29500"). In current PyTorch, `run()` switches a single-node static rendezvous with no
  endpoint and no master port to c10d on `localhost:0`, that is a free port, as `--standalone`
  does. Older versions use 29500, and two jobs collide. So if you gave no `--master-port`, no
  `--rdzv-endpoint` and no `--standalone`, and `--nnodes` is 1, gpuq adds
  `--master_port=<free port>` just after `torchrun` (the spelling of every version, R7-3). This keeps the static rendezvous on a port
  that was free just before the start (a short race is possible, see the README, Limits); on
  current PyTorch it is not needed, but it is harmless.
- Only options before the script name are read; the script's own arguments are never parsed.
- Environment (round 8, R8-5): every torchrun option also comes from `PET_<DEST>` when argv
  does not give it. In `torch/distributed/argparse_util.py`, class `env` takes the value of
  `PET_{dest.upper()}` as the default, and class `check_env` (for `--standalone`) takes
  `bool(int(PET_STANDALONE))`
  ([argparse_util.py](https://raw.githubusercontent.com/pytorch/pytorch/main/torch/distributed/argparse_util.py),
  [run.py](https://raw.githubusercontent.com/pytorch/pytorch/main/torch/distributed/run.py)).
  gpuq reads `PET_NPROC_PER_NODE`, `PET_MASTER_PORT`, `PET_RDZV_ENDPOINT`, `PET_NNODES` and
  `PET_STANDALONE` the same way, and argv wins, as in torchrun. It never adds a
  `--master_port` when you set `PET_MASTER_PORT`, `PET_RDZV_ENDPOINT`, `PET_STANDALONE=1` or
  `PET_NNODES` other than 1.

## Accelerate

Source: <https://huggingface.co/docs/accelerate/package_reference/cli>.

- Recognised as `accelerate launch …`, `accelerate-launch …` or
  `python -m accelerate.commands.launch …`.
- GPUs: `--num_processes`; `--gpu_ids 1,3` becomes a pin to those GPUs (`all` means no pin).
- `--cpu` ("Whether or not to force the training on the CPU") is refused with a message:
  gpuq queues GPU jobs only.
- Port: `--main_process_port`; if it is missing, gpuq adds a free one.

## DeepSpeed

Sources: <https://www.deepspeed.ai/getting-started/> and the launcher
<https://raw.githubusercontent.com/deepspeedai/DeepSpeed/master/deepspeed/launcher/runner.py>.

- GPUs: `--num_gpus` / `--num_accelerators` (default `-1`, all GPUs `[0:N)`: gpuq then uses 1
  unless you say `--gpus`).
- `-i` / `--include localhost:0,1` becomes a pin to GPUs 0 and 1. Other hosts are refused
  (gpuq runs on this machine only). `-e` / `--exclude` is refused: use `--include`.
- Port: `--master_port` (default `TORCH_DISTRIBUTED_DEFAULT_PORT`, 29500); if missing, gpuq
  adds a free one.

## vLLM

Source: <https://docs.vllm.ai/en/stable/cli/serve.html> (checked 2026-12-09).

- Recognised as `vllm serve …` or `python -m vllm.entrypoints…`.
- GPUs: `--tensor-parallel-size` / `-tp` × `--pipeline-parallel-size` / `-pp` ×
  `--prefill-context-parallel-size` / `-pcp` × `--data-parallel-size` / `-dp` (each
  default 1).
  - `-pcp`: "PCP expands the process world size but does not increase the KV-cache shard
    count", so it multiplies the GPU count.
  - `--decode-context-parallel-size` / `-dcp`: "DCP does not expand the process world size"
    ("Without PCP, DCP reuses TP ranks"), so it is not counted.
  - `--data-parallel-size-local` / `-dpl`: "Number of data parallel replicas to run on this
    node". When given, it replaces `-dp` in the count (gpuq runs on one machine).
- `--device-ids` is refused. The docs: "Comma-separated physical GPU device IDs or UUIDs to
  use (e.g. --device-ids "2,3,5,7"). Avoids setting CUDA_VISIBLE_DEVICES". With it, vLLM
  would pick physical GPUs itself, around the GPUs gpuq chose. The message says to use
  `gpuq --gpu-ids 2,3` (or `CUDA_VISIBLE_DEVICES=2,3`) instead.
- Memory: `--gpu-memory-utilization` is the fraction of each GPU's memory the instance may
  use. The documented default is 1.0 with the extensible KV cache and 0.92 otherwise. gpuq
  books *fraction × total memory of the largest GPU the job may get* per GPU (on mixed GPUs
  the server takes that fraction of the GPU it lands on; the same for SGLang and TGI), held
  from the start (like the reservation of a
  growing job). If you do not set it, gpuq treats the server as needing whole GPUs
  (`reserved` mode), because 0.92 of a GPU leaves no useful room. This is a gpuq choice, not a
  vLLM fact.
- Port: `--port` (default 8000). gpuq checks that nothing listens on it before it queues the
  job, and refuses a second queued or running job on the same port.
- It is a **service**: no end and no learned duration.

## SGLang

Source: <https://docs.sglang.io/advanced_features/server_arguments.html> (checked 2026-12-09).

- Recognised as `python -m sglang.launch_server …`.
- GPUs: `--tp-size` (also `--tensor-parallel-size`) × `--pp-size` (also
  `--pipeline-parallel-size`) × `--dp-size` (also `--data-parallel-size`). The page's own
  example, `--dp 2 --tp 2`, "uses 4 GPUs in total": `--tp` and `--dp` are argparse
  abbreviations that the table does not list, and gpuq reads both. `--pp` is not read: it is
  not in the docs, and as an abbreviation it could be ambiguous.
- Refused, because they move or add GPUs outside gpuq's choice: `--base-gpu-id` other than 0
  ("The base GPU ID to start allocating GPUs from", default 0), `--gpu-id-step` other than 1
  ("The delta between consecutive GPU IDs that are used", default 1), and `--nnodes` above 1
  ("The number of nodes", default 1). The message says to use `gpuq --gpu-ids`.
- Not counted, with the note above: `--attn-cp-size`, `--dcp-size`, `--ep-size`,
  `--attn-dp-size`, `--moe-dp-size` (the docs describe them as sizes inside the TP group,
  for example "the number of data-parallel attention groups inside the TP group"; if one of
  them adds GPUs in your version, pass `--gpus N`).
- Memory: `--mem-fraction-static` (default none: SGLang computes it, falling back to 0.88).
  Not set → whole GPUs, as for vLLM (a conservative gpuq choice).
- Port: `--port` (default 30000). A service.

## Text Generation Inference (TGI)

Source: <https://huggingface.co/docs/text-generation-inference/reference/launcher> (checked
2026-12-09: no option there selects GPUs other than through `CUDA_VISIBLE_DEVICES`).

- Recognised as `text-generation-launcher …`.
- GPUs: `--num-shard` (environment `NUM_SHARD`: "The number of shards to use if you don't
  want to use all GPUs on a given machine. You can use `CUDA_VISIBLE_DEVICES=0,1
  text-generation-launcher... --num_shard 2`"); `--sharded false` means 1 ("Setting it to
  `false` deactivates `num_shard`"). Upstream: "By default text-generation-inference will use
  all available GPUs". gpuq gives such a job 1 GPU
  (and `CUDA_VISIBLE_DEVICES` with that GPU only, so TGI runs 1 shard), and says so when you
  submit: pass `--num-shard N` for N GPUs.
- Memory: `--cuda-memory-fraction` (default 1.0, environment `CUDA_MEMORY_FRACTION`).
- Port: `-p` / `--port` (default 3000, environment `PORT`). A service.
- Other fixed endpoints (round 6, D6-6; round 7, R7-3): `--master-port` (default 29500,
  environment `MASTER_PORT`, with more than one shard), `--prometheus-port` (default 9000,
  environment `PROMETHEUS_PORT`, since v3.3.0) and `--shard-uds-path` (default
  `/tmp/text-generation-server`, environment `SHARD_UDS_PATH`). Two TGI servers with
  different `--port`s would still share them. So when you set one neither as an option nor in
  your environment, gpuq sets its environment variable for the job: a free port, or a socket
  path nobody can guess (`/tmp/gpuq-<16 random hex digits>`). Your command line stays as you
  typed it, and a TGI older than v3.3.0 ignores `PROMETHEUS_PORT`.

## Everything else

A plain program (`python train.py`, a shell script, a binary) needs 1 GPU. Its memory, cores
and duration come from your earlier runs of the same command (see the README, "Learning the
memory of a new command").

## One systemd service per job (system mode)

Sources: <https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html>,
`systemd.exec(5)`, `systemd.service(5)`, `systemd.resource-control(5)`, `systemctl(1)` and the
source <https://github.com/systemd/systemd/blob/main/src/core/slice.c> (checked 2026-12-09).

Since round 4 the daemon starts each job as a transient **service** (not a scope):
`/usr/bin/systemd-run --quiet --collect --no-ask-password --service-type=exec
--unit=gpuq-TAG-ID-ATTEMPT.service --slice=user-UID.slice -p StandardInput=file:LAUNCHFILE
-p StandardOutput=null -p StandardError=null -- /usr/bin/python3 -I wrap.py run
--job=ID.ATTEMPT`. The man page says that a service runs "in a clean and detached execution
environment, with the service manager as its parent process", while a scope "will thus inherit
the execution environment of the caller". So the job does not inherit the daemon's sandbox,
and systemd-run still gets only the daemon's fixed environment (`PATH`, `LANG`). gpuq passes
no `--uid`: the wrapper drops to the user inside the unit (docs/SECURITY.md, section 4, "Each
job is a transient service"). A daemon restart finds a starting job by its unit name
(`systemctl show --property=MainPID,ActiveState`), and cancel is `systemctl kill` of the unit.
The tests use a fake `systemd-run` and `systemctl` (`tests/fake_systemd.py`); the real
commands were checked with `systemd-run --user` on this host. There is no switch any more:
`GPUQ_JOB_SCOPE` was removed.
