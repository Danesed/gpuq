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

CMD runs without a shell. For pipes, `&&` or `>` inside the job: `gq run -q --shell 'a && b > out'`.

Useful options (all optional; the defaults are learned from earlier runs of the same script):

    --name NAME     a name you can find again
    --mem 20G       peak GPU memory per GPU
    --gpus 2        number of GPUs
    --est 3h        expected duration (for the forecast only)
    --after ID      start only after job ID succeeded (a chain)
    --expect FILE   the job fails if FILE is missing at the end
    --mode reserved a GPU alone (timing runs)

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

States: PENDING (queued; `reason` says what it waits for), HELD, ADMITTED, STARTING,
RUNNING, then DONE (exit 0), FAILED (`exit_code`, `reason`) or CANCELLED.

Wait for a job without tokens: a shell loop, not a chat loop.

    until gq show $T --json | grep -Eq '"state": "(DONE|FAILED|CANCELLED)"'; do sleep 60; done

## Change

    gq cancel ID ...        stop jobs (only yours)
    gq hold ID / gq release ID
    gq retry ID             queue a copy of a finished job; prints the new id
    gq set ID --prio N      higher runs first

## Errors

A refused command prints one line `gq: reason` on stderr and exits with 1.
`gq doctor` checks the setup. `gq help` lists the commands; `gq help CMD` its options.

