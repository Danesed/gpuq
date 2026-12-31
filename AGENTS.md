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

