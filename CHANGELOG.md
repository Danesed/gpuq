# Changelog

## 0.2.0

**Manage queued jobs**
- `gq set` changes the GPU, priority, memory, cores and mode of queued jobs; `gq move` takes
  `--first` and `--last`. Both take ids, ranges (`14-18`) and names (`'lr_*'`), and print what
  changed and the new planned start.
- `gq top`: Enter opens the card of a queued job, Space marks several. `gq ui`: the same in the
  row of the job.
- `gpuq top`, or any other gq command after `gpuq`, is refused with "did you mean: gq top". It
  was queued as a job before.

**New commands**
- `gq wait ID…` waits for jobs; its exit code says if all of them succeeded.
- `gq run --array 0-3 … {i} … {n}` queues one job per item. Similar queued jobs share one line in
  every view.
- `gq stats`: GPU hours, waits, failures, and the memory each kind of job asked and used.

**Docker**
- The memory, peak and CPU time of a container named with `docker run --name` count for its job,
  and `gq cancel` stops the container.

**Lighter**
- The scheduler no longer uses CPU in a loop after a job ended while others run.
- GPUs are read through the driver's library, without a process for each read.
- `gq top` gets about 0.1 MB per refresh instead of 2 MB with a long history; a request takes 0.5 ms
  instead of 2.6 ms; an installed `gq` command starts in half the time.

**Install**
- A Debian/Ubuntu package. It takes over an install made by `install.sh`, with its queue.
