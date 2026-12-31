# Changelog

## 0.2.6

**`gq run --exclusive --fill-mem`: the job really occupies its GPU**
- Without this option, a running job's memory is reserved only in gpuq's books. A program started
  outside gpuq can take it while the job is between two models or two processes. With `--fill-mem` the
  job occupies the whole GPU, or what `--mem` says, from its start to its end. It works only together
  with `--exclusive`, which alone works as before.
- For jobs with one GPU and one PyTorch process at a time. The script is not changed. See "Hold the
  memory for real" in the README, also for the cases in which the memory is not protected.

## 0.2.5

**`gq top`: each user chooses the look**
- `m` opens the setup, as in htop. The screen shows each change at once; Enter saves, Esc brings back
  what was. The choice is in the user's own `~/.config/gpuq/prefs.json`.
- 20 themes: classic, indigo, orange, lime, amber, matrix, mono, synthwave, dracula, nord, gruvbox,
  monokai, tokyo, catppuccin, rose-pine, everforest, solarized, colorblind, and the light ones paper
  and latte. Any colour of a theme can be changed.
- 14 styles for the memory bar, one with the part of each job; 5 for the bars of the timeline; the load
  as dots, blocks or a bar; the titles, the marks, the hours of the timeline and the layout.
- New default look: the theme classic, the memory green, yellow from 60% and red from 90%, thin bars on
  the timeline. For the look of 0.2.4 choose indigo, `its colour` theme and `timeline bars` solid.
- The bottom of the screen always names every key of the job under the cursor, on two lines if the
  window is narrow. Before, a long line lost some of them.
- `m` no longer switches a job between shareable and reserved: Enter, then the field `mode`.

## 0.2.4

**`gq top`**
- New look: a head line for each part, indigo for your jobs and the memory bars, the load of each GPU
  as a finer line of dots, a ruler with small ticks over the timeline and the time now in a red box.
- With many users: each has one colour, the same on the whole screen and never the red of an error. On
  the timeline the user stands before the name of the job. Beside `16 running` it says how many are yours.
- If the timeline has no room for every job, those that run come first, then yours.
- `closed to your jobs` is no longer cut in a narrow window.
- Faster in terminals with 256 colours: with 200 queued jobs a high window takes 15 ms instead of 120.

**Event log**
- `BARRIER_RELEASED` is written once for each job. Before, every restart of the daemon wrote it again
  for all the jobs that had waited long.

## 0.2.3

**`gq top`**
- The timeline has a bar for each job again, and shows every GPU from about 28 lines and 80 columns
  on. Running jobs get their line first; `+3` beside a GPU counts the jobs with no room (`t`: all).
- The bar of the job under the cursor is lit, and always there if it starts in the next 10 hours.
- The queue has 3 to 8 rows and scrolls. The rest of the screen does not move with the cursor.
- What runs is under its GPU, with name, memory and end: in a low window two jobs share a line.
- Calmer colours: thin bars, green for the load and blue for the memory.

**`gq gantt`**
- Longer names in the bars: the time comes only after at least 16 characters of the name.

## 0.2.2

**`gq top`**
- A job is on the screen once: under its GPU while it runs, else in the queue. The queue gets the
  lines that this frees: with 70 waiting jobs, a window of 140×45 shows 19 of them (before: none).
- The queue shows the priority, the planned start with its GPU, and what each job waits for.
- Memory over what a job asked is red, with a `!`.
- The timeline has one line for each GPU, never cut. `t` shows the whole of it, and it scrolls.
- The job under the cursor in full: its command and the last line of its log.
- New keys: PgUp, PgDn, Home, End; `R` requeues a job (same id); `F` closes a GPU to your jobs or
  opens it again. The log (`l`) is live and scrolls.

## 0.2.1

**Safety**
- A test of 0.1 and 0.2.0 could end every process of the user who ran the test suite
  (`os.kill(-1, SIGTERM)`, a race in `tests/test_ux.py`). Do not run the tests of those versions on a
  machine with real work. Now no test can signal a process that it did not start.
- Jobs run in `gpuq-uUID.slice`, not in the slice of your login sessions: `loginctl kill-user` does
  not end them. Limits that an admin set in `user-.slice.d/` must be copied to `gpuq-.slice.d/`.

**Memory and time**
- Learned from the 5 most similar earlier commands, not from the last 5 runs of the script. On 1400
  real jobs 6 to 12 % go over the learned memory; it was 19 to 22 %.
- `--mem auto`, also for queued jobs: `gq set 14-18 --mem auto`.
- A job over the memory it asked for is reported once (`OVER_MEMORY`).
- The forecast uses similar runs before `--est`, and shows `?` when the time is not known.

**Queue**
- `gq requeue ID` stops a job, or takes an ended one, and queues it again with the same id.
- `gq free 0` keeps your jobs off GPU 0 until `gq free 0 --undo`.
- A large job that waits long keeps only the GPUs it may use. Other jobs go on starting elsewhere,
  and beside it if they surely do not delay it. Before, it stopped the whole queue.
- Jobs killed from outside are shown as `killed` (JSON: `killed` 1, `state` still FAILED). If all your
  running jobs are killed together, they are queued again once.
- After 3 failures in a row within a minute each, the queued jobs of that script are put on hold;
  `gq wait` ends for them with exit code 1.
- 1000 waiting jobs per user instead of 100.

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
