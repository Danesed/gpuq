# gpuq security model

This document is for the admin who installs gpuq and for a security reviewer.
It says what gpuq protects, against whom, how, and what it does not protect.
Section 8 is a changelog of the security hardening, round by round: each finding and its fix.

## 1. Setting

One Linux server, several local users with shell accounts, 4 GPUs. Users trust the admin.
Users do not fully trust each other: a user may be careless or curious, and may try to
act on another user's jobs, to read their data, or to gain another user's (or root's) rights.

gpuq has two modes:

- **System mode** (`sudo ./install.sh`): one root daemon for all users. The only multi-user mode.
- **Private mode** (no install): one user only. The state is `~/.gpuq` (or `GPUQ_HOME`), which
  must be owned by the user with mode 0700, else gq refuses to run. There is no shared folder,
  no shared database and no leader. `GPUQ_SHARED` is refused with the message "multi-user
  needs system mode".

## 2. Assets

1. **The accounts.** No user may run code as another user or as root through gpuq.
2. **Jobs.** Only the owner may change, retry, signal or move a job. The owner and the
   operators may cancel, hold and release it.
3. **Job data.** Commands, folders, environments, log paths and logs are as private as the
   owner's files. Other users see only: owner, name, state, priority, GPUs, memory, cores and
   times (section 4, "What others see").
4. **Shared settings.** The allowed GPUs, the core pool, the headroom and the detail level:
   operators only.
5. **Scheduling itself.** No user can stop the scheduler from serving other users.

## 3. Out of scope

- Fair use. There are no quotas. A user can fill the queue or the GPU memory (local
  denial of service). Social rules handle this; operators can cancel or hold any job.
- GPU isolation. gpuq sets `CUDA_VISIBLE_DEVICES`; a job can ignore it and open other GPUs,
  as any local user can without gpuq. Memory is not fenced on the GPU.
- Root, the admin, and the kernel are trusted.

## 4. System mode

### What runs as root, and why

The daemon `gpuq.service` runs as root. Root is used for exactly two things:

1. To start a job, or a small helper, as the job's owner. **Root never runs anything found
   through a user's environment** (round 2, N1). The daemon starts only fixed programs, by
   absolute path: `/usr/bin/systemd-run` and `/usr/bin/systemctl` (`GPUQ_SYSTEMD_RUN` and
   `GPUQ_SYSTEMCTL` must be absolute, and come only from the unit) and `nvidia-smi`. Their
   environment is fixed: `PATH=/usr/sbin:/usr/bin:/sbin:/bin`, `LANG=C.UTF-8`, nothing else
   (no `LD_*`, no `PYTHON*`). **Nothing of a user runs in gpuq.service (R6-1).** A job's
   wrapper (`wrap.py run`) and each helper (`wrap.py read-exit|check|notify|boxes`) run in a
   transient service of their own in the owner's slice (below); their input is a root-only
   file in `/var/lib/gpuq` that the service manager opens as stdin. The wrapper's and the
   helper's first step, `drop()`, sets the user's
   limits and `priority` from `limits.conf`, then calls `setgroups`, `setgid`, `setuid`, and
   checks the result. Only then does it read or run anything of the user's. The user's
   environment reaches only the job's own command, after the drop (`Popen(cmd, env=...)` in
   the wrapper).
2. To stop a job: `systemctl kill` of the job's unit, which reaches every process of its
   cgroup (cancel), or a signal to the job's command or its process group (`gq signal`, the
   prefix), after checking that the job still owns that process (PID + start time) and that
   the wrapper runs as the owner (N12, R4-12).

Root never opens a path in a user's home. Everything a user can write (exit file, trigger
files, log, notification settings) is read by a helper (`read-exit`, `check`, `notify`, `boxes`) that
runs **as the user**. It answers into a root-only file (system mode; a memfd of the daemon in
private mode), and the daemon reads the answer in a later tick and validates it again.

**The loop never waits for a user's process or for systemd** (N2, N3, D6-1). The daemon
never writes to a pipe that a user's process reads, and never waits for a helper: it starts
a helper (one per user and kind, with all that user's jobs in one batch), goes on, and
collects the answer when its pidfd wakes the loop. A helper that is too slow, or that its
owner stopped with SIGSTOP, is stopped after 10 s (90 s for `notify`): by its unit's
`RuntimeMaxSec` in system mode, by SIGKILL to its process group in private mode. This
delays only that user's own exit records, triggers or notifications. Every `systemctl` call
of the loop (`show`, `stop`, `list-units`) runs as a child whose answer is read in a later
tick (killed after 10 s; then the answer is "unknown", never "gone"). Starting a process
returns at `exec`, before any user code can run. The loop sleeps in `poll()`, which has no
limit on fd numbers (`select()` fails above 1023, N4), and each phase of a tick (collect,
reap, triggers, admit, launch, measure) has its own error handler.

The unit limits root to `CAP_KILL` (no `CAP_DAC_*`: root in the unit cannot read users'
private files even by mistake; no `CAP_SETUID`/`CAP_SETGID`: nothing in the unit becomes a
user, R6-1), and sets `NoNewPrivileges`, `ProtectSystem=full`,
`ProtectKernelTunables/Modules/ControlGroups`, `LockPersonality`, `RestrictRealtime`,
`UMask=0077`, `LimitNOFILE=65536`, `OOMPolicy=continue`, `TasksMax=4096` (only the daemon
and the fixed programs it starts run in it) and `KillMode=control-group`: stopping or
restarting the daemon stops every process of its cgroup, so nothing can outlive it there
(R6-1; it was `process`). State: `/var/lib/gpuq` (0700).

Jobs do **not** inherit this sandbox (round 4, R4-8): each job is its own transient service,
forked by the service manager (next section). `PrivateTmp` and `ProtectHome` stay off because
the helpers, as the user, read trigger and exit files in `/tmp` and in homes.

### Upgrades (`sudo gq upgrade`)

`gq upgrade` installs another version of gpuq from git, as root. It is a convenience for
what the admin did by hand before: copy the source into a root-only folder, then run its
`install.sh`.

- **Root runs code from GitHub.** The upgrade runs, as root, the `install.sh` of the code it
  fetched, and the daemon then runs that code as root. **Trust assumption:** whoever can
  change the repository `https://github.com/Danesed/gpuq` (its maintainers, a stolen
  maintainer account, GitHub itself) can run code as root on the next upgrade. If that is
  not acceptable, pin a reviewed commit (`--ref FULL_HASH`) or install from your own copy.
- **Only from the configured place, at a named ref.** The URL is fixed in the code
  (`upgrade.UPSTREAM`); only root can name another (`--repo URL`, typed on the command line;
  no environment variable or user file can change it). The ref is `main` unless root names
  a branch, tag or full commit hash with `--ref`. A ref must match
  `[A-Za-z0-9][A-Za-z0-9._/-]*` without `..`, so it can never be read as a git option.
- **No code from a user's folder.** The copy is fetched (`git init`, `git fetch --depth 1`,
  `git checkout`) into a new 0700 folder made by `mkdtemp` as root, with umask 022. So it is
  owned by root and writable by nobody else by construction, and `install.sh` still checks
  that (it refuses anything else, as before). git runs with a fixed environment
  (`PATH=/usr/local/bin:/usr/bin:/bin`, `HOME` = the home of the real uid, that is root's,
  never the home of the user who called `sudo`, no terminal prompts), from `/`, so no
  repository setting of a user's folder applies. The folder is deleted at the end.
- **The admin sees what changes.** Before it installs, `gq upgrade` prints the installed
  commit, the new commit and every installed file that is added, removed or changed, and
  asks (`--yes` skips the question; without a terminal it refuses unless `--yes`).
  `--dry-run` installs nothing (as a user: fetch and compare only; as root: also
  `install.sh --dry-run`). Without root and without `--dry-run`, it refuses.
- **Integrity.** git checks object hashes, and https checks the server. Commits and tags are
  not signature-checked: the trust is in the repository, as above.
- **Running jobs.** `install.sh` stops and starts only the daemon. Jobs are transient units in
  the users' slices, outside `gpuq.service`'s cgroup, so `KillMode=control-group` does not
  reach them. At start the new daemon takes them back (`Scheduler.__init__`): a RUNNING row
  whose process still runs is watched again (event ADOPT); one that ended while no daemon
  ran gets its exit code from its exit file; a STARTING row is adopted by its unit name
  (`reconcile`, `adopt_unit`). New jobs can be queued only while the daemon is up, and queued
  jobs start a few seconds later than they would have.
- `install.sh` writes `/opt/gpuq/VERSION` (version, commit, date). It reads the commit from the
  source's `.git` files without running git, so no setting in the source runs.
- **The Debian package.** Its maintainer scripts (`packaging/deb/`) run as root and do what
  `install.sh` does; every file in it belongs to root. GitHub Actions builds it from the tag
  (`.github/workflows/release.yml`), and it is not signed: `SHA256SUMS` in the same release
  shows a broken download, not a stolen account. The trust is in the repository, as above; to
  avoid it, build the package from a commit you reviewed (`packaging/build-deb.sh`). Its
  VERSION file says `package=deb`; `gq upgrade`, `install.sh` and `uninstall.sh` then refuse,
  so nothing changes the package's files behind dpkg's back.
- `gq version` (any user) shows that file. It also asks GitHub for the commit of `main`
  (`git ls-remote`, no code fetched, 5 s timeout, the answer cached for 6 h in
  `~/.cache/gpuq/upstream.json`); a failure is one line of output, never an error. No other
  command contacts the network. `--offline` skips the check.

### Identity

- Clients talk to the daemon over the Unix socket `/run/gpuq/gpuq.sock` (mode 0666).
- The daemon takes the caller's uid from the kernel with `SO_PEERCRED`. Nothing in the
  request names the caller; a `"user"` or `"uid"` key is refused as an unknown argument.
- Operator = uid 0 or a member of the group `gpuq` (`GPUQ_OPERATORS`), looked up from the uid.
- `install.sh` writes the root-owned marker `/etc/gpuq/system`. While it exists, a client whose
  socket is missing reports "the gpuq system daemon does not answer" and never falls back to a
  private queue.

### What a job runs as

- A job always runs with the submitting caller's uid, primary gid and supplementary groups.
- uid 0 jobs are refused unless the admin sets `GPUQ_ALLOW_ROOT_JOBS=1` in the unit.
- The job's command, environment, folder, umask, limits and file paths are in a private spec
  file `/var/lib/gpuq/specs/<id>.json` (root only), written with `O_NOFOLLOW` in the same
  transaction as the job row. The spec is deleted `spec_days` (default 7) after the job ends.
- The command runs **without a shell** unless the user asked with `--shell`.
- Submit checks every input before any row is written: argv and env are lists and dicts of
  strings without NUL, env names have no `=`; memory, duration, priority, cores and GPU counts
  have bounds. The captured environment reaches the job unchanged (round 3: "your command
  runs exactly as you typed it"): no root process ever gets it (section 4, above), so it is
  only the user's own process that sees `LD_PRELOAD` or `PYTHONPATH`. The earlier list of
  removed names (`LD_PRELOAD`, `GPUQ_*`, …) was dropped for that reason.
- **One request schema (round 5).** Every request, to the daemon or in private mode, is
  checked by `gpuq/schema.py` before any operation runs: each operation lists its fields, each
  field has a type and a maximum length or count, and a request has a maximum total size
  (submit 256 KiB, a plan 1 MiB, any other operation 64 KiB). Unknown fields are refused.
  Limits: 4 KiB per path or text field, 128 KiB per argument or variable (Linux
  `MAX_ARG_STRLEN`), 4096 arguments, 4096 variables, 64 ids per `--after`/`--after-any`
  (duplicates removed), 64 GPU ids. A fuzz test sends oversized values of every field to
  every operation.
- **Caps that protect the daemon (R3-1, R4-1, R5-1).** One job's argv, environment,
  dependency lists and text fields take at most 256 KiB. A user may depend (`--after`) only
  on their own jobs (R5-5; operators on any). One user may have at most `max_queued` (1000)
  jobs that have not started (PENDING, also waiting for a trigger or a dependency, HELD,
  ADMITTED, STARTING; round 5; D6-5); a plan is checked as a whole, in one transaction,
  and is queued all or nothing. An OOM retry (`--retry-oom`) counts too: with a full queue
  the job fails instead (R6-5). One user may have at most `max_rows` (5000) rows of any state, and `max_spec_mb` (64) MiB of spec files; above
  `max_rows` the oldest finished rows are deleted (never one that a queued job depends on),
  and when the spec cap is reached the spec files of finished jobs (kept for `gq retry`) give
  way, first those of cancelled jobs that never started, then the oldest. While the state
  file system has less than `GPUQ_MIN_FREE_MB` (1024) MiB free, a user who holds at least
  `GPUQ_LOW_SPACE_USER_MB` (8) MiB of state (every stored byte of their rows, all columns,
  plus their job files) is refused new jobs; the others are not, so one
  user filling the disk blocks only that user. The views of other users' jobs (`gq ls`,
  `snapshot`, `gantt`) read a bounded number of rows by index (the queue, the running jobs
  and the last 1000 finished ones), never the whole table. The
  database keeps at most about 8 KiB of the command (for the owner's views); the full argv is
  only in the spec. The scheduler reads queued rows without the command. Operators change
  the caps with `gq caps`.
- **Every stored column has a bound (R6-2).** `store.BOUNDS` lists a byte bound for each
  text column of each table (for example `key` 255, `cmd` 8192, paths 4096, `events.detail`
  1024) and "a number or NULL" for each number column. `store.connect()` puts one SQLite
  trigger per column on the database (`BEFORE INSERT`, `BEFORE UPDATE OF`), so a write over
  the bound is refused by SQLite whatever code makes it. The code cuts or refuses values
  before that: the command name (`key`, derived from the command) is cut to 255 bytes, the
  stored command to 8 KiB, a path joined to the folder (`--log`, `--when-file`,
  `--when-log`) is refused over 4 KiB, reasons are cut to 1 KiB. A test walks the schema
  and checks every column of every table (`test_r6_2_every_stored_column_*`). Per-user bytes
  count stored bytes, not characters (`length(CAST(col AS BLOB))`, D6-4), and include the
  user's events.
- **The write lock covers only the writes (R6-2).** `submit` and `submit_many` check every job
  and learn from earlier runs (`learn()`, `never_fits`) with reads only; `BEGIN IMMEDIATE`
  covers only the caps and the inserts. `learn()` and the duration forecast use the index
  `jobs(uid, key, state)`. A refused plan costs its number of jobs from a per-user budget
  (2000, refilled at 10 per second); while it is empty, plans of that user are refused at
  once, so a refused plan cannot be sent again for free.
- **Events (R6-3).** Each event row has the uid whose share it uses: the caller of a request,
  else the job's owner (the daemon's own steps of a job). Each uid keeps its last
  `max_events` (10 000) events; trimming one uid never removes another uid's events, and
  operators' `CONFIG` events are never trimmed. A `set_job` that changes nothing writes no
  event. `cancel` records who asked (R6-4).
- **Retry goes through the schema (D6-3).** `gq retry` checks the copied spec again with the
  request schema's types and bounds, and a chosen log path gets the new id in place of the
  old one (`custom.log.12` → `custom.log.13`), so it does not grow.
- The wrapper drops to the user first (above) and refuses to go on if it is not the owner
  afterwards. Then it sets the umask, sets stdin to `/dev/null`, opens the log and output files
  (`O_NOFOLLOW`, as the user), changes directory, pins the cores, runs the command and writes
  the exit file.
- The environment of the job is exactly the one the client captured. gpuq adds only
  `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER=PCI_BUS_ID` (a value set by the user is kept,
  and the GPUs are then given by UUID), `GPUQ_JOB_ID`, with `--threads` the thread
  counts the user did not set, and with `--fill-mem` `GPUQ_FILL_SOCK` and a folder of gpuq in
  `PYTHONPATH` (removed again from jobs that are submitted from inside such a job). HOME, USER and LOGNAME are not rewritten from passwd, so `gpuq env -u HOME ...` and
  `env HOME=/x gpuq ...` behave as without gpuq, in both modes (M-5). `PYTHON*`
  variables are kept for the job on purpose (the user's own `PYTHONPATH` is normal); they
  never reach a root process: the wrapper runs with `-I` and the fixed environment.
- **`--fill-mem`.** The holder (`gpuq/fillmem.py`) is a child of the wrapper and starts after the
  drop: it runs as the user, with `-I`, and ends with the wrapper (`PR_SET_PDEATHSIG`). It listens on
  an abstract Unix socket with a random name and closes every connection whose peer
  (`SO_PEERCRED`) has another uid. It gives memory only to a process on its own GPU (compared by UUID)
  and never signals a process. Its Python part runs inside the user's own processes.
- **Limits (N7).** The daemon does not open a PAM session. So the wrapper applies, as root
  and before the drop, the limits that pam_limits would set at a login of that user: it reads
  `/etc/security/limits.conf` and `limits.d/*.conf` (`gpuq/limits.py`: user, `@group`, `*`,
  uid and gid ranges; a user line wins over a group line, which wins over `*`; `*` and groups
  do not apply to root; KB and minutes units; `unlimited`). This holds for every request,
  also a raw one that sends no limits. Then the limits the client captured from the user's
  shell are set as `ulimit` would let that user set them (round 3): the hard
  limit only goes down, and the soft limit may be anything up to the hard limit. A raw
  request can therefore never raise a hard limit above limits.conf. A bad line in a limits
  file is skipped with a warning in the daemon log (pam_limits also skips it), files are read
  as bytes (any encoding), a file that cannot be read is logged, and the parsed rules and
  group ids are cached by modification time (R3-6).
- **A job is everything it started (D3-1, R4-3).** The command runs as the leader of its own
  process group, like a job of an interactive shell (`Popen(process_group=0)`), so a
  `setpgid` inside it (GNU `timeout`, `make`, `set -m`) is a no-op or stays in the job. In
  system mode the job is its unit's cgroup: the wrapper waits until it is the last process of
  its cgroup before it writes the exit record, and cancel is `systemctl kill` of the unit,
  which also reaches processes that called `setsid`. In private mode the job is the wrapper's
  session (every process group in it). A command that leaves processes behind keeps the job
  RUNNING, with its GPUs and cores, and `gq cancel` stops them. When the command itself ends
  while others remain, the wrapper writes `EXIT.cmd` with its exit code, so the prefix returns
  as `wait $!` does (R4-11). If the owner kills the wrapper, the job stays RUNNING while its
  processes run (system mode: the unit stops its cgroup when its main process ends).
- **Same as a login, except the session.** The job has its own session and no controlling
  terminal. It does not inherit the daemon's sandbox, `NoNewPrivileges`, capability bounding
  set or task budget (R4-8, R4-10): setuid programs work as in the user's shell, and one
  user's fork storm hits that user's slice, not the daemon or other users. The user's nice
  value is kept and the `limits.conf` `priority` is applied as pam_limits would (R4-11). A
  script without `#!` runs through `/bin/sh`, as bash does on `ENOEXEC`.

### Each job is a transient service (round 4: R4-3, R4-6, R4-8, R4-10; round 5: R5-2, R5-3, R5-6 to R5-8)

In system mode the daemon starts each job with

```
/usr/bin/systemd-run --quiet --collect --no-ask-password --service-type=exec \
    --unit=gpuq-TAG-ID-ATTEMPT.service --slice=gpuq-uUID.slice \
    -p StandardInput=file:/var/lib/gpuq/launch/ID.ATTEMPT.json \
    -p StandardOutput=null -p StandardError=null \
    -- /usr/bin/python3 -I /opt/gpuq/gpuq/wrap.py run --job=ID.ATTEMPT
```

with the fixed environment (N1 stays fixed: nothing of the user's reaches root). There is no
`--uid`: the wrapper starts as root inside the unit and drops to the user first, as before.
What each property gives, with its source:

- **Not a child of the daemon.** A service started by `systemd-run` runs "in a clean and
  detached execution environment, with the service manager as its parent process", while a
  `--scope` "will thus inherit the execution environment of the caller"
  ([systemd-run(1)](https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html)). So the job does not inherit gpuq.service's
  `NoNewPrivileges` (default false, [systemd.exec(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html#NoNewPrivileges=)),
  capability bounding set, `ProtectSystem` or cgroup (R4-8). The manager does not pass its
  environment either: "Processes started by the system service manager generally do not
  inherit environment variables" (systemd.exec(5), Environment variables in spawned processes).
- **The owner's slice.** `--slice=gpuq-uUID.slice` puts the unit in a slice for that user's jobs.
  Until 0.2.0 it was `user-UID.slice`, the one of the login sessions: `loginctl kill-user` or
  `terminate-user` then ended the jobs too. gpuq still recognises jobs that run there. The slice
  has `TasksMax=33%`, like systemd's `user-.slice.d/10-defaults.conf`
  (`gpuq-.slice.d/10-gpuq.conf`). An admin's drop-in for `user-.slice.d/` (e.g. `MemoryMax=`) does
  **not** apply to jobs any more: put a copy in `/etc/systemd/system/gpuq-.slice.d/`. These limits
  apply to the job, not to the daemon
  ([systemd.resource-control(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html), `Slice=` and
  `TasksMax=`; [systemd.slice(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.slice.html)). A slice needs no unit file: it is
  loaded with `fragment_required=false` (systemd source
  [src/core/slice.c](https://github.com/systemd/systemd/blob/main/src/core/slice.c),
  `slice_load`). One user's fork storm therefore stops at that user's slice (R4-10).
- **Type=exec, off the loop (R5-8).** `systemd-run` returns once "the main service binary has
  been executed", and reports a failure "when the service's binary cannot be invoked"
  ([systemd.service(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html#Type=)). The daemon does not wait for it: it
  starts `systemd-run` as a child, holds its pidfd in the loop's `poll()`, and collects it in
  a later tick (`launched`). Then it removes the launch file and reads `LoadState`,
  `ActiveState`, `MainPID` and `Slice` with `systemctl show`
  ([systemctl(1)](https://www.freedesktop.org/software/systemd/man/latest/systemctl.html)),
  also off the loop: one `systemctl show U1 U2 ...` child for all the units asked in a tick,
  read when its pidfd wakes the loop (D6-1).
- **Timeouts and doubts (R5-3).** `systemd-run` gets 60 s. Killing it does not cancel the start
  job it queued in PID 1 (systemd-run(1): the request is "verified, enqueued" and waited for),
  so on a timeout the daemon removes the launch file at once (the manager opens it "before the
  executable is invoked", systemd.exec(5), so a late start fails), runs `systemctl stop
  --no-block UNIT`, and keeps the row STARTING. A STARTING row is requeued only when
  `systemctl show` says the unit is gone (`LoadState=not-found`, or loaded and
  inactive/failed) and its exit file has no record; an error, or a unit that is still
  activating, means "ask again next tick". A job whose `systemd-run` returned 0 has started:
  it is never requeued; with no exit record it fails as a reaped job would.
- **Sweep (R5-3, R5-6, L-D5-3).** At start and every 5 minutes (`GPUQ_SWEEP_S`) the daemon
  lists `gpuq-TAG-*` units (`systemctl list-units --all`, run as a child and read in a later
  tick; skipped if it takes over 10 s) and stops each one that no STARTING or RUNNING row
  tracks with the same id and attempt (`systemctl stop --no-block`, event `ORPHAN_UNIT`), and
  removes launch files that no start in progress uses.
- **Failures of systemd-run (L-D5-1).** A shortage (EAGAIN, ENOMEM, too many files or tasks,
  a D-Bus timeout, systemd-run killed by a signal) puts the job back to PENDING without a
  limit on tries. Any other error (an unknown property, a policy refusal, a broken install)
  is tried 3 times; then the job fails with systemd-run's own message as its reason.
- **Identity (R5-2, R5-6).** The unit name carries a random tag of this installation
  (`unit_tag`, 8 hex digits, made once), so a unit left by an earlier install, whose job ids
  start again at 1, is never taken for ours. Adoption and cancel also read `Slice` and
  `MainPID` and require `gpuq-u<row uid>.slice` (or `user-<row uid>.slice`, before 0.2.1) and a main process that runs as root (before
  the drop) or as the row's uid. A GPU process belongs to a job only if its cgroup is exactly
  `0::/gpuq.slice/gpuq-uUID.slice/gpuq-TAG-ID-ATTEMPT.service` (or below it; before 0.2.1:
  `0::/user.slice/user-UID.slice/...`), with the row's
  uid, attempt and our tag; a `systemd-run --user --unit=...` of the same name lives under
  `user@UID.service` and does not match. Private mode does not use the cgroup at all.
- **Session keyring (R5-7).** The default `KeyringMode=private` is kept. `shared` would link
  "the user keyring of the user configured with User=" into the job's session keyring
  ([systemd.exec(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html#KeyringMode=)); the unit has no `User=` (the
  wrapper drops later), so that would be root's user keyring. `inherit` would give PID 1's.
  The job therefore has a new, empty session keyring: Kerberos `KEYRING:` caches of the
  login are not there (documented in the README).
- **The spec.** A unit forked by PID 1 cannot inherit the daemon's memfd, so the spec is a
  file in `/var/lib/gpuq/launch` (0700 folder, 0600 file, `O_EXCL|O_NOFOLLOW`), opened by the
  manager as the wrapper's stdin (`StandardInput=file:PATH`, systemd.exec(5)). The wrapper
  reads it as root before the drop; the daemon deletes it when `systemd-run` returns. Private
  mode keeps the memfd.
- **Cancel.** `systemctl kill --signal=SIGTERM UNIT`, then `SIGKILL` after the grace time;
  `--kill-whom` defaults to `all`, every process of the unit's cgroup (systemctl(1),
  [systemd.kill(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html)). This reaches processes that called `setsid` or
  `setpgid` (R4-3); the default `KillMode=control-group` also kills "all remaining processes
  in the control group" when the unit stops, so a job whose wrapper was killed by its owner
  is cleaned up by the manager. The default `ExitType=main` is kept on purpose.
- **Restart and adoption.** The unit name holds the tag, the job id and the attempt. A
  STARTING row is adopted by `systemctl show` of that name (`MainPID`, checked as above),
  without reading `/proc/PID/exe`, so
  the daemon needs no `CAP_SYS_PTRACE` (R4-6). `--collect` unloads a finished unit even if it
  failed, so names do not pile up (systemd-run(1)).
- **GPU ownership.** The daemon maps a GPU process to its job by `/proc/PID/cgroup` (exact
  path, above), which also covers processes that left the job's session. Admission and
  measurement use the same match (D6-2), and the CPU time learned for a job is its unit's
  `cpu.stat` (`usage_usec`), so a process that called `setsid` is counted too.
- **Helpers are transient services too (R6-1).** `read-exit`, `check` and `notify` run as

  ```
  /usr/bin/systemd-run --wait --quiet --collect --no-ask-password --service-type=exec \
      --unit=gpuq-TAG-KIND-UID.service --slice=gpuq-uUID.slice -p RuntimeMaxSec=10|90 \
      -p StandardInput=file:/var/lib/gpuq/helper/KIND-UID.in \
      -p StandardOutput=truncate:/var/lib/gpuq/helper/KIND-UID.out -p StandardError=null \
      -- /usr/bin/python3 -I /opt/gpuq/gpuq/wrap.py read-exit|check|notify
  ```

  So the user's notify hook, and anything it starts, runs in the user's slice, under its
  limits and `limits.conf` (`drop_info(with_limits=True)`), and is killed as a whole cgroup
  when the helper ends (default `KillMode=control-group`) or after `RuntimeMaxSec`
  ([systemd.service(5)](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html#RuntimeMaxSec=)).
  The fixed name allows one helper per user and kind at a time, also across a daemon restart
  (systemd refuses a second unit of the same name; the helper is then tried again in a later
  tick). Only `systemd-run --wait` runs in gpuq.service, as the daemon's child; its end wakes
  the loop, which reads the answer file (at most 1 MiB) and removes both files. The hook's
  own output goes to `/dev/null`, never into the answer. A trigger check is a unit start, so
  in system mode it runs at most every 10 s per user (`GPUQ_CHECK_S`).

Checked on this host with `systemd-run --user` (systemd 255): the main process is its own
session leader; `StandardInput=file:` works; `systemctl kill` stops `setsid` and `timeout`
children; a collected unit is `not-found` after it ends. The system-wide path needs root and
was tested with a fake `systemd-run` and `systemctl` (`tests/fake_systemd.py`).

### What others see (M1)

Other users' jobs show only: id, owner, name, state, priority, mode, GPUs, memory, cores,
times, dependencies and the exit code. The command, folder, log and output paths, PIDs and
history are hidden, and free-text reasons are replaced by "failed" or "(details hidden)"
unless they are one of the fixed scheduler texts (for example "wait: GPU memory"). **The
name** (N9): a name given with `--name` is shown as given (the user chose it as public); the
default name holds the arguments (which may hold a token), so others see only the script or
program name (`train.py`), and the full default name only the owner and operators. Foreign GPU
processes show only their user and memory; their command line is never read. Operators see
everything; an operator can set `gq details all` to show everything to everyone. All texts
are printed through `clean()`, which also replaces line breaks, tabs and Unicode format
characters such as bidi overrides (N11).

### Requests and the daemon loop

- One JSON object per line, at most 1 MiB, read within 5 s of the moment a worker takes the
  connection from the queue (one deadline for the whole request; time spent waiting in the
  queue does not count, D4-2).
- **Fair between users (N6).** One accept thread at normal priority takes each connection and
  puts it in the queue of its uid; it never waits for a client. Eight worker threads serve
  the queues round-robin, at most two at a time for one uid. A uid with 10 connections open,
  or over its rate (50 new connections per second, bursts of 200), gets "busy" at once,
  without the daemon waiting. The listen backlog is `SOMAXCONN`. The client connects in
  blocking mode (a full backlog makes it wait, not fail), and on "busy" tries again up to
  6 times with a pause growing from 0.1 s to 3.2 s. So one user's flood slows only that user.
- The daemon raises its soft `RLIMIT_NOFILE` to the hard limit at start.
- Only whitelisted operations, each with a fixed set of argument names.
- **Admission (N5, R3-2).** A job that can never fit (memory per GPU above every allowed GPU's size
  minus the headroom, or more GPUs than are allowed) is refused at submit with the largest
  size that would fit. Anti-starvation (a job that waited 30 min stops the backfill behind it)
  applies only if that job would fit once gpuq's own jobs end; a job that waits for memory
  held by others' processes never stops the queue, and a service job (a server) never counts
  as ending. The barrier holds for at most `GPUQ_BARRIER_MAX` seconds (4 h), counted once per
  user (R5-4; it was per user and command, and a renamed script started a new cycle), so a
  `retry`, a cancel and resubmit, or another command of the same user does not restart it
  within `GPUQ_BARRIER_COOLDOWN` (24 h; R4-2). Then it
  is released and the event `BARRIER_RELEASED` is logged; the jobs it holds show
  `wait: behind starving job N`. A priority above `max_user_prio` (100) needs an operator,
  at submit, with `gq set` and for `gq retry`. A plain user may `move` a job only relative
  to that user's own jobs (R4-2), and never relative to the job itself (D4-5).
- **Short shortages (R3-3).** `EAGAIN`, `ENOMEM`, `EMFILE` or `ENFILE` when the daemon starts a
  wrapper put the job back to PENDING with a growing pause (0.5 s doubling, at most 60 s, with
  no limit on the number of tries: a shortage never fails a job, R4-10; event `LAUNCH_RETRY`). A helper that cannot be started is tried again in a later
  tick and never counts against the job: a job that exited 0 is never failed because of
  the daemon's own trouble. Only a helper that ran and gave no answer counts (5 times). The
  wrapper records a fork error of the job's command (as the user, for example limits.conf
  `nproc`) as the exit record's error (R3-10).
- **One bad job never stops the loop.** Each job's reap and launch run in their own `try`
  block, and the error handler itself is protected; an error fails that job only (with the
  reason). The exit record is validated (`rc` an int in −255..255 or null, `oom` and
  `expect_ok` true only if exactly `true`, `error` a short string); anything else is "bad exit
  file". After 3 failed helper runs, the job fails with "cannot read the exit file".
- **A job is never declared dead on doubt.** The daemon holds a pidfd for each running job;
  when the pidfd is readable, the process has ended. Without a pidfd, `/proc` decides, and any
  error other than "no such process" means *unknown*: the job stays RUNNING and keeps its GPU
  memory and cores.
- **Restart (M-1, D3-2, R3-8).** At start the daemon puts ADMITTED rows back to PENDING. A STARTING
  row (the daemon stopped between the start of the wrapper and the RUNNING update) is adopted
  if it runs: in system mode by its unit name (`MainPID` from `systemctl show`); in private
  mode by its wrapper (exact command line `wrap.py run --job=ID.ATTEMPT`, program
  `/proc/PID/exe` = the daemon's Python, leading its own session, as the owner). A
  STARTING row without a wrapper may have run and ended while the daemon was down: a
  read-exit helper (as the owner) looks for its exit file first; a valid record finishes the
  job, and only a missing one puts it back to PENDING. A requeue increases the attempt
  number, and the wrapper removes a stale exit file of its attempt before it starts, so an
  old record is never read as a new run's result. An error after the wrapper started kills
  its process group.
- **`/proc` with hidepid (R3-4).** The daemon must read `/proc/PID` of every job. If `/proc`
  is mounted with `hidepid` (other than 0) and the daemon is not in its `gid=` group, the
  system daemon logs a warning at start (round 8: start-up never fails on an optional
  check), and `gq doctor` says why. Supported setup:
  `mount -o remount,hidepid=2,gid=GROUP /proc` (and the same in `/etc/fstab`), and
  `SupplementaryGroups=GROUP` in `gpuq.service`. `gq cancel` marks a running job CANCELLED
  only after SIGTERM reached it (its unit, or every group of its session); if it cannot, it
  says so and changes nothing.
- Signals and cancel (N12, R4-12): the wrapper is root for a moment before the drop; neither
  `signal_job` nor `cancel` sends anything until all uids of the wrapper (`/proc/PID/status`)
  are the owner's (cancel waits up to 2 s, then says "not cancelled"), and the gpuq prefix
  sends again 0.2 s later. `gq signal` and `kill $!` on the prefix reach the command's
  process only; a terminal signal (Ctrl-C, hangup; `si_code` `SI_KERNEL`) reaches its
  process group, as bash does (R4-7).
- **The loop runs at normal priority on all its start cores (R4-9, D4-1).** It used to be
  pinned to one core at nice 19, where one busy process could starve it, and the pinned set
  was then read back as the core pool, which left the pool empty. The CPU set is captured once
  at import; if the core pool is empty the daemon refuses to start with a clear error.
- **Containers.** A GPU process whose cgroup is one of Docker's (`/system.slice/docker-ID.scope`
  or `/docker/ID`: only root creates cgroups there) is in no job's unit. The daemon does not
  talk to Docker: it asks each user with running jobs through a `boxes` helper (as that user, at
  most one at a time; a container that nobody claims is asked again after 30 s, 60 s, ... 1 h).
  The answer is used only for running jobs of that user, and never for a container that another
  job has. A user could claim somebody else's container first: that container's memory then
  counts for the wrong job, nothing else (the daemon never stops a container). `docker kill` is
  run by the job's own wrapper, as the owner, on SIGUSR2 from the daemon after the grace time.
- **Notifications (R4-12).** At most one `notify` helper per user at a time, with up to 10
  notifications per run; the rest wait in a bounded queue (100 per user).

### Terminal and browser output

- Every text from the database is printed through `clean()`, which turns control characters
  (ANSI and OSC escape sequences) into `?`: `gq ls`, `show`, `events`, `top`, `gantt`.
- The web page builds the DOM with `textContent` and `setAttribute` only (no `innerHTML`).
  The HTML has no inline script, style or event handler. The server sends
  `Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self';
  connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none';
  frame-ancestors 'none'`, plus `nosniff`, `X-Frame-Options: DENY`, `no-store` and
  `no-referrer`.
- The static export (`gq gantt --html`) inlines the script and the data. The data is JSON with
  every `<`, `>` and `&` written as `<`, `>`, `&`, and the page carries a CSP
  with the SHA-256 hashes of its inline script and style only.

### The web UI server

`gq ui` is **not** part of the daemon. It is a small HTTP server started by the user, running as
the user, talking to the daemon over the socket with the user's own `SO_PEERCRED`.

- It listens on a Unix socket, `ui.sock` (0600) in a new 0700 folder (in `XDG_RUNTIME_DIR`
  when that is the user's, else in `/tmp`), only while `gq ui` runs, and removes both at the
  end. The browser reaches it through `ssh -L PORT:/path/ui.sock`. TCP on `127.0.0.1` is an
  opt-in (`--tcp`, or `--open`).
- A random 144-bit token (in the URL, then in `sessionStorage`, sent as `X-Gq-Token`) is
  required for every API call; it is compared in constant time.
- The `Host` header must be `localhost:PORT` or `127.0.0.1:PORT` (DNS rebinding); on the
  Unix socket PORT is the tunnel's, so any port is taken there.
- Changes use `POST` with JSON and the custom header. Cancel needs `{"confirm": true}`.
- The log tail is read with the user's own rights, and only for the user's own jobs.
- On the Unix socket (R9-1, R9-2), the kernel gives the peer's uid (`SO_PEERCRED`, one
  `getsockopt`): a connection of any other uid is closed at accept, before any read, and the
  folder's mode already keeps other users out. No file is parsed on the accept path. At most
  16 connections are served at once; the listen backlog is 128. Each request has one deadline
  of 5 s, from accept to the end of the body, so a client that sends a byte every few seconds
  is still closed. The token is checked before any slow work (every API call).
- With `--tcp`, every local user can connect to `127.0.0.1`. The same caps apply to all
  connections together, so another user can slow the page down (not read or change
  anything: the token). That is the price of the opt-in; the default has no such case.

## 5. Private mode

One user, no root. The state folder must be owned by the user and not open to group or others;
otherwise every gq command stops with the `chmod 700` to run. Every folder above it must be
owned by root or the user, and a folder that group or others may write must have the sticky
bit (like `/tmp`); otherwise another user could swap the state folder between the check and
the use (D4-4). The scheduler runs as the user
and starts only rows whose uid is the user's own, and only from the user's own spec file. No
other user can write anything gpuq reads. Multi-user needs system mode.

## 6. The gpuq prefix

`gpuq CMD` submits CMD like `gq run`, then stays alive as a stand-in: it copies the job's output
files to its own stdout and stderr, forwards signals with the `signal` operation (owner only;
after the ownership check the daemon signals the command, or its process group for a
terminal signal) and exits with the command's code when the command ends, as `wait $!`. It opens only the job's own output files, with the user's rights and `O_NOFOLLOW`. It
adds no right: everything it does, the user can do with `gq cancel` and `gq logs`.

## 7. Things a reviewer should check

- `gpuq/api.py`: `peer_uid`, `caller_for`, `handle_request`, `OPS`, `Server`, `read_request`,
  `mode` (marker).
- `gpuq/ops.py`: `submit` (input checks, one transaction), `own`, `signal`, `job_dict` (redaction),
  `events`, `set_config`.
- `gpuq/sched.py`: `FIXED_ENV`, `systemd_run`, `systemctl`, `sealed_memfd`, `drop_info`,
  `safe`, `phase`, `launch`, `launch_unit`, `launch_child`, `reconcile`, `adopt_unit`,
  `start_helper`, `collect`, `reap`, `got_exits`, `ended`, `finish`, `owns_group` /
  `as_owner` / `signal_job` / `stop_job` / `kill_unit` / `kill_session`, `check_triggers`,
  `notify` / `send_notes`, `serve`, `prune` / `trim_rows`.
- `gpuq/limits.py`: the limits.conf parser.
- `gpuq/wrap.py`: `drop()` runs as root; everything after it runs as the user.
- `gpuq/web.py` and `gpuq/web/app.js`.
- `systemd/gpuq.service`, `install.sh`.
- `gpuq/upgrade.py`: `cmd_upgrade`, `fetch`, `git_env`, `REF_RE` (root runs fetched code).

## 8. Changelog: security hardening by round

### Round 1

Each proof of concept is now a regression test in
[tests/test_security.py](../tests/test_security.py) (or the named file); all tests run with
`taskset -c 176-191` and a fake `nvidia-smi`.

| Finding | Fix | Test |
|---|---|---|
| H1 bad exit file stops scheduling | exit record validated; per-job `try`; operators cancel/hold any job | `test_h1_*`, `test_operators_can_cancel_and_hold_any_job` |
| H2 socket flood → jobs marked FAILED | connection caps (now: 10 per uid, per-uid queues, see N6); one 5 s deadline; `raise_nofile` and `LimitNOFILE`; pidfd per job; unknown liveness keeps the job | `test_h2_*` |
| H3, H4, H5, M4 no-root shared folder | the shared multi-user no-root mode is removed; private mode is single-user and refuses a folder open to others | `test_private_mode_refuses_*` |
| H6 stored XSS | DOM built with `textContent`; strict CSP with no inline script | `test_h6_*` |
| M1 everything visible | redaction (section 4, "What others see"); `details` option for operators | `test_other_users_see_no_command_folder_or_log`, `test_free_text_reasons_of_others_are_hidden` |
| M2 root reads prefs through links | notify helper runs as the user and opens prefs with `O_NOFOLLOW` | `test_m2_*` |
| M3 shared cgroup and limits | round 4: each job is a transient service in the owner's slice; limits.conf applied (round 2, N7) | `test_m3_*` (fake systemd-run) |
| L1 bad env names, partial change | inputs checked before the INSERT; INSERT + spec in one transaction; `except Exception` per job | `test_l1_*` |
| L2 huge numbers | bounds on memory, duration, priority, cores, GPUs; JSON has no `Infinity` | `test_l2_*` |
| L3 trigger blocks the loop | asynchronous helper with a 10 s limit | `test_l3_*` |
| L4 terminal escapes | `clean()` on every printed text | `test_l4_*` |
| L5 kill race | see below | — |
| L6 environments kept for good | specs deleted `spec_days` after the end | `test_l6_*` |
| L7 client fails open | `/etc/gpuq/system` marker | `test_l7_*` |
| L8 no fairness, no admin override | priority limited to −1000..1000 (other values refused); operators cancel/hold any job | `test_l8_*` |
| L9 helpers get root's environment | fixed environment (`FIXED_ENV`), identity from passwd after the drop | `test_l9_*` |
| L10 hidepid bypass | `proc_owner` reads only the owner uid, never `cmdline` | `test_l10_*` |
| L11 weak escaping in the static page | `<` escaping and a hash CSP | `test_l11_*` |
| L12 install.sh | refuses a source folder that is not root-owned or is group/world-writable (unless `--force-source`); removes the old code before copying; stops the daemon during an upgrade | `./install.sh --dry-run` |

**L5, the remaining race (accepted).** Between the ownership check (the leader's PID and start
time) and `killpg` by PGID there are a few microseconds. To hit another process in that window,
the job's leader would have to exit and be reaped, every other process of its group would have
to end, and the kernel would have to hand the same number to a new process group leader, after
cycling through the PID space (`pid_max`, 4 194 304 by default on 64-bit). The kernel also
refuses signals to processes of other users in private mode. Since round 4, cancel in system
mode goes through the unit (`systemctl kill`), so it has no PID race; `gq signal` to the
command still uses a PID checked just before.

### Round 2

Each proof of concept is a regression test in
[tests/test_security_r2.py](../tests/test_security_r2.py) or
[tests/test_review_r2b.py](../tests/test_review_r2b.py). Every one of them was run against
a copy of the code from before the fix and failed there. The reap, trigger and launch paths of
**another** user are run by `tests/run_foreign_daemon.py`: a system-mode daemon in which the
test user's jobs are other users' jobs (only the uid switch itself is not done, as there is no
root in the tests).

| Finding | Fix | Test |
|---|---|---|
| N1 (= H-1 of the second review) root runs systemd-run with the user's env | absolute paths from an allowlist, fixed env, input in a memfd; the wrapper drops privileges; user env only for the job | `test_n1_*` (hostile `PATH`, `LD_LIBRARY_PATH`, `LD_PRELOAD`, `PYTHONPATH`) |
| N2 stopped wrapper or check helper stops the loop | input in a sealed memfd, never a pipe | `test_n2_*` (SIGSTOP by the owner) |
| N3 stopped read-exit helpers stall the loop | asynchronous helpers, one batch per user, deadline, kill by PGID | `test_n3_*`, `test_second_user_*` |
| N4 `select()` above fd 1023; unprotected error path | `poll()`; protected error path; one handler per tick phase | `test_n4_*`, `test_no_select_select_in_the_code`, `test_every_phase_of_a_tick_is_contained` |
| N5 job that can never fit blocks the queue | refused at submit; barrier only if it fits once our jobs end | `test_n5_*`, `test_headroom` |
| N6 one user's connect flood fails others | per-uid queues, worker pool, rate limit, non-blocking "busy"; client blocking connect + bounded retry | `test_n6_*`, `test_h2_*` |
| N7 limits only from the client | limits.conf applied as root before the drop; client values only lower (round 3: the soft limit may rise to the hard one, like `ulimit`) | `test_n7_*` |
| N8 (= L-1 of the second review) install.sh source check | whole tree incl. hidden folders, links out of the tree, owner, every parent; find errors fatal; refuses also in a dry run | `test_n8_*` (crafted trees) |
| N9 default name leaks arguments | public name = chosen name or program name | `test_n9_*`, `test_other_users_see_no_command_folder_or_log` (default name) |
| N10 `cores 5-1` crashes admission | reversed ranges refused; the whole resulting pool checked before anything is stored | `test_n10_*` |
| N11 line breaks, tabs, bidi in names | `clean()` replaces them | `test_n11_*` |
| N12 signal while the leader is root | no signal until the leader runs as the owner; the prefix sends again | `test_n12_*` |
| M2 (round 1) folder symlink in the prefs path | each component below the home opened with `O_NOFOLLOW` | `test_m2_folder_symlink_*`, `test_m2_the_daemon_never_opens_user_prefs` |
| M-1 restart in the STARTING window | `reconcile()` at start; kill the child on an error after start | `test_m1_*` |
| M-2 SGLang `--dp` | parsed | `test_m2_sglang_dp_shorthand` |
| M-3 memory fraction on mixed GPUs | fraction × the largest GPU the job may get | `test_m3_memory_fraction_*` |
| M-4 CPU-only launcher takes a GPU | `torchrun --nproc-per-node cpu/xpu` and `accelerate --cpu` refused with a message | `test_m4_*` |
| M-5 HOME/USER/LOGNAME rewritten | the captured environment is kept as is | `test_m5_*` (as another user) |
| L-2 durations learned across users | per-uid history | `test_l2_duration_history_is_per_user` |
| L-3 port checks | best effort, documented (README, Limits) | — |
| L-4 short memory peaks missed | documented (README, Limits) | — |

### Round 3

Tests: [tests/test_review_r3.py](../tests/test_review_r3.py). Each was run against a copy of
the code from before round 3 (63 of them failed there; the ones marked "guard" passed there
too and keep a correct behaviour from regressing). The second review's findings are called
D3-1 to D3-10 here, because its numbers collide with the first review's.

| Finding | Fix | Test |
|---|---|---|
| Rule: limits like the shell | hard = limits.conf (only lowered); soft = the client's, up to the hard limit | `test_limits_soft_may_rise_to_the_limits_conf_hard_like_ulimit`, `test_n7_*` |
| Rule: the job runs as typed | no environment filtering; threads opt-in (`--threads`); port injection noted and skippable (`--keep-argv`) | `test_the_job_runs_exactly_like_a_shell_run`, `test_thread_variables_*`, `test_port_injection_*` |
| Rule: `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` unless the user set an order; then GPUs by UUID, or fail before the start | `test_cuda_device_order_*`, `test_unknown_uuid_*`, `test_cuda_visible_devices_with_uuids_is_a_pin` |
| R3-1 disk fill, slow tick | 256 KiB per job, `max_queued`, `max_spec_mb` with eviction, free-space check, short `cmd` column, no `cmd` in the scheduler's query, `gq caps` | `test_r3_1_*` (incl. 5000 held + 1000 blocked jobs, 300 × 200 KB argv) |
| R3-2 deliberate barrier | services never "drain", barrier max hold, reason for the held jobs, priority > 100 operators only | `test_r3_2_*` |
| R3-3 fork failure fails jobs | launch requeue with back-off; helper start failures never counted | `test_r3_3_*` |
| R3-4 hidepid | refuse to start blind; `gq doctor`; cancel only after the signal | `test_r3_4_*` |
| R3-5 `sh -c` name leak | interpreter + first program only; a script name has no space or `=` | `test_r3_5_*` |
| R3-6 limits file failures | bytes + latin-1, bad lines skipped and logged, unreadable files logged, cache by mtime (rules and groups) | `test_r3_6_*` |
| R3-7 install.sh copies through a link | copies from the checked `$REAL`; test hooks only with `--test --dry-run` | `test_r3_7_*` |
| R3-8 reconcile details | attempt + 1 on requeue; stale exit file removed by the wrapper; `/proc/PID/exe` checked | `test_r3_8_*` (forged wrapper with another executable; guard: forged wrapper of another uid) |
| R3-9 views run `nvidia-smi topo` | topology cached (1 h) for the daemon and every view | `test_r3_9_*` |
| R3-10 wrapper fork error | `OSError` recorded in the exit record | `test_r3_10_*`; guard: `test_wrapper_and_helpers_keep_python_isolated_mode` (`-I`) |
| R3 note: N6 latency | guard: another user's request stays fast during a flood | `test_n6_latency_of_another_user_during_a_flood` |
| D3-1 orphaned children | the job is its process group; the wrapper waits for it | `test_d3_1_*` |
| D3-2 restart races A and B | A: exit file read before a requeue; B: systemd-run execs in place (source cited in ADAPTERS.md), so adoption already works | `test_d3_2a_*`; guard: `test_d3_2b_*` |
| D3-3 vLLM `-pcp`, `--device-ids` | `-pcp` and `-dpl` counted, `-dcp` not; `--device-ids` refused | `test_d3_3_*` |
| D3-4 quadratic forecast | at most 200 jobs simulated (`GPUQ_FORECAST_MAX`) | `test_d3_4_*` (3000 jobs) |
| D3-5 XDG prefs mismatch | one place, `~/.config/gpuq/prefs.json`, for client and helper | `test_d3_5_*` |
| D3-6 prefix `--shell` | removed from the prefix | `test_d3_6_*` |
| D3-7 nohup fallback | GNU nohup behaviour: `$HOME/nohup.out`, exit 125, same messages, stdin from `/dev/null` | `test_d3_7_*` (compared with the real GNU nohup, every tty combination) |
| D3-8 proxy blocks on a full pipe | writes only when `poll()` says writable, at most PIPE_BUF to a pipe; signals still forwarded | `test_d3_8_*` |
| D3-9 `nvidia-smi` through PATH | absolute `GPUQ_NVSMI`, else `/usr/bin` or `/bin`; never PATH | `test_d3_9_*` |
| D3-10 adapter edges | torchrun `xpu` refused (guard); SGLang `--base-gpu-id`, `--gpu-id-step`, `--nnodes` refused; note for unread parallel flags; sources re-checked | `test_d3_10_*` |

### Round 4

Tests: [tests/test_review_r4.py](../tests/test_review_r4.py). Each was run against a copy of
the code from before round 4: 36 of the 37 failed there. The one that passed there is a
guard: Ctrl-C at a terminal reaches the job's group (the old code sent every signal to the
group, so it already did). Earlier tests that assumed the old behaviour
(OOM retry by default, the scope flag, a nice-19 loop) were updated to the new rules.

| Finding | Fix | Test |
|---|---|---|
| R4-1 disk fill and slow views; the free-space cap blocks everyone | 4 KiB per text field; `max_rows` per user (oldest finished pruned first); free-space refusal per user; bounded, indexed views | `test_r4_1_*` |
| R4-2 barrier restarted by retry; move against others' jobs | barrier start kept per (uid, key) with a cooldown; plain users move only relative to their own jobs | `test_r4_2_*` |
| R4-3 cancel misses `setsid`/`setpgid` escapees; killed wrapper frees the job | transient unit + `systemctl kill`; the command leads its own group; a job ends only when its processes end | `test_r4_3_*` |
| R4-4 port message leaks a private name | public name for users who may not see the full one | `test_r4_4_*` |
| R4-5 automatic OOM re-run | opt-in `--retry-oom` | `test_r4_5_*`, `test_oom_*` |
| R4-6 adoption needs `/proc/PID/exe` | system mode adopts by unit name | `test_r4_6_*`, `test_d3_2b_system_mode_wrapper_is_adopted` |
| R4-7 signals to the whole group | `kill $!` → the command; terminal signals (`SI_KERNEL`) → its group | `test_r4_7_*` (incl. a real pty Ctrl-C, guard) |
| R4-8 jobs inherit the daemon's sandbox | transient service, started by the manager (sources above); `CAP_SYS_RESOURCE` removed from the daemon | `test_r4_8_*`, `test_m3_*` |
| R4-9 pinned, niced loop starved | no pinning, normal priority | `test_r4_9_*`, `test_wakes_on_submit_and_exit_and_keeps_jobs_at_normal_priority` |
| R4-10 one user's fork storm starves others; 20-try limit | the job's tasks count in its owner's slice; no try limit for shortages | `test_r4_10_*` |
| R4-11 smaller shell differences | nofile hard limit and `priority` as PAM; nice kept; `ENOEXEC` → `/bin/sh`; prefix returns at the command's exit | `test_r4_11_*` |
| R4-12 cancel of a root wrapper; helper core; unbounded notify | cancel waits for the owner uid; helpers on all cores; one notify helper per user | `test_r4_12_*` |
| D4-1 empty CPU pool through `serve()` | pool from the start CPU set; refuse to start when empty | `test_d4_1_*` (real `serve()`) |
| D4-2 deadline stamped at accept | stamped at dequeue | `test_d4_2_*` |
| D4-3 pruned dependency fails dependents | rows that queued jobs depend on are never pruned | `test_d4_3_*` |
| D4-4 parent-folder swap in private mode | every parent: owner root or user, sticky if writable by others | `test_d4_4_*` |
| D4-5 move relative to itself | user error | `test_d4_5_*` |
| D4-6 retry appends to a custom log | a custom log gets the suffix `.NEWID` | `test_d4_6_*` |
| D4-7 free-port race | random port above 20000 outside `ip_local_port_range`, checked on the wildcard address | `test_d4_7_*` |
| D4-8 uninstall keeps specs forever | `uninstall.sh` always removes `specs/` and `launch/` | `test_d4_8_*` |

### Round 5

Tests: [tests/test_review_r5.py](../tests/test_review_r5.py). Each was run against a copy of
the code from before round 5: 25 of the 31 failed there. The 6 that passed there are guards:
operators-only caps, three spoofed cgroup paths written with the new unit names (the old
names are covered by `test_r5_2_the_poc_path_is_not_a_job`, which failed there), the
private session keyring, and the unlimited wait on a real shortage (L-D5-1). Older tests were adapted to the new limits (the queue cap, 128 KiB
per argument, the unit tag).

| Finding | Fix | Test |
|---|---|---|
| Rule: queue cap | 1000 (until 0.2.0: 100) jobs per user not started yet (operators change it); plans checked whole, all or nothing (`submit_many`) | `test_queue_cap_*`, `test_a_plan_*` |
| Rule: one request schema | `gpuq/schema.py`: types, lengths, counts, total size per op; unknown fields refused; id lists deduplicated; per-user bytes count every column | `test_unknown_fields_*`, `test_dependency_lists_*`, `test_other_ops_*`, `test_per_user_bytes_*`, `test_fuzz_every_op_*` |
| R5-1 unbounded dependency lists | 64 ids, deduplicated, counted in the 256 KiB and in the per-user bytes | `test_r5_1_*` (the 300 000-item PoC) |
| R5-2 spoofable cgroup match | exact path under `user-UID.slice`, uid, attempt and install tag checked against the row; no cgroup match in private mode | `test_r5_2_*` |
| R5-3 requeue while the unit starts or runs | launch file removed on timeout, unit stopped by name, requeue only on a definite "gone", a started job never requeued, sweep of orphan units and launch files | `test_r5_3_*` |
| R5-4 barrier cycled by renaming | barrier keyed on the uid | `test_r5_4_*` |
| R5-5 `--after` on others' jobs | own jobs only (operators any) | `test_r5_5_*` |
| R5-6 unit trusted by name | install tag in the name; slice and main-process uid checked on adoption and cancel; sweep | `test_r5_6_*` |
| R5-7 service vs shell | private keyring kept (shared would link root's); differences documented | `test_r5_7_*` (guard) |
| R5-8 blocking systemd calls | `systemd-run` collected through its pidfd; `kill_unit` waits on the main pid's pidfd | `test_r5_8_*` |
| L-D5-1 every systemd-run error taken as a shortage | shortages (EAGAIN, ENOMEM, D-Bus timeouts, a signal) wait without limit; any other error is tried 3 times, then the job fails with systemd-run's message | `test_l_d5_1_*` |
| L-D5-2 service vs login shell | documented (README "Differences", section 9); a real PAM/logind session would be the only full fix | — |
| L-D5-3 synchronous sweep and stops | `list-units` runs as a child read in a later tick (10 s limit, then skipped); stops inside the loop use `systemctl stop --no-block`; every `systemctl` call has a 10 s timeout | `test_l_d5_3_*` |

### Round 6

The second review's IDs collide with the first's; here its R6-2 to R6-7 are D6-1 to D6-6 (its R6-1 is
R6-1, its R6-8 is R6-3). Tests: [tests/test_review_r6.py](../tests/test_review_r6.py). Each
was run against a copy of the code from before round 6: all 24 failed there. Older tests were
adapted where round 6 changed the behaviour (adoption after a restart is now asked off the
loop and comes a tick later; helpers are `systemd-run` calls too; TGI gets more endpoints;
the column bounds).

| Finding | Fix | Test |
|---|---|---|
| R6-1 notify hook in gpuq.service (high) | every helper is a transient service in `user-UID.slice` (`--wait`, `RuntimeMaxSec`, one per user and kind, whole-cgroup kill), with `limits.conf`; gpuq.service has `KillMode=control-group` and only `CAP_KILL` | `test_r6_1_*` |
| R6-2 uncapped `key`, 45 s write lock (high) | a bound on every stored column, enforced by SQLite triggers, with a test that walks the schema; `key` cut to 255 bytes; stored command at most 8 KiB; joined paths checked; `learn()` before `BEGIN IMMEDIATE`; index `jobs(uid, key, state)`; refused plans cost from a per-user budget | `test_r6_2_*` |
| R6-3 events push out others' history | per-uid events (`max_events`, 10 000), trimmed only within the uid; `CONFIG` events never trimmed; no event for a `set_job` that changes nothing; events count in the user's bytes; `detail` at most 1 KiB | `test_r6_3_*` |
| R6-4 cancel does not record who | `by` and the caller's uid on `CANCEL` | `test_r6_4_*` |
| R6-5 requeue paths over the queue cap | STARTING counts (D6-5), so requeues from STARTING do not add; an OOM retry with a full queue fails instead | `test_r6_5_*` |
| R6-6 / D6-2 measurement without the unit | `owner_map` with the install tag in `measure`; CPU time from the unit's `cpu.stat` | `test_r6_6_*` |
| R6-7 `free_port` position as text | the schema takes `[int, text]` pairs only; stored as a number | `test_r6_7_*` |
| R6-8 differences from the shell | README "Differences": `RemoveIPC` and `/dev/shm`; the notify hook no longer runs in the daemon's sandbox | `test_r6_8_*` |
| D6-1 synchronous `systemctl` in the loop | `show` (batched) and `stop` run as children read in a later tick; `unit_lookup` is used off the loop only | `test_d6_1_*` |
| D6-3 retry outside the schema | the copied spec is checked with the schema; a chosen log path gets the new id in place of the old | `test_d6_3_*` |
| D6-4 characters counted, not bytes | `length(CAST(col AS BLOB))` | `test_d6_4_*` |
| D6-5 STARTING not counted as waiting | counted | `test_d6_5_*` |
| D6-6 TGI auxiliary endpoints | a free `--prometheus-port` and a fresh `--shard-uds-path` (`/tmp/gpuq-<random>`) when not given (round 7: through the environment, R7-3) | `test_d6_6_*` |

### Round 7

The principle for R7-1: everything that crosses from a user into the daemon is untrusted
bytes. That covers helper answers, exit files and the request JSON. It is decoded strictly:
valid UTF-8, no lone surrogate, no NUL, bounded length. A job with no live process can always
be ended and cancelled, also after a restart. The second review's R7-D1, D3, D5 and D6 are the first's R7-2,
R7-3, R7-4 and R7-5. Tests: [tests/test_review_r7.py](../tests/test_review_r7.py). Each was run
against a copy of the code from before round 7, and 20 of the 22 failed there. The two that
passed are guards, not fixes:
- `test_r7_1_cancel_still_refuses_a_live_job_it_cannot_signal` checks that nothing regressed;
- `test_r7_d8_*` pins the GNU nohup behaviour, which needed no change.

| Finding | Fix | Test |
|---|---|---|
| R7-1 a poisoned exit record gives a RUNNING row with no process, which holds its GPUs and cannot be cancelled (high) | Every helper answer is decoded strictly (`sched.decode_answer`: UTF-8, JSON, depth at most 32, every string and key valid UTF-8 with no NUL). Each record is checked again (`exit_record`). `wrap.parse_exit` refuses a bad `error`. `store.clip` always gives valid UTF-8. A dead job whose `finish` fails for any reason still ends as FAILED "bad exit record" (`end_dead`). `cancel` marks a RUNNING row CANCELLED when no process is left: in system mode, the service manager says the unit is gone (its whole cgroup has ended); in private mode, `kill(pid, 0)` and `killpg(pgid, 0)` both give ESRCH, which does not depend on what `/proc` shows (hidepid, R3-4). On a doubt (EPERM, or systemctl failing) it still answers NOT_SENT. Requests are decoded as strict UTF-8. | `test_r7_1_*`, with fuzz tests of exit files, helper answers and every request op |
| R7-2 a refused plan worked under the lock without charge | The schema (`Str`, and through it `Env`, `cmd` and every text) refuses lone surrogates and NUL. `check_job` checks the whole row against `BOUNDS` (`store.check_row`) and the job file as strict UTF-8 before `BEGIN IMMEDIATE`. Any exception charges the plan budget, and so does a plan that the schema refuses. | `test_r7_2_*` |
| R7-3 TGI `--prometheus-port` before v3.3 | The TGI endpoints go through `MASTER_PORT`, `PROMETHEUS_PORT` and `SHARD_UDS_PATH` in the job's environment (`free_env`), and argv stays as typed. torchrun now gets `--master_port`, the spelling that every version has. The supported versions and sources are listed in docs/ADAPTERS.md. | `test_r7_3_*` |
| R7-4 OOM retry and queue cap in two statements | One `BEGIN IMMEDIATE` covers both the check and the requeue. nvidia-smi is read before the lock. | `test_r7_4_*` |
| R7-5 `gq ui` thread pinning | A 10 s handler timeout, and at most 32 connections (`BoundedSemaphore`). | `test_r7_5_*` |
| R7-D2 the service-port check was racy | The port is checked again under the write lock, in `insert_job`, and that covers plans too. | `test_r7_d2_*` |
| R7-D4 a boolean before a short flag | `-x…` (one dash, then a letter) is an option, never a value. A negative number is still a value. | `test_r7_d4_*` |
| R7-D7 fixed helper input names | Each helper start gets fresh input and answer names, and older files of that user and kind are removed first. A late, older unit finds its input gone and fails to start. | `test_r7_d7_*` |
| R7-D8 remaining differences from the shell | Documented in README "Limits": there is no job control (SIGTSTP, `fg`, `bg`). The `nohup` prefix already opens `/dev/null` O_WRONLY as stdin, as GNU nohup does on purpose (coreutils `src/nohup.c`: "to ensure any read evokes an error"). The proposed O_RDONLY would differ from GNU nohup, so the code is unchanged. | `test_r7_d8_*` (a pin) |

### Round 8

The principle: OS- and user-influenced text is decoded by construction, not case by case.
- **One reader.** [gpuq/osread.py](../gpuq/osread.py) is the only module that reads `/proc`,
  `/sys`, mountinfo, cgroup files, limits files, nvidia-smi output and systemctl output as
  text. It takes bytes in, and gives back bytes or text decoded with `surrogateescape` (or
  U+FFFD for text that is stored or shown), so it never raises on bad bytes.
- The wrapper (standard library only) loads that same file by path, from its own root-owned
  folder.
- [tests/test_osread_lint.py](../tests/test_osread_lint.py) fails on any text-mode `open()`,
  `text=`/`encoding=`/`universal_newlines=` in subprocess, or ad-hoc lenient `.decode()`
  anywhere else in `gpuq/`. Its allowlist names the daemon's and the client's own files, each
  with a reason.
- **Per-item isolation.** No single process, cgroup, mount, GPU row, job row or helper answer
  fails a whole tick, snapshot, signal or start-up:
  - `owner_map` makes an unreadable process foreign;
  - nvidia-smi and NVML skip a bad row or GPU, with a warning;
  - `live_pool`, `measure` and `snapshot` isolate each job and each GPU;
  - a scan of `/proc` skips a process whose stat does not parse (`gpu.Unparsable`);
  - start-up never fails on mountinfo, and hidepid is now a warning, not a refusal.

Tests: [tests/test_review_r8.py](../tests/test_review_r8.py) and the lint. The chaos test runs
the real system-mode `serve` loop ([tests/chaos_daemon.py](../tests/chaos_daemon.py)) with:
- a GPU process named `b"\xff\xfe"`;
- that process's cgroup path, and a mountinfo line, with `\xff`;
- garbage nvidia-smi rows.

It checks that admission, snapshot, signal and cancel keep working within a bound.

Run against a copy of the code from before round 8, 18 of these 19 tests failed. The one that
passed is the lint's self-test (`test_the_lint_catches_each_rule`), which checks the lint, not
gpuq. Older tests were adapted where round 8 changed the behaviour:
- the hidepid check now warns instead of refusing to start;
- the cgroup fake now goes through `osread`;
- the `env` tests use GNU env's order;
- the R7-5 UI test now sets the request deadline too.

| Finding | Fix | Test |
|---|---|---|
| R8-1 a non-UTF-8 process or cgroup name stopped admission, snapshot and signal for all (high) | `proc_stat` reads bytes; `unit_job`, `unit_cpu` and `proc_uids` read through osread; `owner_map` isolates each process | `test_r8_1_*`, `test_r8_chaos_*`, lint |
| R8-2 a non-UTF-8 mount path stopped the daemon from starting (high) | mountinfo through osread; the hidepid check is a warning and never stops start-up | `test_r8_2_*`, `test_r8_chaos_*` |
| R8-3 another user's process name made my exit-0 job FAILED and cancel mark CANCELLED without a signal | the wrapper's `/proc` scans read bytes; `cancel` signals first and marks the row CANCELLED only once the stop was sent (or no process is proven): the row stays RUNNING, marked `cancel requested`, and `finish` ends a marked row CANCELLED; on any failure the mark goes and the job runs on; an OOM retry never requeues a marked row | `test_r8_3_*` |
| R8-4 `gq ui` lock-out with slow connections | a whole-request deadline (`DeadlineReader`), and connections counted per peer uid, with the owner's own share | `test_r8_4_*` |
| R8-5 torchrun `PET_*` variables | read as torchrun does (argv first); no `--master_port` over the user's `PET_MASTER_PORT` | `test_r8_5_*` |
| R8-D1 `env` order | GNU env order, kept as an ordered list of operations and replayed in order | `test_r8_d1_*` |
| R8-D2 `gpuq ls` opened gq's job list | run as `gpuq`, a gq command is refused with both spellings (`gq ls`, or `gpuq -- ls` for the program); every other command line is a job; management is under `gq` | `test_r8_d2_*` |
| R8-D3 the R7-5 web test was stale | it now sets the request deadline too; the full suite is green | `test_r7_5_*` |

### Round 9

| Finding | Fix | Test |
|---|---|---|
| R9-1 `gq ui` lock-out by a connection flood through the accept path | `gq ui` listens on a Unix socket in a new 0700 folder; the peer uid comes from `SO_PEERCRED` (one `getsockopt`), another uid is closed at accept; backlog 128; TCP only with `--tcp`; the printed line is `ssh -N -L PORT:/path/ui.sock user@host` | `test_r9_1_*` |
| R9-2 `peer_uid` matched ports only, so the owner's connections were charged to another uid | the `/proc/net/tcp` parsing is removed; the kernel names the peer | `test_r9_2_*` |
| R9-3 a stale `cancel requested` mark turned a later exit 0 into CANCELLED | at start-up, after the adoption, a RUNNING row with the mark whose job still runs gets its mark cleared, with a log line (the cancel did not happen; cancel again). A wrapper that is certainly dead keeps the mark. `cancel` restores the row on any `BaseException` (Ctrl-C) and re-raises it | `test_r9_3_*` |
| R9-4 non-UTF-8 argv, environment values or folder were refused | the schema's `OsStr`: any text whose surrogates are escapes of bytes (PEP 383), no NUL, bounded in bytes. The job file is ASCII JSON, so the escapes reach the wrapper, and `execve`/`chdir` give back the same bytes. The row (`cmd`, `cwd`, `key`, `name`, `pubname`) holds the U+FFFD form, still strict UTF-8 | `test_r9_4_*` (the real system daemon, and the `gpuq` prefix with a Latin-1 variable exported) |
| R9-5 the osread lint missed most strict text reads | the AST lint now flags `open`, `io.open`, `codecs.open`, `os.fdopen` and `X.open` in a text read mode, `X.read_text`, any `.decode()`, `str(bytes, enc)`, `json.loads` of a call that is not osread's, `sys.stdin.read*` and subprocess text options. Each existing case is in the allowlist with its reason | `test_r9_5_*`, the lint's self-test (the 8 forms) |
| D9-1 (high) the declared floor, Python 3.9, could run no job: `Popen(process_group=)` needs 3.11, and the wrapper died with no exit record and stderr in /dev/null | `wrap.group_kw()`: `process_group=0` from 3.11, else `preexec_fn=os.setpgid(0, 0)` (the wrapper has one thread). `web.UnixServer` is `ThreadingMixIn` + `UnixStreamServer`, spelled out. TOML plans name the Python version they need (or `tomli`). The wrapper's stderr goes to the job log as soon as it runs as the user, and any exception of `execute` writes an exit record `{"error": "wrapper error: ..."}` with the trace in the log. Running the suite on 3.9 found one more break: uv and conda builds of Python have no `os.pidfd_open` or `os.memfd_create` (3.9) and no `fcntl.F_ADD_SEALS` (even 3.11), so every job failed with "launch error: AttributeError". `sched.pidfd_open` and `sched.memfd_create` now fall back to libc (`syscall(434)`, `memfd_create`), with Linux's own constants for the seals. The whole suite runs on Python 3.9.25 (uv and conda builds, in a scratch folder) and 3.12.3 | `test_d9_1_*`, and the suite on 3.9 |
| D9-2 the prefix copier could block in `write()` or spin on EAGAIN, so signals were not forwarded | the output fd is non-blocking while the copier writes (then restored); EAGAIN returns to the signal loop at once | `test_d9_2_*` |
| D9-3 two overlapping cancels could strand the mark | only the cancel that wrote the mark (`UPDATE … AND reason IS NOT mark`) restores it; a second cancel sends its stop but never restores; the restore target is never the mark | `test_d9_3_*` (the exact interleaving) |
| D9-4 an odd `nvidia-smi topo -m` header stopped the daemon from starting | the whole parse is in the `try`; any error gives `{}` (no NUMA hints) | `test_d9_4_*` |
| N-2 `gpuq ./env A=1 x` ran `x` | only the system's `env`, `nohup` and `setsid` are peeled (`adapters.prefix_word`) | `test_r9_n2_*` |

## 9. Known limits and untested parts

- The privilege switch to **another** uid (`setgroups`/`setgid`/`setuid` in `wrap.drop`) is
  tested for its order (limits first, uid last) and its refusals, and the rest of the path
  runs as a simulated second user; a real switch needs root, and the tests never use root.
- The systemd unit, the per-job transient services and `install.sh` were checked with fakes,
  `--dry-run`, `systemd-run --user` on this host and by reading, not by a real system install.
- System mode passes the spec through a root-only launch file, not a memfd (a unit forked by
  PID 1 cannot inherit the daemon's fd). The file lives for the few milliseconds of
  `systemd-run`, in a 0700 folder.
- A system-mode job is a service, not a login: private session keyring (no Kerberos
  `KEYRING:` cache of the login), no logind session or audit login uid, limits from the
  manager's defaults plus `limits.conf` (R5-7, documented in the README). With logind's
  default `RemoveIPC=yes`, the user's `/dev/shm` objects are removed when their last login
  session ends, as for a `nohup` job (R6-8).
- The tests emulate a unit's cgroup with the main process's session (`tests/fake_systemd.py`):
  they show that the notify hook is not in the daemon's process tree and that what it starts
  in its session dies with it; a hook process that calls `setsid` leaves the emulated cgroup,
  but not a real one. The real cgroup behaviour rests on systemd.kill(5) and
  systemd.service(5) (`KillMode=control-group`, `RuntimeMaxSec=`).
- TGI versions without `--prometheus-port` refuse the added option: use `--keep-argv`.
- Private mode does not follow a process that starts its own session (`setsid`): cancel and
  the end of the job see only the job's session. System mode follows it (the unit's cgroup).
- `gq signal` to the command uses its PID, checked (start time, owner uid) just before.
- Exit-file path: the folders above the last component could be symlinks set by the owner.
  The helper that reads it runs as the owner, so this gives the owner nothing they do not have.
- No quotas: local denial of service is possible (operators can cancel or hold any job). The
  caps of R3-1 protect the daemon's disk and loop, not the GPUs.
- hidepid: the startup check reads `/proc/self/mountinfo`; it was tested with sample mount
  lines, not on a host mounted with hidepid (that needs root).
