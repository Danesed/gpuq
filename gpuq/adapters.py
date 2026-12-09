"""Read a command line the way a user typed it, and infer what it needs.

1. peel(): remove the shell-level prefixes that gpuq replaces (nohup, setsid,
   env K=V). The job runs in its own session anyway, and survives a logout.
2. program(): skip programs that only wrap the real one (stdbuf, nice, ionice,
   time, taskset, numactl). They stay in the command; taskset and numactl mean
   "the user pins the cores", so gpuq does not assign cores.
3. infer(): known launchers (torchrun, accelerate, deepspeed, vLLM, SGLang,
   TGI) say how many GPUs and how much GPU memory they use. Every flag name
   and default is checked against the tool's documentation: docs/ADAPTERS.md.

Every inferred value is only a default: gq run --gpus / --mem / --mode win.
"""
import os
import re

PY = re.compile(r"python(\d+(\.\d+)*)?$")


class AdapterError(ValueError):
    """The command line cannot be read. The message says what to do."""


# ---------------------------------------------------------------- prefixes

PREFIXES = ("nohup", "setsid", "env")


def prefix_word(word, env=None):
    """The prefix that word is, or None. Only the system's own program counts
    (R9 N-2): a bare name that PATH finds in /usr/bin or /bin, or that path
    itself. `./env` or a user's /opt/tools/nohup is a command like any other."""
    name = os.path.basename(word)
    if name not in PREFIXES:
        return None
    import shutil
    path = word if "/" in word else shutil.which(word, path=(env or os.environ).get(
        "PATH", os.defpath))
    if not path:
        return None
    real = os.path.realpath(path)
    return name if real in {os.path.realpath(d + name) for d in ("/usr/bin/", "/bin/")} \
        else None


def peel(argv, env=None):
    """Return (argv, info). info: nohup (bool), env (dict), unset (list),
    clear_env (bool), cwd (str or None), ops. env: the caller's environment
    (its PATH finds the prefixes)."""
    argv, info = list(argv), dict(nohup=False, env={}, unset=[], clear_env=False, cwd=None,
                                  ops=[])
    while argv:
        head = prefix_word(argv[0], env)
        if head == "nohup":
            info["nohup"] = True
            argv = argv[1:]
            if argv[:1] == ["--"]:
                argv = argv[1:]
        elif head == "setsid":
            argv = argv[1:]
            while argv and argv[0].startswith("-"):
                if argv.pop(0) == "--":
                    break
        elif head == "env":
            argv = _peel_env(argv[1:], info)
        else:
            break
    if not argv:
        raise AdapterError("no command after the prefixes. Example: gpuq nohup python train.py")
    return argv, info


def _peel_env(argv, info):
    """One `env` word, as GNU env applies it (R8-D1): its options first (-i
    clears, -u unsets), then its NAME=VALUE operands in order; after the
    first operand, a word that starts with "-" is the command, not an option
    (env A=1 -u A x runs "-u"). info["ops"] keeps the order across nested
    env words: [("clear",), ("unset", NAME), ("set", NAME, VALUE)]."""
    sets = []
    try:
        return _peel_env_words(argv, info, sets)
    finally:
        info["ops"] += [("set", k, v) for k, v in sets]


def _peel_env_words(argv, info, sets):
    opts = True  # options are read until "--" or the first NAME=VALUE
    while argv:
        a = argv[0]
        if opts and not sets and a.startswith("-"):
            if a == "--":
                opts = False
            elif a in ("-i", "--ignore-environment", "-"):
                info["clear_env"] = True
                info["ops"].append(("clear",))
            elif a in ("-u", "--unset") and len(argv) > 1:
                info["unset"].append(argv[1])
                info["ops"].append(("unset", argv[1]))
                argv = argv[1:]
            elif a.startswith("--unset="):
                info["unset"].append(a.split("=", 1)[1])
                info["ops"].append(("unset", a.split("=", 1)[1]))
            elif a in ("-C", "--chdir") and len(argv) > 1:
                info["cwd"] = argv[1]
                argv = argv[1:]
            elif a.startswith("--chdir="):
                info["cwd"] = a.split("=", 1)[1]
            else:
                raise AdapterError(f"env option {a} is not supported in front of a gpuq job. "
                                   "Use env K=V, -i, -u NAME or -C DIR, or put env after the "
                                   "program name")
        elif "=" in a:
            k, v = a.split("=", 1)
            info["env"][k] = v
            sets.append((k, v))
        else:
            return argv
        argv = argv[1:]
    return argv


# ---------------------------------------------------------------- wrappers

# Options with a value of each wrapper program (all other options take none).
WRAPPERS = {
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "--class", "--classdata"},
    "time": {"-o", "-f", "--output", "--format"},
    "taskset": set(),
    "numactl": {"-C", "-N", "-m", "-i", "-p", "--physcpubind", "--cpunodebind", "--membind",
                "--interleave", "--preferred", "--preferred-many"},
}


def program(argv):
    """Return (index of the real program, user_pins_cores)."""
    i, pins = 0, False
    while i < len(argv):
        name = os.path.basename(argv[i])
        if name not in WRAPPERS:
            return i, pins
        pins = pins or name in ("taskset", "numactl")
        i += 1
        if name == "nice" and i < len(argv) and re.fullmatch(r"-\d+", argv[i]):
            i += 1
        while i < len(argv) and argv[i].startswith("-"):
            opt = argv[i]
            i += 1
            if opt == "--":
                break
            if "=" not in opt and opt in WRAPPERS[name]:
                i += 1
        if name == "taskset":
            i += 1  # the CPU mask or list
    raise AdapterError("no program found after " + " ".join(argv))


# ---------------------------------------------------------------- flag reading

def is_option(a):
    """--name, or -x... (a letter after one dash: vLLM's -tp, -pp, -dp). A
    negative number such as -1 is a value (R7-D4)."""
    return a.startswith("--") or (len(a) > 1 and a[0] == "-" and a[1].isalpha())


def options(args, booleans=(), stop_at_positional=True):
    """Parse launcher options: {name: value or True}. Stops at the first
    positional argument (the training script: its arguments are not ours).
    Return (opts, index of the script or len(args))."""
    opts, i = {}, 0
    while i < len(args):
        a = args[i]
        if a == "--":
            return opts, i + 1
        if not a.startswith("-") or a == "-":
            if stop_at_positional:
                return opts, i
            i += 1
            continue
        if "=" in a:
            k, v = a.split("=", 1)
            opts[k] = v
        elif a in booleans or i + 1 >= len(args) or is_option(args[i + 1]):
            opts[a] = True
        else:
            opts[a] = args[i + 1]
            i += 1
        i += 1
    return opts, i


def get(opts, *names):
    for n in names:
        if n in opts:
            return opts[n]
    return None


def as_int(value, flag):
    try:
        n = int(str(value))
    except ValueError:
        raise AdapterError(f"{flag} {value!r} is not a number")
    if not 1 <= n <= 64:
        raise AdapterError(f"{flag} {n} is out of range (1-64)")
    return n


def as_port(value, flag):
    try:
        n = int(str(value))
    except ValueError:
        raise AdapterError(f"{flag} {value!r} is not a port number")
    if not 1 <= n <= 65535:
        raise AdapterError(f"{flag} {n} is not a port number (1-65535)")
    return n


def as_frac(value, flag):
    try:
        f = float(str(value))
    except ValueError:
        raise AdapterError(f"{flag} {value!r} is not a number")
    if not 0 < f <= 1:
        raise AdapterError(f"{flag} {f} must be between 0 and 1")
    return f


def local_slots(spec, flag):
    """deepspeed --include localhost:0,1 -> [0, 1]."""
    m = re.fullmatch(r"(localhost|127\.0\.0\.1)(:(\d+(,\d+)*))?", spec or "")
    if not m:
        raise AdapterError(f"{flag} {spec!r}: gpuq runs on this machine only; use "
                           "localhost:0,1 or leave it out")
    return [int(x) for x in m.group(3).split(",")] if m.group(3) else None


# ---------------------------------------------------------------- launchers

TORCHRUN_BOOL = {"--standalone", "--no-python", "--no_python", "-m", "--module",
                 "--run-path", "--run_path"}
ACCEL_BOOL = {"--cpu", "--multi_gpu", "--tpu", "-m", "--module", "--no_python", "--debug",
              "-q", "--quiet", "--use_deepspeed", "--use_fsdp", "--use_megatron_lm",
              "--same_network", "--enable_cpu_affinity", "--downcast_bf16", "--tpu_cluster",
              "--tpu_use_sudo", "--fsdp_activation_checkpointing",
              "--fp8_use_autocast_during_eval"}
DS_BOOL = {"--no_python", "--module", "--no_local_rank", "--force_multi", "--elastic_training",
           "--bind_cores_to_rank", "--no_ssh_check", "--no_ssh"}


def detect(argv, k):
    """Return (kind, index of the first launcher option) or (None, k)."""
    name = os.path.basename(argv[k])
    rest = argv[k + 1:]
    if PY.fullmatch(name):
        for j, a in enumerate(rest):
            if a == "-m" and j + 1 < len(rest):
                mod, at = rest[j + 1], k + 1 + j + 2
                if mod == "torch.distributed.run":
                    return "torchrun", at
                if mod == "accelerate.commands.launch":
                    return "accelerate", at
                if mod.startswith("vllm.entrypoints"):
                    return "vllm", at
                if mod == "sglang.launch_server":
                    return "sglang", at
                return None, k
            if not a.startswith("-"):
                return None, k
        return None, k
    if name == "torchrun":
        return "torchrun", k + 1
    if name == "accelerate-launch":
        return "accelerate", k + 1
    if name == "accelerate" and rest[:1] == ["launch"]:
        return "accelerate", k + 2
    if name == "deepspeed":
        return "deepspeed", k + 1
    if name == "vllm" and rest[:1] == ["serve"]:
        return "vllm", k + 2
    if name == "text-generation-launcher":
        return "tgi", k + 1
    return None, k


def infer(argv, env=None):
    """What the command needs. Return a dict with (all optional):
    kind, gpus, gpu_ids (list), mem_frac (float), whole_gpu (bool), service
    (bool), port (int), port_flag, free_port ([index, option]), free_env
    (names of environment variables that get a fresh value), pins_cores.
    An injected option exists in every version of the launcher that
    docs/ADAPTERS.md lists; otherwise the value goes through the launcher's
    environment variable, never argv (R7-3)."""
    env = env or {}
    k, pins = program(argv)
    kind, at = detect(argv, k)
    out = {"kind": kind or "program", "pins_cores": pins, "notes": []}
    args = argv[at:]
    if kind == "torchrun":
        o, _ = options(args, TORCHRUN_BOOL)
        # Every torchrun option also comes from PET_<DEST> when argv does not
        # give it (torch/distributed/argparse_util.py, class env; R8-5):
        # argv wins, as in torchrun.
        for dest in ("NPROC_PER_NODE", "MASTER_PORT", "RDZV_ENDPOINT", "NNODES"):
            if env.get("PET_" + dest):  # class env: the value as a string
                o.setdefault("--" + dest.lower(), env["PET_" + dest])
        try:  # class check_env: bool(int(PET_STANDALONE))
            if int(env.get("PET_STANDALONE") or 0):
                o.setdefault("--standalone", True)
        except ValueError:
            o.setdefault("--standalone", True)  # torchrun itself fails: add nothing
        n = get(o, "--nproc-per-node", "--nproc_per_node")
        if n in ("cpu", "xpu"):
            raise AdapterError(f"torchrun --nproc-per-node {n} runs on the CPU (or an XPU): "
                               "gpuq queues GPU jobs only, so run it without gpuq")
        if n in ("gpu", "auto"):
            out["gpus_from_visible"] = True
        elif n is not None:
            out["gpus"] = as_int(n, "--nproc-per-node")
        explicit = get(o, "--master-port", "--master_port", "--rdzv-endpoint",
                       "--rdzv_endpoint", "--standalone")
        if explicit is None and str(get(o, "--nnodes") or "1") in ("1", "1:1"):
            # --master_port: the spelling every torchrun has (--master-port
            # came later); --master-port is also accepted where it exists
            out["free_port"] = [at, "--master_port"]
    elif kind == "accelerate":
        o, _ = options(args, ACCEL_BOOL)
        if get(o, "--cpu"):
            raise AdapterError("accelerate launch --cpu trains on the CPU: gpuq queues GPU "
                               "jobs only, so run it without gpuq")
        n = get(o, "--num_processes", "--num-processes")
        if n is not None:
            out["gpus"] = as_int(n, "--num_processes")
        ids = get(o, "--gpu_ids", "--gpu-ids")
        if ids not in (None, True, "all"):
            out["gpu_ids"] = [int(x) for x in str(ids).split(",") if x.strip()]
            out.setdefault("gpus", len(out["gpu_ids"]))
        if get(o, "--main_process_port", "--main-process-port") is None:
            out["free_port"] = [at, "--main_process_port"]
    elif kind == "deepspeed":
        o, _ = options(args, DS_BOOL)
        n = get(o, "--num_gpus", "--num_accelerators")
        if n is not None and str(n) != "-1":
            out["gpus"] = as_int(n, "--num_gpus")
        inc = get(o, "-i", "--include")
        if inc:
            slots = local_slots(inc, "--include")
            if slots:
                out["gpu_ids"], out["gpus"] = slots, len(slots)
        if get(o, "-e", "--exclude"):
            raise AdapterError("deepspeed --exclude is not supported under gpuq; use "
                               "--include localhost:IDS or --num_gpus N")
        if get(o, "--master_port") is None:
            out["free_port"] = [at, "--master_port"]
    elif kind in ("vllm", "sglang", "tgi"):
        o, _ = options(args, stop_at_positional=False)
        out["service"] = True
        if kind == "vllm":
            if get(o, "--device-ids") is not None:
                raise AdapterError("vllm --device-ids picks physical GPUs itself, around "
                                   "gpuq's choice: leave it out and use gpuq --gpu-ids 2,3 "
                                   "(or CUDA_VISIBLE_DEVICES=2,3) to pin GPUs")
            tp = get(o, "--tensor-parallel-size", "-tp") or 1
            # Prefill context parallel expands the world size (vLLM docs); decode
            # context parallel (-dcp) reuses the TP ranks.
            pp = as_int(get(o, "--pipeline-parallel-size", "-pp") or 1, "-pp") * as_int(
                get(o, "--prefill-context-parallel-size", "-pcp") or 1, "-pcp")
            # Replicas on this node: -dpl if given, else all -dp replicas.
            dp = get(o, "--data-parallel-size-local", "-dpl") or \
                get(o, "--data-parallel-size", "-dp") or 1
            frac = get(o, "--gpu-memory-utilization")
            out["port"], out["port_flag"] = as_port(get(o, "--port") or 8000, "--port"), "--port"
            flag = "--gpu-memory-utilization"
        elif kind == "sglang":
            for flag, ok in (("--base-gpu-id", "0"), ("--gpu-id-step", "1"), ("--nnodes", "1")):
                v = get(o, flag)
                if v is not None and str(v) != ok:
                    raise AdapterError(f"sglang {flag} {v}: gpuq runs on this machine only and "
                                       "chooses the GPUs itself; leave it out and use gpuq "
                                       "--gpu-ids to pin GPUs")
            tp = get(o, "--tp-size", "--tp", "--tensor-parallel-size") or 1
            pp = get(o, "--pp-size", "--pipeline-parallel-size") or 1
            # --tp and --dp: argparse abbreviations used in SGLang's own examples
            dp = get(o, "--dp-size", "--dp", "--data-parallel-size") or 1
            frac = get(o, "--mem-fraction-static")
            out["port"], out["port_flag"] = as_port(get(o, "--port") or 30000, "--port"), "--port"
            flag = "--mem-fraction-static"
        else:
            shards = get(o, "--num-shard") or env.get("NUM_SHARD")
            if not shards:
                out["notes"].append("no --num-shard: TGI uses every GPU it can see, and gpuq "
                                    "gives it 1 GPU; pass --num-shard N for N GPUs")
            if str(get(o, "--sharded") or env.get("SHARDED") or "").lower() == "false":
                shards = 1
            tp, pp, dp = shards or 1, 1, 1
            frac = get(o, "--cuda-memory-fraction") or env.get("CUDA_MEMORY_FRACTION") or 1.0
            out["port"] = as_port(get(o, "-p", "--port") or env.get("PORT") or 3000, "--port")
            out["port_flag"] = "--port"
            flag = "--cuda-memory-fraction"
            # Fixed endpoints that two TGI servers would share (D6-6): each
            # one not set gets a fresh value when the job starts, through the
            # launcher's environment variable (clap `env`), never argv: a
            # launcher without the option ignores the variable (R7-3;
            # --prometheus-port exists only since TGI v3.3.0).
            fe = []
            if as_int(tp, "--num-shard") > 1 and not (get(o, "--master-port") or env.get("MASTER_PORT")):
                fe.append("MASTER_PORT")                    # default 29500
            if not (get(o, "--prometheus-port") or env.get("PROMETHEUS_PORT")):
                fe.append("PROMETHEUS_PORT")                # default 9000 (v3.3.0+)
            if not (get(o, "--shard-uds-path") or env.get("SHARD_UDS_PATH")):
                fe.append("SHARD_UDS_PATH")                 # default /tmp/text-generation-server
            if fe:
                out["free_env"] = fe
        out["gpus"] = as_int(as_int(tp, "tensor parallel size") * as_int(pp, "pipeline "
                             "parallel size") * as_int(dp, "data parallel size"), "GPU count")
        known = {"--tensor-parallel-size", "-tp", "--pipeline-parallel-size", "-pp",
                 "--data-parallel-size", "-dp", "--prefill-context-parallel-size", "-pcp",
                 "--data-parallel-size-local", "-dpl", "--tp-size", "--tp", "--pp-size",
                 "--dp-size", "--dp", "--num-shard", "-dcp", "--decode-context-parallel-size"}
        other = sorted(k for k in o if k not in known and re.search(
            r"parallel-size|-(tp|pp|dp|cp|dcp|ep)(-size)?$|^-(dcp|ep)$", k))
        if other:
            out["notes"].append(f"gpuq counts GPUs from tensor x pipeline x data parallel "
                                f"sizes only, not from {', '.join(other)}: if it adds GPUs, "
                                "pass --gpus N")
        if frac is None:
            out["whole_gpu"] = True
            out["notes"].append(f"no {flag}: the server may use the whole GPU, so it gets "
                                f"whole GPUs (set {flag} to share a GPU)")
        else:
            out["mem_frac"] = as_frac(frac, flag)
    return out
