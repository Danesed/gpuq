"""What gpuq reads from a command line (docs/ADAPTERS.md has the sources)."""
import pytest

from gpuq import adapters
from gpuq.adapters import AdapterError, infer, peel, program


def test_peel_prefixes():
    # round 8 (R8-D1): GNU env order, options before NAME=VALUE
    cmd, info = peel(["nohup", "setsid", "-f", "env", "-u", "B", "--", "A=1", "python", "x.py"])
    assert cmd == ["python", "x.py"] and info["nohup"]
    assert info["env"] == {"A": "1"} and info["unset"] == ["B"]
    cmd, info = peel(["env", "-i", "-C", "/data", "PATH=/bin", "python3", "-u", "t.py"])
    assert cmd == ["python3", "-u", "t.py"] and info["clear_env"] and info["cwd"] == "/data"
    assert peel(["python", "env", "nohup"])[0] == ["python", "env", "nohup"]
    with pytest.raises(AdapterError, match="no command"):
        peel(["nohup"])
    with pytest.raises(AdapterError, match="not supported"):
        peel(["env", "--split-string=a b", "x"])


def test_wrappers_are_skipped_and_core_pins_respected():
    assert program(["stdbuf", "-oL", "python", "t.py"]) == (2, False)
    assert program(["nice", "-n", "5", "ionice", "-c", "3", "python", "t.py"]) == (6, False)
    assert program(["taskset", "-c", "0-7", "python", "t.py"]) == (3, True)
    assert program(["numactl", "--cpunodebind", "0", "python", "t.py"]) == (3, True)
    assert infer(["taskset", "-c", "0-3", "python", "t.py"])["pins_cores"]


def test_plain_python_is_a_program():
    a = infer(["python3", "train.py", "--nproc_per_node", "8"])
    assert a["kind"] == "program" and "gpus" not in a and not a.get("service")


@pytest.mark.parametrize("argv", [
    ["torchrun", "--nproc-per-node", "4", "train.py"],
    ["torchrun", "--nproc_per_node=4", "train.py", "--nproc_per_node", "8"],
    ["python", "-m", "torch.distributed.run", "--nproc-per-node", "4", "train.py"],
])
def test_torchrun(argv):
    a = infer(argv)
    assert a["kind"] == "torchrun" and a["gpus"] == 4
    assert a["free_port"][1] == "--master_port"  # R7-3: the spelling of every torchrun


def test_torchrun_keeps_the_users_port_and_auto():
    assert "free_port" not in infer(["torchrun", "--master_port", "29501", "--nproc-per-node",
                                     "2", "t.py"])
    assert "free_port" not in infer(["torchrun", "--standalone", "--nproc-per-node", "2", "t.py"])
    assert infer(["torchrun", "--nproc-per-node", "gpu", "t.py"])["gpus_from_visible"]
    assert "gpus" not in infer(["torchrun", "t.py"])           # default 1 process
    with pytest.raises(AdapterError, match="not a number"):
        infer(["torchrun", "--nproc-per-node", "many", "t.py"])


def test_accelerate():
    a = infer(["accelerate", "launch", "--num_processes", "2", "--gpu_ids", "1,3", "t.py"])
    assert a["kind"] == "accelerate" and a["gpus"] == 2 and a["gpu_ids"] == [1, 3]
    assert a["free_port"][1] == "--main_process_port"
    a = infer(["python", "-m", "accelerate.commands.launch", "--multi_gpu",
               "--num_processes=3", "t.py"])
    assert a["gpus"] == 3
    assert "free_port" not in infer(["accelerate", "launch", "--main_process_port", "1234",
                                     "t.py"])


def test_deepspeed():
    a = infer(["deepspeed", "--num_gpus", "2", "train.py", "--deepspeed", "ds.json"])
    assert a["kind"] == "deepspeed" and a["gpus"] == 2 and a["free_port"][1] == "--master_port"
    a = infer(["deepspeed", "--include", "localhost:0,2", "train.py"])
    assert a["gpu_ids"] == [0, 2] and a["gpus"] == 2
    with pytest.raises(AdapterError, match="this machine only"):
        infer(["deepspeed", "--include", "worker-1:0", "t.py"])
    with pytest.raises(AdapterError, match="exclude"):
        infer(["deepspeed", "--exclude", "localhost:1", "t.py"])


def test_vllm():
    a = infer(["vllm", "serve", "Qwen/Qwen3-8B", "-tp", "2", "--pipeline-parallel-size", "2",
               "--gpu-memory-utilization", "0.45", "--port", "8001"])
    assert a["kind"] == "vllm" and a["service"] and a["gpus"] == 4
    assert a["mem_frac"] == 0.45 and a["port"] == 8001
    a = infer(["python", "-m", "vllm.entrypoints.openai.api_server", "--model", "m"])
    assert a["whole_gpu"] and a["port"] == 8000 and a["gpus"] == 1 and a["notes"]
    with pytest.raises(AdapterError, match="between 0 and 1"):
        infer(["vllm", "serve", "m", "--gpu-memory-utilization", "90"])
    with pytest.raises(AdapterError, match="port"):
        infer(["vllm", "serve", "m", "--port", "http"])


def test_sglang_and_tgi():
    a = infer(["python", "-m", "sglang.launch_server", "--model-path", "m", "--tp-size", "2",
               "--mem-fraction-static", "0.7"])
    assert a["kind"] == "sglang" and a["gpus"] == 2 and a["mem_frac"] == 0.7
    assert a["port"] == 30000
    a = infer(["text-generation-launcher", "--model-id", "m", "--num-shard", "2", "-p", "8080",
               "--cuda-memory-fraction", "0.5"])
    assert a["kind"] == "tgi" and a["gpus"] == 2 and a["port"] == 8080 and a["mem_frac"] == 0.5
    # round 6 (D6-6): also TGI's fixed Prometheus port and shard socket path;
    # round 7 (R7-3): through the environment, argv as typed
    assert a["free_env"] == ["MASTER_PORT", "PROMETHEUS_PORT", "SHARD_UDS_PATH"]
    assert "free_port" not in a
    a = infer(["text-generation-launcher", "--model-id", "m"], {"NUM_SHARD": "2", "PORT": "9"})
    assert a["gpus"] == 2 and a["port"] == 9 and a["mem_frac"] == 1.0


def test_gpu_count_is_bounded():
    with pytest.raises(AdapterError, match="out of range"):
        infer(["vllm", "serve", "m", "-tp", "8", "-pp", "16"])
    assert adapters.as_int("3", "x") == 3
