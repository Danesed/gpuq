"""Test helper (not a test): run the scheduler with 1030 file descriptors
already open, so every new pidfd is above 1023, as after about 1000 running
jobs (one pidfd each)."""
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 4096), hard))
held = [os.open("/dev/null", os.O_RDONLY) for _ in range(1030)]
from gpuq import cli  # noqa: E402
cli.main(["serve"])
