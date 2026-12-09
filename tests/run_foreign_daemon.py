"""Test helper (not a test): run the scheduler so that the test user's jobs are
treated as jobs of ANOTHER user, as for every user under the root daemon. The
daemon then uses the paths it uses for other users (helpers for exit files,
triggers and notify). Only the uid switch itself is "no switch": we have no
root. Same idea as the round-2 reviewer's run_daemon_foreign.py."""
import os
import pwd
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuq import cli, sched  # noqa: E402


class FakeOs:
    def __getattr__(self, k):
        return getattr(os, k)

    @staticmethod
    def getuid():
        return -12345   # "the daemon is not the job owner" (it is root in production)


sched.os = FakeOs()
pw = pwd.getpwuid(os.getuid())
sched.as_user = lambda uid: ({}, pw)
sched.drop_kwargs = lambda uid: ({}, pw)
cli.main(["serve"])
