"""The scheduler loop sleeps: nothing it waits on stays readable for ever."""
from gpuq import sched
from test_review_r3 import submit


def woken_at_once(s):
    return [fd for fd in s.wait_fds() if sched.readable(fd)]


def test_a_cancelled_running_job_does_not_keep_the_loop_awake(env):
    """In system mode `cancel` marks the row CANCELLED before the exit file is
    read, so got_exits never closed the job's pidfd: poll() returned at once
    from then on (one core at 100 % until the daemon restarted)."""
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sleep", "60"])
    env.wait_state(s, jid, "RUNNING")
    assert not woken_at_once(s) and len(s.pidfds) == 1
    assert sched.cancel(s.db, jid, 5, system=True) == "CANCELLED"
    s.tick()
    assert not woken_at_once(s) and not s.pidfds


def test_an_ended_job_does_not_keep_the_loop_awake_while_its_exit_is_read(env):
    s = sched.Scheduler(system=True)
    jid = submit(env, ["sleep", "0.5"])
    env.wait_state(s, jid, "RUNNING")
    assert set(s.pidfds.values()) <= s.wait_fds() and s.pidfds
    while env.job(jid)["state"] == "RUNNING":
        s.tick()
        if s.dead:  # its end was seen: the helper that reads the exit file wakes the loop
            assert not set(s.pidfds.values()) & s.wait_fds()
    env.wait_state(s, jid, "DONE")
    assert not s.pidfds
