"""Own one CI invocation or perf mode until all of its local children exit."""
import os
from pathlib import Path
import select
import signal
import struct
import subprocess
import sys
import time

LINUX = sys.platform.startswith("linux")
CLEANUP_FAILED = 125
cancelled = None
guard_clock = None
SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT)


def cancel(sig, frame):
    global cancelled
    if cancelled is None:
        cancelled = sig


def prepare(guard=None):
    for sig in SIGNALS:
        signal.signal(sig, cancel)
    if LINUX:
        # Each helper supervises exactly one command. Orphaned ranks (including
        # other sessions) become our direct children, even if mpirun was killed.
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "cannot supervise orphaned ranks")
        if guard is not None:
            if libc.prctl(1, signal.SIGTERM, 0, 0, 0):  # PR_SET_PDEATHSIG
                raise OSError(ctypes.get_errno(), "cannot watch cleanup guard")
            # The guard could have died before prctl was installed.
            if os.getppid() != guard:
                cancel(signal.SIGTERM, None)


def children(parent=None):
    parent = parent or os.getpid()
    try:
        return [int(pid) for task in Path(f"/proc/{parent}/task").iterdir()
                for pid in (task / "children").read_bytes().split()]
    except OSError:
        # Some Linux kernels omit the children file.
        owned = []
        for path in Path("/proc").glob("[0-9]*/stat"):
            try:
                if int(path.read_bytes().rsplit(b")", 1)[1].split()[1]) == parent:
                    owned.append(int(path.parent.name))
            except (OSError, IndexError, ValueError):
                continue
        return owned


def notify_workers(root, notified):
    # A shell defers its TERM trap while waiting for a foreground process.
    # Forward to that tree too, stopping at nested owners of a cleanup protocol.
    owners = {b"run_with_timeout.sh", b"run_perf_modes.sh", b"run_perf.py", b"timeout_helper.py"}
    pending = [root]
    while pending:
        parent = pending.pop()
        try:
            args = Path(f"/proc/{parent}/cmdline").read_bytes().split(b"\0")[:3]
        except OSError:
            continue
        if any(arg.rsplit(b"/", 1)[-1] in owners for arg in args):
            continue
        for pid in children(parent):
            fd = None
            try:
                # Unlike direct children, these can be reaped by another process.
                if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                    try:
                        fd = os.pidfd_open(pid)
                    except OSError:
                        pass  # Older kernels have no pidfd support.
                stat = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
                if int(stat[1]) != parent:
                    continue
                for sig in (signal.SIGTERM, signal.SIGCONT):
                    if fd is None:
                        os.kill(pid, sig)
                    else:
                        signal.pidfd_send_signal(fd, sig)
                notified.add(pid)
                pending.append(pid)
            except (OSError, ValueError, IndexError):
                continue  # Exiting or reparented. The subreaper still owns cleanup.
            finally:
                if fd is not None:
                    os.close(fd)


def remaining(group, sig, notified):
    if not LINUX:
        # Local development hosts without child subreapers can only track
        # the dedicated process group created by Popen.
        try:
            if sig == signal.SIGTERM and group in notified:
                os.killpg(group, 0)
            else:
                os.killpg(group, sig)
                if sig == signal.SIGTERM:
                    os.killpg(group, signal.SIGCONT)
                    notified.add(group)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # Darwin can return EPERM between TERM and CONT as a group
            # exits. Keep polling within the same grace. Only ESRCH proves
            # the group is gone, and persistent denial must fail cleanup.
            return True
    # Only reap after Popen has collected its child. ECHILD proves the entire
    # subtree is gone. Between waitpid calls a PID cannot be recycled under us.
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        return False
    for pid in children():
        if sig == signal.SIGTERM and pid in notified:
            continue
        try:
            os.kill(pid, sig)
            if sig == signal.SIGTERM:
                os.kill(pid, signal.SIGCONT)
                notified.add(pid)
        except ProcessLookupError:
            pass
    return True


def guard_deadline(end):
    # Private pipe, never passed to a workload. One atomic write per phase.
    if guard_clock is not None:
        try:
            os.write(guard_clock, struct.pack("d", end))
        except BrokenPipeError:
            cancel(signal.SIGTERM, None)


def supervise(command, deadline, grace, log=None, sample=None):
    log_error = None

    def record(message):
        nonlocal log_error
        if log is not None:
            try:
                log.write((message + "\n").encode())
            except OSError as error:
                # A full log volume must not interrupt termination.
                log_error = error

    # On Linux use parentage, not group membership. This also allows a
    # launcher to call setsid itself. Never signal the caller's process group.
    child = subprocess.Popen(command, start_new_session=not LINUX)
    if sample:
        os.close(1)  # Allow tee to drain as soon as the workload closes stdout.
        try:
            os.write(3, sample)
        except BrokenPipeError:
            cancel(signal.SIGTERM, None)
    guard_deadline(deadline + grace)
    while child.poll() is None and cancelled is None:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        try:
            child.wait(timeout=min(left, 0.04))
            break
        except subprocess.TimeoutExpired:
            pass

    # A timed wait may return a completed child after the last polling
    # interval crosses the deadline. Only a live command needs termination.
    running = child.poll() is None
    interrupted = cancelled
    expired = running and interrupted is None
    now = time.monotonic()
    start = min(now, deadline) if expired else now
    if LINUX:
        guard_deadline(min(start, deadline) + grace)
        # The shell can only kill the guard directly. Bound this process
        # through interpreter shutdown too, leaving time for the guard to reap.
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        shutdown = start + grace - min(0.06, grace * 0.1)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, shutdown - time.monotonic()))
    try:
        os.write(3, f"stopping {time.time() - (now - start):.6f}\n".encode())
    except BrokenPipeError:
        pass  # The shell is gone. Finish reaping our children.
    notified = set()
    if running:
        # A mode driver forwards cancellation to its active MPI wrapper.
        # Broadcasting to that group would also stop its tee and watchdog.
        if LINUX or sample is None:
            child.terminate()
            child.send_signal(signal.SIGCONT)
            if LINUX and sample is not None:
                notify_workers(child.pid, notified)
        else:
            remaining(child.pid, signal.SIGTERM, notified)
    if expired:
        record("deadline expired: TERM")
    elif interrupted:
        record("forwarded: " + signal.Signals(interrupted).name[3:])
    # Reserve part of the same grace period for reaping and tee.
    force = start + grace - min(0.5, grace * 0.55)
    end = start + grace - min(0.15, grace * 0.2)
    killed = False
    while True:
        now = time.monotonic()
        sig = signal.SIGKILL if now >= force else signal.SIGTERM
        if child.poll() is not None:
            if not remaining(child.pid, sig, notified):
                break
        elif sig == signal.SIGKILL:
            child.kill()
        if sig == signal.SIGKILL and not killed:
            record("grace expired: KILL")
            killed = True
        if now >= end:
            print("CI workload cleanup could not be confirmed", file=sys.stderr)
            return "cleanup_failed", CLEANUP_FAILED
        time.sleep(0.01)

    rc = child.returncode
    status = 128 - rc if rc < 0 else rc
    # A cancellation can arrive while reaping a timed-out command. Keep
    # the expiry diagnostic, but never retry after an external stop.
    if cancelled is not None:
        if interrupted is None:
            record("forwarded: " + signal.Signals(cancelled).name[3:])
        record(f"command exit={status}")
        return "cancelled", 128 + cancelled
    if log_error:
        raise log_error
    if expired:
        return "timeout", 137 if killed and log is not None else 124
    return "complete", status


def guard_supervisor(grace, startup_end):
    """Keep a second Linux subreaper above the timer, including standalone runs."""
    if not LINUX:
        return
    global guard_clock
    reader, guard_clock = os.pipe()
    parent = os.getpid()
    owner = os.getppid()
    end = time.monotonic() + max(0, startup_end - time.time()) + grace
    cancel_end = float("inf")
    pid = os.fork()
    if not pid:
        # PR_SET_CHILD_SUBREAPER is not inherited across fork.
        os.close(reader)
        prepare(parent)
        return

    os.close(guard_clock)

    def forward(sig, frame):
        nonlocal cancel_end
        cancel_end = min(cancel_end, time.monotonic() + grace)
        os.kill(pid, sig)
        os.kill(pid, signal.SIGCONT)

    # Only the timer reads the permit and writes the protocol. Hold control
    # open until the timer has exited and any adopted ranks have been reaped.
    os.close(4)
    os.close(1)
    for sig in SIGNALS:
        signal.signal(sig, forward)
    if cancelled:
        forward(cancelled, None)
    # Keep the child waitable while the signal handlers can still use its PID.
    # A stopped timer cannot handle its alarm or parent-death signal. Use
    # the same absolute end as the timer, reserving time to adopt its ranks
    # before the shell's hard stop. Never extend a cancellation deadline.
    poll = select.poll()
    poll.register(reader, select.POLLIN)
    while not os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
        if os.getppid() != owner and cancel_end == float("inf"):
            forward(signal.SIGTERM, None)
        left = min(end, cancel_end) - time.monotonic() - min(0.08, grace * 0.15)
        if left <= 0:
            os.kill(pid, signal.SIGKILL)
            break
        if poll.poll(min(40, int(left * 1000))):
            update = os.read(reader, 8)
            if update:
                end, = struct.unpack("d", update)
            else:
                # EOF normally precedes waitability by a few microseconds.
                # Keep polling HUP so short grace periods don't pay an
                # entire empty poll interval during interpreter exit.
                time.sleep(0.0001)
    os.close(reader)
    for sig in SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    _, status = os.waitpid(pid, 0)
    notified = set()
    adopted = remaining(None, signal.SIGTERM, notified)
    if adopted:
        # A dead timer cannot attest when shutdown started. Escalate now,
        # leaving the shell in charge of the original cleanup deadline.
        end = min(end, cancel_end, time.monotonic() + grace)
        while remaining(None, signal.SIGKILL, notified) and time.monotonic() < end:
            time.sleep(0.01)
    if adopted or not os.WIFEXITED(status):
        # Invalidate even a completion written just before a fatal signal.
        try:
            os.write(3, b"lost\n")
        except BrokenPipeError:
            pass
        os._exit(CLEANUP_FAILED)
    os._exit(os.WEXITSTATUS(status))


def authorized():
    # The parent owns the permit pipe. EOF before permission rules out a launch.
    with os.fdopen(4, "rb", buffering=0) as permit:
        with os.fdopen(3, "wb", buffering=0, closefd=False) as control:
            control.write(b"ready\n")
        return permit.read(1) == b"+" and not cancelled


def launch(seconds, source, cutoff, context, last_attempt, grace, log_path, startup_end, *command):
    limit = float(seconds)
    cutoff = float(cutoff) if cutoff != "-" else float("inf")
    with open(log_path, "wb", buffering=0) as log:
        if time.time() < cutoff:
            if last_attempt:
                os.replace(last_attempt + ".tmp", last_attempt)
            if context:
                os.write(1, ("[ATTEMPT] " + context + "\n").encode())
        guard_supervisor(float(grace), float(startup_end))
        if not authorized():
            return 143
        now, start = time.time(), time.monotonic()
        if now >= float(startup_end) or cutoff <= now:
            if now < cutoff:
                source = "invocation"
            os.write(3, f"{now} 0 {source} {now}\n".encode())
            return 124
        if cutoff - now < limit:
            limit = cutoff - now
        else:
            source = "invocation"
        duration = format(limit, ".6f" if limit >= 1e-6 else ".9f")
        sample = f"{now} {duration} {source} {now + float(duration)}\n".encode()
        cause, status = supervise(command, start + float(duration), float(grace), log, sample)
    # Private descriptor, never inherited by the workload.
    os.write(3, f"{cause} {status}\n".encode())
    return status


def exit_timer(status):
    # After fork, all logs and control messages are explicitly flushed.
    # Do not run inherited interpreter shutdown handlers in the timer.
    if LINUX:
        os._exit(status)
    sys.exit(status)


if __name__ == "__main__":
    prepare()
    if sys.argv[1] == "launch":
        exit_timer(launch(*sys.argv[2:]))
    if sys.argv[1] == "mode":
        limit = float(sys.argv[2])
        guard_supervisor(float(sys.argv[3]), time.time() + limit)
        if not authorized():
            exit_timer(143)
        for name in ("MODE", "TEST", "WORKLOAD"):
            cutoff = os.environ.get(f"FLAGCX_CI_{name}_DEADLINE")
            if cutoff:
                limit = min(limit, float(cutoff) - time.time())
        deadline = time.monotonic() + limit
        if limit <= 0:
            os.write(3, f"stopping {time.time():.6f}\n".encode())
            cause, status = "timeout", 124
        else:
            cause, status = supervise(sys.argv[4:], deadline, float(sys.argv[3]))
        os.write(3, f"{cause} {status}\n".encode())
        exit_timer(status)
    sys.exit("expected mode or launch")
