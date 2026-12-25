"""Run one bounded mode using the pre-build inventory and isolated rank environments."""

import os
from pathlib import Path
import signal
from subprocess import Popen
import sys
import time

from perf_evidence import validate_pass_evidence
from perf_execution import (Invocation, check_evidence_directory, inspect_execution_evidence, launch_deadlines,
                            read_budget_exhaustion, seconds)
from perf_plan import MPI_EXPORTS, benchmark_args, directory, load_verified_plan, rank_options, write_json
from run_perf_rank import clean_environment

CI = Path(__file__).resolve().parent
starting_mpi = False
cancel_status = None


def cancel(signum, frame):
    global cancel_status
    if cancel_status is not None:
        return  # Allow the first cancellation to finish reaping the wrapper.
    cancel_status = 128 + signum
    if not starting_mpi:
        sys.exit(cancel_status)


def finish_startup():
    global starting_mpi
    starting_mpi = False
    if cancel_status is not None:
        sys.exit(cancel_status)


def build_command(identity, case, folder, binary):
    platform, key, plan_id = identity
    env = clean_environment()
    options = rank_options(platform, key, case, folder, plan_id)
    if platform == "ascend" and case["variant"] == "forced-net":
        env["FLAGCX_CI_ATTEMPT_FAILURE_HOOK"] = str(CI / "ascend_rdma_attempt_inventory.sh")
    env.update(options)
    env.update(FLAGCX_CI_ATTEMPT_CONTEXT=identity.label,
               FLAGCX_CI_LOG_DIR=str(folder), FLAGCX_CI_MPI_LABEL=f"{platform} {key}",
               FLAGCX_CI_TEST_MAX_ATTEMPTS="1")
    # Clean twice: Open MPI may import external -x settings from its own configuration.
    args = [str(CI / "run_mpi_with_timeout.sh"), "-np", "4", "--allow-run-as-root"]
    for name in MPI_EXPORTS:
        if name in env:
            args.extend(["-x", name])
    args.extend(["python3", "-B", str(CI / "run_perf_rank.py")])
    args.extend(f"{name}={value}" for name, value in options.items())
    args.extend(["--", str(binary), *benchmark_args(key, case)])
    return args, env


def execute(identity, folder, case, binary, result, policy):
    global starting_mpi
    platform, key, plan_id = identity
    args, env = build_command(identity, case, folder, binary)
    if seconds(env.get("FLAGCX_CI_MPI_TIMEOUT", "")) != policy["invocation_seconds"]:
        raise ValueError("MPI timeout disagrees with perf plan")
    deadlines = launch_deadlines(env)
    if "mode" not in deadlines:
        raise ValueError("missing perf mode deadline")
    write_json(folder / "argv.json", args)
    # The wrapper must acknowledge reaping independently of the log filesystem.
    # Never wait for EOF: a surviving launcher could still hold a descriptor.
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb", buffering=0) as ack, os.fdopen(writer, "wb") as channel:
        os.set_blocking(reader, False)
        env["FLAGCX_CI_COMPLETION_FD"] = str(channel.fileno())
        # Defer cancellation until the wrapper is owned by the cleanup handler.
        # Blocking signals at the OS level would also mask them in the child.
        starting_mpi = True
        try:
            wrapper = Popen(args, env=env, pass_fds=(writer,))
        except BaseException:
            finish_startup()
            raise
        with wrapper as process:
            try:
                finish_startup()
                started = time.time()
                launch = dict(result, launcher_started=True, started_at=started, deadlines=deadlines)
                write_json(folder / "launch.json", launch)
                print(f"\n[PERF START] {platform} {result['runner_ip']} {key} started_at={started} "
                      f"plan_id={plan_id} invocation_id={identity.id} "
                      f"expected={case['runner']} bytes={case['sizes']}", flush=True)
                rc = process.wait()
            except SystemExit:
                # The driver was cancelled. Let the MPI watchdog clean up its group
                # before Popen waits for it on context exit.
                process.terminate()
                raise
            except (OSError, ValueError, KeyError, TypeError) as error:
                process.terminate()
                raise ChildProcessError(f"MPI supervision failed, cleanup unconfirmed: {error}") from error
        try:
            message = ack.read(64)
        except OSError as error:
            raise ChildProcessError(f"MPI completion unreadable, cleanup unconfirmed: {error}") from error
    # A signal that killed the wrapper itself bypassed its cleanup. A
    # signalled MPI command is already normalized by the wrapper.
    wrapper_lost = rc < 0
    if wrapper_lost:
        rc = 128 - rc
    result.update(exit=rc, status="FAIL", reason=f"MPI exit {rc}")
    if not wrapper_lost and message == f"cancelled {rc}\n".encode() and rc in (130, 143):
        result["reason"] = f"MPI wrapper cancelled, exit {rc}"
        return rc
    if wrapper_lost or message != f"complete {rc}\n".encode():
        raise ChildProcessError(f"MPI wrapper exit {rc}, cleanup unconfirmed")
    # The child can finish with a diagnostic that has no trailing newline.
    print(f"\n[PERF EXIT] {platform} {key} exit={rc}", flush=True)
    if rc == 0:
        try:
            _, evidence = validate_pass_evidence(folder, identity, case, result["runner_ip"], policy,
                                                 launch=launch)
        except (ValueError, OSError, TypeError, KeyError):
            # A successful MPI exit can still leave incomplete reports.
            info, _ = inspect_execution_evidence(folder, policy, deadlines, invocation=identity, started_at=started)
            result.update(info)
            raise
        result.update(evidence, status="PASS", reason="", configured_runner=case["runner"])
        return
    exhausted = read_budget_exhaustion(folder, deadlines, identity)
    if exhausted:
        if rc != 124:
            raise ValueError("budget exhaustion requires wrapper exit 124")
        result.update(exhausted)
        return
    info, timed_out = inspect_execution_evidence(
        folder, policy, deadlines, invocation=identity, started_at=started)
    result.update(info)
    if rc in (124, 137) and timed_out:
        result.update(status="TIMEOUT", watchdog_scope="mpi", reason=f"MPI watchdog expired, exit {rc}")


def finish_interrupted(folder, result, status):
    """Diagnostic failures must never turn a platform stop into a retryable failure."""
    message = f"[PERF ERROR] {result['key']} {result.get('reason', 'interrupted')}, stopping platform (exit={status})"
    try:
        write_json(folder / "result.json", result)
    except (OSError, ValueError, TypeError) as error:
        message += f" (cannot save result.json: {error})"
    # Avoid a buffered stderr flush changing the exit code at interpreter shutdown.
    try:
        os.write(2, (message + "\n").encode(errors="backslashreplace"))
    except OSError:
        pass
    return status


def run(platform, mode, variant, binaries):
    try:
        plan = load_verified_plan(platform)
        base = directory(platform)
        # mkdir(parents=True) would follow an existing mode or variant link.
        check_evidence_directory(base, base / mode / variant)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"[PERF PLAN ERROR] platform={platform} {error}. MPI launch prevented.", file=sys.stderr)
        return os.EX_CONFIG
    policy = plan["timeout_policy"]
    ip = plan["runner_ip"]
    cases = {k: v for k, v in plan["cases"].items() if k.startswith(f"{mode}/{variant}/")}
    if not cases:
        raise ValueError(f"no perf cases for {platform}/{mode}/{variant}")
    failed = 0
    statuses = {}
    for key, case in cases.items():
        folder = base / key
        folder.mkdir(parents=True)
        binary = binaries / ("perf_" + key.split("/")[-1])
        identity = Invocation(platform, key, plan["plan_id"])
        result = identity.record(case, ip)
        deadlines = launch_deadlines(os.environ)
        source = min(deadlines, key=lambda k: float(deadlines[k]), default=None)
        if case["exclusion"]:
            rule = case["exclusion"]
            result.update(status=rule["status"], reason=rule["reason"])
        elif source and float(deadlines[source]) <= time.time():
            result.update(status="NOT_RUN", reason=f"{source} budget exhausted", exit=124, timeout_source=source)
        elif not binary.is_file() or not os.access(binary, os.X_OK):
            result.update(status="FAIL", reason=f"missing executable {binary}", exit=1)
        else:
            interrupted = None
            try:
                interrupted = execute(identity, folder, case, binary, result, policy)
            except ChildProcessError as error:
                result.update(status="FAIL", reason=str(error))
                interrupted = 125
            except (ValueError, OSError, TypeError, KeyError) as error:
                result.update(status="FAIL", reason=str(error))
            if interrupted:
                return finish_interrupted(folder, result, interrupted)
        if not case["exclusion"] and result["status"] != "PASS":
            failed = failed or result.get("exit") or 1
        statuses.setdefault(result["status"], []).append(key.split("/")[-1])
        write_json(folder / "result.json", result)
        print(f"[PERF RESULT] {platform} {ip} {key} {result}", flush=True)
    print(f"[PERF SUMMARY] {platform} {ip} {mode}/{variant} {statuses}", flush=True)
    # Only the driver may abort the suite. Preserve child codes in result.json.
    return 1 if failed in (os.EX_CONFIG, 125, 130, 143) else failed


if __name__ == "__main__":
    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    sys.exit(run(os.environ["FLAGCX_CI_PLATFORM"], sys.argv[1], sys.argv[2], Path(sys.argv[3])))
