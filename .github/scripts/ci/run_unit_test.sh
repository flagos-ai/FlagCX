#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <set-env-script> <suite>" >&2
  exit 2
fi

SET_ENV_SCRIPT=$1
SUITE=$2
PROJECT_ROOT=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
export FLAGCX_CI_CONFIG_DIR="${FLAGCX_CI_CONFIG_DIR:-$PROJECT_ROOT/.github/configs}"
MPI_RUNNER="$PROJECT_ROOT/.github/scripts/ci/run_mpi_with_timeout.sh"
TEST_RUNNER="$PROJECT_ROOT/.github/scripts/ci/run_with_timeout.sh"
RUNNER_MPI_RUNNER="$PROJECT_ROOT/.github/scripts/ci/run_runner_mpi.sh"
source "$PROJECT_ROOT/.github/scripts/ci/timeouts.sh"
if [[ "${FLAGCX_CI_WORKLOAD_BOUNDED:-0}" != 1 ]]; then
  workload_timeout=${FLAGCX_CI_WORKLOAD_TIMEOUT:-45m}
  if [[ "${FLAGCX_CI_COVERAGE:-0}" == 1 ]]; then
    workload_timeout=${FLAGCX_CI_WORKLOAD_TIMEOUT:-60m}
  fi
  flagcx_ci_start_budget FLAGCX_CI_WORKLOAD_DEADLINE "$workload_timeout"
  export FLAGCX_CI_WORKLOAD_BOUNDED=1 FLAGCX_CI_TEST_MAX_ATTEMPTS=1
  FLAGCX_CI_TEST_TIMEOUT="$workload_timeout" FLAGCX_CI_TEST_LABEL="unit suite $SUITE" \
    exec bash "$TEST_RUNNER" env -u FLAGCX_CI_TEST_LABEL FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TEST_TIMEOUT" \
    bash "$0" "$@"
fi

if [[ ! -f "$SET_ENV_SCRIPT" ]]; then
  echo "Platform environment script not found: $SET_ENV_SCRIPT" >&2
  exit 1
fi

platform_from_script=$(basename "$SET_ENV_SCRIPT" .sh)
export FLAGCX_CI_PLATFORM="${FLAGCX_CI_PLATFORM:-$platform_from_script}"

# The platform script owns accelerator-specific compiler flags and device
# topology. It is sourced (rather than executed) so it can provide arrays and
# hook functions without unsafe string evaluation.
unset FLAGCX_CI_DEVICE_API_BACKEND
# shellcheck source=/dev/null
source "$SET_ENV_SCRIPT"
if [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == cuda ]]; then
  FLAGCX_CI_BUILD_TEST_TIMEOUT=${FLAGCX_CI_CUDA_BUILD_TEST_TIMEOUT:-$FLAGCX_CI_BUILD_TEST_TIMEOUT}
fi

# Keep one complete transcript per suite. Individual timeout wrappers also
# write attempt logs; this aggregate captures direct MPI/runner invocations
# that do not pass through a wrapper.
suite_log_dir="${FLAGCX_CI_LOG_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/flagcx-ci-attempts}/suites"
mkdir -p "$suite_log_dir"
safe_suite=$(printf '%s' "$SUITE" | tr -c 'A-Za-z0-9_.-' '_')
# Bash does not wait for process substitutions. Own both writers until the
# coverage report is complete, before the outer supervisor reaps descendants.
suite_pipes=$(mktemp -d)
mkfifo "$suite_pipes/out" "$suite_pipes/err"
# Reserve two descriptors for the original streams, including on Bash 3.2.
exec 7>&1 8>&2
tee -a "$suite_log_dir/$safe_suite.log" <"$suite_pipes/out" &
suite_out_pid=$!
tee -a "$suite_log_dir/$safe_suite.log" <"$suite_pipes/err" >&2 &
suite_err_pid=$!
exec >"$suite_pipes/out" 2>"$suite_pipes/err"
suite_started=0
finish_suite() {
  local status=$? report_status=0 writer drain_deadline= log_status=0
  trap - EXIT
  # Diagnostics and supplemental tests share the main suite's stop state.
  if ((suite_started)); then
    if ! flagcx_ci_end_suite; then
      echo "Could not remove suite control directory" >&2
      if ((status == 0)); then status=125; fi
    fi
  fi
  if declare -F collect_cpp_coverage_on_exit >/dev/null; then
    collect_cpp_coverage_on_exit || report_status=$?
    if ((status == 0)); then status=$report_status; fi
  fi
  exec >&7 2>&8 7>&- 8>&-
  flagcx_ci_start_budget drain_deadline "$FLAGCX_CI_TEST_KILL_AFTER"
  for writer in "$suite_out_pid" "$suite_err_pid"; do
    if ! flagcx_ci_child_exited "$writer" "$drain_deadline"; then
      kill -KILL "$writer" 2>/dev/null || true
      log_status=1
    fi
    wait "$writer" || log_status=1
  done
  if ((log_status)); then
    echo "Failed to drain suite log for $SUITE" >&2
    if ((status == 0)); then status=1; fi
  fi
  exit "$status"
}
trap finish_suite EXIT
rm -- "$suite_pipes/out" "$suite_pipes/err"
rmdir "$suite_pipes"

if [[ "${FLAGCX_CI_COVERAGE:-0}" == 1 ]]; then
  coverage_build_dir="$PROJECT_ROOT"
  report_dir=${FLAGCX_CI_CPP_COVERAGE_REPORT:-"$PROJECT_ROOT/.ci-coverage/$SUITE"}
  FLAGCX_CI_PROJECT_MAKE_ARGS+=(FLAGCX_COVERAGE=1)
  coverage_python_dir="${TMPDIR:-/tmp}/flagcx-coverage-python"
  if ! PYTHONPATH="$coverage_python_dir${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m gcovr --version >/dev/null 2>&1; then
    # Record the fallback: a platform whose CI image pins gcovr must never
    # reach this path, which needs outbound network from a hardware runner.
    echo "gcovr is not installed in this CI image; falling back to a runtime" \
      "pip install. Pin gcovr==8.2 in the platform image instead." >&2
    python3 -m pip install --quiet --disable-pip-version-check \
      --target "$coverage_python_dir" gcovr==8.2
  fi
  export PYTHONPATH="$coverage_python_dir${PYTHONPATH:+:$PYTHONPATH}"

  collect_cpp_coverage_on_exit() {
    local -a skip_args=()
    mkdir -p "$report_dir" || return "$?"
    if [[ -n "${FLAGCX_CI_COVERAGE_SKIP_REASON:-}" ]]; then
      skip_args+=(--skip-reason "$FLAGCX_CI_COVERAGE_SKIP_REASON")
    fi
    python3 "$PROJECT_ROOT/.github/scripts/ci/collect_cpp_coverage.py" \
      --root "$PROJECT_ROOT" \
      --build-dir "$coverage_build_dir" \
      --output-dir "$report_dir" \
      --platform "$(basename "$SET_ENV_SCRIPT" .sh)/$SUITE" \
      "${skip_args[@]}"
  }
fi

if declare -F flagcx_ci_configure_suite >/dev/null; then
  flagcx_ci_configure_suite "$SUITE"
fi

if [[ "$SUITE" == device_api_host ]]; then
  # The linked library and every test make invocation must agree on host mode.
  # Reject platform conflicts instead of relying on make's last argument wins.
  flagcx_ci_host_build_args() {
    local argument
    FLAGCX_CI_HOST_BUILD_ARGS=()
    for argument in "$@"; do
      case "$argument" in
        COMPILE_KERNEL=0) ;;
        COMPILE_KERNEL=*)
          echo "device_api_host requires COMPILE_KERNEL=0; conflicting argument: $argument" >&2
          return 1
          ;;
        *) FLAGCX_CI_HOST_BUILD_ARGS+=("$argument") ;;
      esac
    done
    FLAGCX_CI_HOST_BUILD_ARGS+=(COMPILE_KERNEL=0)
  }
  flagcx_ci_host_build_args "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
  FLAGCX_CI_PROJECT_MAKE_ARGS=("${FLAGCX_CI_HOST_BUILD_ARGS[@]}")
  flagcx_ci_host_build_args "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"
  FLAGCX_CI_TEST_MAKE_ARGS=("${FLAGCX_CI_HOST_BUILD_ARGS[@]}")
  unset FLAGCX_CI_HOST_BUILD_ARGS
  unset -f flagcx_ci_host_build_args
  export COMPILE_KERNEL=0
fi

ignore_filter=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
  gtest "$SUITE")
if [[ -n "$ignore_filter" ]]; then
  echo "Excluded $SUITE GoogleTest cases: $ignore_filter"
  if [[ "${GTEST_FILTER:-}" == *-* ]]; then
    GTEST_FILTER+=":$ignore_filter"
  else
    GTEST_FILTER="${GTEST_FILTER:-*}-$ignore_filter"
  fi
  export GTEST_FILTER
fi
if [[ "${FLAGCX_CI_COVERAGE:-0}" != 1 ]]; then
  # GoogleTest gives the --gtest_filter flag precedence over GTEST_FILTER, so
  # this export only reaches invocations that pass no filter of their own.
  # Invocations below that build a filter from this variable inherit the
  # exclusion; an invocation that hard-codes a purely negative --gtest_filter
  # selects everything else and must exclude CoverageSupplemental.* itself.
  GTEST_FILTER=$(bash "$PROJECT_ROOT/.github/scripts/ci/filter_supplemental_tests.sh" \
    "${GTEST_FILTER:-*}" exclude)
  export GTEST_FILTER
fi

flagcx_ci_record_capability_skip() {
  local label=$1
  local reason=$2
  local safe_label
  local skip_dir="${FLAGCX_CI_LOG_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/flagcx-ci-attempts}/capability-skips"
  safe_label=$(printf '%s' "$label" | tr -c 'A-Za-z0-9_.-' '_')
  mkdir -p "$skip_dir"
  {
    echo "label=$label"
    echo "reason=$reason"
    echo "platform=${SET_ENV_SCRIPT##*/}"
    echo "suite=$SUITE"
    echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo
    echo "Known failure evidence:"
    echo "$reason"
    echo
    echo "Environment:"
    env | LC_ALL=C sort | grep -E '^(FLAGCX|MUSA|CUDA|HIP|NCCL|MCCl|MPI|LD_LIBRARY_PATH|PATH)=' || true
    echo
    echo "Device inventory:"
    command -v mthreads-gmi >/dev/null 2>&1 && mthreads-gmi || true
    ls -l /dev/mtgpu* /dev/musa* /dev/mthreads* 2>/dev/null || true
    echo
    echo "Call stack: no live workload remained when this capability skip was recorded."
    echo "For timeout/hang cases, run_with_timeout.sh stores pre-timeout /proc stacks and gdb backtraces."
  } > "$skip_dir/$safe_label.log"
  echo "Capability skip recorded: $skip_dir/$safe_label.log"
}
if declare -F flagcx_ci_skip_suite >/dev/null &&
  flagcx_ci_skip_suite "$SUITE"; then
  if [[ "$SUITE" == device_api || "$SUITE" == device_api_unified_ir ]]; then
    flagcx_ci_record_capability_skip \
      "device-api-$SUITE" \
      "${FLAGCX_CI_DEVICE_API_SKIP_REASON:-Mthreads MUSA device API kernel target is unavailable}"
  fi
  if [[ "${FLAGCX_CI_COVERAGE:-0}" == 1 ]]; then
    export FLAGCX_CI_COVERAGE_SKIP_REASON="platform configuration marks suite unsupported"
  fi
  exit 0
fi

# Keep every hardware backend on the same diagnostic and allocation baseline.
# Individual invocations may add transport selectors, but must not silently
# change the device-memory allocator or reduce the information available when a
# hardware-only failure needs to be diagnosed.
export FLAGCX_DEBUG=INFO
export FLAGCX_DEBUG_SUBSYS=ALL
export FLAGCX_VMM_ENABLE=0
if [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == iluvatar &&
      ( "$SUITE" == adaptor || "$SUITE" == runner ) ]]; then
  export FLAGCX_DEBUG=TRACE
fi

: "${MPI_HOME:?The platform set_env script must define MPI_HOME}"
declare -p FLAGCX_CI_PROJECT_MAKE_ARGS >/dev/null 2>&1 || {
  echo "The platform set_env script must define FLAGCX_CI_PROJECT_MAKE_ARGS" >&2
  exit 1
}
declare -p FLAGCX_CI_TEST_MAKE_ARGS >/dev/null 2>&1 || {
  echo "The platform set_env script must define FLAGCX_CI_TEST_MAKE_ARGS" >&2
  exit 1
}
# Pin the platform choice on the make command line so it takes precedence
# over inherited MAKEFLAGS without parsing or discarding unrelated options.
flagcx_ci_backend() {
  local arg backend=${FLAGCX_CI_DEVICE_API_BACKEND:-} traits_backend=default
  if [[ "$SUITE" == device_api_traits && "$platform_from_script" == ascend ]]; then
    traits_backend=shmem
  fi
  case "$backend" in
    default)
      api_mpi_env=(-x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_VMM_ENABLE=0 -x FLAGCX_TEST_WIN_MODE=asymmetric)
      ;;
    ccl|shmem)
      api_mpi_env=(-x FLAGCX_USE_HETERO_COMM=0 -x FLAGCX_VMM_ENABLE=1 -x FLAGCX_TEST_WIN_MODE=symmetric)
      ;;
    *)
      echo "Missing or invalid FLAGCX_CI_DEVICE_API_BACKEND for $SUITE: $backend" >&2
      return 1
      ;;
  esac
  if [[ ( "$SUITE" == *_shmem && "$backend" != shmem ) ||
        ( "$SUITE" == device_api_traits && "$backend" != "$traits_backend" ) ]]; then
    echo "Inconsistent DEVICE_API_BACKEND for $SUITE: $backend" >&2
    return 1
  fi
  for arg in "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}" "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"; do
    if [[ "$arg" =~ ^[[:space:]]*(DEVICE_API_BACKEND|FORCE_DEFAULT_PATH|USE_SHMEM|PPU_VENDOR_DEVICE_API|ENFLAME_DEVICE_API)[[:space:]:+?!]*= ]]; then
      echo "Unexpected backend assignment in Make arguments for $SUITE: $arg" >&2
      return 1
    fi
  done
  FLAGCX_CI_PROJECT_MAKE_ARGS+=("DEVICE_API_BACKEND=$backend")
  FLAGCX_CI_TEST_MAKE_ARGS+=("DEVICE_API_BACKEND=$backend")
  echo "Device API suite $SUITE uses DEVICE_API_BACKEND=$backend"
}
case "$SUITE" in
  device_api|device_api_unified_ir|device_api_shmem|device_api_unified_ir_shmem|device_api_traits)
    flagcx_ci_backend
    ;;
esac
if ! declare -p FLAGCX_CI_IBUC_ENV >/dev/null 2>&1; then
  FLAGCX_CI_IBUC_ENV=()
fi
: "${FLAGCX_CI_ENABLE_IBUC:=0}"
: "${FLAGCX_CI_TEST_BOTH_P2P_ENGINES:=${FLAGCX_CI_ENABLE_SHARED_P2P_ENGINE:-0}}"

export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$PROJECT_ROOT/build/lib:${LD_LIBRARY_PATH:-}"

flagcx_ci_require_rdma() {
  local suite=$1
  local platform_name

  platform_name=$(basename "$SET_ENV_SCRIPT" .sh)
  case "$platform_name" in
    cuda|iluvatar|metax|hygon|mthreads|ppu|ascend|kunlunxin) ;;
    *) return 0 ;;
  esac

  case "$suite" in
    adaptor|p2p|rma|runner|symmem|device_api|device_api_shmem|device_api_unified_ir|device_api_unified_ir_shmem) ;;
    *) return 0 ;;
  esac

  if [[ "$platform_name" == kunlunxin &&
        "${FLAGCX_CI_DEVICE_API_SHMEM_INTRANODE_ONLY:-0}" == 1 &&
        ( "$suite" == device_api || "$suite" == device_api_unified_ir ) ]]; then
    echo "RDMA preflight is unnecessary for KunlunXin XSHMEM intra-node tests"
    return 0
  fi

  echo "Running $platform_name static RDMA preflight for unit-test suite: $suite"
  if ! declare -F flagcx_ci_validate_rdma >/dev/null; then
    echo "$platform_name does not provide the required static RDMA validator." >&2
    return 1
  fi
  flagcx_ci_validate_rdma "$suite"

  echo "Static RDMA preflight passed"
}

if declare -F flagcx_ci_prepare >/dev/null; then
  flagcx_ci_prepare "$SUITE"
fi

# A suite the image cannot build or run still reports success so one missing
# toolchain does not block the rest of the platform, but the gap has to stay
# visible. A bare `exit 0` renders as a green check that is indistinguishable
# from a suite whose cases all passed, which hides the lost coverage from
# everyone reading the run.
flagcx_ci_report_skipped_suite() {
  local suite=$1
  local reason=$2
  echo "SKIPPED $suite: $reason"
  echo "::warning title=FlagCX CI suite did not run::$suite was skipped: $reason"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    printf -- '- **Suite skipped (no coverage):** `%s` — %s\n' \
      "$suite" "$reason" >> "$GITHUB_STEP_SUMMARY"
  fi
}

# Resolve once for the library, test binaries and both run targets. Make's
# ?= default alone lets an exported legacy mode silently replace the first run.
flagcx_ci_prepare_p2p_args() {
  local arg mode=${USE_SHARED_P2P_ENGINE-1}
  FLAGCX_CI_P2P_PROJECT_ARGS=()
  FLAGCX_CI_P2P_TEST_ARGS=()
  for arg in "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"; do
    if [[ "$arg" == USE_SHARED_P2P_ENGINE=* ]]; then
      mode=${arg#*=}
    else
      FLAGCX_CI_P2P_PROJECT_ARGS+=("$arg")
    fi
  done
  for arg in "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"; do
    if [[ "$arg" == USE_SHARED_P2P_ENGINE=* ]]; then
      mode=${arg#*=}
    else
      FLAGCX_CI_P2P_TEST_ARGS+=("$arg")
    fi
  done
  if ((FLAGCX_CI_TEST_BOTH_P2P_ENGINES != 0)); then
    mode=1
  fi
  FLAGCX_CI_P2P_LABEL=shared
  if [[ "$mode" == 0 ]]; then
    FLAGCX_CI_P2P_LABEL=legacy
  fi
  FLAGCX_CI_PROJECT_MAKE_ARGS=("${FLAGCX_CI_P2P_PROJECT_ARGS[@]}" USE_SHARED_P2P_ENGINE="$mode")
  FLAGCX_CI_TEST_MAKE_ARGS=("${FLAGCX_CI_P2P_TEST_ARGS[@]}" USE_SHARED_P2P_ENGINE="$mode")
}

# Each benchmark binary must link and run with its matching engine library.
flagcx_ci_run_p2p_perf() {
  local engine=$1 build=$2
  local perf_dir="$PROJECT_ROOT/test/perf/host_api"
  local binary="$perf_dir/$build/bin/perf_p2p_engine"
  local lib="$PROJECT_ROOT/$build/lib"
  local mode=0 op status=0
  local -a operations=(write)
  local -a mpi_env=(-x LD_LIBRARY_PATH -x FLAGCX_USE_HETERO_COMM=1
                    -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0)
  if [[ "$engine" == shared ]]; then
    mode=1
    operations+=(read)
  fi
  if [[ -n "${FLAGCX_P2P_TRANSPORT:-}" ]]; then
    mpi_env+=(-x FLAGCX_P2P_TRANSPORT="$FLAGCX_P2P_TRANSPORT")
  fi
  if [[ -n "${FLAGCX_CI_KUNLUNXIN_DEVICES:-}" ]]; then
    mpi_env+=(-x XPU_VISIBLE_DEVICES="$FLAGCX_CI_KUNLUNXIN_DEVICES")
  fi

  flagcx_ci_run build-tests make -C "$perf_dir" "${FLAGCX_CI_P2P_TEST_ARGS[@]}" \
    USE_SHARED_P2P_ENGINE="$mode" BUILDDIR="$perf_dir/$build" FLAGCX_LIB="$lib" \
    "$binary" || return $?
  for op in "${operations[@]}"; do
    LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH" FLAGCX_CI_REQUIRE_GTEST_PASS=0 \
      FLAGCX_CI_MPI_TIMEOUT="$FLAGCX_CI_PERF_TIMEOUT" \
      FLAGCX_CI_MPI_LABEL="p2p ${engine}-engine perf $op" \
      "$MPI_RUNNER" -np 2 --allow-run-as-root "${mpi_env[@]}" \
        -x FLAGCX_P2P_PERF_OP="$op" "$binary" -b 4K -e 64M -f 2 -n 10 || status=$?
  done
  return "$status"
}

# A platform can exclude a phase with a documented backend/SDK limitation.
# Other platforms run every phase by default. Unit coverage remains separate.
flagcx_ci_phase_supported() {
  local phase=$1 reason
  reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
    phase "$SUITE" "$phase")
  if [[ -n "$reason" ]]; then
    flagcx_ci_report_skipped_suite "$SUITE/$phase" "$reason"
    return 1
  fi
  return 0
}

if [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == kunlunxin ]] &&
   declare -F flagcx_ci_build_suite_override >/dev/null; then
  FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED=0
  flagcx_ci_build_suite_override "$SUITE"
  if [[ "$FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED" == 1 ]]; then
    flagcx_ci_report_skipped_suite "$SUITE" \
      "required KunlunXin device toolchain or XSHMEM headers are unavailable in the CI image"
    # These suites are required for KunlunXin coverage. A missing toolchain is
    # an infrastructure failure, not a supported test exclusion.
    exit 1
  fi
fi

# RMA has separate IPC and network invocations. Its RDMA preflight runs only
# before the network invocation so missing RDMA cannot hide IPC regressions.
if [[ "$SUITE" != rma ]]; then
  flagcx_ci_require_rdma "$SUITE"
fi

build_googletest() {
  # Persistent workspaces can move between /__w and /workspace mounts.
  # CMake caches and generated files contain absolute paths.
  rm -rf -- "$PROJECT_ROOT/third-party/googletest/build"
  rm -rf -- "$PROJECT_ROOT/third-party/googletest/CMakeCache.txt" \
    "$PROJECT_ROOT/third-party/googletest/CMakeFiles"
  flagcx_ci_run build-tests cmake -S "$PROJECT_ROOT/third-party/googletest" \
    -B "$PROJECT_ROOT/third-party/googletest/build"
  flagcx_ci_run build-tests cmake --build "$PROJECT_ROOT/third-party/googletest/build" --parallel "$(nproc)"
}

build_project() {
  local -a args=("${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}")
  if [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == kunlunxin &&
        ( "$SUITE" == device_api || "$SUITE" == device_api_unified_ir ) ]]; then
    rm -f "$PROJECT_ROOT/test/kernel/klx/build/obj/device_ir.o" \
      "$PROJECT_ROOT/build/obj/flagcx/adaptor/kernel/kunlunxin/device_api_host_helpers.o"
  fi
  flagcx_ci_run build make -C "$PROJECT_ROOT" --jobs="$(nproc)" "${args[@]}"
}

if [[ "$SUITE" == device_api_traits ]]; then
  traits_target=device_api_traits_run
  case "$platform_from_script" in
    cuda)
      traits_dir="$PROJECT_ROOT/test/kernel/nvidia"
      traits_target=device_api_traits_gpu_ci
      ;;
    hygon) traits_dir="$PROJECT_ROOT/test/kernel/du" ;;
    metax) traits_dir="$PROJECT_ROOT/test/kernel/maca" ;;
    iluvatar) traits_dir="$PROJECT_ROOT/test/kernel/iluvatar" ;;
    mthreads) traits_dir="$PROJECT_ROOT/test/kernel/musa" ;;
    ascend|ppu) traits_dir="$PROJECT_ROOT/test/kernel/$platform_from_script" ;;
    *) echo "Unsupported traits platform: $platform_from_script" >&2; exit 2 ;;
  esac
fi

build_suite() {
  local suite_dir="$PROJECT_ROOT/test/unittest/$SUITE"
  if [[ "$SUITE" == device_api_traits ]]; then
    flagcx_ci_run build-tests make -C "$traits_dir" \
      device_api_traits_build "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"
    return
  fi
  if [[ "$SUITE" == device_api_host ||
        "$SUITE" == device_api_shmem ||
        "$SUITE" == device_api_unified_ir ||
        "$SUITE" == device_api_unified_ir_shmem ]]; then
    suite_dir="$PROJECT_ROOT/test/unittest/device_api"
  fi
  local -a args=("${FLAGCX_CI_TEST_MAKE_ARGS[@]}")

  if declare -F flagcx_ci_build_suite_override >/dev/null; then
    FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED=0
    flagcx_ci_build_suite_override "$SUITE" "$suite_dir" "${args[@]}"
    if [[ "$FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED" == 1 ]]; then
      return
    fi
  fi

  if [[ "$SUITE" == device_api_host ]]; then
    flagcx_ci_run build-tests make -C "$suite_dir" --jobs="$(nproc)" unit-build "${args[@]}"
  elif [[ "$SUITE" == device_api ||
        "$SUITE" == device_api_shmem ||
        "$SUITE" == device_api_unified_ir ||
        "$SUITE" == device_api_unified_ir_shmem ]]; then
    flagcx_ci_run build-tests make -C "$suite_dir" --jobs="$(nproc)" mpi "${args[@]}"
  else
    flagcx_ci_run build-tests make -C "$suite_dir" --jobs="$(nproc)" "${args[@]}"
  fi
}

run_device_api_host() {
  local suite_dir="$PROJECT_ROOT/test/unittest/device_api"
  local -a args=("${FLAGCX_CI_TEST_MAKE_ARGS[@]}")
  FLAGCX_CI_TEST_LABEL="device_api_host unit tests" \
    "$TEST_RUNNER" make -C "$suite_dir" run-unit "${args[@]}"
  FLAGCX_CI_TEST_MAX_ATTEMPTS=1 FLAGCX_CI_TEST_LABEL="device signal protocol model" \
    "$TEST_RUNNER" make -C "$suite_dir" signal-kernel-test "${args[@]}"
}

flagcx_ci_device_api_intra_only() {
  [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == ppu &&
     "${FLAGCX_CI_DEVICE_API_INTRA_ONLY:-0}" == 1 ]]
}

run_device_api() {
  local MPI_RUNNER=${FLAGCX_CI_DEVICE_API_MPI_RUNNER:-$MPI_RUNNER}
  local suite_dir="$PROJECT_ROOT/test/unittest/device_api"
  local platform_name
  platform_name=$(basename "$SET_ENV_SCRIPT" .sh)
  # KunlunXin intentionally builds only the unified-IR device API targets;
  # its legacy test_device_api_* launchers are not part of the backend.
  # Reuse the unified-IR coverage for the device_api matrix entry instead of
  # failing on a binary that cannot be produced by the platform Makefile.
  if [[ "$platform_name" == kunlunxin ]]; then
    echo "Legacy device_api targets are unavailable; running unified-IR coverage for $SUITE"
    run_device_api_unified_ir
    return
  fi
  local -a common_env=(
    -x FLAGCX_GDA_ENABLE=0
    "${api_mpi_env[@]}"
    -x FLAGCX_MEM_ENABLE=1
    -x FLAGCX_P2P_DISABLE="${FLAGCX_CI_DEVICE_API_P2P_DISABLE:-1}"
    -x FLAGCX_KERNEL_PROXY_PARALLELISM=4
    -x FLAGCX_IB_QPS_PER_CONNECTION=2
    -x LD_LIBRARY_PATH
  )
  if declare -p FLAGCX_CI_DEVICE_API_MPI_ARGS >/dev/null 2>&1; then
    common_env+=("${FLAGCX_CI_DEVICE_API_MPI_ARGS[@]}")
  fi
  local -a flags=(-b 1M -e 4M -f 2 -R 2)
  if declare -p FLAGCX_CI_DEVICE_API_FLAGS >/dev/null 2>&1; then
    flags=("${FLAGCX_CI_DEVICE_API_FLAGS[@]}")
  fi

  declare -p FLAGCX_CI_NODE1_MPI_ARGS >/dev/null 2>&1 || {
    echo "The platform set_env script must define FLAGCX_CI_NODE1_MPI_ARGS" >&2
    exit 1
  }
  declare -p FLAGCX_CI_NODE2_MPI_ARGS >/dev/null 2>&1 || {
    echo "The platform set_env script must define FLAGCX_CI_NODE2_MPI_ARGS" >&2
    exit 1
  }
  : "${FLAGCX_CI_INTRA_NP:?The platform set_env script must define FLAGCX_CI_INTRA_NP}"
  : "${FLAGCX_CI_NODE_NP:?The platform set_env script must define FLAGCX_CI_NODE_NP}"

  cd "$suite_dir"
  FLAGCX_CI_MPI_LABEL="device_api intra" \
    "$MPI_RUNNER" -np "$FLAGCX_CI_INTRA_NP" --allow-run-as-root "${common_env[@]}" \
    build/bin/test_device_api_intra "${flags[@]}"
  # A platform whose test Makefile compiles the unified-IR or cross-node
  # cases out (no build/bin entry produced) opts out per step instead of
  # failing on a binary it deliberately does not build. Both default to 1.
  if [[ "${FLAGCX_CI_DEVICE_API_IR:-1}" == 1 ]]; then
    FLAGCX_CI_MPI_LABEL="device IR intra" \
      "$MPI_RUNNER" -np "$FLAGCX_CI_INTRA_NP" --allow-run-as-root "${common_env[@]}" \
      build/bin/test_device_ir_intra "${flags[@]}"
  fi

  if flagcx_ci_device_api_intra_only; then
    echo "Skipping PPU Device API inter runs: BAREX remote signal atomic is unavailable"
    return 0
  fi

  if [[ "${FLAGCX_CI_DEVICE_API_INTER:-1}" == 1 ]]; then
    FLAGCX_CI_MPI_LABEL="device_api inter" \
      "$MPI_RUNNER" --allow-run-as-root \
      -np "$FLAGCX_CI_NODE_NP" "${common_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
      build/bin/test_device_api_inter "${flags[@]}" \
      : -np "$FLAGCX_CI_NODE_NP" "${common_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
      build/bin/test_device_api_inter "${flags[@]}"
  fi
  # The legacy scalar-IR inter binary is a separate product, so a platform
  # that builds the C++ inter suite without it opts out here alone.
  if [[ "${FLAGCX_CI_DEVICE_IR_INTER:-1}" == 1 ]]; then
    FLAGCX_CI_MPI_LABEL="device IR inter" \
      "$MPI_RUNNER" --allow-run-as-root \
      -np "$FLAGCX_CI_NODE_NP" "${common_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
      build/bin/test_device_ir_inter "${flags[@]}" \
      : -np "$FLAGCX_CI_NODE_NP" "${common_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
      build/bin/test_device_ir_inter "${flags[@]}"
  fi
}

run_device_api_unified_ir() {
  local MPI_RUNNER=${FLAGCX_CI_DEVICE_API_MPI_RUNNER:-$PROJECT_ROOT/.github/scripts/ci/run_device_api_checked.py}
  local -x FLAGCX_CI_DEVICE_API_CHECK=${FLAGCX_CI_DEVICE_API_CHECK:-s16}
  local -x FLAGCX_CI_S16_SKIP=
  local suffix=
  case "$(basename "$SET_ENV_SCRIPT" .sh)" in
    cuda)
      if [[ "$FLAGCX_CI_DEVICE_API_BACKEND" == shmem ]]; then
        FLAGCX_CI_S16_SKIP=nvshmem_local_arrival
      fi ;;
    ascend)
      if [[ $FLAGCX_CI_DEVICE_API_BACKEND != shmem ]]; then
        FLAGCX_CI_S16_SKIP=no_peer
      fi ;;
    enflame) suffix=_enflame ;;
  esac
  local suite_dir="$PROJECT_ROOT/test/unittest/device_api"
  local s16_skip_reason
  s16_skip_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
    case "$SUITE" S16)
  unset FLAGCX_CI_UNIFIED_IR_SKIP_S16 FLAGCX_CI_UNIFIED_IR_SKIP_S16_REASON
  if [[ -n "$s16_skip_reason" ]]; then
    FLAGCX_CI_S16_SKIP=ci_ignore
    export FLAGCX_CI_UNIFIED_IR_SKIP_S16=1
    export FLAGCX_CI_UNIFIED_IR_SKIP_S16_REASON="$s16_skip_reason"
  fi
  local -a common_env=(
    -x FLAGCX_GDA_ENABLE=0
    "${api_mpi_env[@]}"
    -x LD_LIBRARY_PATH
  )
  if declare -p FLAGCX_CI_UNIFIED_IR_MPI_ARGS >/dev/null 2>&1; then
    common_env+=("${FLAGCX_CI_UNIFIED_IR_MPI_ARGS[@]}")
  fi
  local -a intra_env=(
    "${common_env[@]}"
    -x FLAGCX_DEBUG=INFO
    -x FLAGCX_DEBUG_SUBSYS=ALL
  )
  if [[ -n "$s16_skip_reason" ]]; then
    intra_env+=(
      -x FLAGCX_CI_UNIFIED_IR_SKIP_S16
      -x FLAGCX_CI_UNIFIED_IR_SKIP_S16_REASON
    )
  fi
  local -a inter_env=(
    "${common_env[@]}"
    -x FLAGCX_DEBUG=INFO
    -x FLAGCX_DEBUG_SUBSYS=ALL
  )
  local -a intra_fallback_env=(
    "${intra_env[@]}"
    -x FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1
  )
  local -a inter_fallback_env=(
    "${inter_env[@]}"
    -x FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1
  )
  # Ascend runs four blocks. Exercise both independent contexts and
  # shared contexts on the existing short, forced-Net sweeps.
  if [[ "${FLAGCX_CI_ASCEND_SHMEM_READY:-0}" == 1 ]]; then
    intra_env+=(-x FLAGCX_TEST_CONTEXTS=4)
    inter_env+=(-x FLAGCX_TEST_CONTEXTS=4)
    intra_fallback_env+=(-x FLAGCX_TEST_CONTEXTS=1 -x FLAGCX_TEST_SIGNAL_SKEW=256 -x FLAGCX_TEST_SIGNAL_REPEATS=2)
    inter_fallback_env+=(-x FLAGCX_TEST_CONTEXTS=2 -x FLAGCX_TEST_SIGNAL_SKEW=256 -x FLAGCX_TEST_SIGNAL_REPEATS=2)
  fi
  local -a intra_flags=(-b 1K -e 16M -f 2 -R 1)
  local -a inter_flags=(-b 1K -e 16M -f 2 -R 1)
  # Two sizes cover both initial and reused signal/shadow/counter state while
  # keeping the forced-fallback regression reasonably small.
  local -a fallback_flags=(-b 1K -e 2K -f 2 -R 1)

  declare -p FLAGCX_CI_NODE1_MPI_ARGS >/dev/null 2>&1 || {
    echo "The platform set_env script must define FLAGCX_CI_NODE1_MPI_ARGS" >&2
    exit 1
  }
  declare -p FLAGCX_CI_NODE2_MPI_ARGS >/dev/null 2>&1 || {
    echo "The platform set_env script must define FLAGCX_CI_NODE2_MPI_ARGS" >&2
    exit 1
  }
  : "${FLAGCX_CI_INTRA_NP:?The platform set_env script must define FLAGCX_CI_INTRA_NP}"
  : "${FLAGCX_CI_NODE_NP:?The platform set_env script must define FLAGCX_CI_NODE_NP}"

  cd "$suite_dir"

  # Keep P2P enabled so the intra test covers signal/counter buffers and their
  # shadows. The INTER team below crosses the two logical nodes through NET.
  # UNIFIED_IR_NP, when a platform set_env exports it, overrides the rank
  # count for BOTH entries of the unified suite - this runner line and the
  # Makefile recipe - so the two can never disagree (MC952 review P1:
  # only the Makefile consumed the knob and CI kept running four ranks).
  # Platforms that do not export it keep the historical
  # $FLAGCX_CI_INTRA_NP invocation byte for byte.
  if [[ "${FLAGCX_CI_DEVICE_API_SHMEM_INTRANODE_ONLY:-0}" == 1 ]]; then
    intra_env+=(-x XSHMEM_SYMMETRIC_SIZE)
    # S23 fans each payload out across 18 combinations. Keep the XSHMEM test
    # bounded: a 64 MiB payload allocates and initializes over 1 GiB per buffer
    # on every rank, which exceeds the CI runtime budget without adding useful
    # coverage over a few representative sizes.
    intra_flags=(-b 1M -e 4M -f 2 -R 1)
    echo "Skipping unified IR inter and forced NET fallback: KunlunXin XSHMEM supports intra-node communication only"
    FLAGCX_CI_MPI_LABEL="unified IR intra" \
      "$MPI_RUNNER" -np "$FLAGCX_CI_INTRA_NP" --allow-run-as-root "${intra_env[@]}" \
      build/bin/test_device_ir_unified_intra"$suffix" "${intra_flags[@]}"
    return
  fi

  FLAGCX_CI_MPI_LABEL="unified IR intra" \
    "$MPI_RUNNER" -np "${UNIFIED_IR_NP:-$FLAGCX_CI_INTRA_NP}" --allow-run-as-root "${intra_env[@]}" \
    build/bin/test_device_ir_unified_intra"$suffix" "${intra_flags[@]}"

  if flagcx_ci_device_api_intra_only; then
    echo "Skipping PPU unified IR inter and forced-Net runs: BAREX remote signal atomic is unavailable"
    return 0
  fi

  # The inter steps exercise the one-sided NET transport across two logical
  # nodes. Platforms without a device NET path can disable both inter steps
  # via FLAGCX_CI_UNIFIED_IR_INTER. Ascend's IPC backend lacks that path,
  # while its required cann-shmem build provides it and builds the inter
  # executable. Both inter steps default to enabled.
  if [[ "${FLAGCX_CI_UNIFIED_IR_INTER:-1}" == 1 ]]; then
    FLAGCX_CI_MPI_LABEL="unified IR inter" \
      "$MPI_RUNNER" --allow-run-as-root \
      -np "$FLAGCX_CI_NODE_NP" "${inter_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
      build/bin/test_device_ir_unified_inter"$suffix" "${inter_flags[@]}" \
      : -np "$FLAGCX_CI_NODE_NP" "${inter_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
      build/bin/test_device_ir_unified_inter"$suffix" "${inter_flags[@]}"
  fi

  # Force one-sided data/signal operations through Net. Barriers retain their
  # configured transport; these runs validate the Net fallback for S18-S25.
  # A platform with no NET transport gates both fallback runs off as well: the
  # intra fallback follows FLAGCX_CI_UNIFIED_IR_FALLBACK_INTRA and the inter
  # fallback follows the same INTER gate as above.
  if [[ "${FLAGCX_CI_UNIFIED_IR_FALLBACK_INTRA:-1}" == 1 ]]; then
    FLAGCX_CI_MPI_LABEL="unified IR intra forced fallback" \
      "$MPI_RUNNER" -np "${UNIFIED_IR_NP:-$FLAGCX_CI_INTRA_NP}" --allow-run-as-root \
      "${intra_fallback_env[@]}" \
      build/bin/test_device_ir_unified_intra"$suffix" "${fallback_flags[@]}"
  fi

  if [[ "${FLAGCX_CI_UNIFIED_IR_INTER:-1}" == 1 ]]; then
    FLAGCX_CI_MPI_LABEL="unified IR inter forced fallback" \
      "$MPI_RUNNER" --allow-run-as-root \
      -np "$FLAGCX_CI_NODE_NP" "${inter_fallback_env[@]}" \
      "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
      build/bin/test_device_ir_unified_inter"$suffix" "${fallback_flags[@]}" \
      : -np "$FLAGCX_CI_NODE_NP" "${inter_fallback_env[@]}" \
      "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
      build/bin/test_device_ir_unified_inter"$suffix" "${fallback_flags[@]}"
  fi
}

run_device_api_unified_ir_shmem() {
  local MPI_RUNNER=$PROJECT_ROOT/.github/scripts/ci/run_device_api_checked.py
  local -x FLAGCX_CI_DEVICE_API_CHECK=s16 FLAGCX_CI_S16_SKIP=
  local suite_dir="$PROJECT_ROOT/test/unittest/device_api"
  local -a common_env=(
    "${api_mpi_env[@]}"
    -x LD_LIBRARY_PATH
  )
  if declare -p FLAGCX_CI_UNIFIED_IR_MPI_ARGS >/dev/null 2>&1; then
    common_env+=("${FLAGCX_CI_UNIFIED_IR_MPI_ARGS[@]}")
  fi
  # DUSHMEM is itself a one-sided NET/IBRC backend, so the forced-fallback
  # runs (FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1) used by the canonical suite
  # are not meaningful here. Keep the reduced size matrix that covers the
  # INTER+WORLD putValue paths (S18/S24) without the extra full sweep.
  local -a flags=(-b 1M -e 4M -f 2 -R 1)

  declare -p FLAGCX_CI_NODE1_MPI_ARGS >/dev/null 2>&1 || {
    echo "The platform set_env script must define FLAGCX_CI_NODE1_MPI_ARGS" >&2
    exit 1
  }
  declare -p FLAGCX_CI_NODE2_MPI_ARGS >/dev/null 2>&1 || {
    echo "The platform set_env script must define FLAGCX_CI_NODE2_MPI_ARGS" >&2
    exit 1
  }
  : "${FLAGCX_CI_INTRA_NP:?The platform set_env script must define FLAGCX_CI_INTRA_NP}"
  : "${FLAGCX_CI_NODE_NP:?The platform set_env script must define FLAGCX_CI_NODE_NP}"

  cd "$suite_dir"

  FLAGCX_CI_MPI_LABEL="unified IR (SHMEM) intra" \
    "$MPI_RUNNER" -np "$FLAGCX_CI_INTRA_NP" --allow-run-as-root "${common_env[@]}" \
    build/bin/test_device_ir_unified_intra "${flags[@]}"

  FLAGCX_CI_MPI_LABEL="unified IR (SHMEM) inter" \
    "$MPI_RUNNER" --allow-run-as-root \
    -np "$FLAGCX_CI_NODE_NP" "${common_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
    build/bin/test_device_ir_unified_inter "${flags[@]}" \
    : -np "$FLAGCX_CI_NODE_NP" "${common_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
    build/bin/test_device_ir_unified_inter "${flags[@]}"
}

run_suite() {
  record_phase_failure() {
    local rc=$?
    if [[ -n "${FLAGCX_CI_SUITE_CONTROL:-}" ]]; then flagcx_ci_check_suite; fi
    printf -v "$1" '%s' "$rc"
  }
  local suite_dir="$PROJECT_ROOT/test/unittest/$SUITE"
  if [[ "$SUITE" == device_api_host ||
        "$SUITE" == device_api_shmem ||
        "$SUITE" == device_api_unified_ir ||
        "$SUITE" == device_api_unified_ir_shmem ]]; then
    suite_dir="$PROJECT_ROOT/test/unittest/device_api"
  fi
  local -a args=("${FLAGCX_CI_TEST_MAKE_ARGS[@]}")

  if declare -F flagcx_ci_run_suite_override >/dev/null; then
    FLAGCX_CI_RUN_SUITE_OVERRIDE_HANDLED=0
    flagcx_ci_run_suite_override "$SUITE" "$suite_dir" "${args[@]}"
    if [[ "$FLAGCX_CI_RUN_SUITE_OVERRIDE_HANDLED" == 1 ]]; then
      return
    fi
  fi

  case "$SUITE" in
    adaptor)
      local unit_status=0
      local ibuc_status=0
      local ipc_status=0
      local geometry_status=0 host_cleanup_status=0
      local gpu_result_xml="$suite_dir/build/adaptor_gpu_results.xml"
      local check_gpu_tests=${FLAGCX_CI_CHECK_ADAPTOR_GPU_TESTS:-1}
      # Each platform declares its own GPU MR capability in set_env; this
      # shared path stays vendor-neutral and demands GPU MR by default.
      local gpu_mr_policy=${FLAGCX_CI_GPU_MR_POLICY:-gpu-mr-required}
      local platform_name
      platform_name=$(basename "$SET_ENV_SCRIPT" .sh)
      if [[ "$platform_name" == enflame &&
            "${FLAGCX_CI_HAS_RDMA:-1}" != 1 ]]; then
        flagcx_ci_report_skipped_suite "$SUITE IB loopback tests" \
          "No active RDMA HCA; NetAdaptorLoopback tests require the IB transport"
      fi
      local adaptor_gtest_filter=${GTEST_FILTER:-*}
      if [[ "$platform_name" == iluvatar ]]; then
        # This CoreX runner cannot export a DMA-BUF FD and mlx5_0 reports
        # EOPNOTSUPP for ibv_reg_dmabuf_mr. Keep the test available for other
        # platforms while excluding it from Iluvatar hardware CI.
        if [[ "$adaptor_gtest_filter" == *-* ]]; then
          adaptor_gtest_filter+=:NetAdaptorLoopback.RegisterDmaBufMr
        else
          adaptor_gtest_filter+=-NetAdaptorLoopback.RegisterDmaBufMr
        fi
      fi
      rm -f "$gpu_result_xml"
      # Build more than one RC QP in every RDMA adaptor job. The current
      # one-sided API intentionally stays on one ordered QP until the transport
      # layer can express QP selection together with ordering boundaries.
      FLAGCX_IB_QPS_PER_CONNECTION=2 \
        GTEST_FILTER="$adaptor_gtest_filter" \
        GTEST_OUTPUT="xml:$gpu_result_xml" \
        FLAGCX_CI_TEST_LABEL="$SUITE unit tests" \
        "$TEST_RUNNER" make -C "$suite_dir" run-unit "${args[@]}" || \
        record_phase_failure unit_status
      if ((unit_status == 0 && check_gpu_tests != 0)) &&
         [[ "${FLAGCX_CI_REQUIRE_ADAPTOR_GPU_TESTS:-1}" == 1 ]]; then
        python3 "$PROJECT_ROOT/.github/scripts/ci/check_adaptor_gpu_tests.py" \
          "$gpu_result_xml" "$gpu_mr_policy" || unit_status=$?
      elif ((unit_status == 0)); then
        echo "Skipping mandatory adaptor GPU one-sided check: platform runtime does not provide the required GDR contract"
      fi
      if ((unit_status == 0)) && [[ "$platform_name" == iluvatar ]]; then
        python3 "$PROJECT_ROOT/.github/scripts/ci/check_required_gtests.py" \
          --case DeviceAdaptorTest.StreamWaitWriteValue64 \
          --case DeviceAdaptorTest.HostRegisterUnregister \
          "$gpu_result_xml" || unit_status=$?
      fi
      if ((unit_status == 0)) && [[ "$platform_name" == mthreads ]]; then
        python3 "$PROJECT_ROOT/.github/scripts/ci/check_required_gtests.py" \
          --case DeviceAdaptorTest.StreamWaitEvent \
          --case DeviceAdaptorTest.StreamWaitWriteValue64 \
          --case GdrFlushPolicyTest.ActivePlatformUsesDocumentedDefault \
          "$gpu_result_xml" || unit_status=$?
      fi

      if ((FLAGCX_CI_ENABLE_IBUC != 0)); then
        # IBUC is another implementation of the net-adaptor contract, not an
        # independent test suite. Build it in isolated output directories so
        # the regular IBRC binary remains available, then run its contract.
        local ibuc_project_build="$PROJECT_ROOT/build-ibuc"
        local ibuc_test_build="$suite_dir/build-ibuc"
        local -a ibuc_project_args=(
          "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
          USE_IBUC=1
          BUILDDIR="$ibuc_project_build"
        )
        local -a ibuc_test_args=(
          "${args[@]}"
          USE_IBUC=1
          BUILDDIR="$ibuc_test_build"
          FLAGCX_LIB="$ibuc_project_build/lib"
        )
        flagcx_ci_run build make -C "$PROJECT_ROOT" --jobs="$(nproc)" \
          "${ibuc_project_args[@]}" || record_phase_failure ibuc_status
        if ((ibuc_status == 0)); then
          flagcx_ci_run build-tests make -C "$suite_dir" --jobs="$(nproc)" \
            "${ibuc_test_args[@]}" || record_phase_failure ibuc_status
        fi
        if ((ibuc_status == 0)); then
          env "${FLAGCX_CI_IBUC_ENV[@]}" \
            LD_LIBRARY_PATH="$ibuc_project_build/lib:$LD_LIBRARY_PATH" \
            FLAGCX_CI_EXPECT_NET_ADAPTOR=IBUC \
            FLAGCX_IB_QPS_PER_CONNECTION=2 \
            FLAGCX_IBUC_SPLIT_DATA_ON_QPS=1 \
            GTEST_FILTER="NetAdaptorInterface.IbucAdvertisesTwoSidedContract:NetAdaptorLoopback.SendRecv:NetAdaptorLoopback.RegisterGpuMr:NetAdaptorLoopback.Ibuc*:IbucOwnershipTest.*:IbucRetransmissionTest.*" \
            FLAGCX_CI_TEST_LABEL="IBUC net adaptor tests" \
            "$TEST_RUNNER" make -C "$suite_dir" run-unit \
              "${ibuc_test_args[@]}" || record_phase_failure ibuc_status
        fi
      fi
      # Exercise device IPC handles across processes and physical devices. Use
      # exactly two ranks so GPU 0 and GPU 1 exercise both exporter/importer
      # directions and the full-mesh mapping setup used by RMA, with an
      # independent timeout from the adaptor unit tests. Always run this
      # invocation even when the RDMA loopback tests fail so an RDMA environment
      # problem cannot hide device IPC coverage. Disable VMM to exercise the
      # same IPC-exportable GDR allocation used by the RMA suite.
      local ipc_mpi_env="-x FLAGCX_VMM_ENABLE=0"
      local ipc_exclude
      ipc_exclude=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" gtest adaptor)
      if [[ -n "$ipc_exclude" ]]; then
        local ipc_filter=${GTEST_FILTER:-*}
        if [[ "$ipc_filter" == *-* ]]; then
          ipc_filter+=":$ipc_exclude"
        else
          ipc_filter+="-$ipc_exclude"
        fi
        echo "Applying configured adaptor IPC exclusions: $ipc_exclude"
        ipc_mpi_env+=" -x GTEST_FILTER=$ipc_filter"
      fi
      local ipc_xml_dir=""
      if [[ "$platform_name" == ascend || "$platform_name" == mthreads ]]; then
        ipc_mpi_env="$ipc_mpi_env -x FLAGCX_CI_REQUIRE_IPC=1"
      fi
      if [[ "$platform_name" == mthreads ]]; then
        ipc_xml_dir=$(mktemp -d "$suite_dir/build/ipc-required.XXXXXX")
      fi
      FLAGCX_CI_MPI_LABEL="$SUITE IPC MPI tests" \
        make -C "$suite_dir" run-mpi "${args[@]}" \
        MPIRUN="$MPI_RUNNER" MPI_NP=2 MPI_XML_DIR="$ipc_xml_dir" \
        MPI_ENV="$ipc_mpi_env" || record_phase_failure ipc_status
      if ((ipc_status == 0)) && [[ "$platform_name" == mthreads ]]; then
        python3 "$PROJECT_ROOT/.github/scripts/ci/check_required_gtests.py" \
          --case IpcMemHandleMpiTest.CrossProcessLifecycle \
          --case IpcMemHandleMpiTest.CrossGpuImportedMappingRead \
          --case IpcMemHandleMpiTest.CrossGpuImportedMappingWrite \
          --case IpcMemHandleMpiTest.CrossGpuImportedGdrMappingReadAsync \
          --case IpcMemHandleMpiTest.CrossGpuBidirectionalGdrMappingsWriteAsync \
          --case IpcMemHandleMpiTest.CrossGpuLargeGdrSubrangesWriteAsync \
          "$ipc_xml_dir/rank-0.xml" "$ipc_xml_dir/rank-1.xml" || ipc_status=$?
      fi

      # Exercise the real IBRC connection handshake with asymmetric rank-local
      # settings. Both peers must report the same terminal error, cleanup must
      # not hang, and neither connector may be published as connected.
      if [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == "cuda" ]]; then
        local geometry_filter="IbConnectionGeometryMpiTest.MismatchedPeersFailConsistentlyWithoutPublishingConnectors"
        local -a geometry_common_env=(
          -x FLAGCX_USE_HETERO_COMM=1
          -x FLAGCX_MEM_ENABLE=1
          -x FLAGCX_VMM_ENABLE=0
          -x FLAGCX_P2P_DISABLE=1
          -x FLAGCX_CI_EXPECT_IB_GEOMETRY_MISMATCH=1
          -x LD_LIBRARY_PATH
        )
        FLAGCX_CI_MPI_LABEL="IBRC QP-count mismatch" \
          "$MPI_RUNNER" --allow-run-as-root \
          -np 1 "${geometry_common_env[@]}" \
          "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
          -x FLAGCX_IB_QPS_PER_CONNECTION=1 \
          -x FLAGCX_IB_SPLIT_DATA_ON_QPS=0 \
          "$suite_dir/build/bin/adaptor_mpi_tests" \
          --gtest_filter="$geometry_filter" \
          : -np 1 "${geometry_common_env[@]}" \
          "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
          -x FLAGCX_IB_QPS_PER_CONNECTION=2 \
          -x FLAGCX_IB_SPLIT_DATA_ON_QPS=0 \
          "$suite_dir/build/bin/adaptor_mpi_tests" \
          --gtest_filter="$geometry_filter" || record_phase_failure geometry_status

        FLAGCX_CI_MPI_LABEL="IBRC split-data mismatch" \
          "$MPI_RUNNER" --allow-run-as-root \
          -np 1 "${geometry_common_env[@]}" \
          "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
          -x FLAGCX_IB_QPS_PER_CONNECTION=2 \
          -x FLAGCX_IB_SPLIT_DATA_ON_QPS=0 \
          "$suite_dir/build/bin/adaptor_mpi_tests" \
          --gtest_filter="$geometry_filter" \
          : -np 1 "${geometry_common_env[@]}" \
          "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
          -x FLAGCX_IB_QPS_PER_CONNECTION=2 \
          -x FLAGCX_IB_SPLIT_DATA_ON_QPS=1 \
          "$suite_dir/build/bin/adaptor_mpi_tests" \
          --gtest_filter="$geometry_filter" || record_phase_failure geometry_status
      fi
      bash "$PROJECT_ROOT/test/script/host_mpi_cleanup_test.sh" || host_cleanup_status=$?
      if ((unit_status != 0 || ibuc_status != 0 || ipc_status != 0 ||
           geometry_status != 0 || host_cleanup_status != 0)); then
        echo "Adaptor failures: IBRC=$unit_status IBUC=$ibuc_status IPC=$ipc_status geometry=$geometry_status host_cleanup=$host_cleanup_status" >&2
        return 1
      fi
      ;;
    core|service)
      FLAGCX_CI_TEST_LABEL="$SUITE unit tests" \
        "$TEST_RUNNER" make -C "$suite_dir" run-unit "${args[@]}"
      ;;
    p2p)
      local unit_status=0
      local mpi_status=0
      local legacy_status=0
      local legacy_mpi_status=0
      local legacy_built=0
      local p2p_mpi_env=""
      if [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == enflame &&
            "${FLAGCX_CI_HAS_RDMA:-1}" != 1 ]]; then
        flagcx_ci_report_skipped_suite "P2P RDMA unit case" \
          "P2pAdaptorTest.DevicesReturnsPositive requires an active IB P2P device"
      fi
      if [[ "${FLAGCX_P2P_TRANSPORT:-ib}" == "accl" ]]; then
        p2p_mpi_env="-x FLAGCX_P2P_TRANSPORT=accl"
      fi
      if [[ "$FLAGCX_CI_P2P_LABEL" != legacy ]] ||
         flagcx_ci_phase_supported p2p-legacy-unit; then
        FLAGCX_P2P_QPS_PER_CONN=2 FLAGCX_IB_QPS_PER_CONNECTION=2 \
          FLAGCX_USE_HETERO_COMM=1 FLAGCX_MEM_ENABLE=1 FLAGCX_VMM_ENABLE=0 \
          FLAGCX_CI_TEST_LABEL="p2p ${FLAGCX_CI_P2P_LABEL}-engine unit tests" \
          "$TEST_RUNNER" make -C "$suite_dir" run-unit "${args[@]}" || \
          record_phase_failure unit_status
      fi
      if flagcx_ci_phase_supported p2p-write-mpi; then
        FLAGCX_P2P_QPS_PER_CONN=2 FLAGCX_IB_QPS_PER_CONNECTION=2 \
          FLAGCX_CI_MPI_LABEL="p2p ${FLAGCX_CI_P2P_LABEL}-engine WRITE MPI tests" \
          make -C "$suite_dir" run-mpi "${args[@]}" \
          MPIRUN="$MPI_RUNNER" \
          MPI_ENV="$p2p_mpi_env" || record_phase_failure mpi_status
      fi
      # Keep the v3 compatibility build isolated from the default v5 library.
      if ((FLAGCX_CI_TEST_BOTH_P2P_ENGINES != 0)); then
        local legacy_project_build="$PROJECT_ROOT/build-p2p-legacy"
        local legacy_test_build="$suite_dir/build-p2p-legacy"
        local -a legacy_project_args=(
          "${FLAGCX_CI_P2P_PROJECT_ARGS[@]}"
          USE_SHARED_P2P_ENGINE=0
          BUILDDIR="$legacy_project_build"
        )
        local -a legacy_test_args=(
          "${FLAGCX_CI_P2P_TEST_ARGS[@]}"
          USE_SHARED_P2P_ENGINE=0
          BUILDDIR="$legacy_test_build"
          FLAGCX_LIB="$legacy_project_build/lib"
        )

        flagcx_ci_run build make -C "$PROJECT_ROOT" --jobs="$(nproc)" \
          "${legacy_project_args[@]}" || record_phase_failure legacy_status
        if ((legacy_status == 0)); then
          flagcx_ci_run build-tests make -C "$suite_dir" --jobs="$(nproc)" \
            "${legacy_test_args[@]}" || record_phase_failure legacy_status
        fi
        if ((legacy_status == 0)); then
          legacy_built=1
          if flagcx_ci_phase_supported p2p-legacy-unit; then
            LD_LIBRARY_PATH="$legacy_project_build/lib:$LD_LIBRARY_PATH" \
              FLAGCX_P2P_QPS_PER_CONN=2 FLAGCX_IB_QPS_PER_CONNECTION=2 \
              FLAGCX_USE_HETERO_COMM=1 FLAGCX_MEM_ENABLE=1 \
              FLAGCX_VMM_ENABLE=0 \
              FLAGCX_CI_TEST_LABEL="p2p legacy-engine unit tests" \
              "$TEST_RUNNER" make -C "$suite_dir" run-unit \
                "${legacy_test_args[@]}" || record_phase_failure legacy_status
          fi
        fi
        if ((legacy_built != 0)) && flagcx_ci_phase_supported p2p-write-mpi; then
          LD_LIBRARY_PATH="$legacy_project_build/lib:$LD_LIBRARY_PATH" \
            FLAGCX_P2P_QPS_PER_CONN=2 FLAGCX_IB_QPS_PER_CONNECTION=2 \
            FLAGCX_CI_MPI_LABEL="p2p legacy-engine WRITE MPI tests" \
            make -C "$suite_dir" run-mpi \
              "${legacy_test_args[@]}" MPIRUN="$MPI_RUNNER" \
              MPI_ENV="$p2p_mpi_env" || record_phase_failure legacy_mpi_status
        fi
      fi

      local perf_status=0 legacy_perf_status=0
      if [[ "${FLAGCX_CI_COVERAGE:-0}" != 1 ]]; then
        if [[ "${FLAGCX_CI_HAS_RDMA:-1}" != 1 ]]; then
          flagcx_ci_report_skipped_suite "perf_p2p_engine" "No active RDMA HCA"
        elif flagcx_ci_phase_supported p2p-engine-perf; then
          local primary_build=build legacy_build=build-p2p-legacy
          if [[ "${FLAGCX_CI_P2P_HOST_COMPARE:-0}" == 1 && "$legacy_built" == 1 ]]; then
            # Leave both unit builds intact. Never mix an optimized library
            # with a unit build or silently time stale binaries after failure.
            flagcx_ci_run build make -C "$PROJECT_ROOT" --jobs="$(nproc)" \
              "${FLAGCX_CI_P2P_PROJECT_ARGS[@]}" BUILDDIR="$PROJECT_ROOT/build" \
              p2p-host-compare || return $?
            primary_build=build/p2p-compare/shared
            legacy_build=build/p2p-compare/legacy
          fi
          flagcx_ci_run_p2p_perf "$FLAGCX_CI_P2P_LABEL" "$primary_build" || record_phase_failure perf_status
          if ((legacy_built)); then
            flagcx_ci_run_p2p_perf legacy "$legacy_build" || record_phase_failure legacy_perf_status
          fi
        fi
      fi

      if ((unit_status != 0 || mpi_status != 0 || legacy_status != 0 ||
           legacy_mpi_status != 0 || perf_status != 0 || legacy_perf_status != 0)); then
        echo "P2P failures: unit=$unit_status MPI_WRITE=$mpi_status legacy=$legacy_status legacy_MPI_WRITE=$legacy_mpi_status perf=$perf_status legacy_perf=$legacy_perf_status" >&2
        return 1
      fi
      ;;
    rma)
      local unit_status=0
      local ipc_status=0
      local network_status=0
      local visibility_status=0
      local rma_platform_name ipc_xml_dir=""
      rma_platform_name=$(basename "$SET_ENV_SCRIPT" .sh)
      if [[ "$rma_platform_name" == iluvatar ]]; then
        ipc_xml_dir=$(mktemp -d "$suite_dir/build/rma-pr2.XXXXXX")
      elif [[ "$rma_platform_name" == mthreads ]]; then
        ipc_xml_dir=$(mktemp -d "$suite_dir/build/rma-ipc-required.XXXXXX")
      fi
      FLAGCX_CI_TEST_LABEL="rma unit tests" \
        "$TEST_RUNNER" make -C "$suite_dir" run-unit "${args[@]}" || record_phase_failure unit_status
      if ! flagcx_ci_phase_supported rma-mpi; then
        return "$unit_status"
      fi
      # Keep these as separate invocations so each transport has its own
      # timeout. Collect both statuses so a failure in one path cannot prevent
      # the other path from running and producing a useful result.
      if flagcx_ci_phase_supported rma-ipc-mpi; then
        # This invocation passes a CLI filter, which overrides GTEST_FILTER.
        # Merge platform exclusions here as well as in the unit-test env.
        local ipc_filter=${FLAGCX_CI_RMA_IPC_FILTER:-RmaTest.IpcResolvedPeerPointerSupportsDirectCopy:RmaTest.IpcPutWithoutNetworkMr:RmaTest.GetAsyncOffsets:RmaTest.IpcGetSameStreamCompletion:RmaTest.PutSignalSmall:RmaTest.PutSignalLarge:RmaTest.SignalOnlyNoData:RmaTest.MultipleSignals}
        local ipc_exclude
        ipc_exclude=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" gtest rma)
        if [[ -n "$ipc_exclude" ]]; then
          if [[ "$ipc_filter" == *-* ]]; then
            ipc_filter+=":$ipc_exclude"
          else
            ipc_filter+="-$ipc_exclude"
          fi
          echo "Applying configured RMA IPC exclusions: $ipc_exclude"
        fi
        FLAGCX_CI_MPI_LABEL="rma IPC MPI tests" \
          make -C "$suite_dir" run-mpi-ipc "${args[@]}" \
          MPIRUN="$MPI_RUNNER" \
          IPC_XML_DIR="$ipc_xml_dir" \
          IPC_FILTER="$ipc_filter" || record_phase_failure ipc_status
      fi
      if ((ipc_status == 0)) && [[ "$rma_platform_name" == iluvatar ]]; then
        python3 "$PROJECT_ROOT/.github/scripts/ci/check_required_gtests.py" \
          --case RmaTest.GetAsyncOffsets \
          --case RmaTest.IpcGetSameStreamCompletion \
          "$ipc_xml_dir/rank-0.xml" "$ipc_xml_dir/rank-1.xml" || ipc_status=$?
      fi
      if ((ipc_status == 0)) && [[ "$rma_platform_name" == mthreads ]] &&
         flagcx_ci_phase_supported rma-ipc-mpi; then
        python3 "$PROJECT_ROOT/.github/scripts/ci/check_required_gtests.py" \
          --case RmaTest.GetAsyncOffsets \
          --case RmaTest.IpcGetSameStreamCompletion \
          --case RmaTest.IpcResolvedPeerPointerSupportsDirectCopy \
          --case RmaTest.IpcPutWithoutNetworkMr \
          "$ipc_xml_dir/rank-0.xml" "$ipc_xml_dir/rank-1.xml" || ipc_status=$?
      fi
      local rma_network_reason
      rma_network_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
        phase rma rma-network)
      if [[ -n "$rma_network_reason" ]]; then
        flagcx_ci_report_skipped_suite "rma network MPI and GDR visibility tests" \
          "$rma_network_reason"
      elif flagcx_ci_require_rdma "$SUITE"; then
        FLAGCX_CI_MPI_LABEL="rma network MPI tests" \
          make -C "$suite_dir" run-mpi-net "${args[@]}" \
          MPIRUN="$MPI_RUNNER" || record_phase_failure network_status

        # Visibility conformance is deliberately a separate process from the
        # general RMA suite: requirement overrides and VMM route selection are
        # cached once, and each case must exercise one unambiguous policy.
        local platform_name visibility_filter base_rma_platform_env
        local run_visibility=1
        local expected_read=success expected_write=success
        local expected_read_required=1 expected_write_required=
        platform_name=$(basename "$SET_ENV_SCRIPT" .sh)
        visibility_filter="RmaTest.DirectConsumerReadVisibility:RmaTest.DirectConsumerWriteVisibility"
        base_rma_platform_env="${RMA_PLATFORM_ENV:-}"
        local visibility_skip_reason
        visibility_skip_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
          phase rma gdr-visibility)
        case "$platform_name" in
          iluvatar)
            # IXCUDA now has a local stream wait but has not established the
            # stronger remote-payload acquire guarantee. Keep the READ data
            # check and require the public WRITE wait to reject that request.
            expected_read_required=0
            expected_write_required=1
            expected_write=unsupported
            ;;
          metax)
            # MACA can complete GET visibility through the provider flush, but
            # its stream wait cannot acquire incoming remote WRITEs yet.
            expected_write=unsupported
            expected_write_required=1
            ;;
          hygon)
            # DU uses the existing RMA correctness tests. No separate device
            # consumer kernel is built for this platform.
            ;;
          mthreads)
            # The MUSA adaptor requires an acquire for both NIC-written data
            # consumed by the GPU and GPU-written data consumed by the NIC.
            expected_read_required=1
            expected_write_required=1
            expected_write=unsupported
            ;;
          ascend)
            # The existing immediate-consumer cases are deliberately outside
            # this Ascend RMA/SymMem change. IPC and NET correctness still run.
            echo "Ascend RMA scope: running existing IPC and NET cases without the CUDA immediate-consumer conformance cases"
            ;;
          enflame)
            # Enflame has no device consumer kernel in its current TOPS image.
            # Keep RMA IPC and network correctness coverage while skipping the
            # optional GDR visibility consumer invocation below.
            ;;
          ppu)
            # BAREX intentionally retains a temporary no-op/NONE policy. The
            # READ consumer runs; WRITE records a capability note if BAREX
            # cannot send a one-sided signal. Forced READ checks fail-close.
            expected_read_required=0
            expected_write_required=0
            ;;
          cuda)
            # READ stays required. WRITE is resolved from compute capability
            # and GPU/NIC/CPU topology, so do not hard-code a pre-Hopper bit.
            ;;
          *)
            if [[ -z "$visibility_skip_reason" ]]; then
              echo "Unsupported visibility conformance platform: $platform_name" >&2
              visibility_status=1
            fi
            ;;
        esac

        local -a visibility_common_env=()
        if [[ -n "$visibility_skip_reason" ]]; then
          run_visibility=0
          echo "Skipping $platform_name GDR visibility conformance: $visibility_skip_reason"
        fi
        if ((run_visibility == 0)); then
          :
        else
        visibility_common_env=(
          -x FLAGCX_CI_GDR_VISIBILITY_RUN=1
          -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_READ="$expected_read"
          -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_WRITE="$expected_write"
          -x FLAGCX_CI_EXPECT_GDR_READ_REQUIRED="$expected_read_required"
          -x FLAGCX_CI_EXPECT_VMM_MR_ROUTE=va
        )
        if [[ -n "$expected_write_required" ]]; then
          visibility_common_env+=(
            -x FLAGCX_CI_EXPECT_GDR_WRITE_REQUIRED="$expected_write_required"
          )
        fi
        if ((run_visibility != 0)) &&
           [[ "$platform_name" != "hygon" && "$platform_name" != "ascend" &&
              ( "$platform_name" != "enflame" ||
                "${FLAGCX_CI_RMA_GDR_VISIBILITY_CONSUMER_SUPPORTED:-1}" == 1 ) ]]; then
          local visibility_xml_dir=""
          if [[ "$platform_name" == mthreads ]]; then
            visibility_xml_dir=$(mktemp -d "$suite_dir/build/rma-visibility-required.XXXXXX")
          fi
          FLAGCX_CI_REQUIRE_GTEST_PASS=1 \
            FLAGCX_CI_MPI_LABEL="rma GDR visibility ordinary" \
            make -C "$suite_dir" run-mpi-net "${args[@]}" \
            MPIRUN="$MPI_RUNNER" NET_FILTER="$visibility_filter" \
            NET_XML_DIR="$visibility_xml_dir" \
            RMA_VMM_ENABLE=0 \
            RMA_PLATFORM_ENV="$base_rma_platform_env ${visibility_common_env[*]} -x FLAGCX_DMABUF_ENABLE=0" || \
            record_phase_failure visibility_status
          if ((visibility_status == 0)) && [[ "$platform_name" == mthreads ]]; then
            python3 "$PROJECT_ROOT/.github/scripts/ci/check_required_gtests.py" \
              --case RmaTest.DirectConsumerReadVisibility \
              --case RmaTest.DirectConsumerWriteVisibility \
              "$visibility_xml_dir/rank-0.xml" "$visibility_xml_dir/rank-1.xml" || visibility_status=$?
          fi
        fi

        if ((run_visibility != 0)) && [[ "$platform_name" == "cuda" ]]; then
          # CUDA validates a VMM route when available. Some runners cannot
          # export DMA-BUF even though VA registration works; the fixture
          # records a capability note and skips that route on those machines.
          local route
          for route in va dmabuf; do
            local dmabuf_enabled=0
            if [[ "$route" == "dmabuf" ]]; then dmabuf_enabled=1; fi
            local expected_route="$route"
            if [[ "$route" == "dmabuf" ]]; then expected_route=auto; fi
            local -a cuda_vmm_env=(
              -x FLAGCX_CI_GDR_VISIBILITY_RUN=1
              -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_SETUP=success_or_unsupported
              -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_READ=success
              -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_WRITE=success
              -x FLAGCX_CI_EXPECT_GDR_READ_REQUIRED=1
              # VMM route does not alter visibility policy; CUDA WRITE remains
              # topology-derived here just as it is for ordinary allocations.
              -x FLAGCX_CI_EXPECT_VMM_MR_ROUTE="$expected_route"
              -x FLAGCX_DMABUF_ENABLE="$dmabuf_enabled"
            )
            FLAGCX_CI_MPI_LABEL="rma GDR visibility VMM $route" \
              make -C "$suite_dir" run-mpi-net "${args[@]}" \
              MPIRUN="$MPI_RUNNER" NET_FILTER="$visibility_filter" \
              RMA_VMM_ENABLE=1 \
              RMA_PLATFORM_ENV="$base_rma_platform_env ${cuda_vmm_env[*]}" || \
              record_phase_failure visibility_status
          done
        elif ((run_visibility != 0)) && [[ "$platform_name" == "hygon" ]]; then
          # SHCA VMM VA must fail closed. If DMA-BUF is available, GetSmall
          # checks its data path; otherwise the fixture records a capability
          # note. DU has no separate consumer kernel in this test suite.
          local route setup_expectation
          for route in va dmabuf; do
            local dmabuf_enabled=0
            if [[ "$route" == "dmabuf" ]]; then dmabuf_enabled=1; fi
            if [[ "$route" == "va" ]]; then
              setup_expectation=unsupported
            else
              setup_expectation=success_or_unsupported
            fi
            local -a hygon_vmm_env=(
              -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_SETUP="$setup_expectation"
              -x FLAGCX_DMABUF_ENABLE="$dmabuf_enabled"
              -x FLAGCX_IB_TIMEOUT=14
              -x FLAGCX_IB_RETRY_CNT=1
            )
            FLAGCX_CI_MPI_LABEL="rma Hygon VMM route $route" \
              make -C "$suite_dir" run-mpi-net "${args[@]}" \
              MPIRUN="$MPI_RUNNER" NET_FILTER="RmaTest.GetSmall" \
              RMA_VMM_ENABLE=1 \
              RMA_PLATFORM_ENV="$base_rma_platform_env ${hygon_vmm_env[*]}" || \
              record_phase_failure visibility_status
          done
        elif ((run_visibility != 0)) && [[ "$platform_name" == "ppu" ]]; then
          # Forcing READ turns the temporary NONE policy into a hard contract.
          # BAREX has no real READ flush capability, so completion must fail
          # closed before a consumer kernel is launched.
          local -a ppu_forced_read_env=(
            -x FLAGCX_CI_GDR_VISIBILITY_RUN=1
            -x FLAGCX_DEBUG=TRACE
            # The unsupported flush is discovered asynchronously by the RMA
            # proxy, so WaitCounter exposes its terminal flag as RemoteError.
            -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_READ=remote_error
            -x FLAGCX_CI_GDR_VISIBILITY_EXPECT_WRITE=success
            -x FLAGCX_CI_EXPECT_GDR_READ_REQUIRED=1
            -x FLAGCX_CI_EXPECT_GDR_WRITE_REQUIRED=0
            -x FLAGCX_CI_EXPECT_VMM_MR_ROUTE=va
            -x FLAGCX_GDR_READ_REQUIRES_FLUSH=1
          )
          FLAGCX_CI_MPI_LABEL="rma GDR visibility forced unsupported READ" \
            make -C "$suite_dir" run-mpi-net "${args[@]}" \
            MPIRUN="$MPI_RUNNER" \
            NET_FILTER="RmaTest.DirectConsumerReadVisibility" \
            RMA_VMM_ENABLE=0 \
            RMA_PLATFORM_ENV="$base_rma_platform_env ${ppu_forced_read_env[*]}" || \
            record_phase_failure visibility_status
        fi
        fi
      else
        network_status=$?
      fi
      if ((unit_status != 0 || ipc_status != 0 || network_status != 0 || visibility_status != 0)); then
        echo "RMA failures: unit=$unit_status IPC=$ipc_status network=$network_status visibility=$visibility_status" >&2
        return 1
      fi
      ;;
    runner)
      : "${FLAGCX_CI_RUNNER_NP:?The platform set_env script must define FLAGCX_CI_RUNNER_NP}"
      local platform_name
      local unit_status=0 default_status=0 hybrid_status=0 net_status=0 stripe_status=0 pxn_status=0
      local p2p_1m_status=0 net_1m_status=0
      local runner_platform_filter="${FLAGCX_CI_RUNNER_MPI_FILTER:-}"
      local runner_mpi_runner="${RUNNER_MPI_RUNNER:-$MPI_RUNNER}"
      local -a runner_net_platform_env=()
      local -a runner_filter_args=()
      platform_name=$(basename "$SET_ENV_SCRIPT" .sh)
      if [[ -n "$runner_platform_filter" ]]; then
        runner_platform_filter="${runner_platform_filter#--gtest_filter=}"
        # A command-line filter overrides GTEST_FILTER. Preserve its exclusions,
        # including CoverageSupplemental.*, when applying a platform filter.
        if [[ "${GTEST_FILTER:-*}" == *-* ]]; then
          if [[ "$runner_platform_filter" == *-* ]]; then
            runner_platform_filter+=":${GTEST_FILTER#*-}"
          else
            runner_platform_filter+="-${GTEST_FILTER#*-}"
          fi
        fi
        runner_filter_args=("--gtest_filter=$runner_platform_filter")
        echo "Runner MPI platform filter: $runner_platform_filter"
      fi
      if [[ "$platform_name" == ascend ]]; then
        runner_mpi_runner="$PROJECT_ROOT/.github/scripts/ci/run_ascend_runner_mpi.sh"
      elif [[ "$platform_name" == iluvatar ]]; then
        runner_mpi_runner="$PROJECT_ROOT/.github/scripts/ci/run_iluvatar_runner_mpi.sh"
        export FLAGCX_CI_INSTALL_GDB=1
      fi
      if [[ "$platform_name" == "hygon" ]]; then
        # A broken SHCA route otherwise consumes the default RC retry budget
        # for several minutes before the completion reports RETRY_EXC_ERR.
        runner_net_platform_env+=(
          -x FLAGCX_IB_TIMEOUT=14
          -x FLAGCX_IB_RETRY_CNT=1
        )
      fi
      FLAGCX_CI_TEST_LABEL="runner unit tests" \
        "$TEST_RUNNER" make -C "$suite_dir" run-unit "${args[@]}" || record_phase_failure unit_status
      if ! flagcx_ci_phase_supported runner-mpi; then
        return "$unit_status"
      fi
      cd "$suite_dir"
      FLAGCX_CI_MPI_LABEL="runner default" \
        "$runner_mpi_runner" -np "$FLAGCX_CI_RUNNER_NP" --allow-run-as-root \
        -x FLAGCX_CI_EXPECT_RUNNER_MODE=HOMO \
        ./build/bin/runner_mpi_tests "${runner_filter_args[@]}" || record_phase_failure default_status
      if flagcx_ci_phase_supported runner-heterogeneous; then
        if [[ "${FLAGCX_CI_SKIP_RUNNER_HYBRID:-0}" == "1" ]]; then
          echo "Skipping runner heterogeneous: platform capability flag FLAGCX_CI_SKIP_RUNNER_HYBRID=1"
        else
        FLAGCX_CI_MPI_LABEL="runner heterogeneous" \
          "$runner_mpi_runner" -np "$FLAGCX_CI_RUNNER_NP" --allow-run-as-root \
          -x FLAGCX_MEM_ENABLE=1 \
          -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
          -x FLAGCX_P2P_DISABLE=0 \
          -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID \
          -x FLAGCX_CI_EXPECT_PEER_TRANSPORT=P2P \
          ./build/bin/runner_mpi_tests "${runner_filter_args[@]}" || record_phase_failure hybrid_status
        fi
      fi
      if [[ "${FLAGCX_CI_HAS_RDMA:-1}" == "1" ]]; then
        FLAGCX_CI_MPI_LABEL="runner forced NET" \
          "$runner_mpi_runner" -np "$FLAGCX_CI_RUNNER_NP" --allow-run-as-root \
          -x FLAGCX_MEM_ENABLE=1 \
          -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
          -x FLAGCX_P2P_DISABLE=1 \
          -x FLAGCX_PXN_DISABLE=1 \
          -x FLAGCX_VMM_ENABLE=0 \
          -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID \
          -x FLAGCX_CI_EXPECT_PEER_TRANSPORT=NET \
          -x FLAGCX_CI_EXPECT_NET_ADAPTOR=IB \
          -x FLAGCX_IB_QPS_PER_CONNECTION=2 \
          -x FLAGCX_IB_SPLIT_DATA_ON_QPS=0 \
          -x FLAGCX_IBUC_SPLIT_DATA_ON_QPS=0 \
          -x FLAGCX_CI_EXPECT_COLL_MULTICHANNEL=1 \
          -x FLAGCX_CI_EXPECT_PXN=0 \
          "${runner_net_platform_env[@]}" \
          ./build/bin/runner_mpi_tests "${runner_filter_args[@]}" || record_phase_failure net_status
      else
        echo "Skipping runner forced NET: FLAGCX_CI_HAS_RDMA=0 (no RDMA device available)"
      fi
      if [[ "$platform_name" == iluvatar ]]; then
        FLAGCX_CI_MPI_LABEL="runner heterogeneous SendRecv 1 MiB" \
          "$runner_mpi_runner" -np "$FLAGCX_CI_RUNNER_NP" --allow-run-as-root \
          -x FLAGCX_MEM_ENABLE=1 \
          -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
          -x FLAGCX_P2P_DISABLE=0 \
          -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID \
          -x FLAGCX_CI_EXPECT_PEER_TRANSPORT=P2P \
          -x FLAGCX_CI_RUNNER_BYTES=1048576 \
          ./build/bin/runner_mpi_tests \
          --gtest_filter=FlagCXCollTest.SendRecv || record_phase_failure p2p_1m_status
        if [[ "${FLAGCX_CI_HAS_RDMA:-1}" == "1" ]]; then
          FLAGCX_CI_MPI_LABEL="runner forced NET SendRecv 1 MiB" \
            "$runner_mpi_runner" -np "$FLAGCX_CI_RUNNER_NP" --allow-run-as-root \
            -x FLAGCX_MEM_ENABLE=1 \
            -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
            -x FLAGCX_P2P_DISABLE=1 \
            -x FLAGCX_PXN_DISABLE=1 \
            -x FLAGCX_VMM_ENABLE=0 \
            -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID \
            -x FLAGCX_CI_EXPECT_PEER_TRANSPORT=NET \
            -x FLAGCX_CI_EXPECT_NET_ADAPTOR=IB \
            -x FLAGCX_IB_QPS_PER_CONNECTION=2 \
            -x FLAGCX_IB_SPLIT_DATA_ON_QPS=0 \
            -x FLAGCX_IBUC_SPLIT_DATA_ON_QPS=0 \
            -x FLAGCX_CI_EXPECT_COLL_MULTICHANNEL=1 \
            -x FLAGCX_CI_EXPECT_PXN=0 \
            -x FLAGCX_CI_RUNNER_BYTES=1048576 \
            "${runner_net_platform_env[@]}" \
            ./build/bin/runner_mpi_tests \
            --gtest_filter=FlagCXCollTest.SendRecv || record_phase_failure net_1m_status
        fi
      fi
      if [[ "${FLAGCX_CI_HAS_RDMA:-1}" == "1" ]]; then
        FLAGCX_CI_MPI_LABEL="runner forced NET multi-QP striping" \
          "$runner_mpi_runner" -np "$FLAGCX_CI_RUNNER_NP" --allow-run-as-root \
          -x FLAGCX_MEM_ENABLE=1 \
          -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
          -x FLAGCX_P2P_DISABLE=1 \
          -x FLAGCX_PXN_DISABLE=1 \
          -x FLAGCX_VMM_ENABLE=0 \
          -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID \
          -x FLAGCX_CI_EXPECT_NET_ADAPTOR=IB \
          -x FLAGCX_IB_QPS_PER_CONNECTION=2 \
          -x FLAGCX_IB_SPLIT_DATA_ON_QPS=1 \
          -x FLAGCX_IBUC_SPLIT_DATA_ON_QPS=1 \
          -x FLAGCX_CI_EXPECT_COLL_MULTICHANNEL=1 \
          -x FLAGCX_CI_EXPECT_COLL_QP_STRIPING=1 \
          -x FLAGCX_CI_EXPECT_PXN=0 \
          -x FLAGCX_CI_RUNNER_BYTES=67108864 \
          "${runner_net_platform_env[@]}" \
          ./build/bin/runner_mpi_tests \
          --gtest_filter=FlagCXCollTest.AlltoAll:FlagCXCollTest.FinalizeThenDestroy || record_phase_failure stripe_status
      else
        echo "Skipping runner forced NET multi-QP striping: FLAGCX_CI_HAS_RDMA=0 (no RDMA device available)"
      fi
      if [[ "${FLAGCX_CI_HAS_RDMA:-1}" == "1" && "${FLAGCX_CI_ENABLE_PXN:-1}" == "1" ]]; then
        local -a pxn_platform_env=()
        local -a pxn_launcher=(env)
        if [[ -n "${FLAGCX_CI_PXN_HCAS:-}" ]]; then
          # Use the platform's PXN HCA selection for the launcher and ranks.
          pxn_launcher+=(FLAGCX_IB_HCA="$FLAGCX_CI_PXN_HCAS")
          pxn_platform_env+=(
            -x FLAGCX_IB_HCA="$FLAGCX_CI_PXN_HCAS"
          )
        fi
        if [[ -n "${FLAGCX_CI_PXN_VISIBLE_DEVICES:-}" ]]; then
          local pxn_visible_devices_var=CUDA_VISIBLE_DEVICES
          if [[ "$platform_name" == "metax" ]]; then
            pxn_visible_devices_var=MACA_VISIBLE_DEVICES
          elif [[ "$platform_name" == "mthreads" ]]; then
            pxn_visible_devices_var=MUSA_VISIBLE_DEVICES
          elif [[ "$platform_name" == "hygon" ]]; then
            pxn_visible_devices_var=HIP_VISIBLE_DEVICES
          elif [[ "$platform_name" == "ascend" ]]; then
            pxn_visible_devices_var=ASCEND_RT_VISIBLE_DEVICES
          fi
          pxn_launcher+=("$pxn_visible_devices_var=$FLAGCX_CI_PXN_VISIBLE_DEVICES")
          pxn_platform_env+=(
            -x "$pxn_visible_devices_var=$FLAGCX_CI_PXN_VISIBLE_DEVICES"
          )
        fi
        FLAGCX_CI_MPI_LABEL="runner $platform_name PXN four-rank" \
          "${pxn_launcher[@]}" "$runner_mpi_runner" -np "$FLAGCX_CI_RUNNER_NP" --allow-run-as-root \
          -x FLAGCX_MEM_ENABLE=1 \
          -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
          -x FLAGCX_P2P_DISABLE=1 \
          -x FLAGCX_PXN_DISABLE=0 \
          -x FLAGCX_CI_PXN_RANKS_PER_NODE="$FLAGCX_CI_NODE_NP" \
          -x FLAGCX_VMM_ENABLE=0 \
          -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID \
          -x FLAGCX_CI_EXPECT_PEER_TRANSPORT=NET \
          -x FLAGCX_CI_EXPECT_NET_ADAPTOR=IB \
          -x FLAGCX_CI_EXPECT_PXN=1 \
          "${pxn_platform_env[@]}" \
          "${runner_net_platform_env[@]}" \
          ./build/bin/runner_mpi_tests \
          --gtest_filter=FlagCXCollTest.SendRecv:FlagCXCollTest.AllReduce:FlagCXCollTest.AlltoAll:FlagCXCollTest.FinalizeThenDestroy || record_phase_failure pxn_status
      elif [[ "${FLAGCX_CI_HAS_RDMA:-1}" != "1" && "${FLAGCX_CI_ENABLE_PXN:-1}" == "1" ]]; then
        echo "Skipping runner PXN: FLAGCX_CI_HAS_RDMA=0 (no RDMA device available)"
      fi
      if ((unit_status != 0 || default_status != 0 || hybrid_status != 0 ||
           net_status != 0 || p2p_1m_status != 0 || net_1m_status != 0 ||
           stripe_status != 0 || pxn_status != 0)); then
        echo "Runner failures: unit=$unit_status default=$default_status hybrid=$hybrid_status NET=$net_status P2P_1MiB=$p2p_1m_status NET_1MiB=$net_1m_status striping=$stripe_status PXN=$pxn_status" >&2
        return 1
      fi
      ;;
    symmem)
      if ! flagcx_ci_phase_supported symmem-mpi; then
        FLAGCX_CI_TEST_LABEL="symmem unit tests" \
          "$TEST_RUNNER" "$suite_dir/build/bin/symmem_unit_tests"
        return
      fi
      local symmem_status=0
      bash "$PROJECT_ROOT/test/script/symmem_test.sh" || record_phase_failure symmem_status
      : "${FLAGCX_CI_SYMMEM_NODE_NP:=2}"
      declare -p FLAGCX_CI_NODE1_MPI_ARGS >/dev/null 2>&1 || {
        echo "symmem NET tests require FLAGCX_CI_NODE1_MPI_ARGS" >&2
        return 1
      }
      declare -p FLAGCX_CI_NODE2_MPI_ARGS >/dev/null 2>&1 || {
        echo "symmem NET tests require FLAGCX_CI_NODE2_MPI_ARGS" >&2
        return 1
      }
      local platform_name expected_adaptor
      local symmem_dmabuf_enable=${FLAGCX_DMABUF_ENABLE:-1}
      local symmem_run_vmm_net_data=1
      local symmem_run_vmm_local=1
      local -a symmem_common_env symmem_platform_env
      platform_name=$(basename "$SET_ENV_SCRIPT" .sh)
      expected_adaptor=IB
      symmem_platform_env=()
      if [[ "$platform_name" == "ppu" ]]; then
        expected_adaptor=BAREX
        symmem_platform_env+=( -x FLAGCX_P2P_TRANSPORT=accl )
      fi
      if declare -p FLAGCX_CI_SYMMEM_MPI_ARGS >/dev/null 2>&1; then
        symmem_platform_env+=("${FLAGCX_CI_SYMMEM_MPI_ARGS[@]}")
      fi
      if [[ -n "$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
        phase symmem vmm-net-data)" ]]; then
        symmem_run_vmm_net_data=0
      fi
      if [[ -n "$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
        phase symmem vmm-local-and-remote-without-net)" ]]; then
        symmem_run_vmm_local=0
      fi
      symmem_common_env=(
        -x FLAGCX_USE_HETERO_COMM=1
        -x FLAGCX_CLUSTER_SPLIT_LIST=2
        -x FLAGCX_MEM_ENABLE=1
        -x FLAGCX_IB_DISABLE=0
        -x FLAGCX_P2P_DISABLE=1
        -x FLAGCX_CI_REQUIRE_NET_MR=1
        -x FLAGCX_CI_EXPECT_NET_ADAPTOR="$expected_adaptor"
        -x LD_LIBRARY_PATH
      )
      local symmem_bin="$PROJECT_ROOT/test/unittest/symmem/build/bin/symmem_mpi_tests"
      local symmem_filter="--gtest_filter=SymMemTest.HybridLocalAndRemoteAccess:SymMemTest.RankLocalStatusFailureConvergesDeterministically:SymMemTest.FullMeshRoundFailureConvergesAndRetries:SymMemTest.RankLocalMrFailureDoesNotPublishPartialWindow:SymMemTest.MrRollbackFailureRetainsWindowLeaseUntilRetry:SymMemTest.AsymmetricLocalDeregisterUsesCommonPublishSlot:SymMemTest.PublicRegistrationUsesVmmMrRouting:SymMemTest.VmmLsaMapFailureDoesNotPublishNetworkOnlyWindow:SymMemTest.SegmentedMapFailureDoesNotPublishNetworkOnlyWindow:SymMemTest.DirectGdrVmmPreservesMrRoute:SymMemTest.VmmRollbackFailureConvergesBeforeMrMetadataExchange:SymMemTest.CrossNodeLocalCleanupFailureRetries:SymMemTest.CrossNodeMixedVmmRejectsSymmetricAndRetriesIpc:SymMemTest.CrossNodeMixedMultiSegmentVmmRejectsSymmetricAndRetriesVmm:SymMemTest.SignalRegistrationUsesAllocationProvenance:SymMemTest.RankLocalSignalMrFailurePreservesErrorAndRetries:SymMemTest.RepeatedRegisterDeregister:SymMemTest.LsaWindowsShareArenaAndReuseReleasedOffset:SymMemTest.DuplicateWindowsShareMrUntilLastDeregister:SymMemTest.CommDestroyReleasesLiveWindow:SymMemTest.FinalizeConfirmsImportsBeforeBackingRelease:IpcFinalizeBootstrapTest.*"

      if ((symmem_run_vmm_local != 0)); then
        FLAGCX_CI_MPI_LABEL="symmem remote without NET" \
          "$MPI_RUNNER" --allow-run-as-root \
          -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          -x FLAGCX_USE_HETERO_COMM=1 \
          -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
          -x FLAGCX_MEM_ENABLE=1 \
          -x FLAGCX_VMM_ENABLE=1 \
          -x FLAGCX_CI_REQUIRE_VMM=1 \
          -x FLAGCX_IB_DISABLE=1 \
          -x FLAGCX_P2P_DISABLE=1 \
          -x FLAGCX_CI_REQUIRE_REMOTE_NO_NET=1 \
          -x LD_LIBRARY_PATH \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
          "$symmem_bin" \
          --gtest_filter=SymMemTest.RemotePeersWithoutNetworkDoNotPublishWindow \
          : -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          -x FLAGCX_USE_HETERO_COMM=1 \
          -x FLAGCX_CLUSTER_SPLIT_LIST=2 \
          -x FLAGCX_MEM_ENABLE=1 \
          -x FLAGCX_VMM_ENABLE=1 \
          -x FLAGCX_CI_REQUIRE_VMM=1 \
          -x FLAGCX_IB_DISABLE=1 \
          -x FLAGCX_P2P_DISABLE=1 \
          -x FLAGCX_CI_REQUIRE_REMOTE_NO_NET=1 \
          -x LD_LIBRARY_PATH \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
          "$symmem_bin" \
          --gtest_filter=SymMemTest.RemotePeersWithoutNetworkDoNotPublishWindow || record_phase_failure symmem_status
      else
        local vmm_local_reason
        vmm_local_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
          phase symmem vmm-local-and-remote-without-net)
        echo "Skipping $platform_name VMM-local and remote-without-NET tests: $vmm_local_reason"
      fi

      local local_ipc_net_reason
      local_ipc_net_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
        phase symmem local-ipc-net-fallback)
      if [[ -z "$local_ipc_net_reason" ]]; then
        FLAGCX_CI_MPI_LABEL="symmem local IPC + NET fallback" \
          "$MPI_RUNNER" --allow-run-as-root \
          -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          "${symmem_common_env[@]}" -x FLAGCX_VMM_ENABLE=0 \
          -x FLAGCX_CI_REQUIRE_LOCAL_IPC_NET_FALLBACK=1 \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
          "$symmem_bin" \
          --gtest_filter=SymMemTest.RankLocalIpcFailureUsesNetworkMrFallback:SymMemTest.P2pDisabledLocalWindowAcquiresNetworkMrBeforePublish || record_phase_failure symmem_status
      else
        flagcx_ci_report_skipped_suite "symmem local IPC + NET fallback" \
          "$local_ipc_net_reason"
      fi

      local ipc_net_reason
      ipc_net_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
        phase symmem ipc-net)
      if [[ -z "$ipc_net_reason" ]]; then
        FLAGCX_CI_MPI_LABEL="symmem IPC + NET" \
          "$MPI_RUNNER" --allow-run-as-root \
          -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          "${symmem_common_env[@]}" -x FLAGCX_VMM_ENABLE=0 \
          -x FLAGCX_DMABUF_ENABLE="$symmem_dmabuf_enable" \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
          "$symmem_bin" "$symmem_filter" \
          : -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          "${symmem_common_env[@]}" -x FLAGCX_VMM_ENABLE=0 \
          -x FLAGCX_DMABUF_ENABLE="$symmem_dmabuf_enable" \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
          "$symmem_bin" "$symmem_filter" || record_phase_failure symmem_status
      else
        flagcx_ci_report_skipped_suite "symmem IPC + NET" "$ipc_net_reason"
      fi

      if ((symmem_run_vmm_net_data != 0)); then
        FLAGCX_CI_MPI_LABEL="symmem VMM + NET auto" \
          "$MPI_RUNNER" --allow-run-as-root \
          -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          "${symmem_common_env[@]}" -x FLAGCX_VMM_ENABLE=1 \
          -x FLAGCX_CI_REQUIRE_VMM=1 \
          -x FLAGCX_DMABUF_ENABLE="$symmem_dmabuf_enable" \
          -x FLAGCX_CI_CHECK_SEGMENTED_NET_FALLBACK=1 \
          -x FLAGCX_CI_REQUIRE_MIXED_NODE_VMM=1 \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
          "$symmem_bin" "$symmem_filter" \
          : -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          "${symmem_common_env[@]}" -x FLAGCX_VMM_ENABLE=1 \
          -x FLAGCX_CI_REQUIRE_VMM=1 \
          -x FLAGCX_DMABUF_ENABLE="$symmem_dmabuf_enable" \
          -x FLAGCX_CI_CHECK_SEGMENTED_NET_FALLBACK=1 \
          -x FLAGCX_CI_REQUIRE_MIXED_NODE_VMM=1 \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
          "$symmem_bin" "$symmem_filter" || record_phase_failure symmem_status
      else
        local vmm_net_reason
        vmm_net_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
          phase symmem vmm-net-data)
        echo "Skipping $platform_name VMM + NET data tests: $vmm_net_reason"
      fi

      local -a symmem_route_union_env=()
      if ((symmem_run_vmm_net_data == 0)); then
        symmem_route_union_env+=( -x FLAGCX_CI_ALLOW_VMM_NET_UNSUPPORTED=1 )
      fi
      local route_union_reason
      route_union_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
        phase symmem vmm-net-route-union)
      if [[ -z "$route_union_reason" ]]; then
        FLAGCX_CI_MPI_LABEL="symmem VMM + NET route union" \
          "$MPI_RUNNER" --allow-run-as-root \
          -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          "${symmem_common_env[@]}" -x FLAGCX_VMM_ENABLE=1 \
          -x FLAGCX_CI_REQUIRE_VMM=1 \
          -x FLAGCX_CI_REQUIRE_VMM_ROUTE_UNION=1 \
          -x FLAGCX_DMABUF_ENABLE="$symmem_dmabuf_enable" \
          "${symmem_route_union_env[@]}" \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
          "$symmem_bin" \
          --gtest_filter=SymMemTest.VmmNetRouteCapabilityUnion \
          : -np "$FLAGCX_CI_SYMMEM_NODE_NP" \
          "${symmem_common_env[@]}" -x FLAGCX_VMM_ENABLE=1 \
          -x FLAGCX_CI_REQUIRE_VMM=1 \
          -x FLAGCX_CI_REQUIRE_VMM_ROUTE_UNION=1 \
          -x FLAGCX_DMABUF_ENABLE="$symmem_dmabuf_enable" \
          "${symmem_route_union_env[@]}" \
          "${symmem_platform_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
          "$symmem_bin" \
          --gtest_filter=SymMemTest.VmmNetRouteCapabilityUnion || record_phase_failure symmem_status
      else
        flagcx_ci_report_skipped_suite "symmem VMM + NET route union" \
          "$route_union_reason"
      fi

      if ((symmem_run_vmm_local == 0)); then
        local vmm_local_reason
        vmm_local_reason=$(python3 "$PROJECT_ROOT/.github/scripts/ci/ignore_test.py" \
          phase symmem vmm-local-and-remote-without-net)
        echo "Skipping $platform_name VMM flat-map data tests: ${vmm_local_reason:-VMM is unavailable}"
        return "$symmem_status"
      fi
      return "$symmem_status"
      ;;
    device_api)
      run_device_api
      ;;
    device_api_shmem)
      run_device_api
      ;;
    device_api_host)
      run_device_api_host
      ;;
    device_api_unified_ir)
      run_device_api_unified_ir
      ;;
    device_api_unified_ir_shmem)
      run_device_api_unified_ir_shmem
      ;;
    device_api_traits)
      FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_BUILD_TEST_TIMEOUT" \
      FLAGCX_CI_TEST_LABEL="$platform_from_script device API traits" \
        "$TEST_RUNNER" make -C "$traits_dir" "$traits_target" "${args[@]}"
      ;;
    *)
      echo "Unsupported unit test suite: $SUITE" >&2
      exit 2
      ;;
  esac
}

run_supplemental_unit_tests() {
  [[ "${FLAGCX_CI_COVERAGE:-0}" == 1 ]] || return 0

  local suite_dir="$PROJECT_ROOT/test/unittest/$SUITE"
  local binary
  case "$SUITE" in
    device_api_host)
      binary="$PROJECT_ROOT/test/unittest/device_api/build/bin/test_dev_comm_cleanup"
      ;;
    adaptor|core|p2p|rma|runner|service|symmem)
      binary="$suite_dir/build/bin/${SUITE}_unit_tests"
      ;;
    *)
      return 0
      ;;
  esac

  [[ -x "$binary" ]] || return 0
  local test_list
  if ! test_list=$(timeout 30s "$binary" --gtest_list_tests 2>&1); then
    echo "Could not enumerate GoogleTest cases for $binary" >&2
    return 1
  fi
  if [[ "$test_list" != *CoverageSupplemental* ]]; then
    return 0
  fi

  FLAGCX_CI_TEST_LABEL="$SUITE supplemental white-box tests" \
    "$TEST_RUNNER" "$binary" --gtest_filter='CoverageSupplemental.*'
}

case "$SUITE" in
  adaptor|core|device_api|device_api_shmem|device_api_host|device_api_unified_ir|device_api_unified_ir_shmem|p2p|rma|runner|service|symmem)
    build_googletest
    ;;
  device_api_traits)
    ;;
  *)
    echo "Unsupported unit test suite: $SUITE" >&2
    exit 2
    ;;
esac

if declare -F flagcx_ci_before_build_project >/dev/null; then
  flagcx_ci_before_build_project "$SUITE" "$SET_ENV_SCRIPT"
fi
if [[ "$SUITE" == p2p ]]; then
  flagcx_ci_prepare_p2p_args
fi
build_project
build_suite
flagcx_ci_start_budget FLAGCX_CI_TEST_DEADLINE "$FLAGCX_CI_SUITE_TEST_BUDGET"
flagcx_ci_start_suite
suite_started=1
set +e
(
  set -e
  run_suite
)
suite_status=$?
set -e
flagcx_ci_check_suite
if ((suite_status != 0)); then
  if [[ "$(basename "$SET_ENV_SCRIPT" .sh)" == ascend &&
        "$suite_status" != 130 && "$suite_status" != 143 ]]; then
    bash "$PROJECT_ROOT/.github/scripts/ci/run_ascend_diagnostics.sh" "$SUITE" || \
      echo "Ascend crash diagnostics did not complete; preserving suite exit=$suite_status" >&2
  fi
  exit "$suite_status"
fi
run_supplemental_unit_tests
