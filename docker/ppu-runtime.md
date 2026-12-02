# FlagCX on PPU 2.2.1 runtime

The final stage uses the requested FlagOS runtime 2.3.0 artifact:

    harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.2.1@sha256:ae1efdf687406f859ced6828662e5105f8ce4423283acb7d57000831130d1ff5

Source: BrianPei/FlagCX, branch ppu-runtime, commit
44c8d78b5942579f4b8af1431df2707d34567eea, plus the local
hggcMemcpyAsync probe compatibility fix. No test exclusions were added.

## Dependencies and SDK layout

- PPU SDK, PCCL, PyTorch 2.13.0, OpenMPI, compilers, CMake, PyYAML,
  Ninja and setuptools-scm come from the requested base.
- PCCL 2.2.1 lives under /usr/local/pccl. The image sets CCL_HOME
  accordingly; DEVICE_HOME remains /usr/local/PPU_SDK.
- BAREX headers and libaccl_barex.so.1.5.2 are absent from the new base.
  The Dockerfile imports them from a digest-pinned SDK donor stage.
- The matching libunicm.so is imported with BAREX. The new base's UNICM
  library has a different ABI; mixing it with BAREX 1.5.2 fails the
  PpuPcclLoading.NativeCommBeforeBarexHostMrRegistration regression. The PXN
  runner passed after rerunning on the original four-card CI topology.
- OpenMPI is exposed at the /usr/local/mpi prefix expected by CI.
- pkg-config, libibverbs-dev and libnuma-dev are explicitly ensured by apt.
- GoogleTest is built and installed from the pinned repository submodule.
- The existing PPU PCCL dlopen shim is preloaded, matching the CI setup.

The donor is the previous runtime, pinned at:

    harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.1.0@sha256:35fcbd0c3777f0af1f936fc725a91be76279ea77849d192ea11d6f90c12172bc

Only the BAREX SDK and matching UNICM library are copied from that stage.
The final image keeps the requested PPU 2.2.1 SDK, PCCL and PyTorch.

## Source compatibility

PPU 2.2.1 adds a templated hggcMemcpyAsync overload. The capability probe
now calls the typed interface instead of taking the unresolved function
address. Required HGGC/PCCL interfaces are still compiled and linked;
capabilities are not forced on or silently disabled.

## Build

From /data/flagcx after initializing the submodules:

    git submodule update --init --recursive --jobs 4
    docker build --network=host --progress=plain -f .github/docker/Dockerfile.ppu-runtime --build-arg FLAGCX_REVISION=$(git rev-parse HEAD) --build-arg FLAGCX_VERSION=0.0.0+ppu2.2.1.g44c8d78 --build-arg BUILD_JOBS=16 -t flagcx:ppu-runtime2.2.1-44c8d78-20261202 .

The source tree, native PPU library, PPU kernels and installed Torch plugin
are included. The wheel version identifies a local build, not an upstream
release. The in-image source directory is /workspace/FlagCX.

## Standard CI unit-test validation

The saved controller is .ci-logs/ppu221-runtime/run-unit-suites.sh.
It uses the repository run_hardware_container.sh / run_hardware_workload.sh
entry points, the suite list and ignore_test JSON from .github/configs/ppu.yml,
and the normal CI timeouts and coverage=0 behavior. The local docker shim
only substitutes verified local image availability for a registry pull.

The original PPU CI environment was used for final validation, preserving
the physical PXN topology. Earlier runs with cards 11-14 are separately
recorded; their runner PXN assertion failed because those cards do not provide
the topology expected by the test.

The configured suites are adaptor, core, device_api, device_api_host,
device_api_unified_ir, p2p, rma, runner, service and symmem. The original
P2P case exclusions, legacy P2P phase exclusion, symmem VMM NET data
exclusion, and PPU Device API inter/forced-NET exclusions remain in force.
CoverageSupplemental cases are excluded by standard non-coverage CI.
No performance or separate torch-api CI jobs are included in this run.

Exact image identity, source patch, configuration hashes, test plan and
per-suite logs are saved under .ci-logs/ppu221-runtime/. Nine suites passed
in ci-final/results.txt; runner passed in the follow-up original-topology
rerun, recorded in topology-controller.log and ci-topology-check/results.txt.



## Known limitation

The retained BAREX-compatible UNICM library causes ACCL-lite UNICM ABI diagnostics in the runtime logs. All listed CI unit suites obtained passing results, including runner on its original topology. This does not establish compatibility of every vendor network path. The attempted symbol-isolated build failed its ELF checks and was not published or used as the final image.

## Published CI image

Pushed to Harbor as:

    harbor.baai.ac.cn/flagos-dev/flagcx-thead-ppu2.2.1:2.3.0-20261202-44c8d78

The PPU ci_image is pinned to the same manifest digest:

    sha256:0e8f3b0c9a3184394c56a418a9fd187ac9b0796541ff4fc6c7c6b873836693c9

The pushed reference was pulled again successfully from Harbor. The PPU
configuration now uses this image. The source compatibility adjustment in
tools/probe_hggc_sdk.py must accompany the config and image change.
