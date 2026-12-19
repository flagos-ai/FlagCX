## Build and Installation

### Obtain Source Code

```
git clone https://github.com/flagos-ai/FlagCX.git
cd FlagCX
git submodule update --init --recursive
```

### Installation

**Option A — Pythonic Installation (pip install):**

```shell
pip install . -v --no-build-isolation
```

The version comes from this checkout's git tags, so `setuptools_scm` (>=8)
must be installed: `--no-build-isolation` skips the build requirements. Drop
the flag and pip installs it for you.

![flagcx_pip_install.png](images/flagcx_pip_install.png)

**Device bitcode and headers (optional):**

A wheel that will be an input to a Device API kernel build also carries the device bitcode and the
headers a consumer compiles against. Both are opt-in because building bitcode needs a
compiler and LLVM tools for the target platform. For CUDA:

```shell
FLAGCX_ADAPTOR=nvidia FLAGCX_BITCODE_ARCH=sm_90 \
pip install . -v --no-build-isolation
```

`FLAGCX_BITCODE_ARCH` (`sm_90`, `ivcore11`, `gfx906`, etc.) enables the BC build.
Supported adaptors are `nvidia`, `iluvatar`, `du`, `musa`, `ppu`, `metax`, `enflame`,
`ascend`, and `klx` (KunlunXin). The root Makefile passes its selected adaptor and
CommTraits flags to the BC build. Without this variable, the wheel contains only
the ordinary library. Explicit `COMPILE_KERNEL=0` is incompatible with bitcode builds.

### Choosing a Device API backend

Pass the same `DEVICE_API_BACKEND` to the library, kernel tests, standalone
Device IR builds and Python wheel builds. Omitting it selects `default`,
regardless of the installed CCL version. This option affects Device API
dispatch only. Host collectives keep using the platform's collective library.

| Platform | Additional backends |
| --- | --- |
| NVIDIA | `ccl` with NCCL 2.29 or newer, `shmem` with NVSHMEM |
| PPU | `ccl` with PCCL device headers |
| Enflame | `ccl` with ECCL device headers, required for device kernels and IR |
| Ascend, DU, KunlunXin | `shmem` with ACLSHMEM, DUSHMEM or XSHMEM respectively |
| Other platforms | None |

The following Make options are deprecated. Native builds, tests and
standalone Device IR builds still accept them with a warning during migration.

| Deprecated option | Replacement |
| --- | --- |
| `USE_SHMEM=1` | `DEVICE_API_BACKEND=shmem` |
| `PPU_VENDOR_DEVICE_API=1` on PPU | `DEVICE_API_BACKEND=ccl` |
| `ENFLAME_DEVICE_API=1` on Enflame | `DEVICE_API_BACKEND=ccl` |

A zero value disables that option's backend on the corresponding platform.
Remove zero-valued options when migrating. The default remains `default`.
Conflicting selections, unsupported backends and invalid values stop the build.

`FORCE_DEFAULT_PATH` is deprecated. Replace `FORCE_DEFAULT_PATH=1` with
`DEVICE_API_BACKEND=default`. Setting `FORCE_DEFAULT_PATH=1` conflicts with
`ccl` and `shmem`. Remove `FORCE_DEFAULT_PATH=0` to keep the selected backend.
Empty values and values other than `0` or `1` fail the build.

XPU NetIO requires NVIDIA and the default backend.

Native library and test builds derive `ADAPTOR_FLAG` from the selected
platform. Setting it on the command line or overriding it with `make -e`
stops the build. Standalone Device IR builds accept additional
`ADAPTOR_FLAG` arguments consistent with their platform and backend.

Test builds accept extra definitions through `ADAPTOR_DEFINE` and host-only
definitions through `HOST_ADAPTOR_DEFINE`. The selected platform and backend
remain in effect. Conflicting definitions or attempts to undefine selection
macros stop the build. Host launchers use the SHMEM allocator without
selecting device-only SHMEM traits.

```shell
make USE_PPU=1 DEVICE_API_BACKEND=ccl COMPILE_KERNEL=1
make -C test/unittest/device_api USE_PPU=1 DEVICE_API_BACKEND=ccl COMPILE_KERNEL=1 mpi
```

For Ascend, use the CANN toolkit and its bisheng compiler:

```shell
FLAGCX_ADAPTOR=ascend FLAGCX_BITCODE_ARCH=Ascend910_9382 \
DEVICE_HOME=/usr/local/Ascend/ascend-toolkit/latest \
pip wheel . -v --no-deps --no-build-isolation -w dist
```

The default Ascend backend does not require SHMEM. To select ACLSHMEM, also set
`DEVICE_API_BACKEND=shmem` and `SHMEM_HOME=/path/to/ascend/shmem`; native helpers and IR then use
the same backend and SoC.

For a cann-shmem 1.6.0 wheel missing the UDMA constants header, run
`python3 .github/docker/repair_cann_shmem.py` with the interpreter that
installed the wheel. It checks the installed consumer and restores the
pinned upstream file. A complete development installation also works.
Check the selected tree with `FLAGCX_SHMEM_STRICT=1 SHMEM_HOME=/path/to/shmem
bash .github/scripts/ci/check_shmem.sh` in a configured Ascend environment.

For KunlunXin, provide matching XTDK, XRE and XCCL installations:

```shell
FLAGCX_ADAPTOR=klx DEVICE_API_BACKEND=shmem FLAGCX_BITCODE_ARCH=xpu3 \
XTDK_HOME=/usr/local/xtdk DEVICE_HOME=/usr/local/xpu CCL_HOME=/usr/local/xccl \
pip wheel . -v --no-deps --no-build-isolation -w dist
```

KunlunXin bitcode builds require `DEVICE_API_BACKEND=shmem` because IR requires XSHMEM from
XCCL. An explicit `DEVICE_API_BACKEND=default` is rejected. Ordinary native builds retain their
existing backend default. `DEVICE_BITCODE_ARCH` selects the native and IR
architecture; a conflicting explicit `XPU_ARCH` is rejected. The default XTDK root
is `/usr/local/xtdk` for both build paths. These settings do not certify additional
XPU architectures beyond the toolchain/device being tested.

For Hygon (`FLAGCX_ADAPTOR=du`), `DEVICE_API_BACKEND=default` selects the default backend.
`DEVICE_API_BACKEND=shmem` selects DUSHMEM. Set `SHMEM_HOME` to its SDK root, or let the root
Makefile detect the DTK-bundled install. The IR build uses the same backend and
SDK root as the native library. Only SHMEM builds add the DUSHMEM include path
and package `dushmem_comm_traits.h`; vendor SDK headers/libraries remain external.
Both backends use `libflagcx_device.bc`, rebuilt when the configuration changes.

**DU SHMEM bitcode consumer support is unverified.** The DTK/HIP backend rejects
`DUSHMEM_BUILD_BITCODE_LIBRARY`. FlagCX's hipcc rule emits wrapper IR; it does not
build or embed DUSHMEM's device implementation, supplied by the vendor's
`libdushmem_device.a`. A consumer must resolve the required DUSHMEM device symbols
through a supported final device-link path. Do not assume TLE can consume that
HIP offload archive as LLVM bitcode. Successful hipcc IR emission or a native-only
link does not establish TLE support: validate the actual TLE loading/link path and
run a multi-rank communication smoke test with matching DTK/DUSHMEM versions on
target hardware. This validation requirement applies to the SHMEM backend.

The files land in the package as `flagcx/lib/libflagcx_device.bc` and headers
under `flagcx/include/`. Manifest-relative subdirectories and `.cuh` files are
preserved, including NVIDIA provider/GDA headers and their SDK include aliases.
Ascend also publishes both named core modules:

```text
build/lib/libflagcx_device.vec.bc                  # AIV
build/lib/libflagcx_device.cube.bc                 # AIC
build/lib/libflagcx_device.bc -> libflagcx_device.vec.bc
```

The build-tree default is a relative symlink. Wheels and editable-install payloads
contain both named modules and a regular `libflagcx_device.bc` with identical vec
contents, so installation does not depend on preserving symlinks. The default TLE
path selects vec only; including cube does not imply TLE can load it. Validate the
packaged headers, LLVM compatibility and loader/link path on the target CANN or
XTDK environment before using them with a consumer.

**Device bitcode cache and packaging:**

The root `device_bitcode` target builds the native library and bitcode with the same
backend and an explicit architecture. For example:

```shell
make USE_NVIDIA=1 DEVICE_BITCODE_ARCH=sm_90 device_bitcode
```

For Enflame, `DEVICE_BITCODE_ARCH` also selects the native helper-kernel architecture.
An explicit `TOPSCC_ARCH` list must include that architecture; conflicting targets
fail before compilation. Without a bitcode architecture, ordinary native builds
keep the default `gcu400 gcu410` targets.

A shared configuration signature tracks the platform, architecture, backend, compiler
flags, SDK roots and versions, and compiler/LLVM tool identities. Unchanged configurations
reuse their bitcode; switching configurations in the same build directory, including
A -> B -> A, rebuilds the IR pipeline. Use separate `BUILDDIR` directories for concurrent
builds of different configurations. These Make/POSIX shell cache rules require no Python
interpreter. Native-library configuration also tracks SDK and compiler identity.

Missing final bitcode is restored from retained intermediates. Ascend also repairs a
missing or incorrect default-to-vec symlink, and regenerates both core modules if
either required staging module is missing. Compiler/LLVM outputs and
success records are published only after successful generation and validation, so failed
pipelines retry on the next build. Included headers remain tracked by compiler dependency
files. SDK symlinks are resolved to their actual paths; for an unversioned SDK replaced
in place, change `DEVICE_IR_SDK_REVISION` or use a clean build.

Successful `llvm_ir` builds publish `lib/.flagcx_device_build`, recording configuration
identity and bitcode/header checksums. Root builds bind it to the native `.build-config`.
Wheel packaging uses its existing Python interpreter to verify the requested platform,
architecture, native configuration, consumer headers, and payload checksums, then packages
`flagcx/lib/.flagcx_device_build.json` with SHA-256 checksums alongside the bitcode.
Headers-only builds do not certify a wheel payload. Packaging reads the verified file
list, checks both Ascend modules and the default alias, and removes obsolete optional
payloads when switching platforms or building a plain wheel.

**Option B — C++ library (make):**

```shell
make <backend>=1 -j$(nproc)
```
where `<backend>` is one of:
- `USE_NVIDIA`: NVIDIA GPU support
- `USE_ILUVATAR`: Iluvatar Corex support
- `USE_CAMBRICON`: Cambricon support
- `USE_METAX`: MetaX support
- `USE_MUSA`: Moore Threads support
- `USE_KUNLUNXIN`: Kunlunxin support
- `USE_DU`: Hygon support
- `USE_ASCEND`: Huawei Ascend support
- `USE_AMD`: AMD support
- `USE_TSM`: TsingMicro support
- `USE_ENFLAME`: Enflame support
- `USE_SUNRISE`: Sunrise support
- `USE_PPU`: PPU support
- `USE_GLOO`: GLOO support
- `USE_MPI`: MPI support

Note that Option A also supports `<backend>=1`, allowing users to explicitly specify the backend. Otherwise, it will be selected automatically.

## Tests

### Performance Test

Performance tests are maintained in `test/perf/`, organized by API level:

- **Host API tests** (`test/perf/host_api/`) — high-level collective operations via FlagCX host API
- **Device API tests** (`test/perf/device_api/`) — low-level device kernel benchmarks via FlagCX Device API

#### Host API Performance Test

```shell
cd test/perf/host_api
make [USE_NVIDIA | USE_ILUVATAR | USE_CAMBRICON | USE_METAX | USE_MUSA | USE_KUNLUNXIN | USE_DU | USE_ASCEND | USE_AMD | USE_TSM | USE_ENFLAME | USE_SUNRISE | USE_PPU]=1
cd build/bin
mpirun --allow-run-as-root -np 8 ./perf_allreduce -b 128K -e 4G -f 2
```

#### Device API Performance Test

Device API perf tests require `-R 1` (IPC mode) or `-R 2` (window mode).
The FlagCX library must be built with `COMPILE_KERNEL=1`:

```shell
# Build FlagCX with kernel support (from project root)
make USE_NVIDIA=1 COMPILE_KERNEL=1 -j$(nproc)

cd test/perf/device_api
make USE_NVIDIA=1
cd build/bin

# Intra-node AllReduce (single node, 8 GPUs)
mpirun --allow-run-as-root -np 8 -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 -x FLAGCX_P2P_DISABLE=1 \
  ./perf_allreduce_intranode -b 1M -e 64M -f 2 -R 1

# Inter-node two-sided AlltoAll (multi-node)
mpirun --allow-run-as-root -np 16 -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 -x FLAGCX_P2P_DISABLE=1 \
  ./perf_internode_twosided -b 1M -e 64M -f 2 -R 1

# Inter-node one-sided AlltoAll (requires -R 2)
mpirun --allow-run-as-root -np 16 -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 -x FLAGCX_P2P_DISABLE=1 \
  ./perf_internode_onesided -b 1M -e 64M -f 2 -R 2
```

Note that the default MPI install path is set to `/usr/local/mpi`, you may specify the MPI path with:

```shell
make MPI_HOME=<MPI path>
```

All tests support the same set of arguments:

- Sizes to scan

  * `-b <min>` minimum size in bytes to start with. Default: 1M.
  * `-e <max>` maximum size in bytes to end at. Default: 1G.
  * `-f <increment factor>` multiplication factor between sizes. Default: 2.

- Performance

  * `-w, <warmup iterations >` number of warmup iterations (not timed). Default: 5.
  * `-n, <iterations >` number of iterations. Default: 20.

- Test operation

  * `-R, <0/1/2>` enable local buffer registration on send/recv buffers. Default: 0.
  * `-s, <OCT/DEC/HEX>` specify MPI communication split mode. Default: 0

- Utils

  * `-p, <0/1>` print buffer info. Default: 0.
  * `-h` print help message. Default: disabled.

Registration modes (`-R`):

- `-R 0`: Raw device memory (default). No explicit registration. Not supported by Device API tests.
- `-R 1`: IPC mode — `cudaMalloc` + `flagcxCommRegister`. Works on all NCCL versions.
- `-R 2`: Window mode — `flagcxMemAlloc` + `flagcxCommWindowRegister`. Requires NCCL >= 2.28.

### Device API Correctness Test

Device API correctness tests are maintained in `test/unittest/device_api/`. These tests verify the functional correctness of the Device API primitives.

| Binary | What it tests |
|---|---|
| `test_device_api` | Correctness suite for 10 one-sided Device API kernels (put, get, signal, flush, counter, etc.). |
| `test_device_ir` | IR wrapper layer correctness. |

Build and run:

```shell
# FlagCX must be built with COMPILE_KERNEL=1 (from project root)
make USE_NVIDIA=1 COMPILE_KERNEL=1 -j$(nproc)

cd test/unittest/device_api
make USE_NVIDIA=1
cd build/bin

# Device API correctness test (requires -R 1 or -R 2)
mpirun --allow-run-as-root -np 8 -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 -x FLAGCX_P2P_DISABLE=1 \
  ./test_device_api -b 1M -e 4M -f 2 -R 2

# IR wrapper correctness test
mpirun --allow-run-as-root -np 8 -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 -x FLAGCX_P2P_DISABLE=1 \
  ./test_device_ir -b 1M -e 4M -f 2 -R 2
```

#### SHMEM Device API memory ownership

When FlagCX is built with a SHMEM backend, memory passed to
`flagcxDevMemCreate`, `flagcxCommRegister`, or `flagcxCommWindowRegister` with
the `flagcxMemSHMEM` allocator must be allocated and freed through FlagCX:

```cpp
void *buffer = nullptr;
flagcxMemAlloc(&buffer, bytes, flagcxMemSHMEM);

flagcxDevMem_t devMem = nullptr;
flagcxDevMemCreate(comm, buffer, bytes, nullptr, &devMem);

flagcxDevMemDestroy(comm, devMem);
flagcxMemFree(buffer, flagcxMemSHMEM);
```

Direct `nvshmem_malloc` or `xshmem_malloc` allocations remain valid for their
native runtime APIs, but FlagCX does not have their allocation bounds or
ownership metadata. Passing such a pointer to `flagcxDevMemCreate` is rejected
with `flagcxInvalidUsage`. Existing code that combines a native SHMEM allocation
with a FlagCX Device API memory handle should migrate to the allocation flow
shown above.

### Torch API Test

Torch API tests verify FlagCX's PyTorch custom process group backend (`flagcx`) by running collective communication operations through `torch.distributed`. Test scripts are maintained in `plugin/torch/example/`.

The test script `example.py` supports the following collective operations:

`broadcast`, `reduce`, `allreduce`, `allgather`, `reducescatter`, `sendrecv`, `gather`, `scatter`, `alltoall`, `all` (default)

Use the `-o` / `--op` flag to test a specific operation (e.g., `-o allreduce`). By default, all operations are tested.

#### Single-Node Test

For single-node testing, use `run.sh`:

```shell
cd plugin/torch/example
# Edit run.sh to set environment variables for your hardware platform,
# e.g., CUDA_VISIBLE_DEVICES for NVIDIA GPUs.
./run.sh
```

To enable NCCL debug output:

```shell
./run.sh debug
```

#### Two-Node Heterogeneous Test

For a 2-node heterogeneous communication test, use `run_hetero.sh`. You need to modify and run the script on each machine separately.

On each node, edit `run_hetero.sh` to set:

- `--node_rank`: `0` on the first node, `1` on the second
- `--master_addr`: IP address of node 0
- `--nproc_per_node`: number of devices per node
- `GLOO_SOCKET_IFNAME` / `FLAGCX_SOCKET_IFNAME`: network interface for inter-node communication (e.g., `eth0` or `ibs4` for InfiniBand)
- Hardware-specific environment variables and library paths for each node's platform

Then run the script manually on each machine:

```shell
cd plugin/torch/example
./run_hetero.sh
```

#### Multi-Node Test

For multi-node testing (both homogeneous and heterogeneous), use the `run_torch_test.py` launcher. It reads a hostfile and YAML config, generates a per-node run script, copies it to each host via SCP, and launches it via SSH.

Prerequisites:
- Passwordless SSH access between all nodes
- PyYAML installed (`pip install pyyaml`)

**Step 1** — Configure the hostfile (see `example_hostfile`):

```
# <ip> slots=<n> type=<device_type>
192.168.1.1 slots=8 type=nvidia
192.168.1.2 slots=8 type=nvidia
```

Each line specifies a node's IP, the number of devices (`slots`), and the device type. All nodes must have the same `slots` count. The `type` field must match a key under `envs.device_type_specific` in the YAML config.

**Step 2** — Configure the YAML env config (see `example_torch_env.yaml`):

```yaml
cmds:
  before_start: source /root/miniconda3/bin/activate flagscale-train
test_dir: ./
log_dir: ./torch_logs
testfile: ./example.py
master_port: 8281
master_addr: 192.168.1.1
envs:
  FLAGCX_DEBUG: INFO
  FLAGCX_DEBUG_SUBSYS: ALL
  device_type_specific:
    nvidia:
      CUDA_VISIBLE_DEVICES: 0,1,2,3,4,5,6,7
```

Key fields:
- `cmds.before_start`: shell command to run before the test (e.g., conda environment activation)
- `test_dir`: directory on remote hosts where generated run scripts are placed
- `log_dir`: directory on remote hosts where stdout/stderr logs are written
- `testfile`: path to `example.py` on the remote hosts
- `master_port`: port for distributed rendezvous (must be in range 10000–19999)
- `master_addr`: IP of the master node (defaults to the first host in the hostfile if omitted)
- `envs`: common environment variables for all nodes
- `envs.device_type_specific`: per-device-type environment variables, keyed by the `type` field in the hostfile

**Step 3** — Launch the test:

```shell
cd plugin/torch/example
python run_torch_test.py --hostfile example_hostfile --config example_torch_env.yaml
```

To test a specific collective operation:

```shell
python run_torch_test.py --hostfile example_hostfile --config example_torch_env.yaml --extra-args "--op allreduce"
```

To validate the generated scripts without executing them:

```shell
python run_torch_test.py --hostfile example_hostfile --config example_torch_env.yaml --dry-run
```

Check log files in the configured `log_dir` on each remote host for output.

**Stopping hung processes** — If distributed training hangs, use `stop_torch_test.py` to kill `torchrun` processes across all nodes:

```shell
python stop_torch_test.py --hostfile example_hostfile
```
