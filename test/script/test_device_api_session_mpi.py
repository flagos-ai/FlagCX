"""Execute actual rank-zero reporting blocks through the MPI session checker."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]

# These sessions own no communicator, windows or registered memory.
UNUSED_SESSION_OPERATIONS = r'''
flagcxResult_t flagcxCommFinalize(flagcxComm_t) { std::abort(); }
flagcxResult_t flagcxCommDestroy(flagcxComm_t) { std::abort(); }
flagcxResult_t flagcxDevCommDestroy(flagcxComm_t, flagcxDevComm_t) { std::abort(); }
flagcxResult_t flagcxDevMemDestroy(flagcxComm_t, flagcxDevMem_t) { std::abort(); }
flagcxResult_t flagcxCommWindowDeregister(flagcxComm_t, flagcxWindow_t,
                                         flagcxMemAllocator_t) { std::abort(); }
flagcxResult_t flagcxCommDeregister(flagcxComm_t, void *, flagcxMemAllocator_t) { std::abort(); }
flagcxResult_t flagcxMemFree(void *, flagcxMemAllocator_t) { std::abort(); }
'''


@unittest.skipUnless(shutil.which("g++"), "C++ compiler is required")
class DeviceApiSessionHeaderTest(unittest.TestCase):
    def test_header_declares_its_own_standard_library_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            # C-only MPI and a minimal yield interface must not accidentally
            # supply declarations for initializer_list or free, as some SDKs do.
            (directory / "thread").write_text(
                "#pragma once\nnamespace std { namespace this_thread { "
                "inline void yield() {} } }\n")
            (directory / "mpi.h").write_text('''
#pragma once
typedef int MPI_Comm;
#define MPI_COMM_WORLD 0
#define MPI_COMM_NULL -1
#define MPI_SUCCESS 0
#define MPI_INT 0
#define MPI_MAX 0
int MPI_Initialized(int *);
int MPI_Allreduce(const void *, void *, int, int, int, MPI_Comm);
int MPI_Bcast(void *, int, int, int, MPI_Comm);
int MPI_Comm_rank(MPI_Comm, int *);
int MPI_Comm_free(MPI_Comm *);
int MPI_Finalize();
int MPI_Abort(MPI_Comm, int);
double MPI_Wtime();
''')
            source = directory / "header.cpp"
            source.write_text('#include "device_api_test_session.hpp"\n')
            result = subprocess.run(
                ["g++", "-std=c++17", "-fsyntax-only", "-DFLAGCX_COMM_TRAITS_DEFAULT",
                 f"-I{directory}", f"-I{ROOT / 'test/fixtures'}",
                 f"-I{ROOT / 'flagcx/include'}", f"-I{ROOT / 'flagcx/adaptor/include'}",
                 str(source)], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(shutil.which("mpic++") and shutil.which("mpirun"),
                     "MPI compiler and launcher are required")
class DeviceApiSessionMpiTest(unittest.TestCase):
    def run_inter_mpi(self, source, *flags):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inter.cpp"
            path.write_text(source)
            binary = path.with_suffix("")
            subprocess.run(["mpic++", "-std=c++17", "-DOMPI_SKIP_MPICXX",
                            "-DMPICH_SKIP_MPICXX", "-I", str(ROOT / "test/unittest/device_api"),
                            *flags, str(path), "-o", str(binary)], check=True, timeout=30)
            env = {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1",
                   "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
                   "OMPI_MCA_rmaps_base_oversubscribe": "1"}
            for ranks in (2, 4):
                with self.subTest(ranks=ranks):
                    result = subprocess.run(["mpirun", "-np", str(ranks), str(binary)],
                                            env=env, capture_output=True, text=True,
                                            timeout=15)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_barrier_readback_drains_before_agreement_and_survives_cleanup(self):
        self.run_inter_mpi(r'''
#include "device_api_test_session.hpp"
#include "device_api_barrier.h"
#include <cassert>
#include <cstring>

// Only stream, device results and the handle participate in this session.
flagcxResult_t flagcxDeviceHandleFree(flagcxDeviceHandle_t) { return flagcxSuccess; }
''' + UNUSED_SESSION_OPERATIONS + r'''

struct Readback {
  int data[FLAGCX_DEVICE_CTA_COUNT] = {};
  int *owner, *pending = nullptr;
  flagcxResult_t copy, sync;
  int drains = 0;
};
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  flagcxDeviceHandle device{};
  device.deviceMemcpy = [](void *dst, void *src, size_t n, flagcxMemcpyType_t kind,
                           flagcxStream_t stream) {
    auto &r = *reinterpret_cast<Readback *>(stream);
    assert(dst == r.owner && src == r.data && !r.pending);
    assert(kind == flagcxMemcpyDeviceToHost && n == sizeof(r.data));
    if (r.copy == flagcxSuccess)
      r.pending = r.owner;
    return r.copy;
  };
  device.streamSynchronize = [](flagcxStream_t stream) {
    auto &r = *reinterpret_cast<Readback *>(stream);
    ++r.drains;
    if (r.drains == 1) {
      if (r.sync != flagcxSuccess) return r.sync;
    } else if (r.drains == 2 && r.pending) {
      return flagcxInProgress; // retry phase 0 after the exception
    }
    if (r.pending) {
      std::memcpy(r.pending, r.data, sizeof(r.data));
      r.pending = nullptr;
    }
    return flagcxSuccess;
  };
  device.deviceFree = [](void *, flagcxMemType_t, flagcxStream_t) { return flagcxSuccess; };
  device.streamDestroy = [](flagcxStream_t stream) {
    assert(!reinterpret_cast<Readback *>(stream)->pending);
    return flagcxSuccess;
  };
  struct Case { flagcxResult_t copy, sync, expected; };
  const Case cases[] = {
      {flagcxSuccess, flagcxSuccess, flagcxSuccess},
      {flagcxSystemError, flagcxSuccess, flagcxSystemError},
      {flagcxSuccess, flagcxInvalidUsage, flagcxInvalidUsage},
      {flagcxSystemError, flagcxInvalidUsage, flagcxSystemError},
      {flagcxInProgress, flagcxInvalidUsage, flagcxInvalidUsage},
      {flagcxSuccess, flagcxInProgress, flagcxInProgress},
  };
  for (auto fault : cases) {
    DeviceApiTestSession s;
    Readback r{};
    r.owner = s.barrierResults;
    r.copy = rank == 1 ? fault.copy : flagcxSuccess;
    r.sync = rank == 1 ? fault.sync : flagcxSuccess;
    r.data[FLAGCX_DEVICE_CTA_COUNT - 1] = rank + 1;
    s.devHandle = &device;
    s.devResults = r.data;
    s.stream = reinterpret_cast<flagcxStream_t>(&r);
    auto observed = flagcxSuccess;
    try {
      flagcxTestReadBarrierResults<FLAGCX_DEVICE_CTA_COUNT>(s, "test", rank);
    } catch (const DeviceApiTestFailure &error) {
      observed = error.status;
    }
    assert(observed == fault.expected && r.drains == 1);
    const bool delayed = r.copy == flagcxSuccess && r.sync != flagcxSuccess;
    assert(bool(r.pending) == delayed);
    auto cleanup = s.finish();
    assert(cleanup == flagcxSuccess);
    assert(!r.pending && (!delayed || r.drains == 3));
    if (r.copy == flagcxSuccess)
      assert(!std::memcmp(s.barrierResults, r.data, sizeof(r.data)));
  }
  MPI_Finalize();
}
''', "-DFLAGCX_COMM_TRAITS_DEFAULT", f"-I{ROOT / 'test/fixtures'}",
     f"-I{ROOT / 'flagcx/include'}", f"-I{ROOT / 'flagcx/adaptor/include'}")

    def test_inter_topology_requires_uniform_contiguous_nodes(self):
        self.run_inter_mpi(r'''
#include "device_api_inter_topology.h"
#include <cassert>
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm group = MPI_COMM_WORLD;
  int rank, size;
  MPI_Comm_rank(group, &rank);
  MPI_Comm_size(group, &size);
  const int width = size / 2;
  assert(flagcxTestInterTopology(group, width, rank % width));
  assert(flagcxTestInterTopology(group, 1, 0));
  assert(!flagcxTestInterTopology(group, size, rank));
  assert(!flagcxTestInterTopology(group, 0, 0));
  assert(!flagcxTestInterTopology(group, width, rank == 0 ? -1 : rank % width));
  assert(flagcxTestInterReady(group, width, 1, width));
  assert(!flagcxTestInterReady(group, width, 1, rank == 0 ? 0 : width));
  if (size == 4) {
    // Both 1 and 2 divide 4. Only cross-rank agreement rejects 2+1+1.
    assert(!flagcxTestInterTopology(group, rank < 2 ? 2 : 1, rank == 1));
    assert(!flagcxTestInterTopology(group, rank < 3 ? 3 : 1, rank % 3));
    assert(!flagcxTestInterTopology(group, 3, rank % 3));
    assert(!flagcxTestInterReady(group, 2, 1, rank == 3 ? 1 : 2));
    MPI_Comm pair;
    MPI_Comm_split(group, rank / 2, rank, &pair);
    assert(flagcxTestInterTopology(pair, 1, 0));
    // The valid pair must also exit before any subsequent WORLD checks.
    assert(!flagcxTestInterTopology(pair, rank < 2 ? 1 : 2, rank < 2 ? 0 : rank % 2));
    MPI_Comm_free(&pair);
  }
  MPI_Finalize();
}
''')

    def test_enflame_s1_failure_exits_before_collective_reset(self):
        original = (ROOT / "test/unittest/device_api/enflame/test_device_ir_inter.cpp").read_text()
        start = original.index("  int hostS1[")
        launch = "  launchKernelNetResetS(devCommPtr, devResults, stream);"
        block = original[start:original.index(launch, start) + len(launch)]
        self.run_inter_mpi(r'''
#include "device_api_inter_topology.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#define FLAGCXCHECK(call) call
enum { flagcxMemcpyDeviceToHost, flagcxMemDevice };
struct Device {
  void deviceMemcpy(void *dst, void *src, int n, int, int) { memcpy(dst, src, n); }
  void deviceMemset(void *dst, int c, int n, int, int) { memset(dst, c, n); }
  void streamSynchronize(int) {}
};
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm splitComm = MPI_COMM_WORLD;
  int proc;
  MPI_Comm_rank(splitComm, &proc);
  Device device, *devHandle = &device;
  const int intraSize = 1;
  int stream = 0, devCommPtr = 0;
  enum Scenario { ok, missingFirst, missingSecond, missingAll, badSize };
  for (auto scenario : {ok, missingFirst, missingSecond, missingAll, badSize}) {
    bool missing = scenario == missingAll || (scenario == missingFirst && proc == 0)
                   || (scenario == missingSecond && proc == 1);
    int devResults[4] = {!missing, scenario == badSize && proc == 0 ? 0 : intraSize};
    int resets = 0, closes = 0;
    auto cleanup = [&](int status) { ++closes; return status; };
    auto launchKernelNetResetS = [&](int, int *, int) {
      ++resets;
      MPI_Barrier(splitComm);
    };
    auto run = [&]() -> int {
''' + block + '''
      return cleanup(0);
    };
    const int status = run();
    assert(status == (scenario != ok) && resets == (scenario == ok) && closes == 1);
  }
  MPI_Finalize();
}
''')

    def test_device_state_finalized_once_after_collective_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "device_state.cpp"
            source.write_text(r'''
// Load the SDK-independent kernel types before selecting the DU test hooks.
#include "flagcx_kernel.h"
#define USE_DU_ADAPTOR
#define FLAGCX_TEST_ALLOCATOR_SHMEM
#include "device_api_test_session.hpp"
#include <cassert>
static int calls, mode, rank;
static bool live;
extern "C" void flagcxDushmemSyncDeviceState() { live = true; }
extern "C" void flagcxDushmemFinalizeDeviceState() {
  int finalized;
  MPI_Finalized(&finalized);
  assert(live && !finalized);
  live = false;
  ++calls;
}
flagcxResult_t flagcxDeviceHandleFree(flagcxDeviceHandle_t) {
  assert(live);
  return mode == 4 && rank == 1 ? flagcxSystemError : flagcxSuccess;
}
''' + UNUSED_SESSION_OPERATIONS + r'''
int run(int, char **, DeviceApiTestSession &s) {
  if (!mode) return 0;
  s.initDeviceState();
  s.devHandle = reinterpret_cast<flagcxDeviceHandle_t>(1);
  if (mode == 1) return 1;
  if (mode == 2) s.check(flagcxSystemError);
  if (mode == 4) {
    assert(s.finish() == flagcxSystemError);
    assert(live && !calls);
    mode = 3;
  }
  s.check(s.finish());
  assert(!live && calls == 1);
  return 0;
}
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  mode = std::atoi(argv[1]);
  const int expected = mode == 1 ? 1 : mode == 2 ? int(flagcxSystemError) : 0;
  int status = deviceApiTestMain(argc, argv, run);
  return status != expected || live || calls != (mode != 0);
}
''')
            binary = source.with_suffix("")
            includes = [ROOT / "test/fixtures", ROOT / "flagcx/include",
                        ROOT / "flagcx/adaptor/include"]
            subprocess.run(["mpic++", "-std=c++17", "-O2", "-DFLAGCX_COMM_TRAITS_DEFAULT",
                            "-DOMPI_SKIP_MPICXX", "-DMPICH_SKIP_MPICXX",
                            *[f"-I{path}" for path in includes], str(source), "-o", str(binary)],
                           check=True, timeout=30)
            env = {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1",
                   "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1"}
            for mode in range(5):
                with self.subTest(mode=mode):
                    subprocess.run(["mpirun", "-np", "2", str(binary), str(mode)],
                                   env=env, check=True, timeout=15)

    def test_flush_first_observation_and_negative_control(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "observe.cpp"
            source.write_text('''
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <cassert>
using flagcxDevComm_t = void *;
using flagcxDevMem_t = void *;
using flagcxStream_t = void *;
enum {flagcxMemcpyHostToDevice, flagcxMemcpyDeviceToHost, flagcxMemDevice};
struct DeviceApiTestSession {
  unsigned char sendBuff[64], recvBuff[64];
  DeviceApiTestSession *devHandle = this;
  MPI_Comm group = MPI_COMM_WORLD;
  void *stream = nullptr;
  void check(int rc) { assert(rc == 0); }
  int streamSynchronize(void *) { return 0; }
  int deviceMemcpy(void *dst, const void *src, size_t bytes, int, void *) {
    std::memcpy(dst, src, bytes);
    return 0;
  }
  int deviceMemset(void *dst, int value, size_t bytes, int, void *) {
    std::memset(dst, value, bytes);
    return 0;
  }
};
#include "flush_completion.hpp"
#ifdef FLAGCX_TEST_SHMEM_FLUSH
static DeviceApiTestSession *active;
static int calls[2][2];
static int fault;
void simulate(ShmemFlushArgs a, flagcxStream_t) {
  ++calls[a.acquire][a.bypass];
  MPI_Sendrecv(active->sendBuff, 4, MPI_BYTE, a.peer, 0,
               active->recvBuff, 4, MPI_BYTE, a.peer, 0,
               active->group, MPI_STATUS_IGNORE);
  *a.result = a.bypass ? FlushStillPending : FlushCompleted;
  if (a.peer == 0) {
    if (fault == 1) *a.result = FlushUnobservable;
    if (fault == 2) *a.result = FlushStillPending;
    if (fault == 3) *a.result = FlushCompleted;
    if (fault == 4) active->recvBuff[0] ^= 1;
    if (fault == 5 && a.acquire) *a.result = FlushStillPending;
  }
}
#endif
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  DeviceApiTestSession session;
  const char *expected[] = {"PASS", "FAIL", "SKIP", "SKIP", "FAIL", "FAIL",
                            "FAIL", "PASS"};
  int scenario = 0;
  for (auto status : expected) {
    int slot, posts = 0;
    auto observed = checkFlushCompletion(
        session, rank, 2, 1, 64, scenario, &slot, [&](int peer, bool bypass) {
          assert(peer == 1 - rank);
          MPI_Sendrecv(session.sendBuff, 64, MPI_BYTE, peer, 0,
                       session.recvBuff, 64, MPI_BYTE, peer, 0,
                       session.group, MPI_STATUS_IGNORE);
          slot = bypass ? FlushStillPending : FlushCompleted;
          if (rank == 1) {
            switch (scenario) {
              case 1: slot = FlushStillPending; break;
              case 2: slot = FlushTooEarly; break;
              case 3: slot = FlushCompleted; break;
              case 4: slot = FlushInvalid; break;
              case 5: slot = FlushOtherProvider; break;
              case 6: session.recvBuff[63] ^= 1; break;
              case 7: if (!posts) slot = FlushTooEarly; break;
            }
          }
          ++posts;
        });
    assert(std::strcmp(observed, status) == 0);
    assert(posts == (scenario == 2 ? 4 : scenario == 3 ? 5 :
                     scenario == 7 ? 3 : scenario == 0 ? 2 : 1));
    ++scenario;
  }
#ifdef FLAGCX_TEST_SHMEM_FLUSH
  active = &session;
  int slot = 0;
  const char *results[] = {"PASS", "SKIP", "FAIL", "SKIP", "FAIL", "FAIL"};
  for (auto status : results) {
    const char *actual = checkShmemFlushCompletion(
        session, rank, 2, 1, fault, &slot, nullptr, nullptr, nullptr, simulate);
    assert(std::strcmp(actual, status) == 0);
    if (!fault) {
      assert(calls[0][0] == 1 && calls[0][1] == 1);
#ifdef USE_DU_ADAPTOR
      assert(calls[1][0] == 1 && calls[1][1] == 1);
#else
      assert(!calls[1][0] && !calls[1][1]);
#endif
    }
    ++fault;
#ifdef USE_ASCEND_ADAPTOR
    if (fault == 5) break;
#endif
  }
#endif
#ifdef USE_PPU_ADAPTOR
  int slot = 0;
  auto delivery = [&](int peer, bool bypass) {
    assert(!bypass);
    MPI_Sendrecv(session.sendBuff, 4, MPI_BYTE, peer, 0,
                 session.recvBuff, 4, MPI_BYTE, peer, 0,
                 session.group, MPI_STATUS_IGNORE);
    slot = FlushUnobservable;
  };
  assert(!std::strcmp(checkFlushCompletion(session, rank, 2, 2, 4, 0, &slot,
                                           delivery, true), "SKIP"));
#endif
  MPI_Finalize();
}
''')
            for platform in ("NVIDIA", "MUSA", "DU", "ASCEND", "PPU"):
                with self.subTest(platform=platform):
                    exe = Path(directory) / "observe"
                    macro = ("FLAGCX_TEST_ALLOCATOR_SHMEM" if platform in ("DU", "ASCEND")
                             else "FLAGCX_COMM_TRAITS_DEFAULT")
                    subprocess.run(
                        ["mpic++", "-std=c++11", "-D" + macro, f"-DUSE_{platform}_ADAPTOR",
                         "-DOMPI_SKIP_MPICXX", "-DMPICH_SKIP_MPICXX",
                         f"-I{ROOT / 'test/kernel/include'}",
                         f"-I{ROOT / 'test/unittest/device_api'}",
                         str(source), "-o", str(exe)], timeout=30, check=True)
                    result = subprocess.run(
                        ["mpirun", "-np", "2", str(exe)], timeout=20,
                        env={**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1",
                             "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
                             "OMPI_MCA_rmaps_base_oversubscribe": "1"},
                        text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_explicit_devcomm_destroy_saves_local_progress_before_agreement(self):
        original = (ROOT / "test/unittest/device_api/test_device_api_intra.cpp").read_text()
        start = original.index("  auto &interOnlyComm = resources.interOnlyComm;")
        block = original[start:original.index("\n#endif", start)]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "destroy.cpp"
            source.write_text('''
#include "device_api_test_session.hpp"
static int rank, injected, destroys;
static bool live;
flagcxResult_t flagcxDevCommCreateSized(flagcxComm_t,
    const flagcxDevCommRequirements *, size_t, flagcxDevComm_t *view) {
  *view = reinterpret_cast<flagcxDevComm_t>(1);
  live = true;
  return flagcxSuccess;
}
flagcxResult_t flagcxDevCommDestroy(flagcxComm_t, flagcxDevComm_t) {
  ++destroys;
  if (!live) return flagcxInvalidUsage;
  if (rank == 1 && injected != flagcxSuccess) return (flagcxResult_t)injected;
  live = false;
  return flagcxSuccess;
}
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  injected = std::atoi(argv[1]);
  const bool retained = rank == 1 && injected != flagcxSuccess;
  flagcxComm_t comm = nullptr;
  flagcxDevCommRequirements interOnlyReqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  DeviceApiTestSession resources;
  int observed = 0;
  try {
''' + block + '''
  } catch (const DeviceApiTestFailure &error) {
    observed = error.status;
  }
  int bad = observed != injected || (resources.interOnlyComm != nullptr) != retained;
  injected = flagcxSuccess;
  resources.check(resources.destroyDevComm(resources.interOnlyComm));
  bad |= resources.interOnlyComm != nullptr || live || destroys != (retained ? 2 : 1);
  int common = 0;
  MPI_Allreduce(&bad, &common, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return common;
}
''')
            binary = directory / "destroy"
            includes = [ROOT / "test/fixtures", ROOT / "flagcx/include",
                        ROOT / "flagcx/adaptor/include"]
            compiled = subprocess.run(
                ["mpic++", "-std=c++17", "-O2", "-DFLAGCX_COMM_TRAITS_DEFAULT",
                 "-DOMPI_SKIP_MPICXX", "-DMPICH_SKIP_MPICXX",
                 *[f"-I{path}" for path in includes], str(source), "-o", str(binary)],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            env = {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1",
                   "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
                   "OMPI_MCA_rmaps_base_oversubscribe": "1",
                   "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,tcp"}
            for ranks in (2, 4):
                for status in (0, 6, 7):
                    with self.subTest(ranks=ranks, status=status):
                        result = subprocess.run(
                            ["mpirun", "-np", str(ranks), str(binary), str(status)],
                            env=env, capture_output=True, text=True, timeout=15)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_rank_local_diagnostic_readback_converges_on_every_rank(self):
        original = (ROOT / "test/unittest/device_api/test_device_ir_unified_intra.cpp").read_text()
        start = original.index("      flagcxResult_t readbackStatus =")
        end = original.index("      resources.check(readbackStatus);", start)
        block = original[start:end + len("      resources.check(readbackStatus);")]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "diagnostic.cpp"
            source.write_text('''
#include "device_api_test_session.hpp"
#include <cstdlib>
#define usleep(value) ((void)0)
static int readbacks = 0, injected = 0;
struct ReadbackDevice {
  flagcxResult_t deviceMemcpy(void *, void *, size_t, flagcxMemcpyType_t,
                              flagcxStream_t) {
    ++readbacks;
    return (flagcxResult_t)injected;
  }
};
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  injected = std::atoi(argv[1]);
  bool s18bOk = rank != 0;
  uint64_t hostRecvV[6] = {}, recvBuff[6] = {};
  constexpr size_t kPutValueStrideBytes = sizeof(uint64_t);
  flagcxStream_t stream = nullptr;
  ReadbackDevice device, *devHandle = &device;
  DeviceApiTestSession resources;
  int observed = 0;
  try {
''' + block + '''
  } catch (const DeviceApiTestFailure &error) {
    observed = (int)error.status;
  }
  int bad = observed != injected || readbacks != (rank == 0 ? 1 : 0);
  int common = 0;
  MPI_Allreduce(&bad, &common, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
  return common;
}
''')
            binary = directory / "diagnostic"
            includes = [ROOT / "test/fixtures", ROOT / "flagcx/include",
                        ROOT / "flagcx/adaptor/include"]
            compiled = subprocess.run(
                ["mpic++", "-std=c++17", "-O2", "-DFLAGCX_COMM_TRAITS_DEFAULT",
                 "-DOMPI_SKIP_MPICXX", "-DMPICH_SKIP_MPICXX",
                 *[f"-I{path}" for path in includes], str(source), "-o", str(binary)],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            env = {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1",
                   "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
                   "OMPI_MCA_rmaps_base_oversubscribe": "1",
                   "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,tcp"}
            for ranks in (2, 4):
                for status in (0, 9):
                    with self.subTest(ranks=ranks, status=status):
                        result = subprocess.run(
                            ["mpirun", "-np", str(ranks), str(binary), str(status)],
                            env=env, capture_output=True, text=True, timeout=15)
                        self.assertEqual(result.returncode, 0,
                                         result.stdout + result.stderr)

    def test_rank_zero_reports_converge_before_other_ranks_continue(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            includes = [ROOT / "test/fixtures", ROOT / "flagcx/include",
                        ROOT / "flagcx/adaptor/include"]
            env = {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1",
                   "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
                   "OMPI_MCA_rmaps_base_oversubscribe": "1",
                   "OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,tcp"}
            for name in ("test_device_api_inter.cpp", "test_device_ir_inter.cpp"):
                original = (ROOT / "test/unittest/device_api" / name).read_text()
                start = original.index("  flagcxResult_t reportStatus =")
                end = original.index("  resources.check(reportStatus);", start)
                block = original[start:end + len("  resources.check(reportStatus);")]
                source = directory / name
                source.write_text('''
#include "device_api_test_session.hpp"
#include <cstdlib>
static int reports = 0, injected = 0;
static flagcxResult_t deviceApiReportWindowMode(flagcxComm_t, int) {
  ++reports;
  return (flagcxResult_t)injected;
}
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int proc = 0, totalProcs = 0, color = 0, winFlags = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &proc);
  MPI_Comm_size(MPI_COMM_WORLD, &totalProcs);
  injected = std::atoi(argv[1]);
  flagcxComm_t comm = nullptr;
  DeviceApiTestSession resources;
  int observed = 0;
  try {
''' + block + '''
  } catch (const DeviceApiTestFailure &error) {
    observed = (int)error.status;
  }
  int bad = observed != injected || reports != (proc == 0 ? 1 : 0);
  int common = 0;
  MPI_Allreduce(&bad, &common, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
  return common;
}
''')
                binary = directory / source.stem
                compiled = subprocess.run(
                    ["mpic++", "-std=c++17", "-O2", "-DFLAGCX_COMM_TRAITS_DEFAULT",
                     "-DOMPI_SKIP_MPICXX", "-DMPICH_SKIP_MPICXX",
                     *[f"-I{path}" for path in includes], str(source),
                     "-o", str(binary)], capture_output=True, text=True,
                    timeout=30)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                for ranks in (2, 4):
                    for status in (0, 9):
                        with self.subTest(source=name, ranks=ranks, status=status):
                            result = subprocess.run(
                                ["mpirun", "-np", str(ranks), str(binary), str(status)],
                                env=env, capture_output=True, text=True, timeout=15)
                            self.assertEqual(result.returncode, 0,
                                             result.stdout + result.stderr)
