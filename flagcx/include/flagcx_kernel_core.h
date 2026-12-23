/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX Kernel Core — Device-side types, enums, and constants.
 *
 * This header contains device-visible content safe for LLVM bitcode
 * compilation. It includes:
 *   - Device primitive enums (flagcxDevicePrim, flagcxFifoIndex, etc.)
 *   - Trigger bit layout constants (flagcxDeviceTrigger*)
 *   - Struct definitions (flagcxDeviceTrigger, flagcxReduceTrigger)
 *   - Kernel launch configuration macros
 *
 * For public host-side lifecycle functions, see flagcx_device_api.h.
 * For normal builds, include flagcx_kernel.h (umbrella header).
 ************************************************************************/

#ifndef FLAGCX_KERNEL_CORE_H_
#define FLAGCX_KERNEL_CORE_H_

#include "device_utils.h"
#include "flagcx.h"
#include <stddef.h>

struct flagcxHeteroComm;

// Device window bounds, indexed by intra rank. IPC pointers already include
// the export displacement. Only flat VMM mappings need a per-peer offset.
struct flagcxPeerLayout {
  size_t userOffset;
  size_t userSize;
};
static_assert(sizeof(flagcxPeerLayout) == 2 * sizeof(size_t) &&
                  offsetof(flagcxPeerLayout, userSize) == sizeof(size_t) &&
                  alignof(flagcxPeerLayout) == alignof(size_t),
              "Peer layouts must match the host table representation");

#define FLAGCX_FIFO_CAPACITY 128
#define flagcxTriggerMask(w) ((w == 64) ? ~0ull : ((1ull << w) - 1))

typedef enum {
  flagcxDevicePrimSend = 0,
  flagcxDevicePrimRecv = 1,
  flagcxDevicePrimTerm = 2,
  flagcxDevicePrimWait = 3,
  flagcxDevicePrimPut = 4,
  flagcxDevicePrimSignal = 5,
  flagcxDevicePrimBarrierSignal =
      6, // Legacy: no-op in proxy (barriers now use PrimSignal)
  flagcxDevicePrimWaitSignal =
      7, // Legacy: no-op in proxy (GPU polls signal buffer directly)
  flagcxDevicePrimPutValue = 8,
  flagcxDevicePrimPutSignal = 9,
  flagcxDevicePrimGet = 10,
  // Both standalone signal primitives carry the complete uint64_t in snd.
  flagcxDevicePrimSignalValue = 11
} flagcxDevicePrim;

// Unified buffer index enumeration for fifo
// Layout:
// [capacity][consumed][produced][terminate|completed][terminalStatus]
// [producerState][data...]
//
// Slot 3 is shared between two FIFO types with mutually exclusive semantics:
//   - flagcxReduceTrigger FIFO: uses slot 3 as "terminate" (host signals GPU to
//     stop). GPU reads, host writes.
//   - flagcxDeviceTrigger FIFO: uses slot 3 as "completed" (proxy reports how
//     many IB ops have finished). GPU reads, single proxy thread writes.
// A given FIFO instance is one type or the other — never both.
typedef enum {
  flagcxFifoIdxCapacity = 0,
  flagcxFifoIdxConsumed = 1,
  flagcxFifoIdxProduced = 2,
  flagcxFifoIdxTerminate = 3, // ReduceTrigger FIFO only
  flagcxFifoIdxCompleted = 3, // DeviceTrigger FIFO only (IB completion count)
  // DeviceTrigger FIFO only. First permanent proxy error, flagcxSuccess while
  // healthy. ReduceTrigger FIFOs leave this reserved word zero.
  flagcxFifoIdxTerminalStatus = 4,
  // DeviceTrigger FIFO only. Highest CompletionWord bit closes new enqueue
  // attempts; remaining bits count producers that entered before closure.
  // ReduceTrigger FIFOs leave this reserved word zero.
  flagcxFifoIdxProducerState = 5,
  flagcxFifoIdxData = 6
} flagcxFifoIndex;

typedef enum {
  flagcxReduceTriggerAvailable = 0,
  flagcxReduceTriggerEnqueued = 1,
  flagcxReduceTriggerInprogress = 2,
  flagcxReduceTriggerComplete = 3
} flagcxReduceTriggerState;

typedef enum {
  flagcxIpcBufferInput = 0,
  flagcxIpcBufferOutput = 1
} flagcxIpcBufferType;

#ifndef FLAGCX_RING_STEP_KIND_DEFINED
#define FLAGCX_RING_STEP_KIND_DEFINED
typedef enum {
  uniRunnerRingStepSend = 0,
  uniRunnerRingStepRecvReduceSend = 1,
  uniRunnerRingStepRecvReduceCopySend = 2,
  uniRunnerRingStepRecvCopySend = 3,
  uniRunnerRingStepRecv = 4
} uniRunnerRingStepKind;
#endif

typedef enum {
  flagcxComputeTriggerReduce = 0,
  flagcxComputeTriggerGemm = 1
} flagcxComputeTriggerType;

typedef enum {
  flagcxStreamFlagIdle = 0,
  flagcxStreamFlagPend = 1,
  flagcxStreamFlagDone = 2
} flagcxStreamFlagState;

// IPC ready slots use monotonically increasing serial numbers with zero
// reserved for "never published".  A producer may advance the same slot to a
// later epoch before a slower consumer observes the exact expected value, so
// equality is too strict.  Serial-number arithmetic keeps that later value
// valid across UINT64_MAX -> 1 while rejecting stale values, provided ranks do
// not differ by 2^63 or more invocations.
FLAGCX_HOST_DEVICE_INLINE_FUNC bool flagcxIpcEpochReached(uint64_t observed,
                                                          uint64_t expected) {
  return observed != 0 && expected != 0 &&
         observed - expected < (uint64_t(1) << 63);
}

FLAGCX_HOST_DEVICE_INLINE_FUNC uint64_t flagcxNextIpcEpoch(uint64_t epoch) {
  ++epoch;
  return epoch == 0 ? 1 : epoch;
}

// Static IPC reserves the high bit of an end-of-invocation control value to
// propagate a remote abort. Epoch zero remains uninitialized, so a static IPC
// invocation uses the closed interval [1, INT64_MAX].
static constexpr uint64_t flagcxIpcControlAbortBit = uint64_t(1) << 63;

FLAGCX_HOST_DEVICE_INLINE_FUNC bool flagcxIpcControlEpochValid(uint64_t epoch) {
  return epoch != 0 && (epoch & flagcxIpcControlAbortBit) == 0;
}

FLAGCX_HOST_DEVICE_INLINE_FUNC bool
flagcxIpcControlEpochReached(uint64_t value, uint64_t epoch) {
  const uint64_t observedEpoch = value & ~flagcxIpcControlAbortBit;
  // Control epochs deliberately do not wrap.  A faster rank may overwrite
  // done[E] with done[E+1] before a slower rank observes E, so accepting only
  // equality can strand the slower rank forever.
  return flagcxIpcControlEpochValid(epoch) && observedEpoch != 0 &&
         observedEpoch >= epoch;
}

struct alignas(16) flagcxStaticIpcControl {
  uint64_t epoch;
  uint64_t readyDataOffset;
  uint64_t abortSlot;
  uint64_t doneBase;
  uint32_t localRank;
  uint32_t localRanks;
};

// ==========================================================================
// flagcxDeviceTrigger bit layout (24 bytes = 3 × uint64_t: fst, snd, trd)
//
// trd (word2, control header — written last with valid bit):
//   [63]    valid
//   [62:59] prim (4 bits)
//   [58:39] peerRank (20 bits)
//   [38:36] slotIdx (3 bits, reserved for future multi-FIFO)
//   [35:0]  prim-specific (36 bits)
//
// fst (word0, payload — written first):
//   prim-specific (64 bits)
//
// snd (word1, payload — written second):
//   prim-specific (64 bits)
// ==========================================================================

// Valid bit (trd[63])
constexpr unsigned int flagcxDeviceTriggerOffValid = 63;
constexpr uint64_t flagcxDeviceTriggerValidMask = (1ULL << 63);

// Common header in trd
constexpr unsigned int flagcxDeviceTriggerOffPrim = 59;
constexpr unsigned int flagcxDeviceTriggerBitsPrim = 4;
constexpr unsigned int flagcxDeviceTriggerOffPeerRank = 39;
constexpr unsigned int flagcxDeviceTriggerBitsPeerRank = 20;
constexpr unsigned int flagcxDeviceTriggerOffSlotIdx = 36;
constexpr unsigned int flagcxDeviceTriggerBitsSlotIdx = 3;

// Shared by native transfers and the exported IR size query.
static FLAGCX_DEVICE_INLINE_FUNC size_t
flagcxDeviceTypeSize(flagcxDataType_t dt) {
  switch (dt) {
    case flagcxChar:
      return sizeof(char);
    case flagcxUint8:
      return sizeof(unsigned char);
    case flagcxInt:
      return sizeof(int);
    case flagcxUint32:
      return sizeof(unsigned int);
    case flagcxInt64:
      return sizeof(long long);
    case flagcxUint64:
      return sizeof(unsigned long long);
    case flagcxHalf:
      return 2;
    case flagcxFloat:
      return sizeof(float);
    case flagcxDouble:
      return sizeof(double);
    case flagcxBfloat16:
      return 2;
    default:
      return 0;
  }
}

// Two-sided Send/Recv: trd prim-specific
//   trd[35:32] = datatype(4), trd[31:0] = count(32)
//   fst = addr(64), snd = 0
constexpr unsigned int flagcxDeviceTriggerOffDatatype = 32;
constexpr unsigned int flagcxDeviceTriggerBitsDatatype = 4;
constexpr unsigned int flagcxDeviceTriggerOffCount = 0;
constexpr unsigned int flagcxDeviceTriggerBitsCount = 32;

// Version 1: Put/Get/PutSignal/Signal/SignalValue control in trd:
//   [35:32] formatVersion(4), [31:26] reserved(6), [25:24] bufferType(2),
//   [23:0] context-local completionId(24). Context comes from the FIFO worker.
//   bufferType: 0 = signal, 1 = counter. Put/Get leave completion fields zero.
// This is an internal protocol change: rebuild host library and device kernels
// together. The proxy requires version 1; mixed old/new binaries are
// unsupported.
constexpr unsigned int flagcxDeviceTriggerFormatVersion = 1;
constexpr unsigned int flagcxDeviceTriggerOffFormatVersion = 32;
constexpr unsigned int flagcxDeviceTriggerBitsFormatVersion = 4;
constexpr unsigned int flagcxDeviceTriggerOffBufferType = 24;
constexpr unsigned int flagcxDeviceTriggerBitsBufferType = 2;
constexpr unsigned int flagcxDeviceTriggerOffSignalIdx = 0;
constexpr unsigned int flagcxDeviceTriggerBitsSignalIdx = 24;
constexpr uint64_t flagcxDeviceTriggerCompletionCapacity = 1ULL << 24;

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxDeviceTriggerUsesVersionedLayout(uint64_t prim) {
  return prim == flagcxDevicePrimPut || prim == flagcxDevicePrimGet ||
         prim == flagcxDevicePrimPutSignal || prim == flagcxDevicePrimSignal ||
         prim == flagcxDevicePrimSignalValue;
}

// Put/Get/PutSignal data parameters:
//   fst[63:32] = srcOffset(32), fst[31:0] = dstOffset(32)
//   snd[63:32] = size(32), snd[31:25] = srcMrIdx(7),
//   snd[24:18] = dstMrIdx(7), snd[17:16] = reserved(2),
//   snd[15:0] = signalValue(16), zero for Put/Get.
constexpr unsigned int flagcxDeviceTriggerOffSrcMrIdx = 25;
constexpr unsigned int flagcxDeviceTriggerBitsSrcMrIdx = 7;
constexpr unsigned int flagcxDeviceTriggerOffDstMrIdx = 18;
constexpr unsigned int flagcxDeviceTriggerBitsDstMrIdx = 7;
// Larger fused increments use Put followed by a standalone 64-bit signal.
constexpr unsigned int flagcxDeviceTriggerOffSignalValuePut = 0;
constexpr unsigned int flagcxDeviceTriggerBitsSignalValuePut = 16;
// fst offsets for srcOffset/dstOffset (shared with PutValue dstOffset accessor)
constexpr unsigned int flagcxDeviceTriggerOffSrcOffset = 32;
constexpr unsigned int flagcxDeviceTriggerBitsSrcOffset = 32;
constexpr unsigned int flagcxDeviceTriggerOffDstOffset = 0;
constexpr unsigned int flagcxDeviceTriggerBitsDstOffset = 32;
// snd offset for size
constexpr unsigned int flagcxDeviceTriggerOffSize = 32;
constexpr unsigned int flagcxDeviceTriggerBitsSize = 32;

// One-sided PutValue: trd prim-specific
//   trd[28:22] = dstMrIdx(7), independent of the versioned layout above
//   fst = 0|dstOffset(32) (fst[31:0], same position as Put/PutSignal)
//   snd = value(64)
constexpr unsigned int flagcxDeviceTriggerOffPutValueDstMrIdx = 22;

// A DevMem can serve as either operand. Check the encoded start offset,
// independently of the request size and the full registration length.
static_assert(flagcxDeviceTriggerBitsSrcMrIdx ==
                      flagcxDeviceTriggerBitsDstMrIdx &&
                  flagcxDeviceTriggerBitsSrcOffset ==
                      flagcxDeviceTriggerBitsDstOffset,
              "Proxy source and destination fields must have the same width");
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxProxyAddressFits(int mrIndex, uint64_t offset) {
  return mrIndex >= 0 &&
         uint64_t(mrIndex) <=
             flagcxTriggerMask(flagcxDeviceTriggerBitsDstMrIdx) &&
         offset <= flagcxTriggerMask(flagcxDeviceTriggerBitsDstOffset);
}

// Signal/SignalValue: fst = 0, snd = complete uint64_t increment.
// Keep the compact-increment threshold for choosing the primitive, but both
// use the same control/value layout. Legacy WaitSignal remains a proxy no-op.
constexpr unsigned int flagcxDeviceTriggerBitsSignalValue =
    16; // compact primitive selection threshold (65535)

constexpr unsigned int flagcxReduceTriggerBitsAddr = 64;
constexpr unsigned int flagcxReduceTriggerOffCount = 0;
constexpr unsigned int flagcxReduceTriggerBitsCount = 32;
constexpr unsigned int flagcxReduceTriggerOffNThreads =
    flagcxReduceTriggerOffCount + flagcxReduceTriggerBitsCount;
constexpr unsigned int flagcxReduceTriggerBitsNThreads = 16;
constexpr unsigned int flagcxReduceTriggerOffDatatype =
    flagcxReduceTriggerOffNThreads + flagcxReduceTriggerBitsNThreads;
constexpr unsigned int flagcxReduceTriggerBitsDatatype = 4;
constexpr unsigned int flagcxReduceTriggerOffRedop =
    flagcxReduceTriggerOffDatatype + flagcxReduceTriggerBitsDatatype;
constexpr unsigned int flagcxReduceTriggerBitsRedop = 4;
constexpr unsigned int flagcxReduceTriggerOffState =
    flagcxReduceTriggerOffRedop + flagcxReduceTriggerBitsRedop;
/* op state: 0 for available, 1 for enqueued, 2 for in-progress, 3 for done */
constexpr unsigned int flagcxReduceTriggerBitsState = 2;
constexpr unsigned int flagcxReduceTriggerOffComputeType =
    flagcxReduceTriggerOffState + flagcxReduceTriggerBitsState;
constexpr unsigned int flagcxReduceTriggerBitsComputeType = 2;
constexpr unsigned int flagcxReduceTriggerBitsFifoReserved = 1;

constexpr unsigned int flagcxReduceWorkerOffWorkerId = 0;
constexpr unsigned int flagcxReduceWorkerBitsWorkerId = 32;
constexpr unsigned int flagcxReduceWorkerOffWorkerCount = 32;
constexpr unsigned int flagcxReduceWorkerBitsWorkerCount = 32;

constexpr unsigned int flagcxGemmTriggerOffWorkerId = 0;
constexpr unsigned int flagcxGemmTriggerBitsWorkerId = 32;
constexpr unsigned int flagcxGemmTriggerOffWorkerCount = 32;
constexpr unsigned int flagcxGemmTriggerBitsWorkerCount = 31;
constexpr unsigned int flagcxGemmTriggerOffAccumulate = 63;
constexpr unsigned int flagcxGemmTriggerBitsAccumulate = 1;

static_assert(flagcxNumTypes <= (1u << flagcxDeviceTriggerBitsDatatype),
              "Send/Recv trigger datatype field is too narrow");
static_assert(flagcxNumTypes <= (1u << flagcxReduceTriggerBitsDatatype),
              "Reduce trigger datatype field is too narrow");
static_assert(flagcxRedNoOp < (1u << flagcxReduceTriggerBitsRedop),
              "Reduce trigger redop field is too narrow");

// Kernel launch configuration constants.
// Also defined in device_api/flagcx_device.h (with same include guard).
#ifndef FLAGCX_DEVICE_CTA_COUNT
#define FLAGCX_DEVICE_CTA_COUNT 36
#endif
#ifndef FLAGCX_DEVICE_THREADS_PER_CTA
#define FLAGCX_DEVICE_THREADS_PER_CTA 512
#endif

struct flagcxDeviceTrigger {
  uint64_t fst; // word0 — payload, written first
  uint64_t snd; // word1 — payload, written second
  uint64_t trd; // word2 — control header (valid bit), written last

  // Common accessors (trd common header)
  FLAGCX_HOST_FUNC uint64_t getPrim();
  FLAGCX_HOST_FUNC uint64_t getPeerRank();
  FLAGCX_HOST_FUNC uint64_t getSlotIdx();
  FLAGCX_HOST_FUNC uint64_t getFormatVersion();

  // Two-sided accessors (Send/Recv)
  FLAGCX_HOST_FUNC uint64_t getAddr();     // fst
  FLAGCX_HOST_FUNC uint64_t getDatatype(); // trd[35:32]
  FLAGCX_HOST_FUNC uint64_t getCount();    // trd[31:0]

  // One-sided accessors (Put/PutSignal/PutValue)
  FLAGCX_HOST_FUNC uint64_t getSrcMrIdx();      // snd[31:25]
  FLAGCX_HOST_FUNC uint64_t getDstMrIdx();      // snd, or trd for PutValue
  FLAGCX_HOST_FUNC uint64_t getSize();          // snd[63:32]
  FLAGCX_HOST_FUNC uint64_t getSrcOffset();     // fst[63:32]
  FLAGCX_HOST_FUNC uint64_t getDstOffset();     // fst[31:0]
  FLAGCX_HOST_FUNC uint64_t getValue();         // snd (PutValue)
  FLAGCX_HOST_FUNC uint64_t getSignalIdx();     // trd[23:0], context-local
  FLAGCX_HOST_FUNC uint64_t getSignalValue();   // snd
  FLAGCX_HOST_FUNC uint64_t getExpectedValue(); // legacy WaitSignal
  FLAGCX_HOST_FUNC uint64_t getBufferType();    // trd (Signal/WaitSignal)

  // Term accessor
  FLAGCX_HOST_FUNC uint64_t getTotalCoops(); // fst (PrimTerm)

  // Backward compat alias
  FLAGCX_HOST_FUNC uint64_t getType(); // alias for getPrim()
};
typedef flagcxDeviceTrigger *flagcxDeviceTrigger_t;
static_assert(sizeof(flagcxDeviceTrigger) == 24,
              "FIFO trigger must remain three uint64_t words");

struct alignas(16) flagcxReduceTrigger {
  uint64_t value[12];

#ifdef COMPILE_KERNEL
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getInput1();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getInput2();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getOutput();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getCount();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getNThreads();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getDatatype();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getRedop();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getState();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getComputeType();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getFlagIn();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getFlagOut();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getReduceWorkerId();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getReduceWorkerCount();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getReduceCompletionCounter();
  FLAGCX_DEVICE_INLINE_FUNC void publishOutputDone();
  FLAGCX_DEVICE_INLINE_FUNC void recycle();
  FLAGCX_DEVICE_INLINE_FUNC void completeReduceWorker();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmM();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmN();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmK();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmLda();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmLdb();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmLdc();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmAccumulate();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmWorkerId();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmWorkerCount();
  FLAGCX_DEVICE_INLINE_FUNC uint64_t getGemmCompletionCounter();
  FLAGCX_DEVICE_INLINE_FUNC void completeGemmWorker();
  FLAGCX_DEVICE_INLINE_FUNC void setComplete();
#endif
  FLAGCX_HOST_FUNC void setValue(uint64_t fst, uint64_t snd, uint64_t out,
                                 size_t count, size_t nthreads,
                                 flagcxDataType_t datatype, flagcxRedOp_t redOp,
                                 flagcxReduceTriggerState state,
                                 uint64_t flagIn, uint64_t flagOut);
  FLAGCX_HOST_FUNC void setReduceWorkerValue(
      uint64_t fst, uint64_t snd, uint64_t out, size_t count, size_t nthreads,
      flagcxDataType_t datatype, flagcxRedOp_t redOp, uint32_t workerId,
      uint32_t workerCount, uint64_t completionCounter,
      flagcxReduceTriggerState state, uint64_t flagIn, uint64_t flagOut);
  FLAGCX_HOST_FUNC void
  setGemmValue(uint64_t a, uint64_t b, uint64_t c, uint32_t m, uint32_t n,
               uint32_t k, uint32_t lda, uint32_t ldb, uint32_t ldc,
               size_t nthreads, flagcxDataType_t datatype, int accumulate,
               uint32_t workerId, uint32_t workerCount,
               uint64_t completionCounter, flagcxReduceTriggerState state,
               uint64_t flagIn, uint64_t flagOut);
  FLAGCX_HOST_FUNC uint64_t pollState();
  FLAGCX_HOST_FUNC void setState(int state);
};
typedef flagcxReduceTrigger *flagcxReduceTrigger_t;
static_assert(sizeof(flagcxReduceTrigger) == 96,
              "compute trigger layout must remain 96 bytes");

// Intra-node IPC/LSA push trigger. The source and destination memory handles
// are bound once at collective-kernel launch; FIFO entries only carry buffer
// selection, byte offsets, peer-local rank, and DAG synchronization metadata.
struct alignas(16) flagcxIpcTrigger {
  uint64_t srcOffsetBytes;
  uint64_t dstOffsetBytes;
  uint64_t bytes;
  uint64_t chunkSize;
  uint64_t flagOut;
  uint64_t epoch;
  uint32_t srcBufferType;
  uint32_t peerLocalRank;
  uint32_t readySlot;
  uint32_t parentFlagsOffset;
  uint32_t numParentFlags;
  uint32_t numChunks;
  uint32_t completedChunks; // atomically published after peer stores
  uint32_t state;
  uint64_t nextChunk; // atomically claimed by IPC executor blocks
};

struct alignas(16) flagcxRingStepTrigger {
  uint64_t offsetElements;
  uint64_t countElements;
  uint64_t flagOut;
  uint32_t channelId;
  uint32_t laneOrdinal;
  uint32_t kind;
  uint32_t postOp;
};

struct alignas(16) flagcxRingLaneDesc {
  uint64_t firstTrigger;
  uint64_t numTriggers;
  uint64_t scratchChannelOffsetBytes;
  uint32_t channelId;
  uint32_t ringIndex;
  int32_t prevLocalRank;
  int32_t nextLocalRank;
  uint32_t nRanks;
  uint32_t reserved;
};

struct alignas(128) flagcxRingCounterLine {
  uint64_t value;
  uint8_t padding[120];
};

struct alignas(128) flagcxRingChannelProgress {
  flagcxRingCounterLine head;
  flagcxRingCounterLine tail;
  uint64_t sendStep;
  uint64_t recvStep;
  uint8_t padding[112];
};

static_assert(sizeof(flagcxRingStepTrigger) % 16 == 0,
              "RingStep trigger must preserve 16-byte ABI granularity");
static_assert(alignof(flagcxRingStepTrigger) >= 16,
              "RingStep trigger must be at least 16-byte aligned");
static_assert(sizeof(flagcxRingLaneDesc) % 16 == 0,
              "Ring lane descriptor must preserve 16-byte ABI granularity");
static_assert(alignof(flagcxRingLaneDesc) >= 16,
              "Ring lane descriptor must be at least 16-byte aligned");
static_assert(offsetof(flagcxRingChannelProgress, tail) -
                      offsetof(flagcxRingChannelProgress, head) >=
                  128,
              "Ring head and tail must occupy distinct cache lines");
static_assert(sizeof(flagcxRingChannelProgress) % 128 == 0,
              "Ring progress must preserve cache-line granularity");
#endif // FLAGCX_KERNEL_CORE_H_
