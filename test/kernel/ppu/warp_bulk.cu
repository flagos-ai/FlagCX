// Copyright (c) 2026 BAAI. All rights reserved.
// Compile with hgcc -x hg -arch=ppu_10 and USE_PPU_ADAPTOR. Two peer GPUs
// required.
#include "device_api/platform_traits.h"
#include <cstdio>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if ((expr) != hggcSuccess) {                                               \
      std::fprintf(stderr, "Failed: %s at %d\n", #expr, __LINE__);             \
      return 1;                                                                \
    }                                                                          \
  } while (0)

using Intrin = PlatformTraits<PpuPlatform>::Intrin;
using CoopOps = PlatformTraits<PpuPlatform>::CoopOps;
using Warp = PlatformTraits<PpuPlatform>::CoopWarp;

__global__ void sendWarp(const uint32_t *src, uint32_t *local, uint32_t *peer) {
#if defined(__HGGC_ARCH__)
  const auto lane = Intrin::lane();
  Bulk16 data = CoopOps::load(Warp{}, src, WarpStriped4x32{});
  for (int j = 0; j < 4; ++j)
    data.words[j] ^= 0xa5000000u + 32 * j + lane;
  CoopOps::store(Warp{}, local, data, WarpStriped4x32{});
  CoopOps::store<true>(Warp{}, peer, data, WarpStriped4x32{});
  Intrin::threadfenceSystem();
#endif
}

__global__ void copyWarp(const uint32_t *src, uint32_t *local, uint32_t *peer,
                         size_t count) {
#if defined(__HGGC_ARCH__)
  CoopOps::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal>(
      Warp{}, local, src, count);
  CoopOps::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal, false,
                true>(Warp{}, peer, src, count);
  Intrin::threadfenceSystem();
#endif
}

__global__ void readWarp(const uint32_t *src, uint32_t *dst) {
#if defined(__HGGC_ARCH__)
  Bulk16 data = CoopOps::load<true>(Warp{}, src, WarpStriped4x32{});
  for (int j = 0; j < 4; ++j)
    dst[32 * j + Intrin::lane()] = data.words[j];
#endif
}

__global__ void recvCopyWarp(const uint32_t *src, uint32_t *dst, size_t count) {
#if defined(__HGGC_ARCH__)
  CoopOps::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal, true,
                false>(Warp{}, dst, src, count);
#endif
}

int main() {
  constexpr unsigned kWords = 140; // 512B bulk chunk + 48B tail
  uint32_t input[kWords], output[kWords];
  for (unsigned i = 0; i < kWords; ++i)
    input[i] = 0x12345678u * (i + 1);
  void *a = nullptr, *b = nullptr;
  CHECK(hggcSetDevice(1));
  CHECK(hggcMalloc(&b, 4096));
  CHECK(hggcSetDevice(0));
  CHECK(hggcDeviceEnablePeerAccess(1, 0));
  CHECK(hggcMalloc(&a, 4096));
  auto aligned = [](void *p) {
    return reinterpret_cast<uint32_t *>((reinterpret_cast<uintptr_t>(p) + 511) &
                                        ~uintptr_t(511));
  };
  auto local = aligned(a);
  auto peer = aligned(b);
  CHECK(hggcMemcpy(local, input, sizeof(input), hggcMemcpyHostToDevice));
  sendWarp<<<1, 32>>>(local, local + 256, peer);
  copyWarp<<<1, 32>>>(local, local + 384, peer + 256, kWords);
  CHECK(hggcDeviceSynchronize());
  CHECK(hggcDeviceDisablePeerAccess(1));
  for (int device = 0; device < 2; ++device) {
    CHECK(hggcSetDevice(device));
    if (device) {
      readWarp<<<1, 32>>>(peer, peer + 128);
      recvCopyWarp<<<1, 32>>>(peer + 256, peer + 512, kWords);
      CHECK(hggcDeviceSynchronize());
    }
    CHECK(hggcMemcpy(output, device ? (peer + 128) : (local + 256),
                     128 * sizeof(uint32_t), hggcMemcpyDeviceToHost));
    for (unsigned i = 0; i < 128; ++i) {
      if (output[i] != (input[i] ^ (0xa5000000u + i))) {
        std::fprintf(stderr, "Incorrect bulk device %d word %u\n", device, i);
        return 1;
      }
    }
    CHECK(hggcMemcpy(output, device ? (peer + 512) : (local + 384),
                     sizeof(output), hggcMemcpyDeviceToHost));
    for (unsigned i = 0; i < kWords; ++i) {
      if (output[i] != input[i]) {
        std::fprintf(stderr, "Incorrect CoopOps copy device %d word %u\n",
                     device, i);
        return 1;
      }
    }
    CHECK(hggcFree(device ? b : a));
  }
  std::puts("PPU warp bulk: PASS");
  return 0;
}
