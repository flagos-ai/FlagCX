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

using Ops = PlatformTraits<PpuPlatform>::Intrin;

__global__ void sendWarp(const uint32_t *src, uint32_t *local, uint32_t *peer) {
#if defined(__HGGC_ARCH__)
  const auto lane = Ops::lane();
  Bulk16 data = Ops::bulkLoad(src);
  for (int j = 0; j < 4; ++j)
    data.words[j] ^= 0xa5000000u + 32 * j + lane;
  Ops::bulkStore(local, data);
  Ops::remoteBulkStore(peer, data);
  Ops::threadfenceSystem();
#endif
}

__global__ void readWarp(const uint32_t *src, uint32_t *dst) {
#if defined(__HGGC_ARCH__)
  Bulk16 data = Ops::bulkLoad<true>(src);
  for (int j = 0; j < 4; ++j)
    dst[32 * j + Ops::lane()] = data.words[j];
#endif
}

int main() {
  uint32_t input[128], output[128];
  for (unsigned i = 0; i < 128; ++i)
    input[i] = 0x12345678u * (i + 1);
  void *a = nullptr, *b = nullptr;
  CHECK(hggcSetDevice(1));
  CHECK(hggcMalloc(&b, 1536));
  CHECK(hggcSetDevice(0));
  CHECK(hggcDeviceEnablePeerAccess(1, 0));
  CHECK(hggcMalloc(&a, 1536));
  auto aligned = [](void *p) {
    return reinterpret_cast<uint32_t *>((reinterpret_cast<uintptr_t>(p) + 511) &
                                        ~uintptr_t(511));
  };
  auto local = aligned(a);
  auto peer = aligned(b);
  CHECK(hggcMemcpy(local, input, sizeof(input), hggcMemcpyHostToDevice));
  sendWarp<<<1, 32>>>(local, local + 128, peer);
  CHECK(hggcDeviceSynchronize());
  CHECK(hggcDeviceDisablePeerAccess(1));
  for (int device = 0; device < 2; ++device) {
    CHECK(hggcSetDevice(device));
    if (device) {
      readWarp<<<1, 32>>>(peer, peer + 128);
      CHECK(hggcDeviceSynchronize());
    }
    CHECK(hggcMemcpy(output, (device ? peer : local) + 128, sizeof(output),
                     hggcMemcpyDeviceToHost));
    for (unsigned i = 0; i < 128; ++i) {
      if (output[i] != (input[i] ^ (0xa5000000u + i))) {
        std::fprintf(stderr, "Incorrect device %d word %u\n", device, i);
        return 1;
      }
    }
    CHECK(hggcFree(device ? b : a));
  }
  std::puts("PPU warp bulk: PASS");
  return 0;
}
