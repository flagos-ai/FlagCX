/**
 * Compatibility copy of cann-shmem's
 * src/host_device/shmemi_host_device_constant.h.
 *
 * The cann-shmem 1.6.0 pip wheel ships only include/ and src/device (setup.py
 * copies those two trees), but the shipped
 * src/device/gm2gm/engine/shmem_device_udma.hpp includes
 * "../host_device/shmemi_host_device_constant.h". <shmem.h> reaches that .hpp
 * unconditionally on the device pass, so without this header no Ascend device
 * translation unit that includes <shmem.h> compiles against the wheel.
 *
 * The root is placed LAST on the include path (Makefile, test/make.inc,
 * bindings/ir/ascend/Makefile, check_shmem.sh), so a source install that ships
 * the real src/host_device still compiles its own copy; this is fallback only.
 *
 * The constants size UDMA queues. This backend never opens UDMA on 910B/910C
 * (the vendor's own ACLSHMEM_UDMA_SUPPORTED is 0 off __NPU_ARCH__ 3510), but
 * the names and values are part of the interface the vendor header uses, so
 * they must match. Remove this tree once the wheel carries src/host_device.
 */
#ifndef SHMEMI_HOST_DEVICE_CONSTANT_H
#define SHMEMI_HOST_DEVICE_CONSTANT_H

#include <stdint.h>

namespace shm {

constexpr uint32_t UDMA_CQ_DEPTH_DEFAULT = 32768;
constexpr uint32_t UDMA_SQ_DEPTH_DEFAULT = 8192;
constexpr uint32_t UDMA_RQ_DEPTH_DEFAULT = 256;
constexpr uint32_t UDMA_MAX_SQE_BB_NUM = 4;
constexpr uint32_t UDMA_SQ_BASKBLK_CNT =
    UDMA_SQ_DEPTH_DEFAULT * UDMA_MAX_SQE_BB_NUM;

} // namespace shm

#endif
