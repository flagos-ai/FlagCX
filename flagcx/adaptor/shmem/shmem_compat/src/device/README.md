Empty on purpose: this directory must exist so that `-I<here>/src/device`
resolves cann-shmem's `#include "../host_device/shmemi_host_device_constant.h"`
to `../src/host_device/shmemi_host_device_constant.h` when a pip wheel omits
that file. See the header in `../host_device/`.
