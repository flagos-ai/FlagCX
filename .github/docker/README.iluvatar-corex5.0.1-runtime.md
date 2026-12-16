# Iluvatar CoreX 5.0.1 FlagCX runtime

This image extends the FlagOS runtime pinned in the Dockerfile and installs
`flagcx==0.14.1+corex5.0.1` into its existing `/flagos` Python environment.
OpenMPI, RDMA development libraries, build tools and `gcovr==8.2` support the
source unit tests selected by `.github/configs/iluvatar.yml`.

Build from the repository root:

```sh
docker build --network host -f .github/docker/Dockerfile.iluvatar-corex5.0.1-runtime -t harbor.baai.ac.cn/flagos-dev/flagcx-iluvatar-corex5.0.1:0.14.1-runtime-20261203 .
```

The Ubuntu and Python package mirrors can be overridden with the
`UBUNTU_MIRROR` and `PIP_INDEX_URL` build arguments. Registry credentials
are supplied through `docker login` and are not part of the image.

Run the ten suites through the existing hardware CI entry point and platform
configuration: adaptor, core, device_api, device_api_host,
device_api_unified_ir, p2p, rma, runner, service and symmem. Each suite compiles
and tests the checked-out C++ source; the installed Python wheel is retained.
The existing CI filters and capability skips remain in effect.
The hardware configuration preserves the runner's four-device
`CUDA_VISIBLE_DEVICES` allocation, defaulting to `4,5,14,15` only when unset.
The first two and last two devices form the simulated MPI nodes; PXN uses the
full allocation. No device health selector substitutes other GPUs. An active
RDMA HCA and the device access specified in the platform YAML are required.
