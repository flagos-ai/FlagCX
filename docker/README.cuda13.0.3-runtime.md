# FlagCX CUDA 13.0.3 CI runtime

The image extends FlagOS runtime 2.3.0 (pinned by digest), retains its
`/flagos` Python environment, and installs `flagcx==0.14.1+cuda13.0.3`.
CUDA compiler/headers, NCCL headers, OpenMPI and RDMA development libraries
support compiling the source unit tests selected by `.github/configs/cuda.yml`.
The wheel remains installed; CI compiles and tests the checked-out source.

Build from the repository root:

```sh
docker build --network host -f docker/Dockerfile.cuda13.0.3-runtime \
  -t harbor.baai.ac.cn/flagos-dev/flagcx-nvidia-cuda13.0.3:0.14.1-runtime-20261203 .
```

Run each suite through `.github/scripts/ci/run_hardware_container.sh` using
the image, Docker arguments, and environment script from the CUDA configuration.
That entry point preserves CI exclusions and capability checks. GPU/RDMA tests
require an NVIDIA driver compatible with CUDA 13, GPUs, active RDMA devices,
and the device access configured in the CUDA YAML. Registry credentials must
be supplied with `docker login`; they are never included in the build context.
