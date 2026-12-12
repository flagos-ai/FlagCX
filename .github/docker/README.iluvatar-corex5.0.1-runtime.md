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
The hardware configuration selects four idle devices after bounded context probes and requires
an active RDMA HCA and the device access specified in the platform YAML.
