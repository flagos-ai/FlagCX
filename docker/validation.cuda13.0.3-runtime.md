# CUDA 13.0.3 runtime validation (2026-12-03)

- Source: BrianPei/FlagCX `cuda-runtime`, base commit `ef2ed00ae30952f2981a615f51ff66df65d58699`, plus the changes in this commit.
- Image: `harbor.baai.ac.cn/flagos-dev/flagcx-nvidia-cuda13.0.3:0.14.1-runtime-20261203`
- Registry digest: `sha256:94b03a155b14bda2643e05bc49eb75aaa8035dd4097ff0808ccf05e2f63a3847`
- Hardware: 8 NVIDIA A100-SXM4-40GB; NVIDIA driver 580.173.02; active mlx5 RDMA.
- Wheel: `flagcx==0.14.1+cuda13.0.3` in `/flagos`; torch `2.13.0+cu130`.
- Smoke: installed wheel import, eight visible GPUs, and a CUDA tensor reduction passed.
- Unit suites used `run_unit_test.sh .github/scripts/set_env/cuda.sh <suite>` in isolated Docker containers with the CUDA YAML's GPU/RDMA options.
- `adaptor` and `core` used the default compiler architectures. Subsequent GPU builds used `DEVICE_COMPILER_GENCODE=-gencode=arch=compute_80,code=sm_80` for this A100 host. Other GPU architectures were not executed.
- CI exclusions and capability skips were preserved; no new exclusions were added. Capability skips are not counted as executed tests.
- `device_traits` initially failed because CCCL requires C++17; its Makefile was corrected and the suite passed on retry.
- Torch API initially lacked CUDA math-library headers; these were added to the Dockerfile and both homogeneous and heterogeneous modes passed on retry.
- The final image adds CUDA math-library development packages to the image used for unit testing. Torch API was tested on that final image; unit suites were not all repeated after that dependency-only addition.
- Server build and test logs: `/data/flagcx/runtime-cuda1303-20261203/` (`test-logs/`, build logs, pip/dpkg manifests, and push logs).

| Suite | Result |
| --- | --- |
| adaptor | PASS |
| core | PASS |
| device_api | PASS |
| device_api_host | PASS |
| device_api_unified_ir | PASS |
| device_traits | PASS |
| p2p | PASS |
| rma | PASS |
| runner | PASS |
| service | PASS |
| symmem | PASS |
| torch-api | PASS |
