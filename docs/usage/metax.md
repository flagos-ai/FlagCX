# MetaX

## Software Stack

| Component | Version |
| --- | --- |
| FlagOS Runtime | MetaX MACA 3.10.1.11 |
| Runtime image | flagos-runtime-metax-maca3.10.1.11 |
| Runtime digest | sha256:4b4dae74dacdabf275fd3ea01b48770de30377d3f05dcb875bcfa9f0e867475a |
| CI image recipe | docker/metax/Dockerfile |

The image recipe follows the base, dev, and test stage layout. Base contains
the pinned accelerator runtime, dev adds build and CI tools, and test is the
minimal runtime stage. Pip installs must use PYTHONPATH=/opt/triton so the
Runtime-provided Triton package remains visible.

The MetaX platform workflow uses Bash as its shell. Its configured CI image is
not switched to a candidate until UT, FT, E2E, and benchmark validation passes
and the published image digest is available.

## Device API CI transport

The `device_api` and `device_api_unified_ir` suites use
`FLAGCX_SIGNAL_HOST_ENABLE=1`: the current MACA GPU signal-memory path fails
one-sided IPut on the C550 runner, while the native host-mapped signal path
passes the same tests. Payload communication still uses RoCE.

The default HCA list for these two suites and `symmem` temporarily excludes `bnxt_roce1`
on the CI runner (`0000:4b:00.0`). A standalone `ibv_create_cq` probe fails
with `ETIMEDOUT`, and the kernel reports `Create HW CQ failed` / `rc=-110`.
Restore this HCA after the infrastructure team repairs and validates the
driver/firmware path. An explicit `FLAGCX_IB_HCA` override remains supported.
No test cases, message sizes, or invocation modes are removed.
