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

## CI transport settings

MetaX unit suites keep the existing CI signal and HCA settings. The CI setup
does not force `FLAGCX_SIGNAL_HOST_ENABLE` or narrow the default
`FLAGCX_IB_HCA` list. Setting either variable on the self-hosted runner does
not pass it into managed unit-test containers. For CI diagnosis, set the
override inside the workload container; when reproducing locally, pass it
explicitly to Docker, for example:

```bash
docker run --env FLAGCX_SIGNAL_HOST_ENABLE=1 \
  --env FLAGCX_IB_HCA=bnxt_roce0,bnxt_roce1 \
  <image> <command>
```
