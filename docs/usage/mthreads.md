# Mthreads MUSA

## Software Stack

| Component | Version |
| --- | --- |
| FlagOS Runtime | MUSA 5.2.0 |
| MUSA runtime image | flagos-runtime-mthreads-musa5.2.0 |
| FlagCX Python wheel | 0.14.1+musa5.2.0 |
| Python package index | FlagOS Mthreads PyPI |

The CI image uses the pinned FlagOS Runtime digest from .github/configs/mthreads.yml.
Runtime dependencies are installed in the base stage. The dev stage adds build,
debugging, MPI, and test tooling; the test stage remains a minimal runtime for
smoke-test environments.

## Build the CI Image

    docker build --target dev -f .github/docker/Dockerfile.mthreads-ci -t flagcx-mthreads-ci .

The image build sets PYTHONPATH=/opt/triton so pip resolves the Triton package
provided by the Runtime instead of installing an upstream copy.
