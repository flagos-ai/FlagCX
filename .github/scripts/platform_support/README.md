# Platform Support Helpers

This directory contains hardware probes, runtime capability checks, and host
inventory helpers. These files are called by platform workload launchers or
environment setup scripts; they are not workflow entry points.

Keep platform workload and performance launchers in `../ci/<platform>/`, shared
orchestration in `../common/`, and environment setup in `../set_env/`.
