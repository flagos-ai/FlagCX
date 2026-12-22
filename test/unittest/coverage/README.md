# Coverage-focused unit tests

Tests in this directory are compiled into an existing component unit-test
binary and run through the normal unit-test entry point. They must exercise
FlagCX production behavior with meaningful assertions.

The initial host-side C++ coverage cases exercise environment parameter parsing
and configuration-file loading. The gcov report covers instrumented host
translation units. CUDA device instructions are reported separately because
the current GCC/gcov backend does not measure device execution.
