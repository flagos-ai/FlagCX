# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Low-level TP8 sum for a single peer-accessible MUSA host.

Call prepare() before capture. The caller owns IPC mappings and stream ordering.
Each rank needs zeroed signal storage of prepare() + maximum message bytes
and a separate staging buffer of maximum message bytes. Pass the eight signal
addresses as a CPU int64 tensor. Unregistered launches take CPU staging
addresses, while registered launches read device-resident input addresses.
Keep these allocations and all graph slots alive until the last replay retires.

All ranks must submit the same sequence of contiguous, 16-byte aligned BF16
messages with matching outputs. The validated policies are shot 4 for captured
messages up to 256 KiB and shot 2 for larger messages or eager execution.
"""
from functools import cache

from .jit import load_musa_jit, load_musa_pybind


def _flags(shot):
    threads, blocks = (512, 120) if shot == 4 else (768, 80)
    return (
        "-Wno-error=address-of-temporary",
        "-fmusa-flush-denormals-to-zero",
        "-fno-signed-zeros",
        f"-DSGL_CUSTOM_AR_THREADS={threads}",
        f"-DSGL_CUSTOM_AR_BLOCKS={blocks}",
        "-DSGL_CUSTOM_AR_MAX_BLOCKS=120",
        "-DSGL_CUSTOM_AR_ATOMIC_BARRIER=1",
        "-DSGL_CUSTOM_AR_VECTOR_LOAD=0",
        f"-DSGL_CUSTOM_AR_DYNAMIC_BLOCKS={0 if shot == 4 else 1}",
    )


@cache
def _module(shot):
    return load_musa_jit(
        f"flagcx_musa_ar_tp8_s{shot}",
        ("distributed/custom_all_reduce.mu",),
        extra_musa_cflags=_flags(shot),
    )


@cache
def _pybind_module(shot):
    name = f"flagcx_musa_ar_tp8_s{shot}_pybind"
    return load_musa_pybind(
        name,
        (
            "distributed/custom_all_reduce.mu",
            "distributed/custom_all_reduce_pybind.cpp",
        ),
        extra_cflags=(f"-DSGL_CUSTOM_AR_TORCH_NS={name}",),
        extra_musa_cflags=_flags(shot),
    )


def prepare():
    """Build the TP8 launchers before capture and return signal bytes per rank."""
    for shot in (2, 4):
        _module(shot)
        _pybind_module(shot)
    return int(_module(2).sgl_musa_custom_ar_meta_size())


def launch_registered(rank_data, signals, out, local_meta, rank, shot):
    """Record a TP8 sum using a persistent device slot of eight input pointers."""
    _module(shot).sgl_musa_custom_ar_launch(
        rank_data, signals, out, local_meta, rank, 8, shot
    )


def launch_unregistered(rank_data, signals, tensor, out, local_meta, buffer, rank, shot):
    """Stage a rank-local input in shared memory and write the TP8 sum to out."""
    _pybind_module(shot).launch_unregistered(
        rank_data, signals, tensor, out, local_meta, buffer, rank, 8, shot
    )
