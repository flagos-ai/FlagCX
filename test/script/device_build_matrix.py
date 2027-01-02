"""Independent expectations for the native kernel and bitcode test drivers."""
from typing import NamedTuple


class Native(NamedTuple):
    directory: str
    suffix: str
    backends: tuple
    compiler: str = "DEVICE_COMPILER"


NATIVE = {
    "nvidia": Native("nvidia", "cu", ("default", "ccl", "shmem")),
    "ppu": Native("ppu", "cu", ("default", "ccl"), "HGGC_BIN"),
    "du": Native("du", "hip", ("default", "shmem")),
    "ascend": Native("ascend", "asc", ("default", "shmem")),
    "musa": Native("musa", "mu", ("default",)),
    "metax": Native("maca", "cu", ("default",)),
    "iluvatar": Native("iluvatar", "cu", ("default",)),
    "kunlunxin": Native("klx", "xpu", ("shmem",), "XPU_CLANG"),
    "enflame": Native("enflame", "tops", ("ccl",)),
}

# IR compiler, architecture selector, default and alternate architecture.
SPECS = {
    "nvidia": ("CLANG", "BITCODE_LIB_ARCH", "sm_80", "sm_90"),
    "du": ("HIP_CLANG", "BITCODE_LIB_ARCH", "gfx906", "gfx928"),
    "iluvatar": ("COREX_CLANG", "BITCODE_LIB_ARCH", "ivcore11", None),
    "musa": ("MCC", "MUSA_ARCH", "mp_31", "mp_32"),
    "ppu": ("HGGC_BIN", "BITCODE_LIB_ARCH", "ppu001", "ppu0015"),
    "metax": ("MXCC", "BITCODE_LIB_ARCH", "xcore1000", "xcore2000"),
    "kunlunxin": ("XPU_CLANG", "XPU_ARCH", "xpu3", None),
    "ascend": ("BISHENG", "ASCEND_SOC", "Ascend910_9382", "Ascend910B1"),
    "enflame": ("TOPSCC", "BITCODE_LIB_ARCH", "gcu400", "gcu410"),
}
