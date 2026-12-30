#!/usr/bin/env python3
# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restore the vector pointer types lost by the PPU SDK's opaque-pointer conversion."""

import os
import re
import subprocess
import sys
from pathlib import Path

BULK = re.compile(r"@llvm\.ppu\.[\w.]*\.bulk\.[\w.]*?(b32x4|v4i32|b32x2|v2i32)(?:\.p\d+\w*)?\(")
P8 = "i8 addrspace(1)*"
OPERAND = re.compile(re.escape(P8) + r" (%[-\w.$]+)")


def restore_types(text):
    out = []
    n = 0
    for line in text.split("\n"):
        match = BULK.search(line) if P8 in line else None
        if match:
            width = 4 if match[1] in ("b32x4", "v4i32") else 2
            vector = f"<{width} x i32> addrspace(1)*"
            if line.lstrip().startswith("declare"):
                line = line.replace(P8, vector)
            else:
                indent = line[:len(line) - len(line.lstrip())]
                for value in OPERAND.findall(line):
                    cast = f"%flagcx.bulk.{n}"
                    n += 1
                    out.append(f"{indent}{cast} = bitcast {P8} {value} to {vector}")
                    line = line.replace(f"{P8} {value}", f"{vector} {cast}", 1)
        out.append(line)
    return "\n".join(out)


if __name__ == "__main__":
    subprocess.run([os.environ["FLAGCX_PPU_IR_FORMATTER"], *sys.argv[1:]], check=True)
    if "-S" in sys.argv and "-o" in sys.argv:
        output = Path(sys.argv[sys.argv.index("-o") + 1])
        ir = output.read_text()
        if ".bulk." in ir:
            output.write_text(restore_types(ir))
