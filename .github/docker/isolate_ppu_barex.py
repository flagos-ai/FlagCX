"""Namespace the legacy BAREX UNICM dependency without replacing runtime UNICM."""
import argparse
import hashlib
import json
from pathlib import Path

import lief


def isolate(barex_path, unicm_path, output):
    barex = lief.ELF.parse(str(barex_path))
    unicm = lief.ELF.parse(str(unicm_path))
    if barex is None or unicm is None:
        raise RuntimeError('Cannot parse donor libraries')
    names = {symbol.name for symbol in unicm.dynamic_symbols
             if symbol.name.startswith('unicm_') and symbol.exported}
    if 'unicm_init2' not in names:
        raise RuntimeError('Expected UNICM ABI is absent from donor')
    imported = {symbol.name for symbol in barex.dynamic_symbols
                if symbol.name.startswith('unicm_') and symbol.imported}
    if not imported or not imported.issubset(names):
        raise RuntimeError('BAREX and donor UNICM symbol sets do not match')
    soname = 'libflagcx_barex_unicm.so'
    needed = barex.get_library('libunicm.so')
    requirement = barex.find_version_requirement('libunicm.so')
    if needed is None or requirement is None:
        raise RuntimeError('Expected versioned BAREX dependency is absent')
    needed.name = soname
    requirement.name = soname
    found_soname = False
    for entry in unicm.dynamic_entries:
        if isinstance(entry, lief.ELF.DynamicSharedObject):
            entry.name = soname
            found_soname = True
    if not found_soname:
        raise RuntimeError('Donor UNICM has no SONAME')
    for binary in (unicm, barex):
        for symbol in binary.dynamic_symbols:
            if symbol.name in names:
                symbol.name = 'flagcx_barex_' + symbol.name
    output.mkdir(parents=True, exist_ok=True)
    targets = [(unicm, output / soname),
               (barex, output / 'libaccl_barex.so.1.5.2')]
    for binary, path in targets:
        binary.write(str(path))
        check = lief.ELF.parse(str(path))
        if check is None or any(s.name.startswith('unicm_')
                                for s in check.dynamic_symbols):
            raise RuntimeError('Failed to isolate UNICM symbols in ' + str(path))
    manifest = {
        'renamed_symbols': sorted(names),
        'donor_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (barex_path, unicm_path)},
        'isolated_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for _, p in targets},
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Isolated', len(names), 'UNICM exports and', len(imported), 'BAREX imports')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--barex', type=Path, required=True)
    parser.add_argument('--unicm', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    isolate(args.barex, args.unicm, args.output)
