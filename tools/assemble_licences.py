#!/usr/bin/env python3
"""Assemble THIRD_PARTY_LICENSES/ for a release archive, and refuse native code without a notice.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Besides the add-on's own code, the frozen bundle carries audio.cpp
(Apache-2.0), built by tools/build_native.py with one patch of ours, with
ggml (MIT), cJSON (MIT), libyaml (MIT) and llama.cpp's tokenizer (MIT)
compiled in, and on Linux parts of the GCC runtime; CPython with the native
libraries its standard modules link against (OpenSSL among them, for the
download), the PyInstaller bootloader (GPL-2.0-or-later with the bootloader
exception), the pure-Python packages in PYTHON_PACKAGES and, on Windows, the
C runtime. The model is downloaded, not bundled; models/README.md describes
it, with the one file of Ming-3.0-tts's code the add-on carries.

The notices committed in THIRD_PARTY_LICENSES/ are copied as they are;
audio.cpp's own (its licence, our patch, and the licences of what the
library compiles in) from build/licences/audiocpp/, where
tools/build_native.py puts them. CPython's licence comes from the interpreter
running this script (the one that froze the bundle), PyInstaller's and the
Python packages' from their installed distributions.

Then every native file in the bundle (ELF, Mach-O or PE, whatever its name)
must match a rule below, and the notice that rule names must be in the output.
Anything else fails the build: a library new to the bundle has to come with its
licence before it ships. The result is indexed in THIRD_PARTY_LICENSES/README.md.

    python tools/assemble_licences.py --bundle dist/ming-addon \
        --out release-staging/THIRD_PARTY_LICENSES
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import sys
import sysconfig
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIOCPP_LICENCES = REPO_ROOT / 'build' / 'licences' / 'audiocpp'

# (pattern on the lower-cased file name, notice inside THIRD_PARTY_LICENSES/, component)
RULES = [
    (r'^ming-addon(\.exe)?$', 'pyinstaller/COPYING.txt', 'PyInstaller bootloader'),
    (r'^(lib)?audiocpp[\d.]*\.(so|dylib|dll)', 'audiocpp/LICENSE', 'audio.cpp'),  # with ggml linked in on macOS
    (r'^(lib)?ggml(-base|-cpu-[\w]+)?[\d.]*\.(so|dylib|dll)', 'audiocpp/third_party/ggml/LICENSE', 'ggml'),
    (r'^(libpython3[\d.]*\.(so|dylib)[\d.]*|python3\d*\.dll|python)$', 'python/LICENSE.txt', 'CPython'),
    (r'(\.cpython-[^/]+\.(so|dylib)|\.pyd)$', 'python/LICENSE.txt', 'CPython extension module'),
    (r'^libffi[-.\d]*\.(so|dylib|dll)', 'python-runtime-libs/libffi-LICENSE', 'libffi'),
    (r'^libexpat[-.\d]*\.(so|dylib|dll)', 'python-runtime-libs/expat-COPYING', 'Expat'),
    (r'^(libz\.(so|dylib)|zlib\d*\.dll)', 'python-runtime-libs/zlib-LICENSE', 'zlib'),
    # OpenSSL 1.1.1 (the Linux build's, from AlmaLinux 8) is under the OpenSSL
    # and SSLeay licences; OpenSSL 3 under Apache-2.0.
    (r'^lib(ssl|crypto)\.so\.1\.1', 'python-runtime-libs/openssl-1.1-LICENSE.txt', 'OpenSSL 1.1.1'),
    (r'^lib(ssl|crypto)[-.\d]', 'python-runtime-libs/openssl-LICENSE.txt', 'OpenSSL'),
    # Excluded from the bundle by pyinstaller.spec. Listed so that, should one
    # come back, the build names the notice to commit instead of a bare file.
    (r'^libbz2', 'python-runtime-libs/bzip2-LICENSE', 'bzip2'),
    (r'^liblzma', 'python-runtime-libs/xz-COPYING', 'XZ Utils'),
    (r'^libzstd', 'python-runtime-libs/zstd-LICENSE', 'zstd'),
    (r'^libmpdec', 'python-runtime-libs/mpdecimal-LICENSE', 'mpdecimal'),
    (r'^libuuid', 'python-runtime-libs/libuuid-COPYING', 'libuuid'),
    (r'^(libsqlite3|sqlite3\.dll)', 'python-runtime-libs/sqlite-NOTICE.txt', 'SQLite'),
    (r'^(vcruntime140(_1|_threads)?|msvcp140(_\w+)?|vcomp140|concrt140)\.dll$', 'msvc-runtime/NOTICE.txt',
     'Microsoft C runtime'),
    (r'^(ucrtbase|api-ms-win-[\w-]+)\.dll$', 'msvc-runtime/NOTICE.txt', 'Universal C runtime'),
]
# Pure-Python packages frozen into the executable's archive: inflect, which
# spells out English numbers, and what it imports. Their licence files come
# from their installed distributions.
PYTHON_PACKAGES = ('inflect', 'jaraco.functools', 'more-itertools', 'typeguard', 'typing_extensions')
_LICENCE_FILE = re.compile(r'(^|/)(LICEN[CS]E|COPYING|NOTICE)[^/]*$', re.I)

_COMPILED = [(re.compile(pattern), notice, component) for pattern, notice, component in RULES]

_MACHO_MAGIC = {b'\xfe\xed\xfa\xce', b'\xfe\xed\xfa\xcf', b'\xce\xfa\xed\xfe',
                b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca'}


def is_native(path: Path) -> bool:
    with path.open('rb') as handle:
        head = handle.read(4)
    return head == b'\x7fELF' or head[:2] == b'MZ' or head in _MACHO_MAGIC


def rule_for(name: str) -> tuple[str, str] | None:
    lowered = name.lower()
    for pattern, notice, component in _COMPILED:
        if pattern.search(lowered):
            return notice, component
    return None


def cpython_licence() -> Path:
    stdlib = Path(sysconfig.get_paths()['stdlib'])
    for candidate in (Path(sys.base_prefix) / 'LICENSE.txt', stdlib / 'LICENSE.txt',
                      Path(sys.base_prefix) / 'LICENSE'):
        if candidate.is_file():
            return candidate
    raise SystemExit(f'FATAL: no CPython licence next to {sys.base_prefix} or in {stdlib}')


def pyinstaller_licence() -> tuple[Path, str]:
    try:
        dist = distribution('pyinstaller')
    except PackageNotFoundError:
        raise SystemExit('FATAL: PyInstaller is not installed in this interpreter') from None
    for entry in dist.files or []:
        if Path(str(entry)).name == 'COPYING.txt':
            path = Path(dist.locate_file(entry))
            if path.is_file():
                return path, dist.version
    raise SystemExit('FATAL: PyInstaller is installed but ships no COPYING.txt')


def package_licences(out: Path) -> list[str]:
    """Copy each of PYTHON_PACKAGES' licence files into python-packages/<name>/."""
    problems = []
    for name in PYTHON_PACKAGES:
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            problems.append(f'{name} is not installed in this interpreter')
            continue
        files = [entry for entry in dist.files or [] if _LICENCE_FILE.search(str(entry).replace('\\', '/'))]
        if not files:
            problems.append(f'{name} {dist.version} ships no licence file')
            continue
        folder = out / 'python-packages' / dist.metadata['Name']
        folder.mkdir(parents=True, exist_ok=True)
        for entry in files:
            shutil.copyfile(dist.locate_file(entry), folder / Path(str(entry)).name)
        (folder / 'SOURCE.txt').write_text(
            f'{dist.metadata["Name"]} {dist.version}, frozen into the add-on executable.\n'
            f'Licence: {dist.metadata.get("License-Expression") or dist.metadata.get("License") or "see the files here"}\n',
            encoding='utf-8')
    return problems


def assemble(bundle: Path, out: Path) -> list[tuple[str, str, str]]:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO_ROOT / 'THIRD_PARTY_LICENSES', out)
    if not (AUDIOCPP_LICENCES / 'LICENSE').is_file():
        raise SystemExit(f'FATAL: no {AUDIOCPP_LICENCES / "LICENSE"}; run tools/build_native.py')
    shutil.copytree(AUDIOCPP_LICENCES, out / 'audiocpp')

    python_licence = cpython_licence()
    (out / 'python').mkdir()
    shutil.copyfile(python_licence, out / 'python' / 'LICENSE.txt')
    (out / 'python' / 'SOURCE.txt').write_text(
        f'CPython {platform.python_version()}, the interpreter that froze this add-on.\n'
        f'Licence copied from {python_licence}.\n', encoding='utf-8')
    licence, version = pyinstaller_licence()
    (out / 'pyinstaller').mkdir()
    shutil.copyfile(licence, out / 'pyinstaller' / 'COPYING.txt')
    (out / 'pyinstaller' / 'SOURCE.txt').write_text(
        f'PyInstaller {version}. Its bootloader is the add-on executable; the GPL-2.0\n'
        f'bootloader exception in COPYING.txt allows distributing it with this program.\n',
        encoding='utf-8')

    rows: list[tuple[str, str, str]] = []
    problems: list[str] = package_licences(out)
    for path in sorted(p for p in bundle.rglob('*') if p.is_file() and not p.is_symlink()):
        relative = 'bin/' + path.relative_to(bundle).as_posix()
        if not is_native(path):
            continue
        match = rule_for(path.name)
        if match is None:
            problems.append(f'{relative}: native file with no licence rule')
            continue
        notice, component = match
        if not (out / notice).is_file():
            problems.append(f'{relative}: {component} needs THIRD_PARTY_LICENSES/{notice}, which is not committed')
            continue
        rows.append((relative, component, notice))
    # On macOS ggml is linked into libaudiocpp; elsewhere it is beside it.
    if not any(row[1] == 'audio.cpp' for row in rows):
        problems.append('the bundle has no audio.cpp')
    required = ['audiocpp/audiocpp-step-callback.patch', 'audiocpp/third_party/ggml/LICENSE',
                'audiocpp/third_party/cJSON/LICENSE', 'audiocpp/third_party/libyaml/License',
                'audiocpp/third_party/llama-tokenizer/LICENSE',
                'models/README.md', 'models/Ming-3.0-tts-MIT.txt']
    if sys.platform.startswith('linux'):
        # Parts of libstdc++ and libgcc are linked into audio.cpp's libraries.
        required += ['gcc-runtime/COPYING.RUNTIME', 'gcc-runtime/COPYING3']
    for notice in required:
        if not (out / notice).is_file():
            problems.append(f'THIRD_PARTY_LICENSES/{notice} is not there')
    if problems:
        raise SystemExit('FATAL: licences are incomplete:\n  ' + '\n  '.join(problems))

    lines = ['# Third-party licences', '',
             'Everything frozen into this add-on, and the notice in this folder that covers it.', '',
             'audio.cpp is built from its source at the commit `bin/_internal/native.json` names, with',
             'one change of ours: [audiocpp/audiocpp-step-callback.patch](audiocpp/audiocpp-step-callback.patch).', '',
             'The Python packages frozen into the executable, with their licences, are in',
             '[python-packages/](python-packages/): ' + ', '.join(PYTHON_PACKAGES) + '.', '',
             '| File | Component | Notice |', '|------|-----------|--------|']
    lines += [f'| `{relative}` | {component} | [{notice}]({notice}) |' for relative, component, notice in rows]
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return rows


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle', type=Path, required=True, help='the PyInstaller onedir output')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    rows = assemble(args.bundle, args.out)
    print(f'{len(rows)} bundled file(s) covered:')
    for relative, component, notice in rows:
        print(f'  {relative}  ->  {notice}  ({component})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
