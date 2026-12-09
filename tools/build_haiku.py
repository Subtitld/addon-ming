"""Build the Haiku release zip.

    python3.14 tools/build_haiku.py [--out DIR]

PyInstaller has no Haiku bootloader, so on Haiku the add-on is not frozen: it
runs on HaikuPorts' Python. The zip holds, under the folder the manifest's
`executable` names:

    bin/ming-addon        shell launcher (the manifest's executable)
    bin/boot.py             puts app/ and lib/ on sys.path, calls main()
    bin/app/                this add-on's own package
    bin/app/build/assets/   audio.cpp's library and its ggml libraries
    bin/lib/                pure-Python wheels from haiku/requirements.txt

plus manifest.json, LICENSE and README.md at the root, as on the other
platforms. Everything else the add-on imports comes from Haiku packages the
manifest lists in `haiku_packages`; Subtitld checks they are installed and
offers to install the missing ones with pkgman.

build/assets/ goes where a run from source finds it, next to the package, so
the add-on needs no Haiku case to find audio.cpp.

audio.cpp is built on Haiku, so this runs there (the build VM), not in the
release workflow. Haiku's Python has no pip there, so the wheels are
downloaded elsewhere and handed over with --wheels:

    pip download --no-deps --only-binary :all: --platform any --implementation py \
        -r haiku/requirements.txt -d wheels/        # anywhere with pip
    python3.14 tools/build_native.py               # on Haiku
    python3.14 tools/build_haiku.py --wheels wheels/
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import stat
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORM_LABEL = 'haiku-x86_64'

LAUNCHER = '''#!/bin/sh
# Subtitld add-on launcher for Haiku: runs the add-on on HaikuPorts' Python.
# Shell builtins and the package's own path only: the add-on may be started
# with a PATH that has neither dirname nor Python on it.
case $0 in */*) here=${{0%/*}} ;; *) here=. ;; esac
here=$(cd "$here" && pwd -P)
exec /boot/system/bin/{python} -I "$here/boot.py" "$@"
'''

# -I: no PYTHONPATH, user site or script folder from whoever started us
# (Subtitld's own environment must not leak into the add-on).
BOOT = '''import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'app'), os.path.join(here, 'lib')]
sys.argv[0] = os.path.join(here, {exe_name!r})

from {module} import {function}

sys.exit({function}())
'''


def _entry_point(pyproject: dict, exe_name: str) -> tuple[str, str]:
    """`module`, `function` of the console script named like the executable."""
    scripts = pyproject.get('project', {}).get('scripts', {})
    target = scripts.get(exe_name)
    if not target:
        raise SystemExit(f'FATAL: pyproject.toml has no [project.scripts] entry {exe_name!r}')
    module, _, function = target.partition(':')
    return module, function or 'main'


def _python_for(manifest: dict) -> str:
    """The HaikuPorts Python the add-on runs on, from `haiku_packages`."""
    for name in manifest.get('haiku_packages') or []:
        if name.startswith('python3.') and '_' not in name:
            return name
    raise SystemExit('FATAL: manifest.json haiku_packages names no python3.x package')


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.write_text(text, encoding='utf-8', newline='\n')
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _zip(folder: Path, archive: Path) -> None:
    """Zip `folder`'s contents, keeping Unix modes (the launcher must stay
    executable; Subtitld puts the bits back on extraction)."""
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(folder).as_posix())


def _key(name: str) -> str:
    return re.sub(r'[-_.]+', '_', name).lower()


def _wanted(requirements: Path) -> dict[str, str]:
    """{normalised name: version} from haiku/requirements.txt; '' for an entry pinned by URL."""
    wanted = {}
    for line in requirements.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if ' @ ' in line:
            wanted[_key(line.split(' @ ', 1)[0])] = ''
        else:
            name, version = line.split('==', 1)
            wanted[_key(name)] = version.strip()
    return wanted


def _unpack_wheels(folder: Path, requirements: Path, lib: Path) -> None:
    """Unpack exactly the pure-Python wheels haiku/requirements.txt names, at its versions."""
    wanted = _wanted(requirements)
    found = {}
    for wheel in sorted(folder.glob('*.whl')):
        name, version = wheel.name.split('-')[:2]
        key = _key(name)
        if key not in wanted or (wanted[key] and wanted[key] != version):
            continue
        if not wheel.name.endswith('-none-any.whl'):
            raise SystemExit(f'FATAL: {wheel.name} is not a pure-Python wheel')
        found[key] = wheel
    missing = sorted(set(wanted) - set(found))
    if missing:
        raise SystemExit(f'FATAL: {folder} lacks the wheels of {", ".join(missing)}')
    for wheel in found.values():
        with zipfile.ZipFile(wheel) as zf:
            zf.extractall(lib)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT, help='where the zip goes (default: repo root)')
    parser.add_argument('--wheels', type=Path, help='the wheels of haiku/requirements.txt, downloaded elsewhere')
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    if 'haiku' not in (manifest.get('platforms') or []):
        raise SystemExit('FATAL: manifest.json platforms has no "haiku"')

    exe_rel = Path(manifest['executable'])
    exe_name = exe_rel.name
    module, function = _entry_point(pyproject, exe_name)
    packages = pyproject.get('tool', {}).get('setuptools', {}).get('packages') or [module.split('.')[0]]

    staging = ROOT / 'release-staging-haiku'
    shutil.rmtree(staging, ignore_errors=True)
    bundle = staging / exe_rel.parent
    (bundle / 'app').mkdir(parents=True)
    for package in packages:
        shutil.copytree(ROOT / package, bundle / 'app' / package,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

    requirements = ROOT / 'haiku' / 'requirements.txt'
    (bundle / 'lib').mkdir()
    if args.wheels:
        _unpack_wheels(args.wheels, requirements, bundle / 'lib')
    elif requirements.is_file():
        # Pure-Python wheels only: anything with native code must be a Haiku
        # package, built for Haiku, not a wheel built for another system.
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',
                        '--only-binary', ':all:', '--platform', 'any', '--implementation', 'py',
                        '--target', str(bundle / 'lib'), '-r', str(requirements)], check=True)

    assets = ROOT / 'build' / 'assets'
    if not (assets / 'native.json').is_file():
        raise SystemExit('FATAL: build/assets/ is not built. Run tools/build_native.py on Haiku first.')
    shutil.copytree(assets, bundle / 'app' / 'build' / 'assets', symlinks=True)

    _write(bundle / exe_name, LAUNCHER.format(python=_python_for(manifest)), executable=True)
    _write(bundle / 'boot.py', BOOT.format(exe_name=exe_name, module=module, function=function))

    for name in ('manifest.json', 'LICENSE', 'README.md'):
        shutil.copy2(ROOT / name, staging / name)
    if (ROOT / 'THIRD_PARTY_LICENSES').is_dir():
        shutil.copytree(ROOT / 'THIRD_PARTY_LICENSES', staging / 'THIRD_PARTY_LICENSES')

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f'{manifest["id"]}-{manifest["version"]}-{PLATFORM_LABEL}.zip'
    archive.unlink(missing_ok=True)
    _zip(staging, archive)
    print(archive)
    return 0


if __name__ == '__main__':
    sys.exit(main())
