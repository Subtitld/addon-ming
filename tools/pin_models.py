#!/usr/bin/env python3
"""Pin the model file the add-on downloads: ming_addon/pins.json.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Ming-3.0-tts-0.5B as audio.cpp's GGUF, from audio-cpp/Ming-3.0-TTS-0.5B-GGUF
at a pinned revision: the file's size and sha256 from the Hugging Face tree
at that revision.

    python tools/pin_models.py [--revision SHA] [--file NAME]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = 'audio-cpp/Ming-3.0-TTS-0.5B-GGUF'
REVISION = '2eb8d37c7f10672e69c8aa33091baa04c461b66c'
FILE = 'ming-3.0-tts-0.5b-q8_0.gguf'
OUT = Path(__file__).resolve().parents[1] / 'ming_addon' / 'pins.json'


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--file', default=FILE)
    args = parser.parse_args(argv)
    url = f'https://huggingface.co/api/models/{REPO}/tree/{args.revision}'
    with urllib.request.urlopen(url, timeout=60) as response:
        tree = {entry['path']: entry for entry in json.loads(response.read())}
    entry = tree.get(args.file)
    if entry is None or not entry.get('lfs'):
        raise SystemExit(f'{args.file} is not at {args.revision}')
    pin = {'path': args.file, 'size': entry['size'], 'sha256': entry['lfs']['oid']}
    print(f'{args.file}: {entry["size"] / 1e9:.2f} GB, sha256 {pin["sha256"]}')
    OUT.write_text(json.dumps({'repo': REPO, 'revision': args.revision, 'file': pin}, indent=1) + '\n',
                   encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
