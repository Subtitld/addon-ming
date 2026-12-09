"""Install a release zip with Subtitld's own installer, then dub through its AddonManager.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The path a user's click takes, short of the window: Subtitld's installer
unpacks the archive, its AddonManager discovers the add-on and spawns it, and
its TTS provider sends the lines (as the dubbing panel does): one in a
built-in voice, then one cloned from that line's audio with its transcript.
Run it with Subtitld's own interpreter, in scratch folders so the real
installation is not touched, and with a model cache that is not the real one
either (the add-on deletes what 26.10.1 downloaded there):

    XDG_DATA_HOME=$T/data XDG_CONFIG_HOME=$T/config XDG_CACHE_HOME=$T/cache \\
    QT_QPA_PLATFORM=offscreen SUBTITLD_MODELS_DIR=$T/models \\
    ~/Projetos/subtitld/.venv/bin/python tools/host_e2e.py ZIP

Prints, per line, the wall time, the seconds of speech and their ratio, and
the add-on process's peak memory (VmHWM) at the end.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
import wave
from pathlib import Path


def _seconds(path: str) -> float:
    with wave.open(path) as clip:
        return clip.getnframes() / clip.getframerate()


def _peak_kb(pid: int) -> int:
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('zip', type=Path)
    parser.add_argument('--subtitld', type=Path, default=Path.home() / 'Projetos' / 'subtitld')
    args = parser.parse_args()

    sys.path.insert(0, str(args.subtitld / 'src'))
    from PySide6.QtWidgets import QApplication

    app = QApplication([])
    from subtitld.modules.addons import installer
    from subtitld.modules.addons.manager import get_manager

    addon_id = installer.install_from_zip(args.zip)
    print('installed', addon_id)
    manager = get_manager()
    manager.discover()
    provider = manager.get(addon_id)
    assert provider is not None, 'not discovered'
    print('provider', type(provider).__name__, 'voices', len(provider.list_voices()))

    outcome: dict = {}
    provider.speech_ready.connect(lambda uid, _subtitle, path: outcome.__setitem__(uid, ('ok', path)))
    provider.speech_error.connect(lambda uid, _subtitle, message: outcome.__setitem__(uid, ('error', message)))

    peak = [0]
    stop = threading.Event()

    def watch() -> None:
        while not stop.is_set():
            proc = getattr(getattr(provider, '_process', None), '_proc', None)
            if proc is not None:
                peak[0] = max(peak[0], _peak_kb(proc.pid))
            time.sleep(0.2)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()

    def speak(uid: str, **subtitle) -> str:
        started = time.monotonic()
        provider.generate_speeches([dict(subtitle, uid=uid, start=0.0, end=5.0)])
        deadline = started + 3600
        while uid not in outcome and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        took = time.monotonic() - started
        status, value = outcome.get(uid, ('error', 'timed out'))
        if status != 'ok':
            raise SystemExit(f'{uid}: error {value}')
        seconds = _seconds(value)
        print(f'{uid}: {seconds:.2f}s of speech in {took:.1f}s, {took / seconds:.2f}s per second of speech')
        return value

    text = 'The door was already open when I got here, so I walked in and waited.'
    first = speak('builtin', text=text, voice='ming-uk-george', language='en', seed=5)
    reference = Path(first).with_name('reference.wav')
    shutil.copyfile(first, reference)
    speak('clone', text='This is a different sentence, spoken in the same voice as before.',
          voice='ming-clone', language='en', seed=5, voice_ref_audio=str(reference), voice_ref_text=text)

    stop.set()
    watcher.join()
    print(f'peak memory of the add-on process: {peak[0] / 1024 / 1024:.2f} GB')
    manager.shutdown_all()
    return 0


if __name__ == '__main__':
    sys.exit(main())
