"""Shared fixtures: the request handler with a stand-in for audio.cpp.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from ming_addon import __main__ as addon  # noqa: E402
    from ming_addon import engine  # noqa: E402
except ImportError:
    # tools/test_archive.sh runs only tests/test_installed.py, which drives the
    # frozen binary, with a Python that has pytest and nothing else (no inflect).
    addon = engine = None

SETTINGS = ('VOICE_DESCRIPTION', 'VOICE_REF_AUDIO', 'VOICE_REF_TEXT', 'THREADS',
            'EMOTION', 'SPEED', 'PITCH', 'VOLUME')


def pytest_configure(config):
    # Also declared in pyproject.toml, which tools/test_archive.sh does not mount.
    config.addinivalue_line('markers', 'weights: needs the 1.74 GB Ming-3.0-tts GGUF (local runs only)')


class FakeModel:
    """Stands in for audio.cpp: records each line's text, request options and
    clip, runs the step callback like the real loop, and returns a 1 s tone."""

    def __init__(self):
        self.calls: list[dict] = []
        self.loads: list[int] = []
        self.steps = 8

    def loaded(self, threads=0):
        threads = threads or 4
        if not self.loads or self.loads[-1] != threads:
            self.loads.append(threads)
        engine._loaded = engine.Loaded(lib=None, registry=None, model=None, session=None, threads=threads)
        return engine._loaded

    def speak(self, model, text, options, *, reference=None, on_step=None):
        call = dict(options, text=text)
        if reference is not None:
            call['reference'] = (reference.frames, reference.rate, reference.channels)
        self.calls.append(call)
        for index in range(self.steps):
            if on_step is not None:
                on_step(index)
        return array.array('f', (0.25 * math.sin(i / 10.0) for i in range(44100)))


@pytest.fixture
def fake(monkeypatch, tmp_path):
    model = FakeModel()
    monkeypatch.setattr(engine, '_loaded', None)
    monkeypatch.setattr(engine, 'model_present', lambda: True)
    monkeypatch.setattr(engine, 'loaded', model.loaded)
    monkeypatch.setattr(engine, 'speak', model.speak)
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path / 'models'))
    monkeypatch.setenv('SUBTITLD_TEMP_DIR', str(tmp_path))
    for name in SETTINGS:
        monkeypatch.delenv(f'MING_{name}', raising=False)
    return model


@pytest.fixture
def run(fake, monkeypatch):
    """run(params) -> (frames, fake): one tts.synthesize request through the handler."""
    frames: list[dict] = []
    monkeypatch.setattr(addon, '_emit', frames.append)

    def _run(params: dict, cancel_at_step: int | None = None):
        state = addon._Request('req-1')
        if cancel_at_step is not None:
            original = fake.speak

            def cancelling(model, text, options, *, on_step=None, **kwargs):
                def step(index):
                    if index == cancel_at_step:
                        state.cancel.set()
                    on_step(index)
                return original(model, text, options, on_step=step, **kwargs)
            monkeypatch.setattr(engine, 'speak', cancelling)
        frames.clear()
        addon._handle_synthesize(state, params)
        return list(frames), fake
    return _run


@pytest.fixture
def reference(tmp_path):
    """A one-second 16 kHz WAV standing in for the speaker's clip."""
    path = tmp_path / 'speaker.wav'
    engine.write_pcm16(path, array.array('f', (0.3 * math.sin(i / 7.0) for i in range(16000))), 16000)
    return str(path)
