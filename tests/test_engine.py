"""engine.py: the clip it reads, the audio it writes, and audio.cpp as tools/build_native.py builds it.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The tests that load audio.cpp need build/assets/audiocpp/ (run
tools/build_native.py first). The tests marked `weights` also need the model:
MING_TEST_MODEL names the GGUF (local runs only, 1.74 GB).
"""

from __future__ import annotations

import array
import os
import sys
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ming_addon import download, engine, voices  # noqa: E402

MODEL = (os.environ.get('MING_TEST_MODEL') or '').strip()
needs_model = pytest.mark.skipif(not MODEL, reason='MING_TEST_MODEL is not set')


def _pcm_wav(path: Path, rate: int, channels: int = 1, seconds: float = 1.0) -> None:
    frames = int(rate * seconds)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(array.array('h', [(i * 37) % 2000 - 1000 for i in range(frames * channels)]).tobytes())


def test_writes_16_bit_mono_and_clips(tmp_path):
    out = tmp_path / 'out' / 'line.wav'
    seconds = engine.write_pcm16(out, array.array('f', [0.0, 0.5, -0.5, 1.5, -2.0]))
    assert seconds == pytest.approx(5 / 44100)
    assert not out.with_name('line.wav.part').exists()
    with wave.open(str(out)) as clip:
        assert (clip.getframerate(), clip.getsampwidth(), clip.getnchannels()) == (44100, 2, 1)
        assert list(array.array('h', clip.readframes(5))) == [0, 16384, -16384, 32767, -32767]


def test_reads_subtitlds_own_clips_without_ffmpeg(tmp_path, monkeypatch):
    clip = tmp_path / 'clip.wav'
    _pcm_wav(clip, 16000)
    monkeypatch.setattr(engine, '_find_ffmpeg', lambda: None)
    read = engine.reference_samples(clip)
    assert (read.frames, read.rate, read.channels) == (16000, 16000, 1)
    assert read.samples[1] == pytest.approx((37 % 2000 - 1000) / 32768)
    # Any 16-bit WAV, as it is: audio.cpp resamples and mixes down itself.
    stereo = tmp_path / 'stereo.wav'
    _pcm_wav(stereo, 44100, channels=2)
    read = engine.reference_samples(stereo)
    assert (read.frames, read.rate, read.channels) == (44100, 44100, 2)


def test_other_clips_need_ffmpeg_and_short_ones_are_refused(tmp_path, monkeypatch):
    clip = tmp_path / 'clip.mp3'
    clip.write_bytes(b'ID3 not a wav')
    monkeypatch.setattr(engine, '_find_ffmpeg', lambda: None)
    with pytest.raises(engine.UnreadableReference, match='ffmpeg'):
        engine.reference_samples(clip)
    short = tmp_path / 'short.wav'
    _pcm_wav(short, 16000, seconds=0.2)
    with pytest.raises(engine.UnreadableReference, match='half a second'):
        engine.reference_samples(short)


def test_the_model_goes_to_the_hosts_model_cache(monkeypatch, tmp_path):
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    assert engine.model_path() == tmp_path / 'ming' / engine.revision() / 'ming-3.0-tts-0.5b-q8_0.gguf'
    assert download.cache_root() == tmp_path / 'ming'
    assert engine.anchors_dir() == tmp_path / 'ming' / 'voices'
    assert not engine.model_present()


def test_old_files_go_and_nothing_else(monkeypatch, tmp_path):
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    root = tmp_path / 'ming'
    for name in ('Ming-3.0-tts-0.5B', 'anchors', 'voices', engine.revision()):
        (root / name).mkdir(parents=True)
        (root / name / 'file').write_bytes(b'x')
    assert sorted(engine.remove_old_files()) == ['Ming-3.0-tts-0.5B', 'anchors']
    assert sorted(p.name for p in root.iterdir()) == sorted([engine.revision(), 'voices'])
    assert engine.remove_old_files() == []


def test_threads():
    assert 1 <= engine.default_threads() <= 8


needs_library = pytest.mark.skipif(
    not (engine.runtime_dir() / engine.LIBRARY.get(sys.platform, engine.LIBRARY['linux'])).is_file(),
    reason='no audio.cpp; run tools/build_native.py')


@needs_library
def test_the_library_has_ming3_tts_and_the_step_callback():
    lib = engine.load_library()
    assert engine.runtime_version().startswith('audio.cpp 0.9.5 (C ABI 0.')
    assert 'ming3_tts' in engine.families()  # with the two VAD families audio.cpp always has
    assert hasattr(lib, 'audiocpp_session_set_step_callback')


def test_a_missing_library_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, '_lib', None)
    monkeypatch.setenv('MING_AUDIOCPP_DIR', str(tmp_path))
    with pytest.raises(engine.EngineError, match='missing'):
        engine.load_library()


@pytest.mark.weights
@needs_model
def test_speaks_clones_and_stops_between_steps(tmp_path):
    model = engine.load(Path(MODEL), 0)
    try:
        steps = []
        george = engine.speak(model, 'We leave at dawn.', dict(voices.built_in_options(
            voices.BY_ID['ming-uk-george'], 'en'), seed=3), on_step=steps.append)
        assert 0.6 < len(george) / engine.SAMPLE_RATE < 5 and steps[:3] == [0, 1, 2]
        engine.write_pcm16(tmp_path / 'george.wav', george)
        clip = engine.reference_samples(tmp_path / 'george.wav')
        clone = engine.speak(model, 'Still here.', dict(voices.clone_options('We leave at dawn.', 'en', {}), seed=3),
                             reference=clip)
        assert len(clone) / engine.SAMPLE_RATE > 0.3

        def stop(index):
            if index == 5:
                raise engine.Cancelled()
        with pytest.raises(engine.Cancelled):
            engine.speak(model, 'This line never gets to its end, it is stopped on its sixth step.',
                         dict(voices.built_in_options(voices.BY_ID['ming-us-emma'], 'en'), seed=3), on_step=stop)
        # The session is fine after a stop.
        again = engine.speak(model, 'Again.', dict(voices.built_in_options(voices.BY_ID['ming-us-emma'], 'en'), seed=3))
        assert len(again) > 0
    finally:
        engine.close(model)
