"""The tts.synthesize request: which task each voice runs, and the frames it answers with.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from ming_addon import engine, voices

REPO = Path(__file__).resolve().parents[1]


def _terminal(frames):
    terminal = [f for f in frames if f.get('type') in ('result', 'error')]
    assert len(terminal) == 1, frames
    return terminal[0]


def test_clone_with_transcript_continues_from_the_clip(run, reference, tmp_path):
    out = tmp_path / 'line.wav'
    frames, fake = run({'text': '  Hola,   mundo ', 'voice': voices.CLONE, 'output_path': str(out),
                        'language': 'es-MX', 'voice_ref_audio': reference,
                        'voice_ref_text': 'Hello there', 'seed': 7})
    result = _terminal(frames)
    assert result['type'] == 'result', result
    assert fake.calls == [{'template_name': 'tts', 'text': 'Hola, mundo', 'language': 'es',
                           'reference_text': 'Hello there', 'seed': 7, 'reference': (16000, 16000, 1)}]
    data = result['data']
    assert data['path'] == str(out) and data['sample_rate'] == 44100 and data['channels'] == 1
    with wave.open(str(out)) as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 44100)
        assert clip.getnframes() == 44100
    assert abs(data['duration_sec'] - 1.0) < 1e-6
    values = [f['value'] for f in frames if f['type'] == 'progress']
    assert values == sorted(values) and values[-1] == 1.0


def test_clone_without_transcript_clones_the_timbre_only(run, reference, tmp_path):
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                        'voice_ref_audio': reference})
    assert _terminal(frames)['type'] == 'result'
    call = fake.calls[0]
    assert call['template_name'] == 'tts' and call['reference'] == (16000, 16000, 1)
    assert 'reference_text' not in call and 'zero_speaker_embedding' not in call


def test_english_numbers_are_spelled_out(run, reference, tmp_path):
    frames, fake = run({'text': 'It costs $12, 3 times.', 'voice': voices.CLONE, 'language': 'en',
                        'output_path': str(tmp_path / 'a.wav'), 'voice_ref_audio': reference})
    assert _terminal(frames)['type'] == 'result'
    assert fake.calls[0]['text'] == 'It costs twelve dollars, three times.'


def test_a_language_the_model_lacks_falls_back_to_english(run, reference, tmp_path):
    frames, fake = run({'text': 'Olá', 'voice': voices.CLONE, 'language': 'pt-BR',
                        'output_path': str(tmp_path / 'a.wav'), 'voice_ref_audio': reference})
    assert _terminal(frames)['type'] == 'result'
    assert fake.calls[0]['language'] == 'en'


def test_clone_falls_back_to_the_configured_clip(run, reference, tmp_path, monkeypatch):
    monkeypatch.setenv('MING_VOICE_REF_AUDIO', reference)
    monkeypatch.setenv('MING_VOICE_REF_TEXT', 'configured words')
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav')})
    assert _terminal(frames)['type'] == 'result'
    assert fake.calls[0]['reference_text'] == 'configured words'


def test_the_configured_transcript_never_pairs_with_the_hosts_clip(run, reference, tmp_path, monkeypatch):
    monkeypatch.setenv('MING_VOICE_REF_TEXT', 'words of another clip')
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                        'voice_ref_audio': reference})
    assert _terminal(frames)['type'] == 'result'
    assert 'reference_text' not in fake.calls[0]


def test_clone_without_any_clip_is_refused(run, tmp_path):
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav')})
    error = _terminal(frames)
    assert error['type'] == 'error' and error['code'] == 'bad_params'
    assert not fake.calls


def test_an_emotion_conditions_on_the_timbre_and_wins_over_speed(run, reference, tmp_path, monkeypatch):
    monkeypatch.setenv('MING_EMOTION', 'sad')
    monkeypatch.setenv('MING_SPEED', 'fast')
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                        'voice_ref_audio': reference, 'voice_ref_text': 'Hello there'})
    assert _terminal(frames)['type'] == 'result'
    call = fake.calls[0]
    assert call['template_name'] == 'emotion' and call['emotion'] == '悲伤'
    assert 'speed' not in call and 'reference_text' not in call and call['reference'] == (16000, 16000, 1)


def test_speed_pitch_and_volume_are_one_basic_request(run, reference, tmp_path, monkeypatch):
    monkeypatch.setenv('MING_EMOTION', 'none')
    monkeypatch.setenv('MING_PITCH', 'low')
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                        'voice_ref_audio': reference})
    assert _terminal(frames)['type'] == 'result'
    call = fake.calls[0]
    assert call['template_name'] == 'basic'
    assert (call['speed'], call['pitch'], call['volume']) == ('中速', '低', '中')


def test_a_built_in_voice_speaks_the_lines_language(run, tmp_path, monkeypatch):
    monkeypatch.setenv('MING_EMOTION', 'happy')  # built-in voices ignore it
    frames, fake = run({'text': 'Guten Tag', 'voice': 'ming-uk-george', 'language': 'de',
                        'output_path': str(tmp_path / 'a.wav')})
    assert _terminal(frames)['type'] == 'result'
    assert fake.calls == [{'template_name': 'ip', 'voice_id': 'UK_George', 'text': 'Guten Tag', 'language': 'de',
                           'zero_speaker_embedding': 'true', 'seed': 0}]


def test_a_chinese_built_in_voice_is_upstreams_instruction_written_out(run, tmp_path):
    frames, fake = run({'text': '你好', 'voice': 'ming-ling-kai', 'language': 'zh-CN',
                        'output_path': str(tmp_path / 'a.wav')})
    assert _terminal(frames)['type'] == 'result'
    call = fake.calls[0]
    assert call['template_name'] == 'freeform' and call['zero_speaker_embedding'] == 'true'
    assert call['instruct'] == (
        '{"audio_sequence": [{"序号": 1, "说话人": "speaker_1", "方言": null, "风格": null, "语速": null, '
        '"基频": null, "音量": null, "情感": null, "BGM": {"Genre": null, "Mood": null, "Instrument": null, '
        '"Theme": null, "ENV": null, "SNR": null}, "IP": "灵楷"}]}')


def test_described_voice_makes_its_anchor_once_per_speaker(run, tmp_path):
    params = {'text': 'Bonjour', 'voice': 'ming-calm-man', 'language': 'fr-CA', 'seed': 11,
              'output_path': str(tmp_path / 'a.wav')}
    frames, fake = run(params)
    assert _terminal(frames)['type'] == 'result'
    anchor, line = fake.calls
    assert anchor == {'template_name': 'voice_design', 'text': voices.ANCHORS['fr'], 'language': 'fr',
                      'instruct': voices.BY_ID['ming-calm-man'].description,
                      'zero_speaker_embedding': 'true', 'seed': 11}
    assert line['template_name'] == 'tts' and line['text'] == 'Bonjour'
    assert line['reference_text'] == voices.ANCHORS['fr'] and line['seed'] == 11
    assert line['reference'] == (44100, 44100, 1)  # the anchor, as made
    assert len(list(engine.anchors_dir().glob('*.wav'))) == 1

    frames, fake = run(dict(params, text='Bonsoir'))
    assert _terminal(frames)['type'] == 'result'
    assert [call['text'] for call in fake.calls[-1:]] == ['Bonsoir']
    assert len(fake.calls) == 3  # the anchor was reused

    frames, fake = run(dict(params, seed=12))  # another speaker, another voice
    assert len(fake.calls) == 5


def test_the_voice_you_describe_reads_the_setting(run, tmp_path, monkeypatch):
    frames, fake = run({'text': 'Hi', 'voice': voices.DESCRIBED, 'output_path': str(tmp_path / 'a.wav')})
    error = _terminal(frames)
    assert error['type'] == 'error' and error['code'] == 'bad_params'

    monkeypatch.setenv('MING_VOICE_DESCRIPTION', 'A child, cheerful voice')
    frames, fake = run({'text': 'Hi', 'voice': voices.DESCRIBED, 'output_path': str(tmp_path / 'a.wav')})
    assert _terminal(frames)['type'] == 'result'
    assert fake.calls[0]['instruct'] == 'A child, cheerful voice'


def test_unknown_voice_and_missing_fields(run, tmp_path):
    error = _terminal(run({'text': 'Hi', 'voice': 'qwen3-ryan', 'output_path': str(tmp_path / 'a.wav')})[0])
    assert error['code'] == 'unsupported_voice'
    assert _terminal(run({'text': '   ', 'voice': voices.CLONE, 'output_path': 'x.wav'})[0])['code'] == 'bad_params'
    assert _terminal(run({'text': 'Hi', 'voice': voices.CLONE})[0])['code'] == 'bad_params'


def test_cancel_stops_the_line_between_steps(run, reference, tmp_path):
    out = tmp_path / 'a.wav'
    frames, _fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(out),
                         'voice_ref_audio': reference}, cancel_at_step=3)
    error = _terminal(frames)
    assert error['type'] == 'error' and error['code'] == 'cancelled'
    assert not out.exists()


def test_the_process_says_hello_and_leaves_on_shutdown():
    env = dict(os.environ, PYTHONPATH=str(REPO))
    proc = subprocess.Popen([sys.executable, '-m', 'ming_addon'], cwd=REPO, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        hello = json.loads(proc.stdout.readline())
        proc.stdin.write(b'{"type":"ready","host":"test"}\n')
        proc.stdin.write(b'{"id":"x","type":"asr.transcribe","params":{}}\n')
        proc.stdin.flush()
        error = json.loads(proc.stdout.readline())
        proc.stdin.write(b'{"type":"shutdown"}\n')
        proc.stdin.flush()
        assert proc.wait(timeout=20) == 0
    finally:
        proc.kill()
    assert hello['type'] == 'hello' and hello['addon'] == 'ming'
    capability = hello['capabilities'][0]
    assert capability['task'] == 'tts.synthesize' and capability['voice_clone'] is True
    assert {v['id'] for v in capability['voices']} == set(voices.BY_ID)
    assert error == {'id': 'x', 'type': 'error', 'code': 'bad_params',
                     'message': "unsupported frame type 'asr.transcribe'", 'retryable': False}


def test_an_emotion_on_a_described_voice_keeps_its_timbre(run, tmp_path, monkeypatch):
    monkeypatch.setenv('MING_EMOTION', 'happy')
    frames, fake = run({'text': 'Hi', 'voice': 'ming-narrator', 'output_path': str(tmp_path / 'a.wav')})
    assert _terminal(frames)['type'] == 'result'
    anchor, line = fake.calls
    assert anchor['template_name'] == 'voice_design'
    assert line['template_name'] == 'emotion' and line['emotion'] == '高兴' and 'reference_text' not in line


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='ffmpeg is not on PATH')
def test_a_reference_that_is_not_wav_goes_through_ffmpeg(run, tmp_path):
    clip = tmp_path / 'speaker.flac'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i', 'sine=frequency=220:duration=1.5',
                    '-ar', '48000', str(clip)], check=True)
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                        'voice_ref_audio': str(clip)})
    assert _terminal(frames)['type'] == 'result'
    assert fake.calls[0]['reference'] == (24000, 16000, 1)


def test_an_unreadable_reference_is_bad_params(run, tmp_path, monkeypatch):
    clip = tmp_path / 'speaker.mp3'
    clip.write_bytes(b'ID3 not audio')
    monkeypatch.setattr(engine, '_find_ffmpeg', lambda: None)
    frames, fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                        'voice_ref_audio': str(clip)})
    error = _terminal(frames)
    assert error['type'] == 'error' and error['code'] == 'bad_params' and 'ffmpeg' in error['message']
    assert not fake.calls


def test_the_first_line_removes_what_26_10_downloaded(run, reference, tmp_path):
    root = tmp_path / 'models' / 'ming'
    for name in ('Ming-3.0-tts-0.5B', 'anchors'):
        (root / name).mkdir(parents=True)
        (root / name / 'model.safetensors').write_bytes(b'x')
    frames, _fake = run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                         'voice_ref_audio': reference})
    assert _terminal(frames)['type'] == 'result'
    assert not (root / 'Ming-3.0-tts-0.5B').exists() and not (root / 'anchors').exists()


def test_progress_follows_the_steps_and_the_threads_setting_reloads(run, reference, tmp_path, monkeypatch):
    frames, fake = run({'text': 'Hi there', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'a.wav'),
                        'voice_ref_audio': reference})
    speaking = [f['value'] for f in frames if f.get('message') == 'Speaking...']
    assert speaking and all(0.3 < v <= 0.95 for v in speaking)
    monkeypatch.setenv('MING_THREADS', '3')
    run({'text': 'Hi', 'voice': voices.CLONE, 'output_path': str(tmp_path / 'b.wav'), 'voice_ref_audio': reference})
    assert fake.loads[-1] == 3
