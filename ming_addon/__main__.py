"""Ming-3.0-tts add-on for Subtitld — JSON-line protocol entry point.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy of
the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

What this add-on is
-------------------
Text-to-speech with inclusionAI's Ming-3.0-tts-0.5B (MIT), in seven
languages, at 44.1 kHz. Serves `tts.synthesize`. A line is spoken in the
speaker's own voice, cloned from the video, in one of the model's built-in
voices, or in a voice made from a description (see voices.py). audio.cpp runs
the model on the CPU (engine.py). The model, 1.74 GB as audio.cpp's GGUF,
downloads on the first synthesis (download.py); after that nothing leaves the
machine.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:ming]` and surfaces.

Options (the host sets them from Configure as MING_<KEY>)
---------------------------------------------------------
threads; emotion, speed, pitch and volume; voice_description for the
described voice; voice_ref_audio and voice_ref_text, a clone reference to
fall back on when the host sends none.

Limits
------
One synthesis at a time: the model holds a single session. A cancel stops a
line between two generated steps, or stops the download (which resumes on the
next request).
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

from ming_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from ming_addon import download, engine, tls, voices
from ming_addon import text as text_prep

ADDON_VERSION = __version__

ERR_MODEL_MISSING = 'model_missing'
ERR_UNSUPPORTED_VOICE = 'unsupported_voice'
ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_OOM = 'oom'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'

# No space left on the device, or over the user's disk quota.
_DISK_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, 'EDQUOT', 122)}

log = logging.getLogger('ming_addon')


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`: native code (audio.cpp,
    ggml) may write to fd 1 directly. Falls back to the
    Python-level swap if the fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _env(*names: str) -> str:
    """First non-empty value among `names`, stripped. '' when none are set."""
    for name in names:
        value = (os.environ.get(name) or '').strip()
        if value:
            return value
    return ''


def _env_number(name: str, default: float, low: float, high: float) -> float:
    raw = _env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        log.warning('%s=%r is not a number; using %s', name, raw, default)
        value = default
    return max(low, min(high, value))


def _options() -> dict:
    return {
        'threads': int(_env_number('MING_THREADS', 0, 0, 256)),
        'emotion': _env('MING_EMOTION'),
        'speed': _env('MING_SPEED'),
        'pitch': _env('MING_PITCH'),
        'volume': _env('MING_VOLUME'),
        'voice_description': _env('MING_VOICE_DESCRIPTION'),
        'voice_ref_audio': _env('MING_VOICE_REF_AUDIO'),
        'voice_ref_text': _env('MING_VOICE_REF_TEXT'),
    }


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None

    def check(self) -> None:
        if self.cancel.is_set():
            raise engine.Cancelled()


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()
_model_lock = threading.Lock()   # held for the whole synthesis: one session


def _seed(params: dict) -> int:
    try:
        return int(params.get('seed', 0)) & 0xFFFFFFFF
    except (TypeError, ValueError):
        return 0


def _ensure_model(state: _Request) -> None:
    """Download the model, once, then remove what 26.10.1 downloaded. The caller holds _model_lock."""
    if not engine.model_present():
        pin = engine.pin()
        last = [0.0]

        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if now - last[0] < 1.0 and done < total:
                return
            last[0] = now
            share = done / total if total else 1.0
            _emit_progress(state.req_id, 0.2 * share,
                           f'Downloading Ming-3.0-tts, once: {done / 1e9:.2f} of {total / 1e9:.2f} GB')

        log.info('model missing in %s; downloading', engine.model_path().parent)
        try:
            download.ensure([pin], engine.pins()['repo'], engine.revision(), progress, state.cancel.is_set)
        except download.DownloadError as exc:
            raise _AddonError(ERR_NETWORK, f'Could not download Ming-3.0-tts: {exc}', retryable=True) from exc
        except OSError as exc:
            if getattr(exc, 'errno', None) in _DISK_FULL_ERRNOS:
                raise _AddonError(ERR_DISK_FULL,
                                  f'Out of disk space downloading Ming-3.0-tts to {engine.model_path().parent} '
                                  f'(it needs {pin["size"] / 1e9:.2f} GB).') from exc
            raise
    gone = engine.remove_old_files()
    if gone:
        log.info('removed what version 26.10.1 downloaded: %s', ', '.join(gone))


def _load_model(state: _Request, options: dict) -> engine.Loaded:
    """Download (once) and load. The caller holds _model_lock."""
    _ensure_model(state)
    threads = options['threads'] or engine.default_threads()
    if engine._loaded is None or engine._loaded.threads != threads:
        _emit_progress(state.req_id, 0.2, 'Loading Ming-3.0-tts...')
    return engine.loaded(threads)


# ---------------------------------------------------------------------------
# Described voices: one anchor clip per speaker, cloned by every line
# ---------------------------------------------------------------------------
def _anchor(state: _Request, model: engine.Loaded, description: str, seed: int,
            language: str) -> tuple[Path, str]:
    """(clip, its text) for this voice in `language`, making the clip if needed."""
    sentence = voices.ANCHORS[language]
    key = hashlib.sha256(
        f'{engine.pin()["sha256"]}\n{description}\n{seed}\n{language}'.encode('utf-8')).hexdigest()[:32]
    clip = engine.anchors_dir() / f'{key}.wav'
    if not clip.is_file():
        _emit_progress(state.req_id, 0.25, 'Making the voice...')
        log.info('anchor %s: %r in %s, seed %d', key, description, language, seed)
        options = dict(voices.design_options(description, language), seed=seed)
        samples = engine.speak(model, sentence, options, on_step=lambda _index: state.check())
        engine.write_pcm16(clip, samples)
    return clip, sentence


def _handle_synthesize(state: _Request, params: dict) -> None:
    req_id = state.req_id
    voice_id = str(params.get('voice') or '')
    output_path = params.get('output_path')
    language = voices.target_language(params.get('language'))
    text = text_prep.prepare(params.get('text'), language)
    if not text:
        _emit_error(req_id, ERR_BAD_PARAMS, 'text is empty')
        return
    if not isinstance(output_path, str) or not output_path.strip():
        _emit_error(req_id, ERR_BAD_PARAMS, 'output_path is required')
        return
    voice = voices.BY_ID.get(voice_id)
    if voice is None:
        _emit_error(req_id, ERR_UNSUPPORTED_VOICE, f'unknown voice {voice_id!r}')
        return
    options = _options()
    seed = _seed(params)

    # What the line clones: the reference the host sent, else the one in
    # Configure; or a built-in voice; or a described voice.
    reference = transcript = description = ''
    if voice.id == voices.CLONE:
        sent = str(params.get('voice_ref_audio') or '')
        if sent:
            reference, transcript = sent, ' '.join(str(params.get('voice_ref_text') or '').split())
        else:
            reference, transcript = options['voice_ref_audio'], options['voice_ref_text']
        if not reference:
            _emit_error(req_id, ERR_BAD_PARAMS,
                        "The speaker's own voice needs a clip of it, and none came with the request. "
                        'Pick a reference clip in Configure, or another voice.')
            return
        if not os.path.isfile(reference):
            _emit_error(req_id, ERR_BAD_PARAMS, f'The reference clip is missing: {reference}')
            return
    elif not voice.ip:
        description = voice.description or options['voice_description']
        if not description:
            _emit_error(req_id, ERR_BAD_PARAMS,
                        'Describe the voice in Configure first (for example: '
                        '"An elderly woman, soft and warm voice").')
            return

    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    try:
        state.check()
        _emit_progress(req_id, 0.0, 'Waiting for Ming-3.0-tts...')
        with _model_lock:
            state.check()
            model = _load_model(state, options)
            state.check()
            clip = None
            if voice.id == voices.CLONE:
                clip = engine.reference_samples(Path(reference))
                request = voices.clone_options(transcript, language, options)
            elif voice.ip:
                request = voices.built_in_options(voice, language)
            else:
                anchor, sentence = _anchor(state, model, description, seed, language)
                clip = engine.reference_samples(anchor)
                request = voices.clone_options(sentence, language, options)
            request['seed'] = seed

            # Progress: 0.3 -> 0.95 against the line's expected length, about
            # 14 characters a second of speech.
            expected = max(4.0, len(text) / 14.0 * engine.STEPS_PER_SECOND)
            steps = [0]

            def on_step(_index: int) -> None:
                state.check()
                steps[0] += 1
                if steps[0] % 4 == 0:
                    _emit_progress(req_id, 0.3 + 0.65 * min(1.0, steps[0] / expected), 'Speaking...')

            log.info('synthesize %s: voice=%s template=%s language=%s seed=%d transcript=%s chars=%d',
                     req_id, voice.id, request['template_name'], language, seed,
                     'yes' if request.get('reference_text') else 'no', len(text))
            started = time.monotonic()
            samples = engine.speak(model, text, request, reference=clip, on_step=on_step)
            took = time.monotonic() - started
        state.check()
        duration = engine.write_pcm16(Path(output_path), samples)
        log.info('synthesize %s: %.2fs of audio in %.1fs', req_id, duration, took)
        outcome = ('result', {
            'path': output_path,
            'duration_sec': round(duration, 3),
            'sample_rate': engine.SAMPLE_RATE,
            'channels': 1,
            'voice': voice.id,
        })
    except engine.Cancelled:
        log.info('synthesize %s: cancelled', req_id)
        outcome = ('error', ERR_CANCELLED, 'cancelled', False)
    except _AddonError as exc:
        log.warning('synthesize %s failed: [%s] %s', req_id, exc.code, exc.message)
        outcome = ('error', exc.code, exc.message, exc.retryable)
    except engine.UnreadableReference as exc:
        log.warning('synthesize %s: %s', req_id, exc)
        outcome = ('error', ERR_BAD_PARAMS, str(exc), False)
    except MemoryError as exc:
        log.warning('synthesize %s: out of memory: %s', req_id, exc)
        outcome = ('error', ERR_OOM, 'Out of memory. Ming-3.0-tts needs about 2 GB free.', False)
    except engine.EngineError as exc:
        log.warning('synthesize %s failed: %s', req_id, exc)
        outcome = ('error', ERR_INTERNAL, str(exc), False)
    except OSError as exc:
        log.exception('synthesize %s failed', req_id)
        if getattr(exc, 'errno', None) in _DISK_FULL_ERRNOS:
            outcome = ('error', ERR_DISK_FULL, f'Out of disk space: {exc}', False)
        else:
            outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)
    except Exception as exc:  # noqa: BLE001 — every path must end in one terminal frame
        log.exception('synthesize %s failed', req_id)
        outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)

    if outcome[0] == 'result':
        _emit_progress(req_id, 1.0, '')
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _spawn(req_id: str, target, *args) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, *args)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'ming-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{
            'task': 'tts.synthesize',
            'languages': list(voices.LANGUAGES),
            'voices': voices.manifest_voices(),
            'voice_clone': True,
        }],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == 'tts.synthesize':
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('tts.synthesize without id')
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_synthesize, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Check what the frozen bundle needs, without the network or the model.

    audio.cpp must load with Ming 3.0 TTS and the step callback in it, a
    reference clip must read, English numbers must be spelled out (inflect),
    and the TLS and hashing modules the download uses must be there.
    """
    import array
    import math
    import ssl
    import tempfile
    import wave

    families = engine.families()
    if engine.FAMILY not in families:
        raise SystemExit(f'audio.cpp has no {engine.FAMILY} family, only {families}')
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / 'tone.wav'
        pcm = array.array('h', (int(9000 * math.sin(2 * math.pi * 220 * i / 16000)) for i in range(16000)))
        with wave.open(str(clip), 'wb') as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(pcm.tobytes())
        frames = engine.reference_samples(clip).frames
    report = {
        'ok': True,
        'version': ADDON_VERSION,
        'runtime': engine.runtime_version(),
        'families': families,
        'threads': engine.default_threads(),
        'frames': frames,
        'voices': len(voices.VOICES),
        'text': text_prep.prepare('It costs $12.50.', 'en'),
        'openssl': ssl.OPENSSL_VERSION,
        'sha256': hashlib.sha256(b'').hexdigest()[:8],
        'ca_bundle': os.environ.get('SSL_CERT_FILE', ''),
    }
    print(json.dumps(report, ensure_ascii=False), file=sys.__stdout__, flush=True)
    return 0


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'ming-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(_env('MING_ADDON_LOG_LEVEL') or 'INFO').upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('ming-addon %s on %s %s, python %s',
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        stopped = _stop_workers()
    if not stopped:
        # A worker is still inside audio.cpp (a line, or loading the model).
        # Normal teardown could free what it is using, so leave without it.
        log.warning('a synthesis is still running; exiting without cleanup')
        try:
            sys.stderr.flush()
        finally:
            os._exit(rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
