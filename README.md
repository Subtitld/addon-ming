# Ming-3.0-tts add-on for Subtitld

Text-to-speech for [Subtitld](https://subtitld.org) dubbing with inclusionAI's
[Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts) (0.5B): Chinese,
English, Japanese, Korean, German, French and Spanish at 44.1 kHz, in the
speaker's own voice cloned from the video, in one of the model's built-in
voices, or in a voice made from a description, with emotion and speed
controls. MIT, the model weights included. The model runs on the CPU in
[audio.cpp](https://github.com/0xShug0/audio.cpp), on Linux, macOS, Windows
and Haiku.

## Voices

- **Speaker's own voice (cloned from the video).** Subtitld cuts a clip of the
  speaker from the video and sends it with the subtitle text spoken in it.
  Ming-3.0-tts then continues from the clip, which comes closest to the
  speaker. Turn on *Clone the timbre only* in Configure to clone the voice
  without the clip's delivery: try it when a dub into another language keeps
  the speaker's accent, or when the subtitles paraphrase the speech.
- **Built-in voices**: Emma (American), George and Charlotte (British), Ling
  Xiaorou and Ling Kai (Chinese). Speakers the model was trained on, the same
  on every line; each speaks all seven languages.
- **Described voices**: Warm woman, Gentle older woman, Calm man, Energetic
  young man, Narrator, and *Voice you describe*, which takes your own words
  from Configure ("An elderly woman, soft and warm voice, slow pace").
  Ming-3.0-tts invents a new voice every time it reads a description, so the
  add-on makes each speaker's voice once, as a fixed sentence in the line's
  language, and every line of that speaker clones it. Two speakers given the
  same described voice still sound like two people.

The voice is chosen per speaker in Subtitld's dubbing panel.

**Emotion** (happy, sad, angry, fearful, disgusted, surprised, neutral) and
**speed, pitch and volume** are settings in Configure, for the cloned and
described voices. They are the model's own controls, which take the
speaker's timbre but not their way of speaking; one at a time, so an emotion
overrides speed, pitch and volume. Built-in voices ignore them.

The model also reads inline sounds in Chinese or English text: `[Laughter]`,
`[Sigh]`, `[Breathing]`, `[Cough]`, `[Uhm]` and a few more (see upstream's
cookbook).

## Languages

Chinese, English, Japanese, Korean, German, French and Spanish. A line in any
other language is read as English.

## What it needs

- **Disk:** about 2 GB. The model, 1.74 GB (audio.cpp's 8-bit GGUF of
  Ming-3.0-tts-0.5B), downloads from Hugging Face on the first synthesis, at
  a pinned revision, checked by sha256, into Subtitld's model cache. An
  interrupted download resumes. `HF_ENDPOINT` points it at a mirror.
- **Memory:** about 2 GB free (1.5 GB for a built-in or described voice,
  2 GB when cloning). 26.10.1 on PyTorch needed about 5 GB.
- **Time:** on a CPU each second of speech takes three to five seconds to
  make (Intel Core i7-13700T, 8 threads), about what 26.10.1 took on PyTorch.
  It runs on the CPU only.

After the download nothing leaves the machine.

## Settings

| Setting | Default | |
|---|---|---|
| CPU threads | 0 | the performance cores on a CPU that has efficiency cores too, else one per core, at most 8 |
| Emotion | As the voice speaks | see Voices |
| Speed, Pitch, Volume | Normal | see Voices |
| Voice description | | for *Voice you describe* |
| Fallback reference clip / transcript | | for the cloned voice when Subtitld has no clip to send |
| Clone the timbre only | off | see Voices |

## Since 26.12.1: audio.cpp instead of PyTorch

Up to 26.10.1 the add-on ran Ming-3.0-tts's own Python code on PyTorch.
26.12.1 runs it in audio.cpp, which needs no Python machine-learning stack,
so the add-on is far smaller and runs on Haiku too. What that changes:

- **The model is downloaded again**, 1.74 GB instead of 2.99 GB. Once it is
  in place, the add-on deletes what 26.10.1 downloaded from its folder of
  Subtitld's model cache (`ming/Ming-3.0-tts-0.5B/`, and the described
  voices it made, `ming/anchors/`).
- **Described voices are made anew**: the same description and speaker give
  a different voice than in 26.10.1, so a dub begun with 26.10.1 and
  finished with 26.12.1 changes voice halfway. Cloned and built-in voices
  are the same speakers, though no line comes out exactly as before.
- **The Inference device setting is gone**: the add-on runs on the CPU. The
  Apple GPU (MPS) was a choice before, never tried.
- **`MING_MODEL_DIR`**, which pointed the add-on at a folder holding the
  PyTorch checkpoint, is gone too.
- Long lines are split by audio.cpp's own chunker (50 characters a piece in
  Chinese, Japanese and Korean, 300 otherwise) instead of upstream's.

## Building

Python 3.10 or newer, CMake, Ninja and a C++ compiler. tools/build_native.py
checks out audio.cpp at a pinned commit (0.9.5), applies
`tools/patches/audiocpp-step-callback.patch` (a callback before each
generated step: progress, and a cancel that stops a line between two steps),
and builds its C library with only Ming 3.0 TTS in.

```bash
pip install -e '.[build,dev]'
python tools/build_native.py
pytest
pyinstaller pyinstaller.spec --noconfirm
dist/ming-addon/ming-addon --self-test
```

Linux: `tools/build_linux.sh` builds the native libraries, the frozen add-on
and its archive in an AlmaLinux 8 container (glibc 2.28), and
`tools/test_archive.sh almalinux:8` runs `tests/test_installed.py` against the
archive in a clean container (`MING_TEST_MODELS_DIR` holding the model makes
it speak, clone and cancel for real). Haiku: on Haiku, `tools/build_native.py`
applies `tools/patches/haiku/` too (it refuses to build there without them),
and `tools/build_haiku.py` makes the zip, which runs on HaikuPorts' Python
3.14 with inflect from `haiku/requirements.txt`.

The release workflow builds, proves and publishes Linux, macOS and Windows on
a tag `v<version>` matching `manifest.json`; a manual run can build only some
platforms (`targets`). The Haiku zip is built on Haiku and attached by hand.
`tools/assemble_licences.py` fails the build when a native file in the bundle
has no notice.

## Licence

The add-on is Apache-2.0. Ming-3.0-tts's code and the Ming-3.0-tts-0.5B
weights, and audio.cpp's GGUF of them, are MIT (inclusionAI, Ant Group); the
add-on carries one file of upstream's code, `ming_addon/number_en.py`.
audio.cpp is Apache-2.0. Each archive carries `THIRD_PARTY_LICENSES/` with the
licence of everything in it.

Voice cloning makes speech that sounds like a real person. Clone voices you
have the right to use, and say that a dub is synthetic where it matters.
