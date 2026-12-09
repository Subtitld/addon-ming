# The model

The add-on downloads the model on the first line it speaks; it is not in this
archive. It is inclusionAI's Ming-3.0-tts-0.5B,
[inclusionAI/Ming-3.0-tts-0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B),
released under the MIT licence ([Ming-3.0-tts-MIT.txt](Ming-3.0-tts-MIT.txt),
Copyright (c) 2025 inclusionAI), as converted to GGUF, with its weights in
8-bit (Q8_0; the stop head kept in bfloat16 and the CAMPPlus speaker encoder
in float32), by the audio.cpp project and published in
[audio-cpp/Ming-3.0-TTS-0.5B-GGUF](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF),
which carries the same licence. It is fetched at the revision
`ming_addon/pins.json` names and checked against its sha256. Subtitld runs that
file on your computer and changes nothing in it.

| File | What it is | When it downloads |
|------|------------|-------------------|
| `ming-3.0-tts-0.5b-q8_0.gguf` (1.74 GB) | The Qwen backbone, flow-matching head, audio VAE, CAMPPlus speaker encoder, configuration and tokenizer | The first line |

The add-on also carries one file of Ming-3.0-tts's code, `ming_addon/number_en.py`
(upstream's English number normalisation, at commit
9332fb9443325d4726ce02cefd4ec1c211df4079), under the same MIT licence.

Up to version 26.10.1 the add-on downloaded the original PyTorch checkpoint
(2.99 GB, revision 7247f4c94a5b2e987404ed28a5cfec41b1a4ca61) and ran
Ming-3.0-tts's own Python code, vendored, on PyTorch.

A cloned voice is made on your computer from the clip Subtitld cuts from the
video. Clone only voices you have the right to use.
