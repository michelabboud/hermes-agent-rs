"""Hermes local neural TTS dispatcher (plan 07 S17b: NeuTTS / KittenTTS).

Run as ``python3 -I -c <this script> <provider> [key=value ...] <output.wav>``
with the text to synthesize on stdin (UTF-8). Writes 24 kHz mono
16-bit PCM WAV to the output path. Stdout stays silent except for the
missing-package markers below; stderr is discarded by the Rust runner.

Tested API assumptions (pinned; the upstream Python sources named in
plan 07 S17b were reconstructed from the plan text, so verify against
the installed package version before relying on other releases):

- NeuTTS (``neutts`` package): ``NeuTTS(backbone_repo=...,
  backbone_device=..., codec_repo=...)`` with
  ``encode_reference(ref_audio_path) -> codes`` and
  ``infer(text, ref_codes, ref_text) -> audio`` returning float
  samples at 24 kHz. A ``cuda`` device maps to ``gpu`` for the
  backbone only; the codec follows the library default.
- KittenTTS (``kitten_tts`` package): ``KittenTTS(model_id)`` with
  ``generate(text, voice=..., speed=..., clean_text=...) -> audio``
  returning float samples at 24 kHz.

Missing optional packages exit with code 44 and a provider marker on
stdout so the Rust side can name the dependency. Nothing is ever
installed or fetched explicitly here; any first-use model download an
engine performs is the operator's optional component, and only
already installed or cached models are reused.
"""

import sys
import wave

SAMPLE_RATE = 24000
NEUTTS_MISSING_MARKER = "hermes-neutts-missing\n"
KITTEN_MISSING_MARKER = "hermes-kittentts-missing\n"
MISSING_EXIT_CODE = 44


def parse_settings(items):
    settings = {}
    for item in items:
        key, sep, value = item.partition("=")
        if sep:
            settings[key] = value
    return settings


def write_wav(path, samples):
    import numpy as np

    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.dtype.kind == "f":
        pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm = data.astype(np.int16)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def missing(marker):
    sys.stdout.write(marker)
    sys.stdout.flush()
    raise SystemExit(MISSING_EXIT_CODE)


def run_neutts(settings, text, output):
    try:
        from neutts import NeuTTS
    except ImportError as exc:
        if getattr(exc, "name", None) in ("neutts", "NeuTTS"):
            missing(NEUTTS_MISSING_MARKER)
        raise
    ref_audio = settings.get("ref_audio") or ""
    ref_text_path = settings.get("ref_text") or ""
    if not ref_audio or not ref_text_path:
        # Never substitute bundled upstream samples: both references
        # are operator-configured requirements.
        raise SystemExit(2)
    with open(ref_text_path, "r", encoding="utf-8") as handle:
        ref_text = handle.read()
    device = settings.get("device") or "cpu"
    backbone_device = "gpu" if device == "cuda" else device
    tts = NeuTTS(
        backbone_repo=settings.get("model") or "neuphonic/neutts-air-q4-gguf",
        backbone_device=backbone_device,
        codec_repo=settings.get("codec") or "neuphonic/neucodec",
    )
    ref_codes = tts.encode_reference(ref_audio)
    audio = tts.infer(text, ref_codes, ref_text)
    write_wav(output, audio)


def run_kittentts(settings, text, output):
    try:
        from kitten_tts import KittenTTS
    except ImportError as exc:
        if getattr(exc, "name", None) in ("kitten_tts", "KittenTTS"):
            missing(KITTEN_MISSING_MARKER)
        raise
    engine = KittenTTS(settings.get("model") or "KittenML/kitten-tts-nano-0.8-int8")
    clean_text = (settings.get("clean_text") or "true").strip().lower()
    audio = engine.generate(
        text,
        voice=settings.get("voice") or "Jasper",
        speed=float(settings.get("speed") or "1.0"),
        clean_text=clean_text not in ("false", "0", "no"),
    )
    write_wav(output, audio)


def main(argv):
    provider = argv[1]
    output = argv[-1]
    settings = parse_settings(argv[2:-1])
    text = sys.stdin.buffer.read().decode("utf-8")
    if provider == "neutts":
        run_neutts(settings, text, output)
    elif provider == "kittentts":
        run_kittentts(settings, text, output)
    else:
        raise SystemExit(2)


main(sys.argv)
