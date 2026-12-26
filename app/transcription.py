import os
from functools import lru_cache

import librosa


@lru_cache(maxsize=1)
def _model():
    import whisper

    return whisper.load_model(os.getenv("WHISPER_MODEL") or "tiny")


def transcribe_audio(audio, sr):
    """Returns the transcript, or None when transcription is switched off."""
    if os.getenv("WHISPER_MODEL", "").lower() == "off":
        return None
    speech = librosa.resample(audio, orig_sr=sr, target_sr=16_000)
    return _model().transcribe(speech.astype("float32"), fp16=False)["text"].strip()
