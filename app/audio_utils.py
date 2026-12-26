import librosa
import numpy as np
import soundfile as sf

MAX_SAMPLE_RATE = 44_100


def load_audio(path):
    """Load as mono at the recording's own quality (up to 44.1 kHz)."""
    audio, sr = librosa.load(path, sr=None, mono=True)
    if sr > MAX_SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=MAX_SAMPLE_RATE)
        sr = MAX_SAMPLE_RATE
    return np.nan_to_num(audio), int(sr)


def save_audio(path, audio, sr):
    sf.write(path, np.clip(audio, -1, 1), sr)
