import librosa
import numpy as np

SILENCE_DB = -90.0


def _levels(audio):
    """Loudness of each short frame, in dB relative to full scale."""
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    return np.maximum(20 * np.log10(np.maximum(rms, 1e-10)), SILENCE_DB)


def calculate_metrics(original_audio, cleaned_audio, sr):
    """Compare the quiet parts (noise) and loud parts (speech) before and after.

    These are estimates: with no clean reference recording, the quietest 10% of
    frames stand in for the noise and the loudest 10% for the speech.
    """
    before, after = _levels(original_audio), _levels(cleaned_audio)
    noise_before, speech_before = np.percentile(before, [10, 90])
    noise_after, speech_after = np.percentile(after, [10, 90])
    values = {
        "duration": len(original_audio) / sr,
        "noise_floor_before_db": noise_before,
        "noise_floor_after_db": noise_after,
        "noise_reduction_db": noise_before - noise_after,
        "snr_before_db": speech_before - noise_before,
        "snr_after_db": speech_after - noise_after,
        "speech_level_change_db": speech_after - speech_before,
    }
    return {name: round(float(value), 1) for name, value in values.items()}
