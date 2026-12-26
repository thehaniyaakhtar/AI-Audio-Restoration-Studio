import noisereduce as nr
import numpy as np

# How much of the estimated noise to take out. Removing all of it tends to make
# speech sound watery, so the default leaves a little behind.
STRENGTHS = {"gentle": 0.6, "balanced": 0.85, "strong": 1.0}


def remove_noise(audio, sr, strength="balanced"):
    """Spectral gating: turn down frequencies that stay near the noise level."""
    cleaned = nr.reduce_noise(y=audio, sr=sr, prop_decrease=STRENGTHS[strength])
    return np.nan_to_num(cleaned)  # pure silence comes back as NaN
