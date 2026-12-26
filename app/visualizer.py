"""Before-and-after charts.

Uses matplotlib's Figure objects rather than pyplot, because pyplot keeps global
state that breaks when two people process audio at the same time.
"""
import librosa
import librosa.display
import numpy as np
from matplotlib.figure import Figure

BACKGROUND, INK, GRID = "#14181b", "#aeb7b5", "#2b3235"
BEFORE, AFTER = "#e2795b", "#5fd0b5"


def _figure(rows, height):
    figure = Figure(figsize=(11, height), facecolor=BACKGROUND, layout="constrained")
    axes = np.atleast_1d(figure.subplots(rows, 1, sharex=True))
    for axis in axes:
        axis.set_facecolor(BACKGROUND)
        axis.tick_params(colors=INK, labelsize=10)
        for spine in axis.spines.values():
            spine.set_color(GRID)
    return figure, axes


def _title(axis, text, color=INK):
    axis.set_title(text, loc="left", color=color, fontsize=12)


def save_waveforms(original, cleaned, sr, path):
    figure, axes = _figure(2, 4.2)
    peak = max(np.abs(original).max(), np.abs(cleaned).max(), 1e-3) * 1.05
    for axis, audio, name, color in (
        (axes[0], original, "Original", BEFORE), (axes[1], cleaned, "Restored", AFTER),
    ):
        librosa.display.waveshow(audio, sr=sr, ax=axis, color=color)
        axis.set_ylim(-peak, peak)
        axis.set_xlabel("")
        _title(axis, name, color)
    axes[1].set_xlabel("Seconds", color=INK)
    figure.savefig(path, dpi=110)


def save_spectrograms(original, cleaned, sr, path):
    """Both panels share one colour scale, so they can be compared directly."""
    figure, axes = _figure(3, 8)
    before, after = (np.abs(librosa.stft(audio)) for audio in (original, cleaned))
    reference = max(before.max(), 1e-10)
    removed = np.maximum(before - after, 0)
    for axis, spectrum, name in (
        (axes[0], before, "Original"), (axes[1], after, "Restored"),
        (axes[2], removed, "What was removed"),
    ):
        image = librosa.display.specshow(
            librosa.amplitude_to_db(spectrum, ref=reference, top_db=None),
            sr=sr, x_axis="time", y_axis="hz", ax=axis, cmap="magma", vmin=-80, vmax=0,
        )
        axis.set_ylim(0, min(sr / 2, 12_000))
        axis.set_xlabel("")
        axis.set_ylabel("Hz", color=INK)
        _title(axis, name)
    axes[2].set_xlabel("Seconds", color=INK)
    bar = figure.colorbar(image, ax=list(axes), format="%+.0f dB", pad=0.01)
    bar.ax.tick_params(colors=INK)
    bar.outline.set_edgecolor(GRID)
    figure.savefig(path, dpi=110)
