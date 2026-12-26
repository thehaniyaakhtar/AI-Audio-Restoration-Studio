import logging
from pathlib import Path

from app.assessment import generate_assessment
from app.audio_utils import load_audio, save_audio
from app.enhancer import remove_noise
from app.metrics import calculate_metrics
from app.reporter import generate_report
from app.transcription import transcribe_audio
from app.visualizer import save_spectrograms, save_waveforms

logger = logging.getLogger(__name__)
MAX_SECONDS = 180


class AudioError(ValueError):
    """A problem with the recording that the user can fix."""


def process_audio(input_path, output_dir, filename="recording", strength="balanced"):
    """Restore one recording and write every result into output_dir."""
    output_dir = Path(output_dir)
    try:
        audio, sr = load_audio(input_path)
    except Exception as error:
        raise AudioError("We couldn't read that file. Try an MP3 or WAV.") from error
    if len(audio) < sr // 2:
        raise AudioError("That recording is too short. Use at least half a second.")
    if len(audio) > sr * MAX_SECONDS:
        raise AudioError(f"Recordings can be up to {MAX_SECONDS // 60} minutes long.")

    cleaned = remove_noise(audio, sr, strength)
    metrics = calculate_metrics(audio, cleaned, sr)

    save_audio(output_dir / "original.wav", audio, sr)
    save_audio(output_dir / "restored.wav", cleaned, sr)
    save_waveforms(audio, cleaned, sr, output_dir / "waveforms.png")
    save_spectrograms(audio, cleaned, sr, output_dir / "spectrograms.png")

    # A missing transcript shouldn't cost the user their restored audio.
    try:
        transcript = transcribe_audio(cleaned, sr)
    except Exception:
        logger.exception("Transcription failed.")
        transcript = None

    assessment, assessment_source = generate_assessment(transcript, metrics)
    report = generate_report(filename, strength, transcript, metrics, assessment)
    (output_dir / "transcript.txt").write_text(transcript or "", encoding="utf-8")
    (output_dir / "report.txt").write_text(report, encoding="utf-8")

    return {
        "filename": filename,
        "strength": strength,
        "metrics": metrics,
        "transcript": transcript,
        "assessment": assessment,
        "assessment_source": assessment_source,
    }
