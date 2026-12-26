import io
import os
import unittest
from unittest.mock import patch

os.environ.update(GEMINI_API_KEY="", WHISPER_MODEL="off")

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app import assessment, main, pipeline
from app.metrics import calculate_metrics
from tests.fake_gemini import fake_gemini

SR = 16_000


def noisy_speech(seconds=3):
    """Bursts of tone over steady hiss, like words with background noise."""
    time = np.arange(SR * seconds) / SR
    bursts = np.sin(2 * np.pi * 300 * time) * (np.sin(2 * np.pi * time) > 0.3) * 0.4
    hiss = np.random.default_rng(0).normal(0, 0.03, len(time))
    return (bursts + hiss).astype("float32")


def wav(audio):
    buffer = io.BytesIO()
    sf.write(buffer, audio, SR, format="WAV")
    return {"file": ("../my talk.wav", buffer.getvalue(), "audio/wav")}


class AppTests(unittest.TestCase):
    client = TestClient(main.app)

    def test_noise_drops_and_every_file_is_served_from_this_site(self):
        body = self.client.post("/process", files=wav(noisy_speech())).json()
        self.assertGreater(body["metrics"]["noise_reduction_db"], 6)
        self.assertGreater(body["metrics"]["snr_after_db"], body["metrics"]["snr_before_db"])
        self.assertEqual(body["filename"], "my talk.wav")
        self.assertEqual(body["assessment_source"], "measurements")
        for name in ("original", "restored", "waveforms", "spectrograms", "report"):
            self.assertTrue(body["files"][name].startswith("/outputs/"))
            self.assertEqual(self.client.get(body["files"][name]).status_code, 200)

    def test_two_people_do_not_share_results(self):
        first, second = (
            self.client.post("/process", files=wav(noisy_speech(1))).json() for _ in range(2)
        )
        self.assertNotEqual(first["files"]["restored"], second["files"]["restored"])

    def test_stronger_setting_removes_more(self):
        results = [
            self.client.post("/process", files=wav(noisy_speech()), data={"strength": s}).json()
            for s in ("gentle", "strong")
        ]
        gentle, strong = (r["metrics"]["noise_reduction_db"] for r in results)
        self.assertGreater(strong, gentle)

    def test_bad_files_get_a_clear_message(self):
        response = self.client.post("/process", files={"file": ("a.mp3", b"nope")})
        self.assertEqual(response.status_code, 400)
        self.assertIn("MP3 or WAV", response.json()["detail"])
        self.assertEqual(self.client.post("/process", files=wav(noisy_speech(1)[:100])).status_code, 400)

    def test_failed_transcription_or_gemini_still_returns_audio(self):
        with patch.object(pipeline, "transcribe_audio", side_effect=RuntimeError), \
                patch.dict("os.environ", GEMINI_API_KEY="x"), \
                patch("google.genai.Client", side_effect=RuntimeError), \
                self.assertLogs(level="ERROR"):
            body = self.client.post("/process", files=wav(noisy_speech(1))).json()
        self.assertIsNone(body["transcript"])
        self.assertIn("restored", body["files"])

    def test_gemini_writes_the_assessment_when_there_is_a_key(self):
        with fake_gemini("Much cleaner now.", "GEMINI_API_KEY") as prompts:
            body = self.client.post("/process", files=wav(noisy_speech(1))).json()
        self.assertEqual((body["assessment"], body["assessment_source"]), ("Much cleaner now.", "gemini"))
        self.assertIn("noise_reduction_db", prompts[0])

    def test_silence_is_handled(self):
        metrics = calculate_metrics(np.zeros(SR), np.zeros(SR), SR)
        self.assertEqual(metrics["noise_reduction_db"], 0)
        self.assertIn("Little steady", assessment._from_measurements(metrics))
        self.assertEqual(self.client.post("/process", files=wav(np.zeros(SR))).status_code, 200)


if __name__ == "__main__":
    unittest.main()
