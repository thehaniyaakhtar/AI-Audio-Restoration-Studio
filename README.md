# AI Audio Restoration Studio

Remove background noise from a recording, switch between the original and restored
versions while it plays, and get a transcript and a short assessment.

**[Live demo](https://audio-restoration-studio.onrender.com/)**

**Built with:** Python, FastAPI, librosa, noisereduce, OpenAI Whisper, Google Gemini, Matplotlib

![Waveforms of a noisy recording and the restored version, with a switch between them](docs/screenshot.png)

- **Noise removal** by spectral gating (`noisereduce`), with three strengths.
- **Before-and-after player** that keeps both versions in step, so switching is instant.
- **Measurements**: background noise, signal-to-noise ratio and speech level, before and after.
- **Charts**: waveforms and spectrograms on a shared scale, including what was removed.
- **Transcript** by OpenAI Whisper, and an **assessment** by Gemini.

Only the noise removal is required. Without a Gemini key the assessment is written
from the measurements, and if Whisper fails you still get your audio.

## Run it

```bash
git clone https://github.com/thehaniyaakhtar/AI-Audio-Restoration-Studio.git
cd AI-Audio-Restoration-Studio
python -m venv .venv
.venv\Scripts\activate          # Windows; on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

Open http://127.0.0.1:8000 and choose **Try the sample**.

Or restore one file from the command line:

```bash
python process_audio.py input.mp3 results/ --strength gentle
```

### Settings

All optional, in a `.env` file or the host's environment settings.

| Variable | Use |
| --- | --- |
| `GEMINI_API_KEY` | Turns on the Gemini assessment ([get a key](https://aistudio.google.com)) |
| `GEMINI_MODEL` | Defaults to `gemini-2.5-flash`. New Gemini projects need a newer model |
| `WHISPER_MODEL` | Defaults to `tiny`. Larger models are more accurate; `off` skips transcripts |

## How it works

```text
upload ─> load as mono ─> spectral gating ─┬─> measurements ─┬─> assessment (Gemini)
                                           ├─> charts        │
                                           └─> transcript (Whisper) ─┘
```

Each upload gets its own folder, which is deleted after about an hour. That is what
keeps two people using the site at once from seeing each other's audio.

### What the measurements mean

There is no clean reference to compare with, so they are estimates. The quietest 10%
of the recording stands in for the noise and the loudest 10% for the speech. In the
included sample, the balanced setting lowers background noise by about 16 dB.

## Deploy on Render

Create a Blueprint from this repository; `render.yaml` has the settings. Whisper needs
more memory than the smallest instances have. If the service restarts during
processing, set `WHISPER_MODEL` to `off` or use a larger instance.

## Test

```bash
python -m unittest discover -s tests -t .
```

## Limits

- Works best on steady noise such as hiss, hum and fans. It can't remove other voices,
  music or sudden sounds.
- Strong removal can make speech sound watery. Start with balanced.
- Recordings can be up to 3 minutes and 25 MB.
