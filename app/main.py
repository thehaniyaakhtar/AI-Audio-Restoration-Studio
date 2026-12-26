import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.pipeline import AudioError, process_audio

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS = BASE_DIR / "outputs"
SAMPLE = BASE_DIR / "sample_audio" / "sample.mp3"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
KEEP_SECONDS = 60 * 60

OUTPUTS.mkdir(exist_ok=True)

app = FastAPI(title="AI Audio Restoration Studio")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")

Strength = Literal["gentle", "balanced", "strong"]


def delete_old_results():
    for folder in OUTPUTS.iterdir():
        if folder.is_dir() and time.time() - folder.stat().st_mtime > KEEP_SECONDS:
            shutil.rmtree(folder, ignore_errors=True)


def restore(path, filename, strength):
    """Give every request its own folder, so people never see each other's audio."""
    delete_old_results()
    job = uuid.uuid4().hex
    folder = OUTPUTS / job
    folder.mkdir()
    try:
        result = process_audio(path, folder, filename, strength)
    except AudioError as error:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, str(error)) from error
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    result["files"] = {
        file.stem: f"/outputs/{job}/{file.name}" for file in folder.iterdir()
    }
    return result


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


# Plain functions, so FastAPI runs this slow work in a thread and stays responsive.
@app.post("/process")
def process(file: UploadFile = File(...), strength: Strength = Form("balanced")):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Files can be up to 25 MB.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload"
        path.write_bytes(data)
        return restore(path, Path(file.filename or "recording").name, strength)


@app.post("/sample")
def sample(strength: Strength = Form("balanced")):
    return restore(SAMPLE, SAMPLE.name, strength)
