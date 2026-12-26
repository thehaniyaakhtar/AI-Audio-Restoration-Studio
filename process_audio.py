"""Restore one file from the command line: python process_audio.py input.mp3 out/"""
import argparse
from pathlib import Path

from app.enhancer import STRENGTHS
from app.pipeline import process_audio

parser = argparse.ArgumentParser(description="Remove noise from a recording.")
parser.add_argument("input", type=Path)
parser.add_argument("output_dir", type=Path)
parser.add_argument("--strength", choices=STRENGTHS, default="balanced")
args = parser.parse_args()

args.output_dir.mkdir(parents=True, exist_ok=True)
process_audio(args.input, args.output_dir, args.input.name, args.strength)
print((args.output_dir / "report.txt").read_text(encoding="utf-8"))
