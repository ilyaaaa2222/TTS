from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_PDFS_DIR = BASE_DIR / "input_pdfs"
OUTPUT_AUDIO_DIR = BASE_DIR / "output_audio"

MATH_FONTS = ["cmmi", "cmsy", "cmex", "symbol", "math", "euler"]