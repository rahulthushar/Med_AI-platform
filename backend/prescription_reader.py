"""
prescription_reader.py
-----------------------
Extracts raw text from doctor prescription images or PDFs.
Output is a plain string — ready to pipe into any LLM.

Supports:
  - Images : JPG, PNG, BMP, TIFF, WEBP
  - PDFs   : Text-based (direct extract) + Scanned (OCR fallback)

Usage:
  from prescription_reader import read_prescription

  text = read_prescription("prescription.jpg")
  text = read_prescription("prescription.pdf")

  # Then send to your model:
  response = your_llm_model(text)
"""

import tempfile
import shutil
from pathlib import Path

import pdfplumber
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Tesseract OCR config — optimised for printed medical text
_OCR_CONFIG = r"--oem 3 --psm 6"

# If a PDF page yields fewer chars than this after direct extraction,
# treat it as a scanned page and OCR it instead
_MIN_CHARS_THRESHOLD = 30

# DPI to rasterise PDF pages for OCR (higher = better quality, slower)
_PDF_OCR_DPI = 300


def _ensure_tesseract_available() -> None:
    """Ensure Tesseract binary is available for OCR calls."""
    if shutil.which("tesseract"):
        return

    # Common macOS install locations (Homebrew Intel/Apple Silicon)
    common_paths = [
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]

    for candidate in common_paths:
        if Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return

    raise RuntimeError(
        "Tesseract OCR is not installed or not available in PATH. "
        "Install it with: `brew install tesseract`"
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _preprocess_image(img: Image.Image) -> Image.Image:
    """
    Light preprocessing to improve OCR accuracy on prescription images:
    - Convert to greyscale
    - Sharpen slightly
    - Boost contrast
    """
    img = img.convert("L")                          # greyscale
    img = img.filter(ImageFilter.SHARPEN)           # sharpen
    img = ImageEnhance.Contrast(img).enhance(2.0)   # boost contrast
    return img


def _ocr_image(img: Image.Image) -> str:
    """Run Tesseract OCR on a PIL image and return extracted text."""
    _ensure_tesseract_available()
    processed = _preprocess_image(img)
    return pytesseract.image_to_string(processed, config=_OCR_CONFIG)


def _extract_from_image(path: str) -> str:
    """Extract text from a prescription image file."""
    img = Image.open(path)
    text = _ocr_image(img)
    return text.strip()


def _rasterise_pdf_page(page) -> Image.Image:
    """
    Rasterise a pdfplumber page to a PIL Image for OCR.
    Uses pdftoppm under the hood via a temp file.
    """
    import subprocess

    # pdfplumber exposes the underlying pdf path via page.pdf.stream.name
    # Safest cross-platform approach: write page to tmp pdf, then rasterise
    pdf_path = page.pdf.stream.name
    page_num = page.page_number  # 1-based

    out_prefix = tempfile.mktemp(prefix="rx_page_")
    try:
        subprocess.run(
            [
                "pdftoppm",
                "-jpeg",
                "-r", str(_PDF_OCR_DPI),
                "-f", str(page_num),
                "-l", str(page_num),
                pdf_path,
                out_prefix,
            ],
            check=True,
            capture_output=True,
        )
        # Find the output file (pdftoppm pads the number)
        candidates = sorted(Path(out_prefix).parent.glob(
            Path(out_prefix).name + "*.jpg"
        ))
        if not candidates:
            return None
        return Image.open(str(candidates[0]))
    except Exception:
        return None
    finally:
        # Cleanup temp jpegs
        for f in Path(out_prefix).parent.glob(Path(out_prefix).name + "*.jpg"):
            try:
                f.unlink()
            except Exception:
                pass


def _extract_from_pdf(path: str) -> str:
    """
    Extract text from a PDF prescription.
    Strategy per page:
      1. Try direct text extraction (fast, accurate for digital PDFs)
      2. If insufficient text found, OCR the rasterised page (scanned PDFs)
    """
    pages_text = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            direct_text = (page.extract_text() or "").strip()

            if len(direct_text) >= _MIN_CHARS_THRESHOLD:
                # Good digital text — use it directly
                pages_text.append(direct_text)
            else:
                # Likely scanned — rasterise and OCR
                img = _rasterise_pdf_page(page)
                if img is not None:
                    ocr_text = _ocr_image(img).strip()
                    pages_text.append(ocr_text)
                elif direct_text:
                    # Rasterisation failed but we have some text — use it
                    pages_text.append(direct_text)

    return "\n\n".join(pages_text).strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def read_prescription(file_path: str) -> str:
    """
    Extract raw text from a doctor's prescription.

    Args:
        file_path (str): Path to an image (JPG/PNG/BMP/TIFF/WEBP)
                         or a PDF file.

    Returns:
        str: Extracted text, cleaned and ready to send to an LLM.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the file type is not supported.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    PDF_EXTS = {".pdf"}

    if ext in IMAGE_EXTS:
        text = _extract_from_image(str(path))
    elif ext in PDF_EXTS:
        text = _extract_from_pdf(str(path))
    else:
        raise ValueError(
            f"Unsupported file type: '{ext}'. "
            f"Supported: {IMAGE_EXTS | PDF_EXTS}"
        )

    return text


# ---------------------------------------------------------------------------
# CLI — quick test from terminal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python prescription_reader.py <path_to_image_or_pdf>")
        sys.exit(1)

    result = read_prescription(sys.argv[1])
    print("=" * 60)
    print("EXTRACTED TEXT:")
    print("=" * 60)
    print(result)
    print("=" * 60)
    print(f"\nTotal characters extracted: {len(result)}")
