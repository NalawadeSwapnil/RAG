"""Step 1 — Extract raw text from a PDF file."""

import fitz  # PyMuPDF
from pathlib import Path


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Open a PDF and return all page text as a single string.
    Each page is separated by a blank line.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(pdf_path))
    pages = []
    for page in doc:
        text = page.get_text()
        cleaned = text.replace("\n", " ").replace("  ", " ").strip()
        pages.append(cleaned)

    return "\n\n".join(pages)


def save_text(text: str, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(f"[pdf_extractor] Saved extracted text -> {output_path}")
