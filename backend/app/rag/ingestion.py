"""Step 1 & Step 2: Document ingestion, validation, OCR fallback, and text preprocessing."""

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf
from docx import Document as DocxDocument

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}


@dataclass
class ExtractedPage:
    page_number: int
    text: str


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and control characters while preserving paragraph structure."""
    if not raw_text:
        return ""
    text = raw_text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace runs into a single space per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines into at most one blank line
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return cleaned.strip()


def compute_sha256(file_bytes: bytes) -> str:
    """Compute SHA-256 content hash for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_upload(filename: str, file_size: int, max_bytes: int) -> str:
    """Validate filename extension and payload size, returning normalized file_type."""
    if not filename or "." not in filename:
        raise ValueError("Invalid filename: file extension is required.")
    ext = filename.rsplit(".", 1)[-1].lower().strip()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '.{ext}'. Allowed types: PDF, DOCX, TXT."
        )
    if file_size <= 0:
        raise ValueError("Uploaded file is empty.")
    if file_size > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise ValueError(f"File exceeds maximum allowed size of {max_mb} MB.")
    return ext


def _ocr_pdf_page(page: pymupdf.Page) -> str:
    """Run OCR on a scanned PDF page using PyMuPDF pixmap + pytesseract if available."""
    try:
        import io

        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img) or ""
    except Exception as exc:  # pragma: no cover - depends on external Tesseract binary
        logger.debug("OCR fallback unavailable or failed: %s", exc)
        return ""


def extract_pdf_pages(file_path: Path) -> List[ExtractedPage]:
    """Extract text page-by-page from a PDF, using OCR when a page appears scanned."""
    pages: List[ExtractedPage] = []
    with pymupdf.open(str(file_path)) as doc:
        for idx, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text") or "")
            if len(text) < 15:
                ocr_text = clean_text(_ocr_pdf_page(page))
                if len(ocr_text) > len(text):
                    text = ocr_text
            if text:
                pages.append(ExtractedPage(page_number=idx, text=text))
    return pages


def extract_docx_pages(file_path: Path) -> List[ExtractedPage]:
    """Extract paragraphs and tables from a DOCX file, respecting explicit page breaks."""
    doc = DocxDocument(str(file_path))
    pages: List[ExtractedPage] = []
    current_lines: List[str] = []
    page_num = 1

    for para in doc.paragraphs:
        # Check for explicit page break XML runs
        has_break = any(
            "w:br" in run._element.xml and 'w:type="page"' in run._element.xml
            for run in para.runs
        )
        txt = clean_text(para.text)
        if txt:
            current_lines.append(txt)
        if has_break and current_lines:
            pages.append(
                ExtractedPage(page_number=page_num, text="\n".join(current_lines))
            )
            page_num += 1
            current_lines = []

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(clean_text(cell.text) for cell in row.cells if cell.text.strip())
            if row_text:
                current_lines.append(row_text)

    if current_lines:
        pages.append(
            ExtractedPage(page_number=page_num, text="\n".join(current_lines))
        )

    return pages


def extract_txt_pages(file_path: Path) -> List[ExtractedPage]:
    """Extract text from a TXT file, splitting on form-feeds or virtual 3,000-char pages."""
    raw_bytes = file_path.read_bytes()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("latin-1", errors="replace")

    if "\f" in raw_text:
        segments = raw_text.split("\f")
    else:
        cleaned_all = clean_text(raw_text)
        if not cleaned_all:
            return []
        chunk_len = 3000
        segments = [
            cleaned_all[i : i + chunk_len]
            for i in range(0, len(cleaned_all), chunk_len)
        ]

    pages: List[ExtractedPage] = []
    for idx, seg in enumerate(segments, start=1):
        cleaned = clean_text(seg)
        if cleaned:
            pages.append(ExtractedPage(page_number=idx, text=cleaned))
    return pages


def extract_document_pages(file_path: Path, file_type: str) -> List[ExtractedPage]:
    """Dispatch document extraction by file type and validate non-empty output."""
    normalized = file_type.lower().strip()
    if normalized == "pdf":
        pages = extract_pdf_pages(file_path)
    elif normalized == "docx":
        pages = extract_docx_pages(file_path)
    elif normalized == "txt":
        pages = extract_txt_pages(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")

    if not pages:
        raise ValueError(
            "No extractable text found in document (it may be empty or an unreadable scan)."
        )
    return pages
