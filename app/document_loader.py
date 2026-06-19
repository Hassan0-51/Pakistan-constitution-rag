"""
Document loading utilities.

Supports PDF, DOCX, and plain-text files.
Each loader returns a list of page dicts:  { "page": int, "text": str }
"""

import re
from pathlib import Path
from typing import List, Dict, Any


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Normalize raw extracted text:
      - Remove null bytes
      - Rejoin hyphenated line breaks (e.g. "consti-\\ntution" → "constitution")
      - Collapse multiple newlines
      - Collapse inline whitespace
    """
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n", "", text)       # rejoin hyphenated breaks
    text = re.sub(r"\n+", "\n", text)     # collapse multiple newlines
    text = re.sub(r"[ \t]+", " ", text)   # collapse inline whitespace
    return text.strip()


# ---------------------------------------------------------------------------
# PDF loader
# ---------------------------------------------------------------------------

def load_pdf(path: Path) -> List[Dict[str, Any]]:
    """
    Extract text from every page of a PDF.

    Args:
        path: Absolute path to the PDF file.

    Returns:
        List of dicts: [{"page": 1, "text": "..."}, ...]

    Raises:
        FileNotFoundError: If the file does not exist.
        ImportError: If pypdf is not installed.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError(
            "pypdf is required to load PDF files. "
            "Install it with: pip install pypdf"
        )

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))
    pages: List[Dict[str, Any]] = []

    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        pages.append({"page": i, "text": clean_text(raw)})

    return pages


# ---------------------------------------------------------------------------
# DOCX loader
# ---------------------------------------------------------------------------

def load_docx(path: Path) -> List[Dict[str, Any]]:
    """
    Load a DOCX file and return its content as a single page.

    Args:
        path: Absolute path to the .docx file.

    Returns:
        List with one dict: [{"page": 1, "text": "..."}]

    Raises:
        FileNotFoundError: If the file does not exist.
        ImportError: If python-docx is not installed.
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError(
            "python-docx is required to load DOCX files. "
            "Install it with: pip install python-docx"
        )

    if not path.exists():
        raise FileNotFoundError(f"DOCX file not found: {path}")

    doc = Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs)
    return [{"page": 1, "text": clean_text(text)}]


# ---------------------------------------------------------------------------
# Plain-text loader
# ---------------------------------------------------------------------------

def load_txt(path: Path) -> List[Dict[str, Any]]:
    """
    Load a plain UTF-8 text file as a single page.

    Args:
        path: Absolute path to the .txt file.

    Returns:
        List with one dict: [{"page": 1, "text": "..."}]

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")

    text = path.read_text(encoding="utf-8")
    return [{"page": 1, "text": clean_text(text)}]


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

_LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
}


def load_document(path: Path) -> List[Dict[str, Any]]:
    """
    Load any supported document type and return a list of page dicts.

    Supported formats: .pdf, .docx, .txt

    Args:
        path: Path to the document file.

    Returns:
        List of dicts: [{"page": int, "text": str}, ...]

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    suffix = path.suffix.lower()

    if suffix not in _LOADERS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported: {list(_LOADERS.keys())}"
        )

    return _LOADERS[suffix](path)
