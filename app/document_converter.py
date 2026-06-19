"""
Document format conversion utilities.

Currently supports:
  - DOCX → PDF  (via LibreOffice headless)
  - PDF  → PDF  (no-op pass-through)

Future extensions: PPTX, HTML, etc.
"""

import shutil
import subprocess
from pathlib import Path


# ---------------------------------------------------------------------------
# DOCX → PDF via LibreOffice
# ---------------------------------------------------------------------------

def docx_to_pdf(docx_path: Path, output_dir: Path) -> Path:
    """
    Convert a DOCX file to PDF using LibreOffice in headless mode.

    Requirements:
        LibreOffice must be installed and available as ``libreoffice`` or
        ``soffice`` on the system PATH.
        Download: https://www.libreoffice.org/download/

    Args:
        docx_path: Path to the source .docx file.
        output_dir: Directory where the output PDF will be written.

    Returns:
        Path to the generated PDF file.

    Raises:
        FileNotFoundError: If the DOCX file does not exist.
        EnvironmentError: If LibreOffice is not found on PATH.
        RuntimeError: If the conversion process fails.
    """
    if not docx_path.exists():
        raise FileNotFoundError(f"DOCX file not found: {docx_path}")

    executable = shutil.which("libreoffice") or shutil.which("soffice")
    if not executable:
        raise EnvironmentError(
            "LibreOffice is not installed or not on PATH.\n"
            "Install it from https://www.libreoffice.org/download/ and try again."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        [
            executable,
            "--headless",
            "--convert-to", "pdf",
            str(docx_path),
            "--outdir", str(output_dir),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"LibreOffice conversion failed (exit {result.returncode}):\n"
            f"{result.stderr.strip()}"
        )

    pdf_path = output_dir / (docx_path.stem + ".pdf")
    if not pdf_path.exists():
        raise RuntimeError(
            f"Conversion reported success but PDF not found at: {pdf_path}"
        )

    return pdf_path


# ---------------------------------------------------------------------------
# Unified convert-to-PDF dispatcher
# ---------------------------------------------------------------------------

def convert_to_pdf(input_path: Path, output_dir: Path) -> Path:
    """
    Convert any supported document to PDF format.

    Supported inputs:
        .pdf   → returned as-is (no conversion needed)
        .docx  → converted via LibreOffice headless

    Args:
        input_path: Path to the source document.
        output_dir: Directory for the converted output (ignored for .pdf inputs).

    Returns:
        Path to the PDF file.

    Raises:
        FileNotFoundError: If input_path does not exist.
        ValueError: If the input format is not supported.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()

    if suffix == ".pdf":
        return input_path

    if suffix == ".docx":
        return docx_to_pdf(input_path, output_dir)

    raise ValueError(
        f"Cannot convert '{suffix}' to PDF. "
        f"Supported input formats: .pdf, .docx"
    )
