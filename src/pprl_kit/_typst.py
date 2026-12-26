"""Compile the PDF files that pprl writes, from Typst documents.

A document is put together from the templates in TEMPLATES, in Typst's markup.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import typst

if TYPE_CHECKING:
    from datetime import datetime

TEMPLATES = Path(__file__).parent / "templates"
# The PDF standard that every PDF file meets: PDF/A-3b, for archiving.
PDF_STANDARD = "a-3b"


def pdf(source: str, generated: datetime) -> bytes:
    """Compile a Typst document to PDF/A.

    Only the fonts built into Typst are used, and the PDF is dated
    ``generated``, to the second, so the same document always gives the
    same bytes.
    """
    return typst.compile(
        source.encode(),
        ignore_system_fonts=True,
        format="pdf",
        pdf_standards=PDF_STANDARD,
        timestamp=generated.replace(microsecond=0),
    )
