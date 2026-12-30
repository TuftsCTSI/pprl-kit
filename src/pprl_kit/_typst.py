"""Write text for Typst documents, and compile them to PDF files."""

from pathlib import Path
from typing import TYPE_CHECKING

import typst

if TYPE_CHECKING:
    from datetime import datetime

TEMPLATES = Path(__file__).parent / "templates"
# PDF/A-3b, a standard for archiving.
PDF_STANDARD = "a-3b"


def literal(value: object) -> str:
    r"""Write a value as a Typst string.

    >>> print(literal('rm -r "$(uv tool dir)"'))
    "rm -r \"$(uv tool dir)\""
    """
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def pdf(source: str, generated: datetime) -> bytes:
    """Compile a Typst document to PDF/A.

    The PDF is dated ``generated``, to the second, and uses only the fonts built into
    Typst. So the same document always gives the same bytes.
    """
    return typst.compile(
        source.encode(),
        ignore_system_fonts=True,
        format="pdf",
        pdf_standards=PDF_STANDARD,
        timestamp=generated.replace(microsecond=0),
    )
