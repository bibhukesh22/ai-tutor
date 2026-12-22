
"""Extract clean text from a PDF, page by page."""

import re
import pymupdf


NOISE = re.compile(
    r"^(Reprint \d{4}-\d{2}|\d{1,3})$",
    re.I
)


def _dedupe_lines(text: str) -> str:
    """Remove repeated lines and unnecessary headers."""

    output = []

    for line in (line.strip() for line in text.splitlines()):

        if not line or NOISE.match(line):
            continue

        if output and line == output[-1]:
            continue

        output.append(line)

    return "\n".join(output)


def extract_pages(pdf_path: str):
    """Extract readable text from every PDF page."""

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as error:
        raise ValueError(f"Not a valid PDF: {error}")

    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    pages = []

    for i, page in enumerate(doc, start=1):

        middle = page.rect.width / 2

        blocks = [
            block
            for block in page.get_text("blocks")
            if block[6] == 0
        ]

        def sort_key(block):
            column = 0 if block[0] < middle - 20 else 1
            return (column, round(block[1]), block[0])

        blocks.sort(key=sort_key)

        text = "\n".join(block[4] for block in blocks)
        text = _dedupe_lines(text)

        if text:
            pages.append({
                "page": i,
                "text": text
            })

    doc.close()
    total_chars = sum(len(page["text"]) for page in pages)

    if total_chars == 0:
        raise ValueError(
            "No extractable text (scanned PDF?). OCR is not supported."
        )

    return pages
