"""Detect figure captions and their locations in a PDF."""

import re
import pymupdf

PDF_PATH = "Sound.pdf"

PATTERN = re.compile(
    r"^\s*(?:Fig\.?|Figure)\s*\d+(?:\.\d+)*",
    re.IGNORECASE
)

total_figures = 0

with pymupdf.open(PDF_PATH) as doc:

    for page_number, page in enumerate(doc, start=1):

        blocks = page.get_text("blocks")

        for block in blocks:

            x0, y0, x1, y1 = block[:4]
            text = block[4].strip()

            if PATTERN.match(text):

                total_figures += 1

                print(f"\nFigure {total_figures}")
                print(f"Page: {page_number}")
                print(f"Caption: {text}")
                print(f"Coordinates: {x0:.1f}, {y0:.1f}, "
                      f"{x1:.1f}, {y1:.1f}")

print(f"\nTotal figure captions detected: {total_figures}")