"""Render PDF pages as images for diagram inspection."""

from pathlib import Path
import pymupdf

PDF_PATH = Path("Sound.pdf")
OUTPUT_DIR = Path("static/images/sound/pages")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with pymupdf.open(PDF_PATH) as doc:

    for index, page in enumerate(doc):

        pixmap = page.get_pixmap(dpi=150, alpha=False)

        output_path = OUTPUT_DIR / f"page_{index + 1:02d}.png"

        pixmap.save(str(output_path))

        print(f"Saved: {output_path}")

    print(f"\nSuccessfully rendered {len(doc)} pages.")