"""Automatically extract captioned diagrams from a PDF."""

import re
from pathlib import Path

import pymupdf

PDF_PATH = Path("Sound.pdf")
OUTPUT_DIR = Path("static/images/sound/diagrams")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATTERN = re.compile(
    r"^\s*(?:Fig\.?|Figure)\s*(\d+(?:\.\d+)*)\s*:",
    re.IGNORECASE
)

seen_figures = set()
total = 0

with pymupdf.open(PDF_PATH) as doc:

    for page_number, page in enumerate(doc, start=1):

        lines = []

        # Step 1: Extract individual text lines.
        data = page.get_text(
            "dict",
            flags=pymupdf.TEXTFLAGS_TEXT
        )

        for block in data["blocks"]:

            for line in block.get("lines", []):

                spans = line["spans"]

                if not spans:
                    continue

                # Ignore rotated text.
                if abs(line["dir"][1]) > 0.05:
                    continue

                text = "".join(
                    span["text"] for span in spans
                ).strip()

                rect = pymupdf.Rect(line["bbox"])

                font_size = max(
                    span["size"] for span in spans
                )

                if text:
                    lines.append((text, rect, font_size))

        # Step 2: Find figure captions.
        captions = {}

        for text, rect, size in lines:

            match = PATTERN.match(text)

            if match:

                figure_id = match.group(1)

                captions.setdefault(
                    figure_id, []
                ).append((text, rect, size))

        # Step 3: Process each detected figure.
        for figure_id, candidates in captions.items():

            if figure_id in seen_figures:
                continue

            # Keep the most complete caption candidate.
            caption, cap_rect, _ = max(
                candidates,
                key=lambda item: len(item[0])
            )

            middle = page.rect.width / 2

            full_width = (
                cap_rect.width > page.rect.width * 0.60
            )

            right_column = (
                (cap_rect.x0 + cap_rect.x1) / 2
                >= middle
            )

            def same_column(rect):

                if full_width:
                    return True

                center = (rect.x0 + rect.x1) / 2

                return (center >= middle) == right_column

            # Step 4: Identify surrounding body text.
            body = [
                rect
                for text, rect, size in lines
                if same_column(rect)
                and size >= 9.4
                and not PATTERN.match(text)
            ]

            wide_lines = [
                rect for rect in body
                if rect.width > page.rect.width * 0.15
            ]

            # Step 5: Calculate vertical boundaries.
            preceding_text = [
                rect.y1
                for rect in body
                if rect.y1 < cap_rect.y0 - 2
            ]

            top = max(
                preceding_text +
                [page.rect.height * 0.07]
            ) + 4

            bottom = cap_rect.y0 - 3

            # Step 6: Calculate horizontal boundaries.
            left = min(
                [rect.x0 for rect in wide_lines]
                + [cap_rect.x0]
            ) - 4

            right = max(
                [rect.x1 for rect in wide_lines]
                + [cap_rect.x1]
            ) + 4

            # Allow enough width for indented columns.
            if not full_width:

                column_widths = [
                    rect.width
                    for text, rect, size in lines
                    if size >= 9.4
                    and rect.width < page.rect.width * 0.5
                ]

                if column_widths:
                    left = min(
                        left,
                        right - max(column_widths) - 8
                    )

            crop = pymupdf.Rect(
                left, top, right, bottom
            ) & page.rect

            if crop.is_empty or crop.height < 20:

                print(f"Skipped figure {figure_id}")

                continue

            # Step 7: Render the selected PDF region.
            pixmap = page.get_pixmap(
                dpi=180,
                clip=crop,
                alpha=False
            )

            filename = (
                f"figure_{figure_id.replace('.', '_')}.png"
            )

            output_path = OUTPUT_DIR / filename

            pixmap.save(str(output_path))

            seen_figures.add(figure_id)

            total += 1

            print(
                f"Extracted Figure {figure_id}"
                f" | Page {page_number}"
                f" | {filename}"
            )

print(f"\nTotal diagrams extracted: {total}")