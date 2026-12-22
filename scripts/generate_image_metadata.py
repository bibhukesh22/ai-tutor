"""Generate metadata for extracted PDF diagrams."""

import json
import re
from pathlib import Path

import pymupdf

PDF_PATH = Path("Sound.pdf")
DIAGRAM_DIR = Path("static/images/sound/diagrams")
OUTPUT_PATH = DIAGRAM_DIR / "images.json"

PATTERN = re.compile(
    r"^\s*(?:Fig\.?|Figure)\s*(\d+(?:\.\d+)*)\s*:",
    re.IGNORECASE
)

metadata = []
seen = set()

with pymupdf.open(PDF_PATH) as doc:

    for page_number, page in enumerate(doc, start=1):

        lines = []

        # Extract text lines with position and font size.
        data = page.get_text(
            "dict",
            flags=pymupdf.TEXTFLAGS_TEXT
        )

        for block in data["blocks"]:

            for line in block.get("lines", []):

                spans = line["spans"]

                if not spans:
                    continue

                if abs(line["dir"][1]) > 0.05:
                    continue

                text = "".join(
                    span["text"] for span in spans
                ).strip()

                rect = pymupdf.Rect(line["bbox"])

                size = max(
                    span["size"] for span in spans
                )

                if text:
                    lines.append((text, rect, size))

        # Group repeated figure labels.
        captions = {}

        for text, rect, size in lines:

            match = PATTERN.match(text)

            if match:

                figure_id = match.group(1)

                captions.setdefault(
                    figure_id, []
                ).append((text, rect, size))

        for figure_id, candidates in captions.items():

            if figure_id in seen:
                continue

            # Select the most complete first line.
            text, rect, size = max(
                candidates,
                key=lambda item: len(item[0])
            )

            caption = PATTERN.sub("", text).strip()

            full_width = (
                rect.width > page.rect.width * 0.60
            )

            middle = page.rect.width / 2

            right_column = (
                (rect.x0 + rect.x1) / 2 >= middle
            )

            continuation = []

            # Recover split and multiline captions.
            for other_text, other_rect, other_size in lines:

                if other_text == text:
                    continue

                if PATTERN.match(other_text):
                    continue

                if abs(other_size - size) > 0.3:
                    continue

                if not full_width:

                    other_center = (
                        other_rect.x0 + other_rect.x1
                    ) / 2

                    if (
                        (other_center >= middle)
                        != right_column
                    ):
                        continue

                vertical_distance = (
                    other_rect.y0 - rect.y0
                )

                if vertical_distance < -1:
                    continue

                if vertical_distance > size * 2.8:
                    continue

                if abs(vertical_distance) <= 1:

                    if other_rect.x0 < rect.x1 - 1:
                        continue

                elif other_rect.x0 < rect.x0 - 5:
                    continue

                continuation.append(
                    (other_text, other_rect)
                )

            continuation.sort(
                key=lambda item: (
                    item[1].y0,
                    item[1].x0
                )
            )

            parts = [caption]

            for other_text, _ in continuation:

                if other_text not in parts:
                    parts.append(other_text)

            caption = " ".join(
                " ".join(parts).split()
            )

            # Match metadata with an existing image.
            image_id = (
                f"figure_{figure_id.replace('.', '_')}"
            )

            filename = f"{image_id}.png"

            if not (DIAGRAM_DIR / filename).exists():
                continue

            metadata.append({
                "id": image_id,
                "filename": filename,
                "caption": caption,
                "page": page_number
            })

            seen.add(figure_id)

            print(
                f"Added Figure {figure_id} "
                f"| Page {page_number} "
                f"| {caption}"
            )

# Save metadata as JSON.
with OUTPUT_PATH.open("w", encoding="utf-8") as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False
    )

print(f"\nTotal metadata records: {len(metadata)}")
print(f"Saved to: {OUTPUT_PATH}")