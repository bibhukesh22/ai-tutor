"""Reusable PDF diagram extraction and metadata generation."""

import json
import re
from pathlib import Path

import pymupdf


PATTERN = re.compile(
    r"^\s*(?:Fig\.?|Figure)\s*(\d+(?:\.\d+)*)\s*[:–—-]\s*",
    re.IGNORECASE
)


def get_page_lines(page):
    """Extract text lines, coordinates and font sizes."""

    lines = []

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

    return lines


LABEL = re.compile(r"^(?:Fig\.?|Figure)\s*(\d+(?:\.\d+)*)$", re.I)


def standalone_crop(page, rect, lines):
    """Bound the blank region above a detached caption by adjacent prose."""
    width = page.rect.width
    left, right = 0, width
    top = page.rect.height * .07
    for text, box, size in lines:
        if box.y1 > rect.y0 - 1:
            continue
        if LABEL.fullmatch(text):
            top = max(top, box.y1 + 2)
        elif size >= 9.4 and box.width > width * .14:
            if box.x1 < rect.x0 and rect.y0 - box.y1 < 90:
                left = max(left, box.x1 + 1)
            elif box.x0 > rect.x1 and rect.y0 - box.y1 < 90:
                right = min(right, box.x0 - 1)
            elif box.x0 <= rect.x1 and box.x1 >= rect.x0:
                top = max(top, box.y1 + 1)
    # Exclude page-spanning watermarks and follow stacked vector panels.
    paths = [path for path in page.get_drawings()
             if path["rect"].width < width * .8
             and path["rect"].height < page.rect.height * .6]
    groups = page.cluster_drawings(drawings=paths, x_tolerance=9, y_tolerance=12)
    edge = rect.y0
    for group in sorted(groups, key=lambda g: -g.y1):
        if (group.width > 50 and group.height > 25 and group.x0 >= left - 5
                and group.x1 <= right + 5 and group.y0 >= top - 5
                and -2 <= edge - group.y1 <= 36):
            edge = group.y0
    if edge < rect.y0:
        top = max(top, edge - 15)
    return pymupdf.Rect(left, top, right, rect.y0 - 1) & page.rect


def find_captions(lines):
    """Detect and group numbered figure captions."""

    captions = {}

    for text, rect, size in lines:

        match = PATTERN.match(text) or LABEL.fullmatch(text)

        if match:

            figure_id = match.group(1)

            captions.setdefault(
                figure_id, []
            ).append((text, rect, size))

    return captions


def same_column(rect, caption_rect, page_width):
    """Determine whether two regions share a column."""

    if caption_rect.width > page_width * 0.60:
        return True

    middle = page_width / 2

    caption_center = (
        caption_rect.x0 + caption_rect.x1
    ) / 2

    rect_center = (
        rect.x0 + rect.x1
    ) / 2

    return (
        caption_center >= middle
    ) == (
        rect_center >= middle
    )


def recover_caption(candidate, lines, page_width):
    """Recover complete multiline figure captions."""

    text, rect, size = candidate

    caption = PATTERN.sub("", text).strip()

    if LABEL.fullmatch(text):
        parts = []
        for line, box, font in sorted(lines, key=lambda item: item[1].y0):
            if abs(font - size) > .4 or not -1 <= box.y0 - rect.y0 <= size * 2.8:
                continue
            if line.startswith(text):
                line = line[len(text):].strip()
            elif abs(box.x0 - rect.x0) > 8 and abs(box.x0 - rect.x1) > 8:
                continue
            if line and line not in parts:
                parts.append(line)
        return " ".join(parts)

    continuation = []

    for other_text, other_rect, other_size in lines:

        if other_text == text:
            continue

        if PATTERN.match(other_text):
            continue

        if abs(other_size - size) > 0.3:
            continue

        if not same_column(
            other_rect, rect, page_width
        ):
            continue

        distance = other_rect.y0 - rect.y0

        if distance < -1 or distance > size * 2.8:
            continue

        if abs(distance) <= 1:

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

    return " ".join(" ".join(parts).split())


def calculate_crop(page, caption_rect, lines):
    """Estimate the diagram boundaries."""

    page_width = page.rect.width

    body = [
        rect
        for text, rect, size in lines
        if same_column(
            rect, caption_rect, page_width
        )
        and size >= 9.4
        and not PATTERN.match(text)
    ]

    wide_lines = [
        rect for rect in body
        if rect.width > page_width * 0.15
    ]

    preceding_text = [
        rect.y1
        for rect in body
        if rect.y1 < caption_rect.y0 - 2
    ]

    top = max(
        preceding_text
        + [page.rect.height * 0.07]
    ) + 4

    bottom = caption_rect.y0 - 3

    left = min(
        [rect.x0 for rect in wide_lines]
        + [caption_rect.x0]
    ) - 4

    right = max(
        [rect.x1 for rect in wide_lines]
        + [caption_rect.x1]
    ) + 4

    full_width = (
        caption_rect.width > page_width * 0.60
    )

    if not full_width:

        column_widths = [
            rect.width
            for text, rect, size in lines
            if size >= 9.4
            and rect.width < page_width * 0.5
        ]

        if column_widths:

            left = min(
                left,
                right - max(column_widths) - 8
            )

    return pymupdf.Rect(
        left, top, right, bottom
    ) & page.rect


def extract_diagrams(pdf_path, output_dir):
    """Extract captioned diagrams and generate image metadata."""

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = []
    seen_figures = set()

    with pymupdf.open(pdf_path) as doc:

        for page_number, page in enumerate(doc, start=1):

            lines = get_page_lines(page)

            captions = find_captions(lines)

            for figure_id, candidates in captions.items():

                if figure_id in seen_figures:
                    continue

                candidate = max(
                    candidates,
                    key=lambda item: len(item[0])
                )

                caption_rect = candidate[1]

                caption = recover_caption(
                    candidate,
                    lines,
                    page.rect.width
                )

                if not caption:
                    continue

                crop_fn = standalone_crop if LABEL.fullmatch(candidate[0]) else calculate_crop
                crop = crop_fn(
                    page,
                    caption_rect,
                    lines
                )

                if crop.is_empty or crop.height < 20:
                    continue

                # Render the original textbook diagram.
                pixmap = page.get_pixmap(
                    dpi=180,
                    clip=crop,
                    alpha=False
                )

                image_id = (
                    f"figure_{figure_id.replace('.', '_')}"
                )

                filename = f"{image_id}.png"

                pixmap.save(
                    str(output_dir / filename)
                )

                metadata.append({
                    "id": image_id,
                    "filename": filename,
                    "caption": caption,
                    "page": page_number
                })

                seen_figures.add(figure_id)

                print(
                    f"Extracted Figure {figure_id}"
                    f" | Page {page_number}"
                )

    # Save the metadata alongside the diagrams.
    metadata_path = output_dir / "images.json"

    with metadata_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nTotal diagrams: {len(metadata)}")
    print(f"Metadata saved: {metadata_path}")

    return metadata
