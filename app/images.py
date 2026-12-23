"""Reusable PDF diagram extraction and metadata generation."""

import json
import re
from pathlib import Path

import pymupdf


from collections import Counter
from app.config import MIN_IMAGE_SIM, IMAGE_WEIGHT, KEYWORD_BONUS
from app.llm import embed
from app.store import rank_records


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


STOP_WORDS = {
    "this", "that", "with", "from", "into",
    "there", "which", "their", "shown",
    "figure", "these", "those", "just",
    "when", "where", "have", "does",
    "also", "both"
}


def extract_keywords(text):
    """Extract useful keywords from metadata text."""

    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())

    words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    counts = Counter(words)

    return [
        word
        for word, _ in counts.most_common(8)
    ]


def enrich_image_metadata(
    metadata_path,
    text_store_path,
    output_path
):
    """Add titles, descriptions and keywords to diagram metadata."""

    metadata_path = Path(metadata_path)
    output_path = Path(output_path)

    with metadata_path.open("r", encoding="utf-8") as file:
        images = json.load(file)

    with open(text_store_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    enriched = []

    for image in images:

        caption = image["caption"]

        figure_number = image["id"].removeprefix(
            "figure_"
        ).replace("_", ".")

        # Find textbook chunks referencing this exact figure.
        pattern = re.compile(
            r"\b(?:Fig\.?|Figure)\s*"
            + re.escape(figure_number)
            + r"(?!\d|\.\d)",
            re.IGNORECASE
        )

        matching_chunks = [
            chunk
            for chunk in chunks
            if image["page"] in chunk["pages"]
            and pattern.search(chunk["text"])
        ]

        # Prefer references within explanatory text over captions.
        reference_chunks = [
            chunk
            for chunk in matching_chunks
            if any(
            not chunk["text"][match.end():].lstrip().startswith(":")
            for match in pattern.finditer(chunk["text"]))
        ]

        if reference_chunks:
            matching_chunks = reference_chunks



        sections = [
            chunk["section"]
            for chunk in matching_chunks
            if chunk.get("section")
            and not chunk["section"].endswith("?")
        ]

        section = (
            Counter(sections).most_common(1)[0][0]
            if sections
            else ""
        )

        words = caption.split()

        title = " ".join(words[:8])

        if len(words) > 8:
            title += "..."

        description = caption

        if section:
            description += f" Chapter section: {section}."

        keywords = extract_keywords(
            caption + " " + section
        )

        enriched.append({
            **image,
            "title": title,
            "keywords": keywords,
            "description": description,
            "section": section
        })

        print(
            f"Enriched {image['id']} "
            f"| Section: {section or 'Unknown'} "
            f"| Keywords: {keywords}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            enriched,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nEnriched {len(enriched)} image records.")
    print(f"Saved to: {output_path}")

    return enriched


def build_image_text(image):
    """Combine searchable image metadata."""

    title = image.get("title", "")
    keywords = image.get("keywords", [])
    description = image.get("description", "")
    caption = image.get("caption", "")

    parts = []

    if title:
        parts.append(f"Title: {title}")

    if keywords:
        parts.append(f"Keywords: {', '.join(keywords)}")

    if description:
        parts.append(f"Description: {description}")

    elif caption:
        parts.append(caption)

    return ". ".join(parts)


def create_image_embedding_store(metadata_path, output_path):

    metadata_path = Path(metadata_path)
    output_path = Path(output_path)

    with metadata_path.open("r", encoding="utf-8") as file:
        images = json.load(file)

    records = []

    for index, image in enumerate(images, start=1):

        image_text = build_image_text(image)

        if not image_text.strip():
            continue

        print(f"Embedding image {index}/{len(images)} | {image['id']}")

        # Embed the full metadata, not just the caption.
        embedding = embed(image_text)

        records.append({
            **image,
            "embedding": embedding
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2)

    print(f"\nSaved {len(records)} image embeddings.")
    print(f"Output: {output_path}")

    return records


def load_image_embedding_store(input_path):

    with open(input_path, "r", encoding="utf-8") as file:
        return json.load(file)


def rank_images(
    question,
    store_path,
    top_k=3,
    answer_text=None
):
    """Rank diagrams using question and answer similarity."""

    records = load_image_embedding_store(store_path)

    if not records or not question.strip():
        return []

    # Retrieve question-to-image similarity scores.
    question_results = rank_records(
        question,
        records,
        top_k=len(records)
    )

    # Preserve question-only retrieval for older tests.
    if not answer_text or not answer_text.strip():

        for result in question_results:
            result["score"] = result["similarity"]

        return question_results[:top_k]

    # Retrieve answer-to-image similarity scores.
    answer_results = rank_records(
        answer_text[:500],
        records,
        top_k=len(records)
    )

    answer_scores = {
        result["id"]: result["similarity"]
        for result in answer_results
    }

    query_text = (
        question + " " + answer_text[:500]
    ).lower()

    results = []

    for record in question_results:

        question_similarity = record["similarity"]

        answer_similarity = answer_scores[record["id"]]

        # Calculate keyword matching bonus.
        keyword_matches = 0

        for keyword in record.get("keywords", []):

            if re.search(
                r"\b" + re.escape(keyword.lower()) + r"\b",
                query_text
            ):
                keyword_matches += 1

        keyword_bonus = KEYWORD_BONUS * min(keyword_matches, 2)

        # Combine question and answer similarities.
        blended_similarity = (
            IMAGE_WEIGHT * question_similarity
            + (1 - IMAGE_WEIGHT) * answer_similarity
        )

        final_score = (
            blended_similarity + keyword_bonus
        )

        result = record.copy()

        result["question_similarity"] = round(
            question_similarity, 4
        )

        result["answer_similarity"] = round(
            answer_similarity, 4
        )

        result["keyword_bonus"] = round(
            keyword_bonus, 4
        )

        result["similarity"] = blended_similarity
        result["score"] = final_score

        results.append(result)

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


def retrieve_image(
    question,
    store_path,
    min_similarity=MIN_IMAGE_SIM,
    answer_text=None
):
    """Return at most one relevant diagram."""

    results = rank_images(
        question,
        store_path,
        top_k=1,
        answer_text=answer_text
    )

    if not results:
        return None

    best_image = results[0]

    if best_image["score"] < min_similarity:
        return None

    return best_image


# Supplemental artwork is independent of the per-PDF vector indexes.
ILLUSTRATIONS = {
    "bell": {
        "caption": "A school bell vibrates after it is struck, creating pressure waves in the air.",
        "question": r"\bbells?\b",
        "answer": r"\bvibrat\w*",
        "evidence": r"\bbells?\b",
    },
    "voice": {
        "caption": "Air passing through the vocal folds makes them vibrate as we speak.",
        "question": r"\b(?:voices?|vocal (?:cords?|folds?)|speaking)\b",
        "answer": r"\bvocal (?:cords?|folds?)\b",
        "evidence": r"\bvocal (?:cords?|folds?)\b",
    },
}


def supplemental_image(question, answer, sources):
    """Require a matching question, a relevant answer and cited book evidence."""
    for key, item in ILLUSTRATIONS.items():
        if (re.search(item["question"], question, re.I)
                and re.search(item["answer"], answer, re.I)
                and any(re.search(item["evidence"], s["excerpt"], re.I) for s in sources)):
            return {"id": "supplement_" + key, "filename": key + ".png",
                    "kind": "supplemental", "page": None, "caption": item["caption"],
                    "url": "/illustrations/" + key + ".png"}
    return None
