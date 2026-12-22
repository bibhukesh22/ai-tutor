"""Generate and store enriched diagram embeddings."""

import json
from pathlib import Path

from app.llm import get_embedding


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
        embedding = get_embedding(image_text)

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