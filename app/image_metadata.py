"""Enrich diagram metadata using textbook context."""

import json
import re
from pathlib import Path
from collections import Counter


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