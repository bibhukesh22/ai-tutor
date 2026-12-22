
"""Generate and save embeddings for PDF chunks."""

import json
from pathlib import Path

from app.llm import get_embedding


def create_embedding_store(chunks, output_path):
    """Generate embeddings and save chunks to JSON."""

    records = []

    for index, chunk in enumerate(chunks):
        print(
            f"Embedding chunk {index + 1}/{len(chunks)}..."
        )

        vector = get_embedding(chunk["text"])

        records.append({
            **chunk,
            "embedding": vector
        })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file)

    print(f"\nSaved {len(records)} embedded chunks.")
    return records


def load_embedding_store(input_path):
    """Load previously generated embeddings."""

    with open(input_path, "r", encoding="utf-8") as file:
        return json.load(file)

