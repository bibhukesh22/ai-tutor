"""Persist topic vectors and compute cosine rankings."""
import json
from pathlib import Path

import numpy as np
from app.llm import embed


def create_embedding_store(chunks, output_path):
    """Generate embeddings and save chunks to JSON."""

    records = []

    for index, chunk in enumerate(chunks):
        print(
            f"Embedding chunk {index + 1}/{len(chunks)}..."
        )

        vector = embed(chunk["text"])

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


def rank_records(question, records, top_k=4):
    """Rank records using cosine similarity."""

    if not records or not question.strip():
        return []

    query_vector = np.array(
        embed(question, is_query=True),
        dtype=np.float32
    )

    results = []

    for record in records:

        vector = np.array(
            record["embedding"],
            dtype=np.float32
        )

        similarity = float(
            np.dot(query_vector, vector)
        )

        result = record.copy()

        # Do not return large embedding vectors.
        result.pop("embedding", None)

        result["similarity"] = similarity

        results.append(result)

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]
