"""Hybrid text retrieval and semantic diagram retrieval."""

import re
import math
from collections import Counter

import numpy as np

from app.llm import get_embedding
from app.embed_store import load_embedding_store
from app.image_embed_store import load_image_embedding_store


from app.config import MIN_IMAGE_SIM, SEMANTIC_WEIGHT, KEYWORD_WEIGHT, IMAGE_WEIGHT, KEYWORD_BONUS

STOP_WORDS = {
    "what", "is", "the", "a", "an",
    "of", "in", "to", "and", "or",
    "how", "does", "do", "are", "was",
    "were", "can", "you", "please",
    "explain", "tell", "me"
}

GENERIC_TERMS = {"si", "unit", "units"}


def tokenize(text):
    """Convert text into searchable lowercase words."""

    words = re.findall(r"\b\w+\b", text.lower())

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


def calculate_bm25(question, records):
    """Calculate keyword relevance using BM25."""

    if not records:
        return []

    query_words = set(tokenize(question))

    # Focus on the exact concept being asked about.
    focused_words = query_words - GENERIC_TERMS

    if focused_words:
        query_words = focused_words

    documents = [
        tokenize(record["text"])
        for record in records
    ]

    document_counts = [
        Counter(document)
        for document in documents
    ]

    total_documents = len(documents)

    average_length = (
        sum(len(document) for document in documents)
        / total_documents
    ) or 1

    k1 = 1.5
    b = 0.75

    # Calculate document frequencies once for efficiency.
    document_frequencies = {
        word: sum(
            word in counts
            for counts in document_counts
        )
        for word in query_words
    }

    scores = []

    for document, counts in zip(
        documents, document_counts
    ):

        score = 0.0

        for word in query_words:

            frequency = counts[word]

            if frequency == 0:
                continue

            document_frequency = document_frequencies[word]

            idf = math.log(
                1 + (
                    total_documents
                    - document_frequency
                    + 0.5
                ) / (document_frequency + 0.5)
            )

            denominator = (
                frequency
                + k1 * (
                    1 - b
                    + b * len(document) / average_length
                )
            )

            score += idf * (
                frequency * (k1 + 1)
                / denominator
            )

        scores.append(score)

    # Normalize keyword scores to the range 0–1.
    max_score = max(scores, default=0)

    if max_score > 0:

        scores = [
            score / max_score
            for score in scores
        ]

    return scores


def rank_records(question, records, top_k=4):
    """Rank records using cosine similarity."""

    if not records or not question.strip():
        return []

    query_vector = np.array(
        get_embedding(question, is_query=True),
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


def retrieve_chunks(question, store_path, top_k=4):
    """Retrieve text using hybrid semantic and keyword search."""

    records = load_embedding_store(store_path)

    if not records or not question.strip():
        return []

    # Step 1: Calculate semantic similarity.
    semantic_results = rank_records(
        question,
        records,
        top_k=len(records)
    )

    semantic_by_id = {
        record["id"]: record
        for record in semantic_results
    }

    # Preserve the best semantic score before reranking.
    best_semantic_score = max(
        record["similarity"]
        for record in semantic_results
    )

    # Step 2: Calculate keyword relevance.
    keyword_scores = calculate_bm25(
        question,
        records
    )

    results = []

    # Step 3: Combine both scores.
    for record, keyword_score in zip(
        records, keyword_scores
    ):

        result = semantic_by_id[record["id"]].copy()

        semantic_score = result["similarity"]

        hybrid_score = (
            SEMANTIC_WEIGHT * semantic_score
            + KEYWORD_WEIGHT * keyword_score
        )

        result["keyword_score"] = keyword_score
        result["hybrid_score"] = hybrid_score

        result["best_semantic_score"] = best_semantic_score

        results.append(result)

    # Step 4: Rank by hybrid relevance.
    results.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    return results[:top_k]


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


