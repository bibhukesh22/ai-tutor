"""Test hybrid text retrieval."""

from app.retriever import retrieve_chunks

STORE_PATH = "data/sound/embeddings.json"

questions = [
    "What is the SI unit of speed?",
    "What is the SI unit of wavelength?",
    "What is photosynthesis?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("Question:", question)

    results = retrieve_chunks(
        question,
        STORE_PATH,
        top_k=4
    )

    for index, chunk in enumerate(results, start=1):

        print(f"\nRank: {index}")
        print("Chunk:", chunk["id"])
        print("Page:", chunk["pages"])

        print(
            "Semantic:",
            round(chunk["similarity"], 4)
        )

        print(
            "Keyword:",
            round(chunk["keyword_score"], 4)
        )

        print(
            "Hybrid:",
            round(chunk["hybrid_score"], 4)
        )

        print("Text:", chunk["text"])