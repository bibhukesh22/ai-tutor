"""Inspect retrieved context to diagnose incorrect answers."""

from app.retriever import retrieve_chunks

STORE_PATH = "data/sound/embeddings.json"

question = "What is the SI unit of speed?"

results = retrieve_chunks(
    question,
    STORE_PATH,
    top_k=8
)

print("Question:", question)

for index, chunk in enumerate(results, start=1):

    print("\n" + "=" * 60)
    print("Rank:", index)
    print("Chunk ID:", chunk["id"])
    print("Pages:", chunk["pages"])
    print("Section:", chunk["section"])
    print("Similarity:", round(chunk["similarity"], 4))

    print("\nRetrieved text:")
    print(chunk["text"])
    