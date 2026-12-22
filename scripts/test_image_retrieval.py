"""Evaluate semantic diagram retrieval."""
from app.retriever import rank_images

STORE_PATH = "data/sound/image_embeddings.json"

questions = [
    "How is sound produced by vibrations?",
    "Explain compressions and rarefactions.",
    "What is a longitudinal wave?",
    "What is the relationship between pitch and frequency?",
    "How does amplitude affect loudness?",
    "Explain the reflection of sound.",
    "How does a stethoscope work?",
    "How is ultrasound used to detect cracks?",
    "What is the SI unit of speed?",
    "What is photosynthesis?",
    "What is the capital of France?"
]

for question in questions:

    print("\n" + "=" * 60)
    print(f"Question: {question}")

    results = rank_images(
        question,
        STORE_PATH,
        top_k=3
    )

    for index, image in enumerate(results, start=1):

        print(
            f"{index}. {image['id']} "
            f"| Score: {image['similarity']:.4f}"
        )

        print(f"   Caption: {image['caption']}")
        print(f"   Page: {image['page']}")