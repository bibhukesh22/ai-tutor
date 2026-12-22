"""Compare question-only and blended diagram retrieval."""

from app.retriever import rank_images

STORE_PATH = "data/sound/image_embeddings_enriched.json"

tests = [
    (
        "How does amplitude affect loudness?",
        "A larger amplitude produces a louder sound, "
        "while a smaller amplitude produces a softer sound."
    ),
    (
        "How is sound produced?",
        "Sound is produced when objects vibrate, "
        "such as the prongs of a tuning fork."
    ),
    (
        "What is a longitudinal wave?",
        "Particles vibrate parallel to the direction "
        "of wave propagation, as demonstrated using a slinky."
    ),
    (
        "What is the SI unit of speed?",
        "The SI unit of speed is metres per second."
    )
]

for question, answer in tests:

    print("\n" + "=" * 60)
    print("Question:", question)

    old = rank_images(
        question,
        STORE_PATH,
        top_k=1
    )

    new = rank_images(
        question,
        STORE_PATH,
        top_k=3,
        answer_text=answer
    )

    print("\nPrevious best match:")

    for image in old:
        print(image["id"], round(image["similarity"], 4))

    print("\nNew rankings:")

    for image in new:

        print(
            image["id"],
            "| Question:", image["question_similarity"],
            "| Answer:", image["answer_similarity"],
            "| Final:", round(image["score"], 4)
        )