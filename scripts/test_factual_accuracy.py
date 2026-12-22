"""Test factual accuracy for related scientific quantities."""

from app.rag import answer_question

STORE_PATH = "data/sound/embeddings.json"

questions = [
    "What is the SI unit of speed?",
    "What is the SI unit of frequency?",
    "What is the SI unit of time period?",
    "What is the SI unit of wavelength?"
]

for question in questions:

    print("\n" + "=" * 60)
    print("Question:", question)

    result = answer_question(question, STORE_PATH)

    print("Answer:", result["answer"])