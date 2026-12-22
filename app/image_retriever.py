"""Legacy question-only interface."""
from app.retriever import rank_images, retrieve_image as _retrieve

MIN_IMAGE_SIM = 0.68


def retrieve_image(question, store_path, min_similarity=MIN_IMAGE_SIM):
    return _retrieve(question, store_path, min_similarity)
