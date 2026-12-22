"""Unified PDF ingestion pipeline for the AI Tutor."""

import hashlib
import json
import tempfile
from pathlib import Path
from threading import Lock

import pymupdf

from app.extract import extract_pages
from app.chunker import chunk_pages
from app.embed_store import create_embedding_store
from app.diagram_extract import extract_diagrams
from app.image_metadata import enrich_image_metadata
from app.image_embed_store import create_image_embedding_store


from app.config import TOPICS_DIR, MAX_FILE_SIZE, MAX_PAGES

INGEST_LOCK = Lock()


def validate_pdf(pdf_path):
    """Validate the uploaded PDF."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise ValueError("PDF file does not exist.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if pdf_path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("PDF exceeds the 20 MB size limit.")

    content = pdf_path.read_bytes()

    if not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file.")

    return content


def ingest_pdf(pdf_path):
    """Create a complete text and image knowledge base."""

    pdf_path = Path(pdf_path)

    # Step 1: Validate PDF.
    content = validate_pdf(pdf_path)

    # Step 2: Generate a unique content-based topic ID.
    topic_id = hashlib.sha256(content).hexdigest()

    TOPICS_DIR.mkdir(parents=True, exist_ok=True)

    topic_dir = TOPICS_DIR / topic_id

    topic_metadata_path = topic_dir / "topic.json"

    with INGEST_LOCK:

        # Step 3: Check for duplicate PDFs.
        if topic_metadata_path.exists():

            with topic_metadata_path.open(
                "r", encoding="utf-8"
            ) as file:

                metadata = json.load(file)

            print("PDF has already been processed.")

            return {
                **metadata,
                "duplicate": True
            }

        print(f"\nProcessing: {pdf_path.name}")

        # Process everything in a temporary directory.
        with tempfile.TemporaryDirectory(
            dir=TOPICS_DIR
        ) as temp_dir:

            stage = Path(temp_dir)

            source_path = stage / "source.pdf"

            source_path.write_bytes(content)

            # Validate page count.
            with pymupdf.open(source_path) as doc:

                if doc.needs_pass:
                    raise ValueError("Password-protected PDFs are unsupported.")
                page_count = doc.page_count

                if page_count == 0:
                    raise ValueError("PDF has no pages.")

                if page_count > MAX_PAGES:
                    raise ValueError(
                        "PDF exceeds the 100-page limit."
                    )

            # Step 4: Extract textbook text.
            print("\nExtracting text...")

            pages = extract_pages(str(source_path))

            # Step 5: Create text chunks.
            print("\nCreating text chunks...")

            chunks = chunk_pages(pages)

            if not chunks:
                raise ValueError("No usable text chunks found.")

            print(f"Created {len(chunks)} text chunks.")

            # Step 6: Generate text embeddings.
            print("\nGenerating text embeddings...")

            text_store_path = stage / "embeddings.json"

            create_embedding_store(
                chunks,
                text_store_path
            )

            # Step 7: Extract diagrams.
            print("\nExtracting diagrams...")

            diagram_dir = stage / "diagrams"

            extract_diagrams(
                source_path,
                diagram_dir
            )

            # Step 8: Enrich diagram metadata.
            print("\nEnriching diagram metadata...")

            image_metadata_path = diagram_dir / "images.json"

            images = enrich_image_metadata(
                image_metadata_path,
                text_store_path,
                image_metadata_path
            )

            # Step 9: Generate enriched image embeddings.
            print("\nGenerating diagram embeddings...")

            create_image_embedding_store(
                image_metadata_path,
                stage / "image_embeddings.json"
            )

            # Step 10: Save topic information.
            metadata = {
                "topic_id": topic_id,
                "filename": pdf_path.name,
                "pages": page_count,
                "text_chunks": len(chunks),
                "images": len(images),
                "status": "ready"
            }

            with (stage / "topic.json").open(
                "w", encoding="utf-8"
            ) as file:

                json.dump(
                    metadata,
                    file,
                    indent=4
                )

            # Step 11: Publish the completed knowledge base.
            stage.rename(topic_dir)

        print("\nPDF successfully processed!")

        return {
            **metadata,
            "duplicate": False
        }
