"""FastAPI backend for the AI Tutor."""

import json
import re
import tempfile
from pathlib import Path

import httpx
import pymupdf

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, AliasChoices


import hashlib
from threading import Lock

from app.config import BASE_DIR, TOPICS_DIR, MAX_FILE_SIZE, MAX_PAGES
from app.extract import extract_pages
from app.chunker import chunk_pages
from app.store import create_embedding_store
from app.images import ILLUSTRATIONS, extract_diagrams, enrich_image_metadata, create_image_embedding_store
from app.rag import answer_question

WEB = BASE_DIR / "static"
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


app = FastAPI(
    title="AI Tutor API",
    description="PDF-based AI Tutor with automatic diagram retrieval",
    version="1.0.0"
)


class ChatRequest(BaseModel):

    topic_id: str = Field(
        validation_alias=AliasChoices("topicId", "topic_id")
    )

    question: str = Field(
        min_length=2,
        max_length=500
    )


def get_topic_dir(topic_id):
    """Validate and locate a document knowledge base."""

    if not re.fullmatch(r"[a-f0-9]{64}", topic_id):

        raise HTTPException(
            status_code=400,
            detail="Invalid topic ID."
        )

    topic_dir = TOPICS_DIR / topic_id

    if not (topic_dir / "topic.json").is_file():

        raise HTTPException(
            status_code=404,
            detail="Topic not found. Please upload a PDF first."
        )

    return topic_dir


def load_image_metadata(topic_dir):
    """Load the selected document's image metadata."""

    metadata_path = topic_dir / "diagrams" / "images.json"

    if not metadata_path.is_file():

        raise HTTPException(
            status_code=409,
            detail="Image metadata is not ready."
        )

    with metadata_path.open("r", encoding="utf-8") as file:

        return json.load(file)


@app.get("/")
def root():
    return FileResponse(WEB / "index.html")


def suggestions(topic_id):
    path = TOPICS_DIR / topic_id / "embeddings.json"
    if not path.is_file():
        return []
    sections = dict.fromkeys(re.sub(r"^[\d.]+\s+", "", c["section"])
                             for c in json.loads(path.read_text())
                             if c.get("section") and c["section"] != "Introduction")
    return list(sections)[:3]


@app.get("/topics")
def topics():
    return [dict(json.loads(p.read_text()), sections=suggestions(p.parent.name)) for p in sorted(TOPICS_DIR.glob("*/topic.json"))
            if re.fullmatch("[a-f0-9]{64}", p.parent.name)]


@app.get("/health")
def health_check():

    return {"status": "healthy"}


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    """Upload and process a textbook PDF."""

    try:

        filename = Path(
            (file.filename or "").replace("\\", "/")
        ).name

        if len(filename.encode()) > 240 or not filename or Path(filename).suffix.lower() != ".pdf":

            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported."
            )

        with tempfile.TemporaryDirectory() as temp_dir:

            pdf_path = Path(temp_dir) / filename
            total_bytes = 0

            with pdf_path.open("wb") as output:

                while True:

                    chunk = file.file.read(1024 * 1024)

                    if not chunk:
                        break

                    total_bytes += len(chunk)

                    if total_bytes > MAX_FILE_SIZE:

                        raise HTTPException(
                            status_code=413,
                            detail="PDF exceeds the 20 MB size limit."
                        )

                    output.write(chunk)

            if total_bytes == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty."
                )

            result = ingest_pdf(pdf_path)

            # Support the assignment's required field names.
            return {
                **result,
                "sections": suggestions(result["topic_id"]),
                "topicId": result["topic_id"],
                "chunks": result["text_chunks"]
            }

    except ValueError as error:

        message = str(error)

        if (
            "No extractable text" in message
            or "No usable text chunks" in message
        ):

            raise HTTPException(
                status_code=422,
                detail=message
            )

        raise HTTPException(
            status_code=400,
            detail=message
        )

    except pymupdf.FileDataError:

        raise HTTPException(
            status_code=400,
            detail="Invalid or unreadable PDF."
        )

    except httpx.HTTPError:

        raise HTTPException(
            status_code=503,
            detail="Ollama service is unavailable."
        )

    finally:

        file.file.close()


@app.post("/chat")
def chat(request: ChatRequest):
    """Answer a question using the selected textbook."""

    question = request.question.strip()

    if len(question) < 2:

        raise HTTPException(
            status_code=422,
            detail="Please enter a valid question."
        )

    topic_dir = get_topic_dir(request.topic_id)

    store_path = topic_dir / "embeddings.json"

    if not store_path.is_file():

        raise HTTPException(
            status_code=409,
            detail="Document knowledge base is not ready."
        )

    try:

        result = answer_question(
            question,
            str(store_path)
        )

        if result.get("image") and result["image"].get("kind") != "supplemental":

            filename = result["image"]["filename"]

            result["image"]["url"] = (
                f"/images/{request.topic_id}/{filename}"
            )

        return {
            "topicId": request.topic_id,
            "topic_id": request.topic_id,
            **result
        }

    except httpx.HTTPError:

        raise HTTPException(
            status_code=503,
            detail="Ollama service is unavailable."
        )


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    """Return all diagram metadata for a topic."""

    topic_dir = get_topic_dir(topic_id)

    images = load_image_metadata(topic_dir)

    return [
        {
            **image,
            "url": (
                f"/images/{topic_id}/{image['filename']}"
            )
        }
        for image in images
    ]


@app.get("/images/{topic_id}/{filename}")
def get_image(topic_id: str, filename: str):
    """Serve an original extracted textbook diagram."""

    topic_dir = get_topic_dir(topic_id)

    if not re.fullmatch(
        r"figure_\d+(?:_\d+)*\.png",
        filename
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid image filename."
        )

    images = load_image_metadata(topic_dir)

    allowed_filenames = {
        image["filename"]
        for image in images
    }

    if filename not in allowed_filenames:

        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )

    diagram_dir = (topic_dir / "diagrams").resolve()

    image_path = (diagram_dir / filename).resolve()

    if (
        image_path.parent != diagram_dir
        or not image_path.is_file()
    ):

        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )

    return FileResponse(
        path=image_path,
        media_type="image/png"
    )

@app.get("/illustrations/{key}.png")
def illustration(key: str):
    if key not in ILLUSTRATIONS:
        raise HTTPException(404, "Unknown illustration.")
    return FileResponse(WEB / "illustrations" / (key + ".png"), media_type="image/png")
