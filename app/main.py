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

from app.ingest import ingest_pdf, MAX_FILE_SIZE, TOPICS_DIR
from app.rag import answer_question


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


from fastapi.staticfiles import StaticFiles
from app.config import BASE_DIR

WEB = BASE_DIR / "web"
app.mount("/ui", StaticFiles(directory=WEB), name="ui")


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

        if result.get("image") is not None:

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