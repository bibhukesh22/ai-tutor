# AI Tutor

Study a searchable textbook locally. Upload a PDF, ask a question, inspect original figures and compare the answer with passages from the book. The interface and API run in one FastAPI process. No cloud key is needed.

## Run on macOS

Use Python 3.15 and Ollama. For a fresh checkout, run these commands in the project directory. Skip installation and model downloads when already present. Open the Ollama app or run `ollama serve` in a separate terminal first.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Start from the project directory with one worker.

```sh
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [AI Tutor](http://127.0.0.1:8000/). Choose a saved textbook or drop a PDF onto the page. Enter sends a question and Shift+Enter adds a line. Switch documents to revisit each conversation during this page session. Reloading clears messages. Indexed books remain available.

Copy `.env.example` to `.env` for optional overrides. Keep Ollama on loopback for privacy. Changing embedding models requires a fresh index. Stop the app and move the entire data/topics directory to a private backup before re-uploading. Duplicate uploads otherwise reuse saved vectors.

## Architecture

```mermaid
flowchart LR
  UI[Browser] --> API[FastAPI]
  API --> Validate[Validate PDF and hash bytes]
  Validate -->|new| PDF[PyMuPDF]
  PDF --> Text[Sections and overlapping chunks]
  PDF --> Figures[Crop numbered figures and enrich captions]
  Text --> Embed[Ollama nomic-embed-text]
  Figures --> Embed
  Embed --> Disk[(Local topic directory)]
  Validate -->|duplicate| Disk
  API --> Search[Question embedding and BM25]
  Disk --> Search
  Search --> Gate{Enough evidence?}
  Gate -->|no| Refuse[Refusal]
  Gate -->|yes| LLM[Ollama llama3.2 3B]
  LLM --> Rank[Rank diagram metadata]
  Disk --> Rank
  Rank --> Result[Answer with passages and optional PNG]
  Result --> UI
```

Each upload must have a PDF extension, PDF signature, readable pages and extractable text. Limits are 20 MiB and 100 pages. A process lock serializes ingestion. SHA-256 identifies the document. A temporary directory becomes data/topics/&lt;hash&gt; after all writes succeed. It contains source.pdf, topic.json, embeddings.json, image_embeddings.json and diagrams with PNGs and images.json.

The extractor orders text blocks by column. Numbered headings start new sections. Each 140-word window retains up to 30 words with their PDF page numbers. PyMuPDF renders regions above numbered Fig. or Figure captions. Captions, titles, section descriptions and keywords supply searchable text for each figure. The model embeds metadata, not pixels.

Nomic receives search_document prefixes for indexed text and search_query prefixes for retrieval. NumPy computes cosine similarity from normalized vectors. The top four passages use 0.6 × cosine + 0.4 × normalized BM25. The highest cosine must reach 0.64. Below 0.70 there must also be a keyword hit. Common override requests and vague pronoun questions are filtered. The prompt treats excerpts and questions as untrusted data and requests a fixed refusal for missing evidence. Refusals omit sources and figures.

For eligible answers the image score is 0.6 × question cosine + 0.4 × answer cosine + 0.03 per matching keyword, capped at two matches. At most one figure scoring at least 0.74 appears. Unit questions and questions containing two or more digits skip diagrams. The UI inserts untrusted content with textContent.

## API

See [interactive schemas](http://127.0.0.1:8000/docs). All paths are relative to the local server.

| Method and path | Result |
|---|---|
| GET / | Study room HTML |
| GET /health | Process liveness |
| GET /topics | Saved textbooks and suggested sections |
| POST /upload | Multipart file, returns topicId, topic_id, filename, pages, chunks, images and duplicate |
| POST /chat | JSON question of 2–500 characters and either ID spelling. Returns answer, sources with PDF pages and excerpts, optional image with URL, debug.top_similarity |
| GET /images/{topic_id} | Figure metadata and URLs |
| GET /images/{topic_id}/{filename} | Listed PNG only |

```sh
base=http://127.0.0.1:8000
id=$(curl -fsS -F file=@Sound.pdf "$base/upload" | .venv/bin/python -c 'import json,sys;print(json.load(sys.stdin)["topicId"])')
curl -fsS "$base/chat" -H 'Content-Type: application/json' -d "{\"topicId\":\"$id\",\"question\":\"What is a longitudinal wave?\"}"
curl -fsS "$base/images/$id"
```

Invalid files or IDs return 400, missing resources 404, incomplete indexes 409, oversized uploads 413, invalid questions or scans 422 and Ollama HTTP failures 503. Check `ollama list` and the configured service URL on 503.

## Validation and limitations

Run `.venv/bin/python -m unittest discover -v` for isolated tests. For live evaluation put the matching Sound.pdf in the project root, upload it, then run `.venv/bin/python -m tests.golden`. The measured runs passed 10 isolated tests, 21 Sound cases and 12 Light cases. See [evaluation](EVALUATION.md) and [demo](DEMO.md).

Keep this single-user app on localhost. There is no authentication or encryption of stored books. The repository excludes PDFs, generated data, environment files and local test output. Review files before sharing. Sample textbooks are not distributed.

Scans need OCR elsewhere. Unusual reading order, unnumbered diagrams, repeated figure IDs and nonstandard headings can cause misses. Sources show retrieved context, not verified sentence-level attribution. History is display-only and each question stands alone. Local models can make mistakes or follow misleading text despite safeguards. Future work includes OCR, layout-aware extraction, citation verification, broader evaluations and background indexing for large libraries.
