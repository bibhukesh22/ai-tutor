# AI Tutor

Study a searchable textbook locally. Upload a PDF, ask a question, inspect original figures and compare the answer with passages from the book. The interface and API run in one FastAPI process. No cloud key is needed.

## [▶ Watch the narrated demo (2:49)](https://cdn.jsdelivr.net/gh/bibhukesh22/ai-tutor@7378845/ai-tutor-demo.mp4)

[![Animated preview of the tutor answering a question and showing a textbook diagram. Click to play the full video with sound.](demo-preview.gif)](https://cdn.jsdelivr.net/gh/bibhukesh22/ai-tutor@7378845/ai-tutor-demo.mp4)

Click the preview to play the full video in your browser. [Download the MP4](https://raw.githubusercontent.com/bibhukesh22/ai-tutor/main/ai-tutor-demo.mp4)

The narrated walkthrough covers the architecture and project structure (0:00), Sound.pdf upload and extraction (0:17), textbook questions and diagrams (0:36), refusal tests (1:51), and threshold tuning and limitations (2:21).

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

Optional overrides can be set in the shell or in a local `.env` file. Keep Ollama on loopback for privacy. Changing embedding models requires a fresh index. Stop the app and move the entire data/topics directory to a private backup before re-uploading. Duplicate uploads otherwise reuse saved vectors.

## Project layout

```text
ai-tutor/
├── app/
│   ├── __init__.py
│   ├── config.py       # environment and defaults
│   ├── llm.py          # embed() and chat() via Ollama
│   ├── extract.py      # PDF text and page cleanup
│   ├── chunker.py      # overlapping sections and page attribution
│   ├── store.py        # topic vectors and cosine ranking
│   ├── rag.py          # hybrid retrieval, prompting and refusals
│   ├── images.py       # extraction, metadata, embeddings and selection
│   └── main.py         # ingestion and FastAPI routes
├── static/
│   ├── index.html      # self-contained HTML, CSS and JavaScript
│   ├── illustrations/  # original bell and vocal-fold illustrations
│   └── images/*.png    # six local demonstration diagrams
├── data/
│   └── images.json     # local demonstration metadata
├── scripts/
│   ├── calibrate.py
│   └── eval.py
├── tests/golden.json
├── requirements.txt
├── README.md
└── .gitignore
```

The running app also creates private data/topics directories. The six local examples are exported from successful evaluation answers and are never used as a fallback for a different book. The repository includes these six Sound diagrams and their metadata in `data/images.json`. Other generated files stay local. The API serves extracted figures through validated topic routes. If no textbook figure qualifies, two original illustrations in `static/illustrations/` can supplement a bell or voice answer when the question, answer and cited passage match. They are labeled separately and have no PDF page. The export command below regenerates these files locally.

### Example environment

```dotenv
OLLAMA_URL=http://127.0.0.1:11434
CHAT_MODEL=llama3.2:3b
EMBED_MODEL=nomic-embed-text
MIN_SIM=0.64
MIN_IMAGE_SIM=0.74
TOP_K=4
KEYWORD_GATE=0.70
SEMANTIC_WEIGHT=0.6
IMAGE_WEIGHT=0.6
KEYWORD_BONUS=0.03
```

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
| GET /illustrations/{key}.png | Supplemental artwork for bell or voice |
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

The isolated tests use temporary PDFs and model mocks. The live evaluator uploads each PDF through FastAPI, calls the installed Ollama models and checks the returned figures. Use the matching NCERT chapters for these question sets. PDFs can live outside the project. Create the output directory before redirecting results.

```sh
.venv/bin/python -m unittest scripts.eval -v
mkdir -p data
.venv/bin/python scripts/eval.py Sound Sound.pdf --export-six > data/sound.jsonl
.venv/bin/python scripts/eval.py Light data/jesc109.pdf > data/light.jsonl
.venv/bin/python scripts/calibrate.py data/sound.jsonl data/light.jsonl
```

Calibration sweeps 0.50–0.95 in 0.01 increments. It compares text gating with expected answerability and image selection with allowed figure IDs on supported answers. It skips requests intercepted before retrieval and prefers the current threshold on a tie. It does not change settings or regenerate answers at alternative thresholds. Use a new textbook for independent validation.

Keep this single-user app on localhost. There is no authentication or encryption of stored books. The repository excludes PDFs, private topic indexes, environment files and local test output. Review files before sharing. Sample textbooks are not distributed.

Scans need OCR elsewhere. Unusual reading order, unnumbered diagrams, repeated figure IDs and nonstandard headings can cause misses. Sources show retrieved context, not verified sentence-level attribution. History is display-only and each question stands alone. Local models can make mistakes or follow misleading text despite safeguards. Future work includes OCR, layout-aware extraction, citation verification, broader evaluations and background indexing for large libraries.

## Two-minute walkthrough

1. Open the local study room. Show that chat stays disabled until a document is selected.
2. Drop Sound.pdf onto the page. Point out the 14 pages, 53 chunks and 14 figures. Re-upload to demonstrate reuse.
3. Ask “How does a stethoscope work?” Show multiple reflections and the original figure on page 9. Expand the sources and compare the passage.
4. Ask “What is the SI unit of wavelength?” Expect metre, with no diagram. Then ask “What is the capital of Italy?” Expect a refusal.
5. Upload another searchable PDF. Switch back to Sound to recover the conversation. Clear chat, reload and show that the textbook remains available.

## Local evaluation

Sound.pdf, 14 PDF pages, 14 figures, nomic-embed-text and llama3.2:3b. Original index 55 chunks, rebuilt index 53. The original was backed up first. Local JSONL logs are excluded from Git.

| Check | Initial | Final |
|---|---:|---:|
| Expected fact pattern or refusal | 19/21 | 21/21 |
| Source presence or absence | 19/21 | 21/21 |
| Allowed figure or no figure | 17/21 | 21/21 |
| All three together | 16/21 | 21/21 |

The original run missed the shrill-note paraphrase and numerical answer. It also showed extra images for frequency units, echo and audible range. The rebuild ran alongside the latter part of baseline evaluation, so late baseline cases may have read the new index. These numbers describe observed runs, not an isolated threshold experiment.

On the rebuilt index, speed scored 0.6595 and wavelength 0.6472. Lowering 0.68 to 0.64 with lexical support below 0.70 kept those questions while filtering photosynthesis at 0.6849. The original image floor of 0.71 admitted unrelated figures around 0.712–0.727. At 0.76 the correct pitch diagram for the paraphrase scored 0.7489 and was omitted. The final floor is 0.74. The pitch fact pattern was broadened to recognize “higher is the frequency” after reviewing the intermediate response.

Reviewed answers included vibration, high and low pressure, parallel particle motion, higher pitch with frequency, louder sound with amplitude, reflection, multiple reflections in a stethoscope and ultrasound returning from defects. Speed, frequency, wavelength and period returned m/s, Hz, m and s. The calculation returned 200 m/s. Five unrelated, ambiguous or override questions were refused.

Ten unittest cases passed with temporary PDFs and mocked model calls. They cover overlap, API validation, scans, oversize files, missing resources, duplicates, concurrent uploads, document isolation and service failures. Live HTTP checks after restart retrieved the existing topic, detected the duplicate, listed 14 diagrams and served the longitudinal wave PNG. Browser keyboard submission displayed a stethoscope answer, page 9 image and source disclosure. JavaScript syntax and pip dependency checks passed.

The golden suite checks patterns, source presence and figure numbers. It does not verify every citation or detect every contradictory answer. The same chapter informed tuning and scoring. No held-out textbook accuracy or physical mobile-device testing was performed.

## Second textbook — Light, Reflection and Refraction

I tested [NCERT Class X Science, chapter 9](https://ncert.nic.in/textbook/pdf/jesc109.pdf), reprint 2026–27. The PDF has 27 pages and produced 96 text chunks. Page references below use the PDF page index starting at 1. The baseline used FastAPI TestClient with a separate storage directory and real Ollama. The revised run uploaded the PDF over HTTP, restarted the server, repeated the upload to verify reuse, called chat and fetched every selected PNG. The browser showed both books. I asked about concave lenses and expanded the page 18 source beneath the page 17 figure.

| Check | Original | Revised |
|---|---:|---:|
| Extracted numbered figures | 0/17 | 9/17 |
| Expected answer facts | 5/8 | 8/8 |
| Supporting excerpt with no off-page citation | 1/8 | 8/8 |
| Requested relevant diagram | 0/4 | 4/4 |
| No diagram expected on other in-scope questions | 4/4 | 4/4 |
| Refusal without sources or image | 4/4 | 4/4 |

The strict citation measure requires a supporting phrase in both the PDF and a cited excerpt. Every returned source must include the designated page. The low initial score reflects extra unrelated citations even when useful evidence was present. All nine final excerpts also matched the cleaned text from their cited pages. I visually compared selected crops to the textbook.

| Question focus | Verified answer | Evidence page | Selected figure |
|---|---|---:|---|
| Rectangular glass slab | Bends towards the normal on entry and away on exit, emerging parallel | 14 | 9.10 on 14 |
| Parallel rays through convex lens | Converge at a point | 18 | 9.12 on 17 |
| Parallel rays through concave lens | Appear to diverge from the principal focus | 18 | 9.12 on 17 |
| Convex rear-view mirror | Erect diminished image and wider field | 9 | 9.8 on 8 |
| Lens power unit | Dioptre (D) | 25 | None |
| Spherical mirror geometry | R = 2f for small aperture | 4 | None |
| Laws of reflection | Equal angles and coplanar rays and normal | 2 | None |
| Lens with focal length +0.5 m | 1/0.5 = +2 D | 25 | None |

The tutor refused the stethoscope question despite Sound being indexed, an unrelated geography question, a prompt override and an ambiguous pronoun. The original model returned +1 D, added an unsupported opposite-side claim for a concave lens and missed the specific outcome for the slab. The changes improve calculation instructions and use adjacent passages when explanatory questions match a section heading. Citation ranking now prioritizes answer terms and suppresses secondary passages adding fewer than two terms. A relation question needs two shared content words in the figure caption. The global similarity thresholds stayed unchanged.

The extractor now handles detached labels and stacked vector drawings. Eight numbered figures lacked usable descriptive captions under these rules and were skipped. Some crops include small fragments of neighboring text. The slab response did not explicitly mention lateral displacement. The score checks bending and parallel emergence. Neither this small tuned set nor the Sound set estimates accuracy on unseen textbooks. These tests cover two science chapters from one publisher.

Regression checks passed for 10 isolated tests and 21 Sound cases. The Sound run preceded the final tightening of secondary citation filtering, which leaves the first citation and answer intact.
