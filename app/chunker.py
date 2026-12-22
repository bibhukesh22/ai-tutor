"""Keep page provenance for every word carried across chunk boundaries."""
import re

HEAD = re.compile(r"^\d+(?:\.\d+)+\s+[A-Z][^?!:]{1,85}(?<!\.)$")


def chunk_pages(pages, target_words=140, overlap_words=30):
    if not 0 <= overlap_words < target_words:
        raise ValueError("Overlap must be smaller than target")
    chunks = []
    section = "Introduction"
    buffer = []
    fresh = 0

    def emit():
        nonlocal fresh
        if fresh:
            chunks.append(dict(id=f"c{len(chunks):03d}", section=section,
                               pages=sorted({p for _, p in buffer}),
                               text=" ".join(w for w, _ in buffer)))
            fresh = 0

    for page in pages:
        lines = iter(page["text"].splitlines())
        continuation = False
        for line in lines:
            line = line.strip()
            if HEAD.fullmatch(line):
                emit()
                buffer.clear()
                section = line
                continuation = line.isupper()
                continue
            if continuation and line.isupper() and len(line) < 45:
                if not section.endswith(line):
                    section += " " + line
                continuation = False
                continue
            continuation = False
            for word in line.split():
                buffer.append((word, page["page"]))
                fresh += 1
                if len(buffer) == target_words:
                    emit()
                    del buffer[:target_words - overlap_words]
    emit()
    return chunks
