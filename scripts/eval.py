"""Run isolated tests or evaluate an uploaded textbook through FastAPI."""
from contextlib import redirect_stdout
import argparse
import json
import re
import sys
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx
import pymupdf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import main
from app.chunker import chunk_pages


def pdf(text):
    with pymupdf.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((50, 50), text)
        else:
            page.draw_circle((80, 80), 20)
        return doc.tobytes()


class TutorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(main, 'TOPICS_DIR', Path(directory.name)))
        self.enterContext(patch('app.store.embed', return_value=[1., 0.]))
        self.client = TestClient(main.app)
        self.data = pdf('The orchard contains five apple trees.')

    def upload(self, content, name='book.pdf'):
        return self.client.post('/upload', files={'file': (name, content)})

    def test_supplemental_images(self):
        from app.images import supplemental_image
        for name, question, answer, passage in [
            ("bell", "How does a school bell ring?", "It vibrates.", "The bell rings."),
            ("voice", "How do we produce voice?", "Vocal cords vibrate.", "The vocal cords vibrate.")
        ]:
            image = supplemental_image(question, answer, [{"excerpt": passage}])
            self.assertIsNone(image["page"])
            self.assertEqual(image["url"], f"/illustrations/{name}.png")
            self.assertTrue(self.client.get(image["url"]).content.startswith(b"\x89PNG"))
            self.assertIsNone(supplemental_image(question, answer, [{"excerpt": "Only lenses."}]))
            self.assertIsNone(supplemental_image(question, answer, []))
        self.assertEqual(self.client.get("/illustrations/unknown.png").status_code, 404)

    def test_root(self):
        self.assertIn('AI Tutor', self.client.get('/').text)
        self.assertEqual(self.client.get('/health').json()['status'], 'healthy')

    def test_invalid(self):
        for content in [b'', b'not a PDF', b'%PDF-broken']:
            self.assertEqual(self.upload(content).status_code, 400)
        self.assertEqual(self.upload(self.data,'book.exe').status_code, 400)

    def test_scanned(self):
        self.assertEqual(self.upload(pdf('')).status_code, 422)

    def test_size(self):
        self.assertEqual(self.upload(b'x'*(main.MAX_FILE_SIZE+1)).status_code, 413)

    def test_invalid_question(self):
        for q in ['', '   ', 'a'*501]:
            self.assertEqual(self.client.post('/chat',json=dict(topicId='a'*64, question=q)).status_code,422)

    def test_missing(self):
        for key, code in [('f'*64,404),('bad',400)]:
            self.assertEqual(self.client.post('/chat',json=dict(topicId=key,question='trees?')).status_code,code)
        key = self.upload(self.data).json()['topicId']
        self.assertEqual(self.client.get('/images/'+key).json(), [])
        self.assertEqual(self.client.get('/images/'+key+'/figure_99.png').status_code,404)

    def test_concurrency(self):
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(self.upload,[self.data]*3))
        self.assertEqual(sum(r.json()['duplicate'] for r in results),2)
        self.assertEqual(len(self.client.get('/topics').json()),1)

    def test_independence(self):
        for field, data, word in [('topicId',self.data,'orchard'),('topic_id',pdf('The sky is blue.'),'sky')]:
            topic = self.upload(data).json()[field]
            with patch('app.rag.chat',return_value=word):
                result = self.client.post('/chat',json={field:topic,'question':word+'?'}).json()
            self.assertIn(word,result['sources'][0]['excerpt'])
            self.assertEqual(result['sources'][0]['pages'],[1])
        self.assertEqual(len(TestClient(main.app).get('/topics').json()),2)

    def test_service_down(self):
        with patch('app.store.embed',side_effect=httpx.ConnectError('offline')):
            self.assertEqual(self.upload(self.data).status_code,503)
        self.assertEqual(self.client.get('/topics').json(),[])
        key = self.upload(self.data).json()['topicId']
        with patch('app.rag.chat',side_effect=httpx.ConnectError('offline')):
            self.assertEqual(self.client.post('/chat',json=dict(topicId=key,question='trees?')).status_code,503)

    def test_overlap(self):
        chunks = chunk_pages([dict(page=1,text='2.1 Plants\na b c d'),dict(page=2,text='e f\n1.5 km?\n2.2 Roots\ng')],4,2)
        self.assertEqual(chunks[1]['pages'],[1,2])
        self.assertEqual(chunks[1]['section'],'2.1 Plants')
        self.assertEqual(chunks[-1]['pages'],[2])
        self.assertEqual(chunks[-1]['section'],'2.2 Roots')


def evaluate(book, path, export=False):
    cases = json.loads((ROOT / "tests/golden.json").read_text())[book]
    client = TestClient(main.app)
    with path.open("rb") as f, redirect_stdout(sys.stderr):
        topic = client.post("/upload", files={"file": (book+".pdf", f)}).raise_for_status().json()["topicId"]
    failures = 0
    chosen = {}
    with pymupdf.open(path) as doc:
        pages = [" ".join(p.get_text().split()) for p in doc]
    for case in cases:
        q = case["question"]
        result = client.post("/chat", json={"topicId": topic, "question": q}).raise_for_status().json()
        answer, sources, image = result["answer"], result["sources"], result["image"]
        fact = case["fact"]
        ok = bool(re.search(fact, answer, re.I | re.S)) if fact else "uploaded chapter" in answer
        if case.get("exclude") and case["exclude"] in answer:
            ok = False
        cited = bool(sources) == bool(fact)
        if case.get("page"):
            page, phrase = case["page"], case["phrase"]
            cited = (cited and phrase in pages[page-1] and all(page in s["pages"] for s in sources)
                     and any(phrase in s["excerpt"] for s in sources))
        fig = image["id"] if image else None
        relevant = fig in (case["figures"] or [None])
        if image:
            png = client.get(image["url"]).raise_for_status().content
            relevant &= png.startswith(b"\x89PNG") and image["page"] == (case.get("figure_page") or image["page"])
            if relevant and image.get("kind") != "supplemental" and len(chosen) < 6:
                chosen[fig] = image["filename"]
        failures += not (ok and cited and relevant)
        print(json.dumps(dict(book=book, question=q, fact=ok, citation=cited, diagram=relevant,
                              figure=fig, answer=answer, debug=result["debug"])), flush=True)
    if export:
        if len(chosen) != 6:
            raise ValueError("Fewer than six distinct relevant diagrams returned")
        folder = main.TOPICS_DIR / topic / "diagrams"
        records = json.loads((folder / "images.json").read_text())
        dest = ROOT / "static/images"
        dest.mkdir(parents=True, exist_ok=True)
        for name in chosen.values():
            shutil.copyfile(folder / name, dest / name)
        (ROOT / "data/images.json").write_text(json.dumps(
            [x for x in records if x["id"] in chosen], indent=2) + "\n")
    print(f"{book}: {len(cases)-failures}/{len(cases)} passed", file=sys.stderr)
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("book", choices=["Sound", "Light"])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--export-six", action="store_true")
    args = parser.parse_args()
    sys.exit(evaluate(args.book, args.pdf, args.export_six))
