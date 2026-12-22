import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx
import pymupdf
from fastapi.testclient import TestClient

from app import main, ingest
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
        for module in (main, ingest):
            self.enterContext(patch.object(module, 'TOPICS_DIR', Path(directory.name)))
        self.enterContext(patch('app.embed_store.get_embedding', return_value=[1., 0.]))
        self.enterContext(patch('app.retriever.get_embedding', return_value=[1., 0.]))
        self.client = TestClient(main.app)
        self.data = pdf('The orchard contains five apple trees.')

    def upload(self, content, name='book.pdf'):
        return self.client.post('/upload', files={'file': (name, content)})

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
            with patch('app.rag.generate_answer',return_value=word):
                result = self.client.post('/chat',json={field:topic,'question':word+'?'}).json()
            self.assertIn(word,result['sources'][0]['excerpt'])
            self.assertEqual(result['sources'][0]['pages'],[1])
        self.assertEqual(len(TestClient(main.app).get('/topics').json()),2)

    def test_service_down(self):
        with patch('app.embed_store.get_embedding',side_effect=httpx.ConnectError('offline')):
            self.assertEqual(self.upload(self.data).status_code,503)
        self.assertEqual(self.client.get('/topics').json(),[])
        key = self.upload(self.data).json()['topicId']
        with patch('app.rag.generate_answer',side_effect=httpx.ConnectError('offline')):
            self.assertEqual(self.client.post('/chat',json=dict(topicId=key,question='trees?')).status_code,503)

    def test_overlap(self):
        chunks = chunk_pages([dict(page=1,text='2.1 Plants\na b c d'),dict(page=2,text='e f\n1.5 km?\n2.2 Roots\ng')],4,2)
        self.assertEqual(chunks[1]['pages'],[1,2])
        self.assertEqual(chunks[1]['section'],'2.1 Plants')
        self.assertEqual(chunks[-1]['pages'],[2])
        self.assertEqual(chunks[-1]['section'],'2.2 Roots')
