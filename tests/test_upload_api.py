"""Local regression tests. Ollama is simulated and the real data folder is never used."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter
import requests

from backend import api

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "orion.txt"


def fake_ollama(session, request, **kwargs):
    """Stand in for both local Ollama endpoints. The real retrieval code still runs."""
    payload = json.loads(request.body)
    if request.url == "http://127.0.0.1:11434/api/embed":
        data = {"embeddings": [[1.0] + [0.0] * 383]}
    elif request.url == "http://127.0.0.1:11434/api/chat":
        if "queries" in payload["format"]["properties"]:
            answer = {"queries": ["Orion leave approval"]}
        else:
            # A missing answer should exercise the existing role fallback.
            answer = {"points": [], "follow_up": ""}
        data = {"message": {"content": json.dumps(answer)}, "done_reason": "stop"}
    else:
        raise AssertionError("Unexpected network call")
    reply = requests.Response()
    reply.status_code = 200
    reply._content = json.dumps(data).encode()
    return reply


class UploadTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        for obj, key, value in [
            (api.update_index, "DATA", self.data),
            (api.semantic_search.embeddings, "OUTPUT", self.data / "processed" / "embeddings.json"),
            (requests.Session, "send", fake_ollama),
        ]:
            replacement = patch.object(obj, key, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.client = TestClient(api.app, base_url="http://127.0.0.1:8000")
        self.addCleanup(self.client.close)

    def upload(self, name="orion.txt", body=None):
        if body is None:
            body = SAMPLE.read_bytes()
        return self.client.post("/documents", files={"file": (name, body)})

    def test_end_to_end(self):
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertEqual(self.client.get("/documents").json()["total_chunks"], 0)
        result = self.upload()
        self.assertEqual(result.status_code, 201, result.text)
        document = result.json()["source"]
        self.assertEqual(document, "upload-orion-txt.md")
        self.assertIn(document, self.client.get("/documents").json()["documents"])
        query = {"question": "Who approves Orion leave requests?", "source": document}
        response = self.client.post("/ask", json=query)
        self.assertEqual(response.status_code, 200, response.text)
        answer = response.json()["answers"][0]
        self.assertIn("People Operations Manager", answer["text"])
        self.assertIn(document, answer["citation"])
        self.assertIn(answer["evidence"], SAMPLE.read_text(encoding="utf-8"))

    def test_no_overwrite(self):
        self.assertEqual(self.upload().status_code, 201)
        path = self.data / "raw" / "upload-orion-txt.md"
        before = path.read_bytes()
        self.assertEqual(self.upload(body=b"Conflicting policy.").status_code, 409)
        self.assertEqual(path.read_bytes(), before)

    def test_scope_two_different_documents(self):
        self.upload()
        draft = SAMPLE.with_name("orion-draft.txt").read_bytes()
        self.assertEqual(self.upload("orion-draft.txt", draft).status_code, 201)
        query = {"question": "Who approves Orion leave requests?", "source": "upload-orion-draft-txt.md"}
        response = self.client.post("/ask", json=query).json()
        self.assertIn("Finance Lead", response["answers"][0]["text"])
        self.assertNotIn("People Operations", str(response))
        query["source"] = "invalid.md"
        self.assertEqual(self.client.post("/ask", json=query).status_code, 404)

    def test_markdown_and_section(self):
        result = self.upload("handbook.md", b"# Leave\n\nEmployees provide a three day notice.")
        self.assertEqual(result.status_code, 201)
        self.assertIn("Leave", api.load_index()[0]["section"])

    def test_docx(self):
        document = Document()
        document.add_paragraph("The Orion help desk opens on Mondays.")
        document.add_table(rows=1, cols=1).cell(0, 0).text = "Open at 9 AM"
        stream = BytesIO()
        document.save(stream)
        self.assertEqual(self.upload("hours.docx", stream.getvalue()).status_code, 201)
        saved = (self.data / "raw" / "upload-hours-docx.md").read_text(encoding="utf-8")
        self.assertIn("9 AM", saved)
        self.assertIn("Mondays", saved)

    def test_bad_input(self):
        blank = BytesIO()
        pdf = PdfWriter()
        pdf.add_blank_page(width=612, height=792)
        pdf.write(blank)
        for name, body in [("blank.pdf", blank.getvalue()), ("fake.pdf", b"broken"),
                           ("empty.txt", b""), ("invalid.docx", b"broken"), ("notes.csv", b"1,2"),
                           ("bad.md", b"# Heading only"), ("bad.txt", bytes([255]))]:
            with self.subTest(name=name):
                self.assertEqual(self.upload(name, body).status_code, 422)
        self.assertEqual(self.upload("large.txt", b"a"*(api.MAX_BYTES+1)).status_code, 413)
        self.assertEqual(self.client.post("/ask", json={"question": " "}).status_code, 422)
        self.assertEqual(self.client.post("/ask", json={"question": "Topic?"}).status_code, 409)
        self.assertEqual(list((self.data / "raw").glob("*.md")), [])

    def test_rollback_when_ollama_is_down(self):
        self.upload()
        saved = self.data / "processed" / "embeddings.json"
        before = saved.read_bytes()
        with patch.object(requests.Session, "send", side_effect=requests.ConnectionError):
            result = self.upload("other.txt", b"An entirely new document.")
        self.assertEqual(result.status_code, 503)
        self.assertFalse((self.data / "raw" / "upload-other-txt.md").exists())
        self.assertEqual(saved.read_bytes(), before)

    def test_other_website_blocked(self):
        r = self.client.post("/documents", files={"file": ("a.txt", b"Test text")},
                             headers={"origin": "https://other.example"})
        self.assertEqual(r.status_code, 403)


if __name__ == "__main__":
    unittest.main()
