import io
import unittest
import zipfile
from pathlib import Path

from backend import app
from backend.extract import extract
from ml.models.public import score
from benchmark import evaluate

TEXT = Path("frontend/folio.js").read_text(encoding="utf8").split("const sample = `")[1].split("`;")[0]


class BetaTests(unittest.TestCase):
    def test_ready(self):
        self.assertEqual(app.health()["status"], "ready")
        self.assertEqual(app.info()["languages"], {"en": "English"})

    def test_document(self):
        result = app.analyze(TEXT)
        self.assertEqual(result["status"], "analyzed")
        self.assertTrue(0 <= result["ai_likelihood"] <= 1)
        self.assertEqual(result, app.analyze(TEXT))
        self.assertNotIn(TEXT, str(result))

    def test_abstain(self):
        for text in ("This is a little short.", "another sentence here " * 50):
            self.assertIsNone(app.analyze(text)["ai_likelihood"])

    def test_file(self):
        self.assertEqual(extract(TEXT.encode(), ".txt"), TEXT)
        with self.assertRaises(ValueError):
            extract(b"bad\x00text", ".txt")
        with self.assertRaises(ValueError):
            extract(b"anything", ".exe")

    def test_docx(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as doc:
            doc.writestr('[Content_Types].xml', '<Types/>')
            doc.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>')
        self.assertEqual(extract(data.getvalue(), ".docx").strip(), "Hello")

    def test_metrics(self):
        self.assertEqual(sum(r["pairs"] for r in app.metrics()["test"].values()), 4800)
        result = evaluate([dict(label=0, source="test", text="Short")])
        self.assertEqual(result["test"]["human_skipped"], 1)
