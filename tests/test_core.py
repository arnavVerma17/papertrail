"""Regression checks for Papertrail's core document and workspace flows."""

import hashlib
from io import BytesIO
from importlib.util import find_spec
import json
import unittest
import zipfile

import pymupdf

from research_assistant.crossref import normalize_doi
from research_assistant.evaluation import (
    EvaluationCase,
    parse_evaluation_cases,
    score_query_metrics,
    serialize_evaluation_cases,
)
from research_assistant.notebook import create_finding, parse_tags
from research_assistant.pdfs import TextChunk, extract_document_chunks
from research_assistant.references import build_bibtex_export
from research_assistant.workspace import (
    WORKSPACE_FORMAT,
    WORKSPACE_VERSION,
    build_workspace_archive,
    load_workspace_archive,
    preview_workspace_archive,
)


class CoreRegressionTests(unittest.TestCase):
    def test_doi_normalization_accepts_common_inputs(self):
        expected = "10.1038/s41586-020-2649-2"
        self.assertEqual(normalize_doi(expected), expected)
        self.assertEqual(normalize_doi(f"doi:{expected}"), expected)
        self.assertEqual(normalize_doi(f"https://doi.org/{expected}"), expected)
        with self.assertRaises(ValueError):
            normalize_doi("not-a-doi")

    def test_bibtex_export_escapes_fields_and_deduplicates_keys(self):
        metadata = {
            "entry_type": "article",
            "title": "A & B: 100% robust",
            "authors": "Ada Lovelace",
            "year": "2025",
        }
        export, missing = build_bibtex_export(
            ["one.pdf", "two.pdf"], {"one.pdf": metadata, "two.pdf": metadata}
        )
        self.assertEqual(missing, [])
        self.assertIn("@article{Lovelace2025A", export)
        self.assertIn("@article{Lovelace2025A2", export)
        self.assertIn(r"\&", export)
        self.assertIn(r"\%", export)

    def test_evaluation_csv_round_trip_and_unique_location_metrics(self):
        cases = [
            EvaluationCase("Find the result", "paper.pdf", 2, True),
            EvaluationCase("Find the result", "paper.pdf", 3, True),
        ]
        self.assertEqual(parse_evaluation_cases(serialize_evaluation_cases(cases)), cases)

        results = [
            (TextChunk("first passage", "paper.pdf", 1), 0.9),
            (TextChunk("duplicate page passage", "paper.pdf", 1), 0.8),
            (TextChunk("relevant passage", "paper.pdf", 2), 0.7),
        ]
        metrics = score_query_metrics(results, cases, k=2)
        self.assertEqual(metrics["hit"], 1.0)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)

    def test_text_extraction_keeps_source_location(self):
        chunks = extract_document_chunks(
            b"line one\nline two\nline three", "notes.md", chunk_words=3, overlap=0
        )
        self.assertTrue(chunks)
        self.assertTrue(all(chunk.source == "notes.md" for chunk in chunks))
        self.assertTrue(all(chunk.citation_location.startswith("Lines ") for chunk in chunks))

    def test_pdf_extraction_keeps_page_citation(self):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "A small searchable research passage for regression testing.")
        pdf_bytes = document.tobytes()
        document.close()

        chunks = extract_document_chunks(pdf_bytes, "paper.pdf")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].citation_location, "Page 1")
        self.assertIn("searchable research passage", chunks[0].text)

    @unittest.skipUnless(find_spec("docx"), "python-docx is not installed")
    def test_docx_extraction_keeps_content_block_location(self):
        from docx import Document

        document = Document()
        document.add_heading("1. Explain reliable software testing", level=1)
        document.add_paragraph("Testing checks that software behaves as expected.")
        file_bytes = BytesIO()
        document.save(file_bytes)

        chunks = extract_document_chunks(file_bytes.getvalue(), "notes.docx")
        self.assertTrue(chunks)
        self.assertIn("software behaves as expected", " ".join(chunk.text for chunk in chunks))
        self.assertTrue(chunks[0].citation_location.startswith("Content blocks "))

    @unittest.skipUnless(find_spec("pptx"), "python-pptx is not installed")
    def test_pptx_extraction_keeps_slide_citation(self):
        from pptx import Presentation

        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = "Research result"
        slide.placeholders[1].text = "The intervention improved model calibration."
        file_bytes = BytesIO()
        presentation.save(file_bytes)

        chunks = extract_document_chunks(file_bytes.getvalue(), "slides.pptx")
        self.assertTrue(chunks)
        self.assertTrue(all(chunk.citation_location == "Slide 1" for chunk in chunks))
        self.assertIn("improved model calibration", " ".join(chunk.text for chunk in chunks))

    def test_workspace_round_trip_preserves_documents_and_research_data(self):
        finding = create_finding(
            "Key result",
            "What did the paper find?",
            "The study found a measurable improvement.",
            [{"filename": "notes.txt", "location": "Lines 1–2", "excerpt": "measurable improvement"}],
            tags="results, important, RESULTS",
            collection="Study",
        )
        cases = [EvaluationCase("What did it find?", "notes.txt", 1, True)]
        archive_bytes = build_workspace_archive(
            {"notes.txt": b"The study found a measurable improvement."},
            cases,
            {"What did it find?": "Supported"},
            {"notes.txt": {"ocr": False, "language": "eng"}},
            [finding],
            {"notes.txt": {"title": "Study notes", "entry_type": "misc"}},
        )

        bundle = load_workspace_archive(archive_bytes)
        preview = preview_workspace_archive(archive_bytes)
        self.assertEqual(bundle.document_files["notes.txt"], b"The study found a measurable improvement.")
        self.assertEqual(bundle.evaluation_cases, cases)
        self.assertEqual(bundle.answer_reviews, {"What did it find?": "Supported"})
        self.assertEqual(bundle.saved_findings[0]["collection"], "Study")
        self.assertEqual(bundle.saved_findings[0]["tags"], ["results", "important"])
        self.assertEqual(bundle.source_metadata["notes.txt"]["title"], "Study notes")
        self.assertEqual(preview.evaluation_questions, 1)
        self.assertEqual(preview.references, 1)
        self.assertEqual(preview.collections, ["Study"])

    def test_workspace_rejects_modified_document_contents(self):
        archive_bytes = build_workspace_archive({"notes.txt": b"original"}, [], {})
        source = zipfile.ZipFile(BytesIO(archive_bytes))
        output = BytesIO()
        with source, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as altered:
            for item in source.infolist():
                contents = source.read(item.filename)
                if item.filename.startswith("documents/"):
                    contents = b"tampered"
                altered.writestr(item.filename, contents)
        with self.assertRaisesRegex(ValueError, "integrity check"):
            load_workspace_archive(output.getvalue())

    def test_workspace_rejects_unsafe_archive_paths(self):
        contents = b"document"
        manifest = {
            "format": WORKSPACE_FORMAT,
            "version": WORKSPACE_VERSION,
            "documents": [{
                "name": "notes.txt",
                "path": "../notes.txt",
                "size": len(contents),
                "sha256": hashlib.sha256(contents).hexdigest(),
                "extraction": {},
            }],
            "evaluation_csv": "",
            "answer_reviews": {},
            "saved_findings": [],
            "source_metadata": {},
        }
        archive_bytes = BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            archive.writestr("../notes.txt", contents)
        with self.assertRaisesRegex(ValueError, "unsafe path"):
            load_workspace_archive(archive_bytes.getvalue())

    def test_tags_are_deduplicated_case_insensitively(self):
        self.assertEqual(parse_tags("Methods, limitations, METHODS"), ["Methods", "limitations"])


if __name__ == "__main__":
    unittest.main()
