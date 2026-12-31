"""Small real PDF fixtures, generated in an isolated temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from localai.papers import read_paper


class PaperTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "测试 paper.pdf"

    def test_title_dehyphenation_and_physical_pages(self):
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((40, 500), "arXiv:9999.00000", rotate=90, fontsize=25)
            page.insert_text((50, 60), "Neural Search", fontsize=16)
            page.insert_text((50, 80), "Across Languages", fontsize=16.02)
            page.insert_text((50, 140), "Find rele-\nvant passages with self-\nattention.")
            doc.new_page()  # Page 2 has no extractable text.
            doc.new_page().insert_text((50, 60), "Page three")
            doc.set_metadata({"title": "Untitled"})
            doc.save(self.path)
        title, passages = read_paper(self.path)
        self.assertEqual(title, "Neural Search Across Languages")
        self.assertEqual(passages, [
            (1, "Neural Search Across Languages Find relevant passages with self-attention."),
            (3, "Page three"),
        ])

    def test_metadata_and_interleaved_columns(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=610, height=800)
            doc.set_metadata({"title": "True  title"})
            for y in (70, 220):
                for side, x in (("Left", 40), ("Right", 340)):
                    page.insert_text((x, y), f"{side} {y}\n" + "This text is on one side.\n" * 4)
            doc.save(self.path)
        title, passages = read_paper(self.path)
        self.assertEqual(title, "True title")
        text = " ".join(s for _, s in passages)
        self.assertLess(text.index("Left 220"), text.index("Right 70"))

    def test_chinese_chunking(self):
        line = "基于多模态检索的文献管理系统。"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((50, 60), (line + "\n") * 35, fontname="china-s")
            doc.save(self.path)
        _, passages = read_paper(self.path)
        self.assertGreater(len(passages), 1)
        self.assertTrue(all(0 < len(s) <= 232 for _, s in passages))
        self.assertEqual("".join(s for _, s in passages), line * 35)

    def test_empty(self):
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(self.path)
        with self.assertRaisesRegex(ValueError, "OCR"):
            read_paper(self.path)

    def test_protected(self):
        with pymupdf.open() as doc:
            doc.new_page().insert_text((50, 60), "Requires password")
            doc.save(self.path, encryption=pymupdf.PDF_ENCRYPT_AES_256,
                     owner_pw="owner", user_pw="reader")
        with self.assertRaisesRegex(ValueError, "加密"):
            read_paper(self.path)


if __name__ == "__main__":
    unittest.main()
