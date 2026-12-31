"""No model download is needed for these storage, CLI and filesystem tests."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pymupdf

import main
from localai.library import Library, scan
from localai.models import checksum
from localai.organize import Organizer, move_exclusive, parse_topics


class TestEncoder:
    def text(self, texts, query=False):
        return np.asarray([[1, 0] if "vision" in t.lower() else [0, 1]
                           for t in texts], dtype=np.float32)

    def image(self, path):
        with Image.open(path) as image:
            return np.array(image.getpixel((0, 0))[:2], dtype=np.float32) / 255

    def image_query(self, text):
        return np.array([1, 0] if text == "red" else [0, 1], dtype=np.float32)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.db = self.folder / "test.db"
        self.lib = Library(self.db, TestEncoder())
        self.addCleanup(self.lib.close)

    def pdf(self, name="笔记.PDF"):
        path = self.folder / name
        with pymupdf.open() as doc:
            doc.new_page().insert_text((60, 60), "A text passage")
            doc.new_page().insert_text((60, 60), "Examples from computer vision")
            doc.set_metadata({"title": "Sample"})
            doc.save(path)
        return path

    def test_persistence_incremental_relocation(self):
        paper = self.pdf()
        self.assertEqual(self.lib.index(paper, "paper"), "indexed")
        self.assertEqual(self.lib.index(paper, "paper"), "skipped")
        new_path = paper.rename(self.folder / "other.pdf")
        self.assertEqual(self.lib.index(new_path, "paper"), "reused")
        self.assertEqual(self.lib.prune(self.folder, "paper"), 1)
        lib = Library(self.db, TestEncoder())
        self.addCleanup(lib.close)
        result, = lib.search("paper", "vision")
        self.assertEqual(result["page"], 2)
        self.assertEqual(Path(result["path"]).name, "other.pdf")
        new_path.unlink()
        self.assertEqual(lib.search("paper", "vision"), [])

    def test_image_contents_and_stale_filter(self):
        for name, color in [("a", "lime"), ("z", "red")]:
            path = self.folder / f"{name}.PNG"
            Image.new("RGB", (32, 20), color).save(path)
            self.lib.index(path, "image")
        self.assertEqual(len(scan(self.folder, "image")), 2)
        self.assertEqual(self.lib.search("image", "red")[0]["title"], "z.PNG")
        path.write_bytes(b"broken")
        self.assertEqual(self.lib.stats()["images"], 1)

    def test_reject_unsafe_topics(self):
        self.assertEqual(parse_topics(" CV，文本挖掘 "), ["CV", "文本挖掘"])
        for bad in ("..", "../x,合法", r"a\b", "CON", "CV,cv", "", "a,,b", ".", "x:"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_topics(bad)

    def test_preview_collision_move_and_repeated_organization(self):
        paper = self.pdf()
        root = self.folder / "归档"
        preview = Organizer(self.lib, "NLP", root, dry_run=True)
        self.assertEqual(preview.process(paper)["action"], "预览")
        self.assertTrue(paper.exists())
        self.assertFalse(root.exists())
        self.assertEqual(self.lib.stats()["papers"], 0)
        self.lib.index(paper, "paper")
        organize = Organizer(self.lib, "NLP", root)
        collision = root / "NLP" / paper.name
        collision.parent.mkdir(parents=True)
        collision.write_bytes(b"existing")
        result = organize.process(paper)
        target = result["target"]
        self.assertEqual(target.name, "笔记 (2).PDF")
        self.assertEqual(collision.read_bytes(), b"existing")
        self.assertFalse(paper.exists())
        self.assertEqual(organize.process(target)["action"], "已在原位")
        hit, = self.lib.search("paper", "vision")
        self.assertEqual(Path(hit["path"]).resolve(), target)

    def test_rollback_after_database_error(self):
        src = self.pdf()
        before = checksum(src)
        with patch.object(self.lib, "save", side_effect=OSError("database busy")):
            with self.assertRaisesRegex(OSError, "database busy"):
                Organizer(self.lib, "NLP", self.folder).process(src)
        self.assertEqual(checksum(src), before)
        self.assertEqual(scan(self.folder, "paper"), [src])

    def test_cross_device_copy_failure_and_concurrent_change(self):
        src, target = self.pdf(), self.folder / "target.pdf"
        original = checksum(src)
        with patch("os.link", side_effect=OSError("cross-device")):
            with patch.object(shutil, "copyfileobj", side_effect=OSError("full")):
                with self.assertRaises(OSError):
                    move_exclusive(src, target, original)
            self.assertFalse(target.exists())
            with self.assertRaises(ValueError):
                move_exclusive(src, target, "wrong digest")
            self.assertFalse(target.exists())
            self.assertTrue(src.exists())
            move_exclusive(src, target, original)
        self.assertEqual(checksum(target), original)
        self.assertFalse(src.exists())

    def test_corrupt_pdf_does_not_block_other_files(self):
        self.pdf()
        (self.folder / "bad.pdf").write_bytes(b"not a PDF")
        stdout = StringIO()
        with patch("localai.library.Encoders", TestEncoder), redirect_stdout(stdout), redirect_stderr(StringIO()):
            result = main.main(["index_papers", str(self.folder), "--db", str(self.db), "--json"])
        data = json.loads(stdout.getvalue())
        self.assertEqual(result, 1)
        self.assertEqual(data["counts"]["indexed"], 1)
        self.assertEqual(len(data["errors"]), 1)

    def test_files_only_json_and_bad_query(self):
        path = self.pdf()
        self.lib.index(path, "paper")
        stdout = StringIO()
        with patch("localai.library.Encoders", TestEncoder), redirect_stdout(stdout):
            main.main(["search_paper", "vision", "--files-only", "--json", "--db", str(self.db)])
        self.assertEqual(Path(json.loads(stdout.getvalue())[0]).resolve(), path)
        with self.assertRaises(ValueError):
            self.lib.search("paper", " ")
        with self.assertRaises(ValueError):
            self.lib.search("image", "x", 0)
