from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
from localai.library import Library
from localai.web import make_server
from tests.test_library import TestEncoder


class WebTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.image = Path(temp.name) / "red.png"
        Image.new("RGB", (40, 40), "red").save(self.image)
        db = self.image.with_suffix(".db")
        with closing(Library(db, TestEncoder())) as lib:
            lib.index(self.image, "image")
        with patch("localai.web.Encoders", TestEncoder):
            server = make_server(db, 0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_port}"

    def fetch(self, path, **headers):
        with urlopen(Request(self.url + path, headers=headers), timeout=5) as res:
            return res.read()

    def test_real_http_search_and_read_only_views(self):
        self.assertIn("拾页".encode(), self.fetch("/"))
        self.assertEqual(json.loads(self.fetch("/api/stats")), {"papers": 0, "images": 1})
        result, = json.loads(self.fetch("/api/search?kind=image&q=red&limit=1"))["results"]
        self.assertEqual(self.fetch(f"/file/{result['id']}"), self.image.read_bytes())
        self.assertTrue(self.fetch(f"/thumb/{result['id']}").startswith(b"\xff\xd8"))
        self.image.unlink()
        with self.assertRaises(HTTPError) as error:
            self.fetch(f"/file/{result['id']}")
        self.assertEqual(error.exception.code, 404)

    def test_reject_wrong_host_bad_path_and_invalid_kind(self):
        for path, headers, status in [
            ("/", {"Host": "example.org"}, 403),
            ("/api/stats", {"Sec-Fetch-Site": "cross-site"}, 403),
            ("/file/../index.sqlite3", {}, 404),
            ("/api/search?kind=audio&q=a", {}, 400),
        ]:
            with self.subTest(path=path), self.assertRaises(HTTPError) as error:
                self.fetch(path, **headers)
            self.assertEqual(error.exception.code, status)
