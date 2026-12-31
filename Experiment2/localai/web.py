"""Loopback-only, read-only search interface for an existing library."""
from __future__ import annotations

from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import re
import shutil
from threading import Lock
from urllib.parse import parse_qs, urlsplit, quote

from PIL import Image, ImageOps

from .library import Library, SUFFIXES
from .models import Encoders


def make_server(db, port):
    models = Encoders()
    model_lock = Lock()
    html = Path(__file__).with_name("index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def headers_for(self, mime, length, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cache-Control", "no-store")

        def respond(self, content, mime="application/json; charset=utf-8", status=200):
            if isinstance(content, dict):
                content = json.dumps(content, ensure_ascii=False).encode()
            self.headers_for(mime, len(content), status)
            self.end_headers()
            self.wfile.write(content)

        def serve_file(self, lib, route, file_id):
            row = lib.conn.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
            if row is None or not lib.current(row):
                return self.respond({"error": "文件已移动或修改，请重新索引"}, status=404)
            path = Path(row["path"])
            if path.suffix.lower() not in SUFFIXES[row["kind"]]:
                return self.respond({"error": "不支持的格式"}, status=400)
            if route == "thumb":
                if row["kind"] != "image":
                    return self.respond({"error": "仅图片支持缩略图"}, status=400)
                with Image.open(path) as image, BytesIO() as buf:
                    image.thumbnail((720, 600), Image.Resampling.LANCZOS)
                    ImageOps.exif_transpose(image).convert("RGB").save(buf, "JPEG", quality=90)
                    return self.respond(buf.getvalue(), "image/jpeg")
            with path.open("rb") as src:
                mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self.headers_for(mime, row["size"])
                self.send_header("Content-Disposition", "inline; filename*=UTF-8''" + quote(path.name))
                self.end_headers()
                shutil.copyfileobj(src, self.wfile)

        def do_GET(self):
            port = self.server.server_port
            if (self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}
                    or self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}):
                return self.respond({"error": "只允许本地同源请求"}, status=403)
            try:
                url = urlsplit(self.path)
                if url.path == "/":
                    return self.respond(html, "text/html; charset=utf-8")
                if url.path == "/favicon.ico":
                    return self.respond(b"", "image/x-icon", 204)
                with closing(Library(db, encoders=models)) as lib:
                    if url.path == "/api/stats":
                        return self.respond(lib.stats())
                    if url.path == "/api/search":
                        params = parse_qs(url.query)
                        kind = params.get("kind", ["paper"])[0]
                        q = params.get("q", [""])[0]
                        k = int(params.get("limit", ["5"])[0])
                        if kind not in SUFFIXES or len(q) > 1000:
                            raise ValueError("检索类型或查询长度有误")
                        with model_lock:
                            results = lib.search(kind, q, k)
                        return self.respond({"results": results})
                    match = re.fullmatch(r"/(thumb|file)/([0-9]{1,18})", url.path)
                    if match:
                        return self.serve_file(lib, *match.groups())
                    return self.respond({"error": "资源不存在"}, status=404)
            except (ConnectionError, BrokenPipeError):
                return
            except ValueError as exc:
                self.respond({"error": str(exc)}, status=400)
            except Exception as exc:
                self.respond({"error": str(exc)}, status=500)

        def log_message(self, *args):
            pass  # Do not store search queries in an HTTP access log.

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(db, port, open_browser=False):
    with make_server(db, port) as server:
        print(f"拾页 Folio  http://127.0.0.1:{server.server_port}/   按 Ctrl+C 退出", flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        server.serve_forever()
