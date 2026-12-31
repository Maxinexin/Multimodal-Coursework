"""Persistent, incrementally updated index. One transaction per file."""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3
from typing import NamedTuple

import numpy as np

from .models import HOME, Encoders, checksum
from .papers import read_paper

SUFFIXES = {
    "paper": {".pdf"},
    "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"},
}
VERSIONS = {"paper": "e5-small-int8-v1", "image": "siglip2-base-int8-v1"}


def scan(folder, kind):
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"目录不存在：{folder}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUFFIXES[kind]
                  and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root))


def display(path):
    return Path(os.path.relpath(path)).as_posix() if Path(path).is_relative_to(Path.cwd()) else str(path)


class Record(NamedTuple):
    title: str
    parts: list
    digest: str
    reused: bool


def signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


class Library:
    def __init__(self, db=None, encoders=None):
        self.models = encoders or Encoders()
        db = Path(db or HOME / "index.sqlite3").expanduser()
        db.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS files(
                id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL, version TEXT NOT NULL, title TEXT,
                size INTEGER, mtime INTEGER, digest TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS file_digest ON files(digest,version);
            CREATE TABLE IF NOT EXISTS parts(
                file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
                pos INTEGER, page INTEGER, text TEXT, vector BLOB NOT NULL,
                PRIMARY KEY(file_id,pos)
            );
        """)

    def close(self):
        self.conn.close()

    def documents(self, kind):
        rows = self.conn.execute("SELECT * FROM files WHERE kind=? AND version=? ORDER BY path",
                                 (kind, VERSIONS[kind]))
        return {r["id"]: r for r in rows if self.current(r)}

    @staticmethod
    def current(row):
        path = Path(row["path"])
        try:
            return (not path.is_symlink() and path.resolve() == path and path.is_file()
                    and signature(path) == (row["size"], row["mtime"]))
        except (OSError, RuntimeError):
            return False

    def parts(self, file_id):
        return self.conn.execute(
            "SELECT page,text,vector FROM parts WHERE file_id=? ORDER BY pos", (file_id,)
        ).fetchall()

    def prepare(self, path, kind):
        """Reuse vectors by content, including renamed files and copies."""
        digest = checksum(path)
        existing = self.conn.execute(
            "SELECT id,title FROM files WHERE digest=? AND version=? LIMIT 1",
            (digest, VERSIONS[kind])
        ).fetchone()
        if existing:
            title = existing["title"] if kind == "paper" else path.name
            return Record(title, [tuple(r) for r in self.parts(existing["id"])], digest, True)
        if kind == "paper":
            title, chunks = read_paper(path)
            vectors = self.models.text([title[:140] + "\n" + t for _, t in chunks])
            parts = [(page, text, v.astype("<f4").tobytes())
                     for (page, text), v in zip(chunks, vectors, strict=True)]
        else:
            title = path.name
            parts = [(0, "", self.models.image(path).astype("<f4").tobytes())]
        return Record(title, parts, digest, False)

    def save(self, path, kind, record, old_path=None):
        size, mtime = signature(path)
        with self.conn:
            if old_path is not None:
                self.conn.execute("DELETE FROM files WHERE path=?", (str(old_path),))
            self.conn.execute("DELETE FROM files WHERE path=?", (str(path),))
            file_id = self.conn.execute(
                "INSERT INTO files(path,kind,version,title,size,mtime,digest) VALUES(?,?,?,?,?,?,?)",
                (str(path), kind, VERSIONS[kind], record.title, size, mtime, record.digest)
            ).lastrowid
            self.conn.executemany("INSERT INTO parts VALUES(?,?,?,?,?)",
                                  ((file_id, i, *part) for i, part in enumerate(record.parts)))

    def index(self, path, kind):
        path = path.resolve()
        before = signature(path)
        row = self.conn.execute("SELECT * FROM files WHERE path=?", (str(path),)).fetchone()
        if row and row["version"] == VERSIONS[kind] and self.current(row):
            return "skipped"
        record = self.prepare(path, kind)
        if before != signature(path):
            raise ValueError("文件在处理期间被修改，请重试")
        self.save(path, kind, record)
        return "reused" if record.reused else "indexed"

    def prune(self, folder, kind):
        root = Path(folder).expanduser().resolve()
        rows = self.conn.execute("SELECT id,path FROM files WHERE kind=?", (kind,))
        missing = [(r["id"],) for r in rows if Path(r["path"]).is_relative_to(root)
                   and not Path(r["path"]).is_file()]
        with self.conn:
            self.conn.executemany("DELETE FROM files WHERE id=?", missing)
        return len(missing)

    def stats(self):
        return {kind + "s": len(self.documents(kind)) for kind in SUFFIXES}

    def search(self, kind, query, limit=5):
        from .ranking import rank_paper
        query = query.strip()
        if not query or not 1 <= limit <= 100:
            raise ValueError("检索词不能为空，返回条数须在 1 到 100 之间")
        docs = self.documents(kind)
        if not docs:
            return []
        q = (self.models.text([query], query=True)[0] if kind == "paper"
             else self.models.image_query(query))
        results = []
        for key, doc in docs.items():
            parts = self.parts(key)
            if not parts:  # an index update may have just replaced this id
                continue
            matrix = np.frombuffer(b"".join(p["vector"] for p in parts), dtype="<f4")
            scores = matrix.reshape(len(parts), -1) @ q
            if kind == "paper":
                best, score = rank_paper(query, doc["title"], parts, scores)
            else:
                best, score = 0, scores[0]
            results.append(dict(id=key, title=doc["title"], path=display(doc["path"]),
                                page=parts[best]["page"], text=parts[best]["text"], score=float(score)))
        return sorted(results, key=lambda x: -x["score"])[:limit]
