"""Validate labels, plan safe destinations and relocate PDFs without overwriting."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil

from .library import signature
from .models import checksum
from .ranking import topic_vectors, classify


def parse_topics(value):
    labels = [part.strip() for part in re.split("[,，]", value)]
    seen = set()
    for name in labels:
        if (not name or len(name) > 100 or name.startswith(".") or name.endswith(".")
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
                or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name)):
            raise ValueError(f"主题须为合法的单层目录名：{name!r}")
        if name.casefold() in seen:
            raise ValueError(f"主题重复：{name}")
        seen.add(name.casefold())
    return labels


def move_exclusive(source, target, digest):
    """Reserve destination atomically. Never use rename() over existing paths."""
    original = source.stat()
    created = None
    try:
        try:
            os.link(source, target)
            created = target.stat()
        except FileExistsError:
            raise
        except OSError:  # Different devices or a filesystem without hard links.
            with source.open("rb") as src, target.open("xb") as dst:
                created = os.fstat(dst.fileno())
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            shutil.copystat(source, target)
        if (checksum(target) != digest or not os.path.samestat(source.stat(), original)
                or signature(source) != (original.st_size, original.st_mtime_ns)
                or not os.path.samestat(target.stat(), created)):
            raise ValueError("文件在移动期间发生变化，已取消")
        source.unlink()
    except BaseException as error:
        if created is not None and source.exists() and target.exists():
            try:
                if os.path.samestat(target.stat(), created):
                    target.unlink()
            except OSError:
                raise OSError(f"无法清理未完成的副本，请检查 {source} 和 {target}") from error
        raise


class Organizer:
    def __init__(self, library, topics, root, dry_run=False):
        self.lib = library
        self.topics = parse_topics(topics)
        self.root = Path(root).expanduser().resolve()
        if self.root.exists() and not self.root.is_dir():
            raise ValueError("归档位置必须是目录")
        self.dry_run = dry_run
        self.reserved = set()
        self.vectors = topic_vectors(library.models, self.topics)

    def destination(self, source, label):
        folder = self.root / label
        if folder.is_symlink() or folder.resolve() != folder:
            raise ValueError(f"拒绝通过目录链接归档：{folder}")
        if source.parent == folder:
            return source
        target = folder / source.name
        number = 2
        while os.path.lexists(target) or target in self.reserved:
            target = folder / f"{source.stem} ({number}){source.suffix}"
            number += 1
        self.reserved.add(target)
        return target

    def process(self, source):
        source = Path(source).expanduser()
        if source.is_symlink() or not source.is_file() or source.suffix.lower() != ".pdf":
            raise ValueError(f"请输入存在的 PDF 文件（不支持符号链接）：{source}")
        source = source.resolve()
        before = signature(source)
        record = self.lib.prepare(source, "paper")
        label, score = classify(record, self.topics, self.vectors)
        target = self.destination(source, label)
        if not self.dry_run:
            if signature(source) != before:
                raise ValueError("文件在分类期间被修改，请重试")
            if target != source:
                target.parent.mkdir(parents=True, exist_ok=True)
                move_exclusive(source, target, record.digest)
            try:
                self.lib.save(target, "paper", record, old_path=source)
            except BaseException:
                if source != target:
                    try:
                        move_exclusive(target, source, record.digest)
                    except Exception as error:
                        raise OSError(f"索引与回滚均失败，请核对 {source} 和 {target}") from error
                raise
        return dict(source=source, target=target, topic=label, title=record.title, score=score,
                    action="已在原位" if target == source else "预览" if self.dry_run else "已移动")
