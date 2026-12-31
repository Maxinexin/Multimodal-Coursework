"""Extract page-local passages for embedding. No OCR or external service."""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf


# Keep the original text order within each block and expand ligatures (e.g. ﬁ).
_FLAGS = pymupdf.TEXTFLAGS_DICT & ~(
    pymupdf.TEXT_PRESERVE_IMAGES | pymupdf.TEXT_PRESERVE_LIGATURES
)
_CJK = r"\u3400-\u9fff\u3000-\u303f\uff00-\uffef"
_SECTION = re.compile(r"^(abstract|introduction|摘要|引言|arxiv:.*)$", re.I)


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u200b", "")
    # Keep common compound prefixes and multi-part terms like English-to-German.
    text = re.sub(r"(?i)\b(self|cross|multi|task|non|semi|off|low|high|large|few|zero|real|long)-\n",
                  r"\1-", text)
    text = re.sub(r"-\n(?=[A-Z]|[a-z]+-)", "-", text)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])", "", text)
    return " ".join(text.split())


def _title(metadata: str, candidates: list, fallback: str) -> str:
    title = _clean(metadata)
    if (3 <= len(title) <= 260 and any(c.isalpha() for c in title)
            and not re.search(r"(?i)^(untitled|microsoft word|arxiv:|paper$)|\.(pdf|docx?|tex|dvi|ps)$", title)):
        return title
    if not candidates:
        return fallback

    # Largest horizontal text near the top. Include adjacent lines of a similar size.
    candidates.sort(key=lambda item: item[1])
    # PDF generators sometimes round adjacent lines to slightly different sizes.
    largest = max(item[0] for item in candidates)
    size, top, bottom, title = next(item for item in candidates if item[0] >= 0.98 * largest)
    for height, y0, y1, text in candidates:
        if (y0 > top and -0.3 * size <= y0 - bottom <= size
                and height >= size * 0.90 and len(title) + len(text) < 260):
            title += "\n" + text
            bottom = y1
    return _clean(title)


def _page_text(page: pymupdf.Page, candidates: list | None) -> str:
    parts = []
    center = page.rect.width / 2
    for block in page.get_text("dict", flags=_FLAGS)["blocks"]:
        lines = []
        for line in block.get("lines", []):
            if abs(line["dir"][1]) > 0.9:  # Vertical arXiv stamp
                continue
            spans = line["spans"]
            text = "".join(s["text"] for s in spans).strip()
            if not text:
                continue
            lines.append(text)
            if candidates is not None:
                _, y0, _, y1 = line["bbox"]
                if (y0 < page.rect.height * 0.48 and 2 <= len(text) < 240
                        and any(c.isalpha() for c in text)
                        and not _SECTION.fullmatch(text) and "@" not in text):
                    size = max(s["size"] for s in spans if s["text"].strip())
                    candidates.append((size, y0, y1, text))
        text = "\n".join(lines)
        x0, y0, x1, _ = block["bbox"]
        if not text or (text.isdecimal() and y0 > page.rect.height * 0.88):
            continue
        side = -1 if x1 <= center + 3 else 1 if x0 >= center - 3 else 0
        parts.append((side, y0, text))

    # A two-column PDF can store alternating left and right paragraphs.
    # Reorder the columns only when the central gutter is clear of body text.
    left = [p for p in parts if p[0] == -1 and len(p[2]) >= 80]
    right = [p for p in parts if p[0] == 1 and len(p[2]) >= 80]
    if left and right:
        start = min(p[1] for p in left + right)
        end = max(p[1] for p in left + right)
        if not any(side == 0 and start <= y <= end for side, y, _ in parts):
            def order(part):
                side, y, _ = part
                return (side if side else (-2 if y < start else 2), y)
            parts.sort(key=order)
    return _clean("\n".join(text for _, _, text in parts))


def _passages(text: str):
    """Prefer sentence boundaries. Reserve extra budget for CJK and numeric tables."""
    start = 0
    while start < len(text):
        cost = end = space = sentence = 0
        for end in range(start + 1, min(len(text), start + 810) + 1):
            char = text[end - 1]
            cost += 3.5 if not char.isascii() else 1.4 if char.isdigit() else 1
            if cost >= 560:
                if char in "。！？" or (char in ".!?" and text[end:end + 1] == " "):
                    sentence = end
                if char == " ":
                    space = end
            if cost >= 810:
                break
        cut = end if end == len(text) else sentence or space or end
        yield text[start:cut].strip()
        start = cut


def read_paper(path: Path) -> tuple[str, list[tuple[int, str]]]:
    """Return title and (1-based PDF page number, passage) entries."""
    path = Path(path)
    with path.open("rb") as stream:
        if b"%PDF-" not in stream.read(1024):
            raise ValueError("文件头无效，请检查 PDF 是否损坏")
    candidates = []
    passages = []
    with pymupdf.open(path) as doc:
        if not doc.is_pdf:
            raise ValueError("文件内容不是 PDF")
        if doc.needs_pass:
            raise ValueError("PDF 已加密，请先解密后再导入")
        for number, page in enumerate(doc, start=1):
            text = _page_text(page, candidates if number == 1 else None)
            passages.extend((number, part) for part in _passages(text))
        if not passages:
            raise ValueError("PDF 没有可提取的文本，扫描件请先进行 OCR")
        title = _title(doc.metadata.get("title") or "", candidates, path.stem)
    return title, passages
