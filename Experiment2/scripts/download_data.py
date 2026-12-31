"""Download the optional Experiment 2 test data, using only the standard library."""

import argparse
import csv
import hashlib
import re
import sys
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

HERE = Path(__file__).resolve().parent
COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
COCO_SHA256 = "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e"
JPEG_NAME = re.compile(r"coco128/images/train2017/[0-9]{12}\.jpg")
ARXIV_INTERVAL = 3.1
last_request = -float("inf")


def is_pdf(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as f:
        if f.read(5) != b"%PDF-":
            return False
        f.seek(-1024, 2)
        return b"%%EOF" in f.read()


def is_coco(path: Path) -> bool:
    return (path.is_file() and path.stat().st_size == 6_983_030
            and hashlib.sha256(path.read_bytes()).hexdigest() == COCO_SHA256)


def download(url: str, target: Path, check, retries: int) -> None:
    """Verify cached files. Only replace the destination after a complete download."""
    global last_request
    if check(target):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        tmp = None
        if url.startswith("https://arxiv.org/"):
            time.sleep(max(0, last_request + ARXIV_INTERVAL - time.monotonic()))
            last_request = time.monotonic()
        try:
            req = Request(url, headers={"User-Agent": "Experiment2-LocalLibrary/1.0"})
            with urlopen(req, timeout=40) as response:
                with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as f:
                    tmp = Path(f.name)
                    while block := response.read(256 * 1024):
                        f.write(block)
                    expected = response.headers.get("Content-Length")
                    if expected and f.tell() != int(expected):
                        raise OSError("Incomplete transfer")
            if not check(tmp):
                raise OSError("Unexpected format or invalid checksum")
            tmp.replace(target)
            return
        except (OSError, HTTPException) as error:
            if attempt == retries:
                raise
            delay = 4 * (2 ** attempt)
            if isinstance(error, HTTPError):
                if error.code not in (408, 429, 500, 502, 503, 504):
                    raise
                retry_after = error.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
            print(f"Retry {target.name} in {delay}s ({error})", file=sys.stderr, flush=True)
            time.sleep(delay)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def images(root: Path, retries: int) -> None:
    archive = root / "coco128.zip"
    download(COCO_URL, archive, is_coco, retries)
    folder = root / "coco128" / "images" / "train2017"
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        names = [name for name in z.namelist() if JPEG_NAME.fullmatch(name)]
        if len(names) != 128 or len(set(names)) != 128:
            raise BadZipFile("COCO128 must contain 128 different JPEGs")
        for name in names:
            data = z.read(name)  # also verifies the entry CRC
            if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
                raise BadZipFile(f"Invalid JPEG: {name}")
            path = folder / Path(name).name
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
    print(f"COCO128: 128/128 JPEGs in {folder}", flush=True)


def main() -> int:
    with (HERE / "papers.tsv").open(encoding="utf-8", newline="") as f:
        ids = [row["arxiv_id"] for row in csv.DictReader(f, delimiter="\t")]
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--images-only", action="store_true", help="Only fetch COCO128")
    group.add_argument("--papers-only", action="store_true", help="Only fetch all papers")
    group.add_argument("--ids", nargs="+", choices=ids, metavar="ID",
                       help="Only fetch these papers, e.g. --ids 1706.03762 1512.03385")
    parser.add_argument("--output", type=Path, default=HERE.parent / "data",
                        help="Dataset root (default: project/data)")
    parser.add_argument("--retries", type=int, choices=range(4), default=1,
                        help="Extra attempts after transient errors (default: 1)")
    args = parser.parse_args()
    failed = []
    if not args.papers_only and not args.ids:
        try:
            images(args.output, args.retries)
        except (OSError, BadZipFile, HTTPException) as error:
            failed.append("COCO128")
            print(f"COCO128: {error}", file=sys.stderr)
    if not args.images_only:
        selected = list(dict.fromkeys(args.ids or ids))
        ok = 0
        for i, paper in enumerate(selected, 1):
            path = args.output / "papers" / f"{paper}.pdf"
            print(f"[{i}/{len(selected)}] {paper}", end=" ", flush=True)
            try:
                download(f"https://arxiv.org/pdf/{paper}", path, is_pdf, args.retries)
                print(f"OK ({path.stat().st_size:,} bytes)", flush=True)
                ok += 1
            except (OSError, HTTPException) as error:
                failed.append(paper)
                print(f"Failed: {error}", flush=True)
                if isinstance(error, HTTPError) and error.code in (403, 429):
                    print("arXiv denied or rate-limited this request. Try again later.")
                    break
        print(f"Papers: {ok}/{len(selected)} verified", flush=True)
    if failed:
        print("Failed: " + ", ".join(failed), file=sys.stderr)
        print("Run the command again to resume. Valid files will be reused.", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
