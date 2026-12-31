"""Pinned ONNX weights, cached locally. Only missing assets require a network."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import urlopen
from functools import cached_property

import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("FOLIO_HOME", ROOT / ".localai")).expanduser().resolve()
E5 = "Xenova/multilingual-e5-small"
SIGLIP = "onnx-community/siglip2-base-patch16-224-ONNX"
REVISIONS = {
    E5: "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
    SIGLIP: "dedd1e35000301332db9d8d769b3c0f9d5af72ad",
}
DIGESTS = {
    (E5, "tokenizer.json"): "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    (E5, "onnx/model_quantized.onnx"): "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    (SIGLIP, "tokenizer.json"): "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    (SIGLIP, "onnx/text_model_quantized.onnx"): "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
    (SIGLIP, "onnx/vision_model_quantized.onnx"): "5f2b401c1a4fc095702a5d45348e17ad46c4f87064085365b43c6e8eaa5c0070",
}


class ModelError(RuntimeError):
    """A model dependency failed independently of the file being processed."""


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def asset(repo, name):
    path = HOME / "models" / repo.split("/")[-1] / name
    expected = DIGESTS[repo, name]
    if path.is_file() and checksum(path) == expected:
        return str(path)
    if os.environ.get("FOLIO_OFFLINE") == "1":
        raise ModelError(f"离线模式下缺少模型或文件损坏：{path}")
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{base}/{repo}/resolve/{REVISIONS[repo]}/{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        print(f"下载 {repo}/{name}（第 {attempt} 次）", file=sys.stderr)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out, urlopen(url, timeout=90) as source:
                shutil.copyfileobj(source, out, 1024 * 256)
            if checksum(Path(tmp)) != expected:
                raise OSError("SHA-256 不匹配")
            os.replace(tmp, path)
            return str(path)
        except Exception as exc:
            if attempt == 3:
                raise ModelError(f"无法获取 {name}，请检查网络或 HF_ENDPOINT：{exc}") from exc
            time.sleep(attempt)
        finally:
            Path(tmp).unlink(missing_ok=True)


def session(repo, name):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.getenv("FOLIO_THREADS", min(5, os.cpu_count() or 1)))
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    path = asset(repo, "onnx/" + name + "_quantized.onnx")
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def normalize(array):
    array = np.asarray(array, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-12)


def tokens(model, tokenizer, texts):
    encodings = tokenizer.encode_batch(texts)
    fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
    return {node.name: np.asarray([getattr(e, fields[node.name]) for e in encodings], dtype=np.int64)
            for node in model.get_inputs()}


class Encoders:
    """Public methods return L2-normalized float32 embeddings."""

    @cached_property
    def e5(self):
        tokenizer = Tokenizer.from_file(asset(E5, "tokenizer.json"))
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        tokenizer.enable_truncation(max_length=320)
        return session(E5, "model"), tokenizer

    def text(self, texts, *, query=False):
        model, tokenizer = self.e5
        prefix = "query: " if query else "passage: "
        result = []
        for start in range(0, len(texts), 8):
            batch = [prefix + t for t in texts[start:start + 8]]
            inputs = tokens(model, tokenizer, batch)
            states = model.run(None, inputs)[0]
            mask = inputs["attention_mask"][:, :, None].astype(np.float32)
            result.append((states * mask).sum(axis=1) / mask.sum(axis=1))
        return normalize(np.vstack(result))

    @cached_property
    def image_text(self):
        tokenizer = Tokenizer.from_file(asset(SIGLIP, "tokenizer.json"))
        tokenizer.enable_truncation(max_length=64)
        tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")
        return session(SIGLIP, "text_model"), tokenizer

    def image_query(self, query):
        model, tokenizer = self.image_text
        inputs = tokens(model, tokenizer, [query.lower().strip()])
        return normalize(model.run(["pooler_output"], inputs)[0])[0]

    @cached_property
    def vision(self):
        return session(SIGLIP, "vision_model")

    def image(self, path):
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
            pixels = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
        vector = self.vision.run(["pooler_output"], {"pixel_values": pixels[None, ...]})[0]
        return normalize(vector)[0]

