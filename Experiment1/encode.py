"""读入实验一的原始数据，用 OpenCLIP 提取图像与类别特征。"""
import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import open_clip
import torch
from PIL import Image
from torch.nn import functional as F

MODEL = "ViT-B-16"
REPO = "laion/CLIP-ViT-B-16-laion2B-s34B-b88K"
REVISION = "7288da5a0d6f0b51c4a2b27c624837a9236d0112"
SHA256 = "3f25d29d3cc74e1d25d47e0593b4dd0864ced1e9b4d8e486a247ca4502f227f1"
META = "experiment_1_infos.json"
IMAGES = "Experiment1_Image"

# 为歧义词和细分类别补充语境。键是第一个英文别名，写入答案时始终保留原全称。
DESCRIPTIONS = {
    "amphibian": "amphibious vehicle",
    "Angora": "Angora rabbit",
    "apiary": "apiary with beehives",
    "black widow": "black widow spider",
    "Blenheim spaniel": "Blenheim Cavalier King Charles Spaniel dog",
    "bolete": "bolete mushroom",
    "breastplate": "armour breastplate",
    "chickadee": "chickadee bird",
    "chiton": "chiton mollusk on a rock",
    "chow": "chow chow dog",
    "clumber": "Clumber spaniel dog",
    "collie": "collie dog",
    "consomme": "consomme soup",
    "container ship": "cargo ship loaded with shipping containers",
    "dock": "dock for ships",
    "English springer": "English springer spaniel dog",
    "face powder": "cosmetic face powder",
    "harvestman": "harvestman daddy longlegs arachnid",
    "jacamar": "jacamar bird",
    "Madagascar cat": "ring-tailed lemur",
    "marmoset": "marmoset monkey",
    "Newfoundland": "Newfoundland dog",
    "notebook": "laptop computer",
    "organ": "pipe organ in a church",
    "patas": "patas monkey",
    "ptarmigan": "ptarmigan bird",
    "pickup": "pickup truck",
    "sax": "saxophone",
    "scale": "weighing scale",
    "shoji": "Japanese shoji sliding paper screen",
    "siamang": "siamang gibbon",
    "studio couch": "daybed sofa",
    "swing": "playground swing",
    "switch": "electrical switch",
    "tripod": "camera tripod",
    "tub": "large tub or vat",
    "vestment": "religious vestment",
    "wok": "Chinese wok for cooking",
}
TEMPLATES = (
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a picture of the {}.",
    "a photo of one {}.",
    "a photo of the {} in the scene.",
    "a cropped photo of a {}.",
)


@contextmanager
def open_dataset(source):
    """支持直接读课程双层 ZIP，也支持已解压的目录。只读取指定成员。"""
    source = Path(source)
    if source.is_file():
        with ZipFile(source) as outer:
            rows = json.loads(outer.read("Experiment1/" + META))
            inner = io.BytesIO(outer.read("Experiment1/" + IMAGES + ".zip"))
    else:
        if not (source / META).is_file():
            source = source / "Experiment1"
        rows = json.loads((source / META).read_text(encoding="utf-8-sig"))
        inner = source / (IMAGES + ".zip")
        if (source / IMAGES).is_dir():
            yield rows, lambda name: (source / IMAGES / name).read_bytes()
            return
    with ZipFile(inner) as images:
        yield rows, lambda name: images.read(IMAGES + "/" + name)


def checkpoint(weights):
    if weights is None:
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(REPO, "open_clip_model.safetensors", revision=REVISION)
    digest = hashlib.sha256()
    with open(weights, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"权重文件校验失败，请检查 {weights}")
    return str(weights)


def class_prompts(label):
    short = label.split(",")[0]
    desc = DESCRIPTIONS.get(short, short)
    return [t.format(desc) for t in TEMPLATES] + [f"a photo of {label}."]


def encode_texts(model, classes, device, batch):
    tokenizer = open_clip.get_tokenizer(MODEL)
    prompts = [p for label in classes for p in class_prompts(label)]
    embeddings = []
    for tokens in tokenizer(prompts).split(batch):
        embeddings.append(model.encode_text(tokens.to(device), normalize=True).cpu())
    per_prompt = torch.cat(embeddings).view(len(classes), -1, 512)
    return F.normalize(per_prompt.mean(1), dim=1).numpy()


@torch.inference_mode()
def encode(data, weights, batch, device):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"OpenCLIP {MODEL} | {device} | batch={batch}", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL, pretrained=checkpoint(weights), device=device
    )
    model.eval()
    with open_dataset(data) as (rows, read):
        names = [r["filename"] for r in rows]
        labels = [r["annotation_cls"] for r in rows]
        classes = sorted(set(labels))
        if len(names) != 441 or len(set(names)) != 441 or len(classes) != 97:
            raise ValueError("请检查输入，应为 441 个唯一文件和 97 个类别。")
        if any(Path(n).name != n or "/" in n or "\\" in n for n in names):
            raise ValueError("图片名不应包含路径。")
        texts = encode_texts(model, classes, device, batch)
        features = []
        for start in range(0, len(names), batch):
            views = []
            for name in names[start:start + batch]:
                with Image.open(io.BytesIO(read(name))) as im:
                    rgb = im.convert("RGB")
                    # 视图一是标准中心裁剪，视图二保留原图边缘。
                    views.append(preprocess(rgb))
                    views.append(preprocess(rgb.resize((224, 224), Image.Resampling.BICUBIC)))
            x = torch.stack(views).to(device)
            z = model.encode_image(x, normalize=True).reshape(-1, 2, 512)
            features.append(F.normalize(z.mean(dim=1), dim=1).cpu())
            print(f"已编码 {min(start + batch, len(names))}/{len(names)}", flush=True)
    return dict(images=torch.cat(features).numpy(), texts=texts,
                filenames=np.array(names), labels=np.array(labels), classes=np.array(classes))
