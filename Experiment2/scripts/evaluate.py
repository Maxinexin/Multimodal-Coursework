"""Small reproducible retrieval checks, not a training or validation split."""
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localai.library import Library


PAPERS = {
    "Transformer 的核心架构是什么？": "1706.03762",
    "如何用残差连接训练更深的图像识别网络？": "1512.03385",
    "如何用深度强化学习玩 Atari 游戏？": "1312.5602",
    "BERT 如何预训练双向语言模型？": "1810.04805",
    "变分自编码器的重参数化技巧": "1312.6114",
    "端到端的实时目标检测": "1506.02640",
    "如何把检索到的文档用于知识密集型问答？": "2005.11401",
    "图文对比学习如何实现零样本分类？": "2103.00020",
    "生成器和判别器如何相互对抗？": "1406.2661",
    "How do proximal policy optimization algorithms work?": "1707.06347",
}

# Zero-based YOLO category indices in the original COCO128 archive.
IMAGES = {
    "一群斑马": 22, "两只长颈鹿": 23, "一只大象": 20, "一只猫": 15,
    "一个人正在打网球": 38, "盘子里的比萨饼": 53, "一辆火车": 6,
    "街道上的交通信号灯": 9, "城市街道上行驶的公交车": 5, "a baseball player": 35,
}


def evaluate(lib, kind, cases, relevant):
    rows = []
    for query, target in cases.items():
        hits = lib.search(kind, query, 5)
        ids = [Path(hit["path"]).stem for hit in hits]
        rank = next((i for i, key in enumerate(ids, 1) if relevant(key, target)), None)
        rows.append(dict(query=query, target=target, top5=ids, rank=rank))
    return {"hits@1": sum(r["rank"] == 1 for r in rows),
            "hits@5": sum(r["rank"] is not None for r in rows), "queries": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--coco", type=Path, default=ROOT / "data" / "coco128.zip")
    args = parser.parse_args()
    with closing(Library(args.db)) as lib, ZipFile(args.coco) as z:
        keys = {Path(row["path"]).stem for row in lib.documents("paper").values()}
        if not set(PAPERS.values()) <= keys or lib.stats()["images"] != 128:
            raise SystemExit("请先导入附录测试论文和全部 128 张 COCO 图片。")
        labels = {}
        for name in z.namelist():
            if name.startswith("coco128/labels/train2017/") and name.endswith(".txt"):
                labels[Path(name).stem] = {int(line.split()[0]) for line in
                                           z.read(name).splitlines() if line.strip()}
        result = {
            "library": lib.stats(),
            "paper": evaluate(lib, "paper", PAPERS, lambda key, target: key == target),
            "image": evaluate(lib, "image", IMAGES, lambda key, target: target in labels.get(key, set())),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
