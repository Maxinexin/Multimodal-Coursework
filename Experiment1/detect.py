"""实验一。用原始 ZIP 做推理，或用缓存向量离线重算。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

K = 50


def classify(images, texts, y):
    """只接收图像特征、文本特征及原标注下标。"""
    # einsum 直接按特征维求点积，避免部分 Windows 环境的 MKL 与 PyTorch 运行库冲突。
    scores = np.einsum("id,cd->ic", images, texts, dtype=np.float64, optimize=False)
    i = np.arange(len(y))
    top = scores.argmax(axis=1)
    old = scores[i, y]
    margin = scores[i, top] - old
    order = np.argsort(-margin, kind="stable")
    rank = np.empty_like(order)
    rank[order] = i + 1
    # 对每列在所有图片上的相似度做标准化，缓解不同文本的分数基线、离散度差异。
    # 只用这个分数选更正类别，不改变上面按原始余弦分差得到的可疑度排名。
    std = scores.std(axis=0, ddof=0)
    calibrated = (scores - scores.mean(axis=0)) / np.maximum(std, 1e-12)
    return scores, top, margin, rank, calibrated


def save_csv(path, records):
    # Excel 直接打开时识别 UTF-8，含多个逗号的类别由 CSV 标准引号保护。
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(features, out):
    names, labels, classes = (features[k].tolist() for k in ("filenames", "labels", "classes"))
    x, t = features["images"], features["texts"]
    if (x.shape != (441, 512) or t.shape != (97, 512) or len(set(names)) != 441
            or len(names) != 441 or len(labels) != 441 or classes != sorted(set(labels))):
        raise ValueError("特征维度或类别表不符合本实验。")
    if any(not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5) for z in (x, t)):
        raise ValueError("图像或文本特征未归一化。")
    y = np.array([classes.index(label) for label in labels])
    scores, top, margin, rank, calibrated = classify(x, t, y)
    best = np.argsort(-calibrated, axis=1, kind="stable")[:, :2]
    if np.count_nonzero(margin > 0) < K:
        raise ValueError("模型给出的冲突少于题设数量，请检查特征。")
    rows = []
    for i, name in enumerate(names):
        rows.append(dict(
            filename=name, annotation_cls=labels[i], clip_top1=classes[top[i]],
            original_similarity=round(float(scores[i, y[i]]), 6),
            top1_similarity=round(float(scores[i, top[i]]), 6),
            margin=round(float(margin[i]), 6), noise_rank=int(rank[i]),
            original_rank=int(1 + (scores[i] > scores[i, y[i]]).sum()),
            z_top1=classes[best[i, 0]], z_first=round(float(calibrated[i, best[i, 0]]), 6),
            z_top2=classes[best[i, 1]], z_second=round(float(calibrated[i, best[i, 1]]), 6),
            selected=int(rank[i] <= K),
        ))
    candidates = [dict(filename=r["filename"], true_label=r["z_top1"])
                  for r in rows if r["noise_rank"] <= K]
    if any(r["z_top1"] == r["annotation_cls"] for r in rows if r["selected"]):
        raise ValueError("标准化后有候选图片仍支持原标注，请复查结果。")
    save_csv(out / "results" / "clip_scores.csv", rows)
    save_json(out / "noisy_labels.json", candidates)
    save_csv(out / "noisy_labels.csv", candidates)
    print(f"CLIP 首选与标注不同的图片有 {np.count_nonzero(top != y)} 张。按分差取前 {K} 张。")
    cutoff = np.sort(margin)[::-1][K - 1:K + 1]
    print(f"分差排名第 {K} / {K+1} 的分数为 {cutoff[0]:.6f} / {cutoff[1]:.6f}。")
    print(f"标准化后有 {np.sum((top != best[:, 0]) & (rank <= K))} 个候选的建议类别变化。")
    print(f"结果已写入 {out.resolve()}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Experiment1.zip 或解压后的目录")
    source.add_argument("--features", type=Path, help="离线重算用的 features.npz")
    p.add_argument("--weights", type=Path, help="可选，已下载的 OpenCLIP safetensors 文件")
    p.add_argument("--device", choices=("cuda", "cpu"), help="默认优先使用 CUDA")
    p.add_argument("--batch", type=int, default=16, help="每批图片数，每张有两个视图")
    p.add_argument("--out", type=Path, default=Path("run"))
    args = p.parse_args()
    if args.batch < 1:
        p.error("batch 必须为正整数")
    (args.out / "results").mkdir(exist_ok=True, parents=True)
    if args.data:
        from encode import encode
        features = encode(args.data, args.weights, args.batch, args.device)
        np.savez_compressed(args.out / "results" / "features.npz", **features)
    else:
        with np.load(args.features, allow_pickle=False) as f:
            features = dict(f)
    run(features, args.out)


if __name__ == "__main__":
    main()
