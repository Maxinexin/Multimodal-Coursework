"""单独核对前缀分组的标注众数。只在 CLIP 的排序结束后调用。"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import json


def group_modes(rows):
    groups = defaultdict(list)
    for row in rows:
        prefix = row["filename"].split("_", 1)[0]
        groups[prefix].append(row["annotation_cls"])
    modes = {}
    for prefix, annotations in groups.items():
        counts = Counter(annotations).most_common()
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            raise ValueError(f"{prefix} 的类别众数不唯一，需要人工复核。")
        modes[prefix] = counts[0][0]
    classes = set(r["annotation_cls"] for r in rows)
    if len(modes) != len(classes) or set(modes.values()) != classes:
        raise ValueError("前缀组与类别未形成一一对应关系，需要人工复核。")
    return [modes[r["filename"].split("_", 1)[0]] for r in rows]


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path("."),
                   help="包含 noisy_labels.json 的输出目录")
    base = p.parse_args().directory
    rows = read_table(base / "results" / "clip_scores.csv")
    answer = json.loads((base / "noisy_labels.json").read_text(encoding="utf-8"))
    if answer != read_table(base / "noisy_labels.csv"):
        raise ValueError("两种格式的答案不一致。")
    if len(rows) != 441 or len({row["filename"] for row in rows}) != 441:
        raise ValueError("得分表的图片数量有误。")
    ranked = sorted(rows, key=lambda x: int(x["noise_rank"]))
    if [int(r["noise_rank"]) for r in ranked] != list(range(1, 442)):
        raise ValueError("得分表的排名不完整。")
    actual = {a["filename"]: a["true_label"] for a in answer}
    expected = {r["filename"]: r["z_top1"] for r in ranked[:50]}
    if len(answer) != 50 or actual != expected:
        raise ValueError("答案与模型排名或标准化预测不一致。")
    ref = group_modes(rows)
    proxy = {r["filename"]: label for r, label in zip(rows, ref) if r["annotation_cls"] != label}
    raw = {r["filename"]: r["clip_top1"] for r in ranked[:50]}
    print("以下只衡量与前缀组内众数的一致性，不能作为官方准确率。")
    print(f"前缀组数 {len(set(ref))}，组内标注与众数不一致的图片数 {len(proxy)}。")
    print(f"文件名交集 {len(actual.keys() & proxy.keys())} / {len(actual)}。")
    print(f"原始余弦首选与核验结果成对一致 {len(raw.items() & proxy.items())} / {len(raw)}。")
    print(f"标准化首选与核验结果成对一致 {len(actual.items() & proxy.items())} / {len(actual)}。")
    for name in sorted(actual.keys() | proxy.keys()):
        if actual.get(name) != proxy.get(name) or raw.get(name) != actual.get(name):
            print(f"{name} | 余弦 {raw.get(name)} | 标准化 {actual.get(name)} | 众数 {proxy.get(name)}")


if __name__ == "__main__":
    main()

