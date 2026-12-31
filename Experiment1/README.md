# 实验一 · 基于 OpenCLIP 的噪声标签检测

## 提交文件

`noisy_labels.json` 按课程标注文件的顺序列出 50 条更正记录。每条记录只有 `filename` 和 `true_label` 两个字段。类别采用原始 97 类词表的英文全称，保留大小写和别名。内容相同的 `noisy_labels.csv` 可用 Excel 查看。

`实验一_多模态噪声标签检测.pdf` 前两页说明方法、结果和具体案例，后五页逐张给出缩略图、原标注和更正类别。

## 快速复算

在本说明文件所在目录运行下列命令。已安装 NumPy 时可以完全离线执行后两条命令，无需原始图像、模型或 GPU。

```sh
python -m pip install numpy
python detect.py --features results/features.npz --out replay
python audit.py replay
```

缓存含 441 个图像向量、97 个文本向量、文件名、原标注和类别表。复算会重新计算全部余弦分数、分差排名和标准分。输出保存在 `replay`，不会覆盖随附的答案。

## 从原始图片重新推理

建议使用 Python 3.10 或 3.11 的独立环境。从 ZIP 解压本作业后，将课程原包 `Experiment1.zip` 放在本目录的上一级，也可以自行修改 `--data` 路径。

```sh
python -m pip install -r requirements.txt
python detect.py --data "../Experiment1.zip" --out rerun
python audit.py rerun
```

- `--data` 也接受内含 `experiment_1_infos.json` 和 `Experiment1_Image/` 或 `Experiment1_Image.zip` 的文件夹。实际标注字段是 `filename` 和 `annotation_cls`。
- 默认优先使用 CUDA。可指定 `--device cpu`，显存不足时可加 `--batch 4`。
- 首次完整推理会从 [LAION 模型仓库](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/tree/7288da5a0d6f0b51c4a2b27c624837a9236d0112) 获取约 599 MB 的权重。已有权重时可加 `--weights "本地路径/open_clip_model.safetensors"`。程序核对文件的 SHA-256。
- 完整推理实测环境为 Python 3.10.20、PyTorch 2.13.0+cu126、torchvision 0.28.0+cu126、OpenCLIP 2.32.0、NumPy 2.2.5、Pillow 11.1.0、RTX 4060 Laptop GPU，批量大小 16。不同设备的浮点分数可能略有差别。

## 方法与复核

1. `encode.py` 对每张图使用中心裁剪和整图缩放两个视图，对每类使用 6 条短提示和 1 条带原标签全称的提示。模型参数固定。各视图或提示的单位向量先平均，再归一化。
2. `detect.py` 计算 441 × 97 的图文余弦相似度矩阵。最高相似度减去原标注相似度为分差。按分差降序取题设要求的 50 张。按类别在 441 张图上计算均值与总体标准差，对各列做 Z 标准化，为每张候选图选择标准分最高的类别。类别推断不解析文件名，也没有逐图写入的更正规则。
3. `results/clip_scores.csv` 列出全量分数。按每张图的原标注得分看 `original_similarity` 和 `original_rank`，模型首选看 `clip_top1` 和 `top1_similarity`，筛选依据看 `margin`、`noise_rank` 和 `selected`。标准化后的前两类与分数分别为 `z_top1`、`z_first` 和 `z_top2`、`z_second`。计算时保留原有精度，得分表四舍五入到六位小数。
4. `audit.py` 单独读取已生成的清单和得分表，按文件名前缀计算组内标注众数，只输出一致性检查结果。它不参与候选排序或改写答案。

本次原始余弦首选有 57 项与原标注不同。第 50、51 名的分差为 0.161835、0.060017。标准化仅改变入选图片中的 1 个犬种判断。原始余弦首选、标准化首选与分组核验结果的文件名和类别分别有 49 组、50 组一致。分组核验依赖同组同类的假设，且标准化方案是在分析本批数据时选用的。课程包没有独立真值，以上数字只表示本批数据的一致性。

方法参考 [Radford 等，ICML 2021](https://proceedings.mlr.press/v139/radford21a.html) 和 [LAION OpenCLIP ViT-B/16 模型说明](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K)。

