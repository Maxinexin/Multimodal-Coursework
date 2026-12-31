# 多模态机器学习 · 两次课程作业

本仓库收录噪声标签检测和本地多模态资料管理两项实验。两个目录分别包含可运行代码、依赖、使用说明、实验结果与 PDF 报告。

| 作业 | 说明与源码 | 结果 | 报告 |
| --- | --- | --- | --- |
| 一 · 基于 OpenCLIP 的噪声标签检测 | [Experiment1](Experiment1/) | [50 条更正记录 · JSON](Experiment1/noisy_labels.json) · [CSV](Experiment1/noisy_labels.csv) | [实验报告与逐图复核](Experiment1/实验一_多模态噪声标签检测.pdf) |
| 二 · 拾页 Folio 本地文献与图像管理助手 | [Experiment2](Experiment2/) | [检索测试明细](Experiment2/docs/evaluation.json) | [运行截图与演示报告](Experiment2/docs/Folio-Demo.pdf) |

## 作业一　从 441 张图片中找出 50 条错标

用 OpenCLIP ViT-B/16 分别编码图片和 97 个候选类别。按最优类别与原标注的余弦相似度之差筛选 50 个候选，再用类内标准化分数推断更正类别。原始分数及所有候选的排序保存在[逐图得分表](Experiment1/results/clip_scores.csv)中。

仓库包含已提取的特征。在仓库根目录执行以下命令即可离线复算和核对结果，无需模型权重或原始图片。

~~~bash
python -m pip install numpy
python Experiment1/detect.py --features Experiment1/results/features.npz --out Experiment1/replay
python Experiment1/audit.py Experiment1/replay
~~~

50 条更正与文件名前缀分组的众数核验一致。该核验独立于模型排序，但不等同于课程官方真值。使用课程原始压缩包重新提取特征的步骤见[作业一说明](Experiment1/README.md)。

## 作业二　用自然语言检索本地论文与图片

拾页使用多语种 E5 做跨语言论文检索和自定义主题分类，使用 SigLIP 2 做以文搜图。ONNX Runtime 在本机推理，SQLite 保存索引。论文结果可以展开原文并定位到页，也可仅列出文件。分类支持移动前预览、重名保护和导出归档清单。

![拾页在 COCO128 上以文搜图的运行截图](Experiment2/docs/image.png)

### 快速运行

建议 Python 3.10–3.13 及独立虚拟环境。以下命令从仓库根目录执行。根目录的 `main.py` 直接调用作业二的入口，保留调用者的工作目录。首次使用需联网获取模型，缓存后可离线运行。

~~~bash
python -m pip install -r requirements.txt
python Experiment2/scripts/download_data.py --ids 1706.03762 1512.03385 1312.5602
python Experiment2/scripts/download_data.py --images-only
python main.py index_papers Experiment2/data/papers
python main.py index_images Experiment2/data/coco128/images/train2017
python main.py search_paper "Transformer 的核心架构是什么？" -k 3
python main.py search_image "野生动物" -k 8
python main.py serve --open
~~~

归档操作默认移动原件。下列两条命令只预览计划，确认后可去掉 `--dry-run` 执行。

~~~bash
python main.py add_paper Experiment2/data/papers/1512.03385.pdf --topics "CV,NLP,RL" --dry-run
python main.py organize_papers Experiment2/data/papers --topics "CV,NLP,RL" --dry-run
~~~

完整测试库包含 50 篇论文和 128 张 COCO 图片。详细命令、数据下载、模型版本、评测方法和运行截图见[作业二说明](Experiment2/README.md)。仓库不包含课程原始压缩包、整套论文与图片、模型权重或个人文件索引。
