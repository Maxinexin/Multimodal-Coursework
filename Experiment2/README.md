# 拾页 Folio · 本地多模态文献与图像管理助手

用中文或英文提问，定位本地 PDF 中的原文页码；给出一组主题，把论文放入相应目录；用自然语言描述查找本地图片。全部推理均在本机完成，无需 API 密钥。命令行与网页共用同一个 SQLite 索引。

**[查看四页演示报告](docs/Folio-Demo.pdf)** · [检索测试明细](docs/evaluation.json) · [附录论文清单](scripts/papers.tsv)

![拾页本地检索首页](docs/home.png)

## 1. 安装与最小示例

需要 Python 3.10–3.13（建议 64 位）、8 GB 以上内存。实测环境为 Windows、Python 3.13、CPU 推理。无需配置 CUDA。克隆后请进入仓库的 `Experiment2` 子目录执行。

~~~bash
git clone https://github.com/Maxinexin/Multimodal-Coursework.git
cd Multimodal-Coursework/Experiment2
python -m venv .venv
~~~

Windows PowerShell 启用环境。

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

macOS / Linux 启用环境。

~~~bash
source .venv/bin/activate
~~~

若系统不允许执行激活脚本，可直接用 `.venv\Scripts\python.exe` 代替下文的 `python`。安装依赖后即可运行。

~~~bash
python -m pip install -r requirements.txt
python main.py --help
python main.py download_models
~~~

首次使用对应功能也会自动下载缺少的模型。完整模型与分词器约 548 MB，默认从 Hugging Face 的固定版本获取，下载后校验 SHA-256。下载参考数据是可选步骤，已有资料时可直接使用自己的目录。

**先用三篇论文和 COCO128 试运行。**

~~~bash
python scripts/download_data.py --ids 1706.03762 1512.03385 1312.5602
python scripts/download_data.py --images-only
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
python main.py stats
python main.py search_paper "Transformer 的核心架构是什么？" -k 1
python main.py search_image "野生动物" -k 8
python main.py serve --open
~~~

打开 [本地网页](http://127.0.0.1:8765/) 可以切换论文和图片检索。单击页码打开原文，单击图片查看大图。按 Ctrl+C 停止服务。Windows 也可双击 `start.bat` 启动网页，首次运行时若缺少环境会创建并安装依赖。网页只读，首次使用请用上面的命令导入数据。

## 2. 六个评测命令

| 命令 | 输入与行为 |
| --- | --- |
| `index_papers <目录>` | 递归提取 PDF 标题与分页文本，构建段落索引，原文件保持原位 |
| `index_images <目录>` | 递归读取图像像素，支持 JPG、PNG、WebP、BMP、TIFF、GIF 等常见格式 |
| `search_paper <问题>` | 每篇论文只返回最高分片段，附标题、路径、物理页码与排序分数 |
| `search_image <描述>` | 按图文向量的余弦相似度返回图片路径 |
| `add_paper <PDF> --topics <主题>` | 依据指定主题分类，移动单篇 PDF 并更新索引 |
| `organize_papers <目录> --topics <主题>` | 递归扫描目录中的 PDF，逐篇分类并归档，可预览或生成清单 |

命令均通过 `python main.py` 调用。支持带空格的中文路径，用引号括起。`--db <文件>` 可为每组实验指定独立的 SQLite 索引，`--json` 便于程序读取。默认根据路径、大小和修改时间判断文件是否变化，相同内容可复用已有向量。再次导入目录时会清除该目录下已消失文件的记录。

### 论文检索

~~~bash
python main.py search_paper "Transformer 的核心架构是什么？" --top-k 3
python main.py search_paper "如何用深度强化学习玩 Atari 游戏？" --files-only
python main.py search_paper "What is residual learning?" -k 2 --json
~~~

`--files-only` 每行只输出一个文件路径，和 `--json` 同用时输出路径数组。`-k` 范围是 1 到 100，默认 5。普通模式显示片段开头，JSON 和网页展开后可查看整个命中片段。示例中，首条结果是 *Attention Is All You Need* 的第 2 页。

![论文检索结果及命中页码](docs/paper.png)

### 单篇分类与批量整理

**默认会移动文件。** 建议第一次先对副本运行 `--dry-run`。下面用独立的 `demo.db` 演示，以免副本参与主库检索。先准备六篇论文的副本。

~~~bash
python scripts/download_data.py --ids 1506.02640 1512.03385 1706.03762 1810.04805 1312.5602 1707.06347
python -c "from pathlib import Path; import shutil; d=Path('data/demo'); d.mkdir(); [shutil.copy2(Path('data/papers')/(i+'.pdf'),d) for i in '1506.02640 1512.03385 1706.03762 1810.04805 1312.5602 1707.06347'.split()]"
python main.py add_paper data/demo/1512.03385.pdf --topics "CV,NLP,RL" --db demo.db
python main.py organize_papers data/demo --topics "CV,NLP,RL" --dry-run --db demo.db
python main.py organize_papers data/demo --topics "CV,NLP,RL" --report archive.html --db demo.db
python main.py search_paper "Transformer 的核心架构是什么？" --files-only -k 1 --db demo.db
~~~

示例的复制命令只需要执行一次。预览不移动文件，也不保存新向量。`--report` 要求指定尚不存在的 HTML 文件。`--output <归档根目录>` 可把分类结果放到另一个位置。主题支持中英文逗号和自定义名称，如 `"计算机视觉,自然语言处理,强化学习,多模态,生成模型,具身智能"`。主题名不能含目录分隔符。已有同名文件时自动追加 ` (2)`、` (3)` 等后缀，原地重复整理不会嵌套创建同名目录。归档时会核对文件内容，写入索引失败时尝试将该文件移回原处。批量操作以单个文件为单位，部分失败不撤销其他成功项。

![六篇副本的归档记录，三个目录各有两篇](docs/archive.png)

### 以文搜图

~~~bash
python main.py search_image "野生动物" --top-k 8
python main.py search_image "城市街道上行驶的公交车" -k 4 --files-only
python main.py search_image "a baseball player" --json
~~~

下面的查询只使用图像像素和文本描述。文件名是数字，检索过程不读取 COCO 类别标注。

![COCO128 上检索野生动物](docs/image.png)

## 3. 技术方案

| 模块 | 实现 |
| --- | --- |
| PDF 解析 | `localai/papers.py` 使用 PyMuPDF 读取元数据或首页大字号标题，识别双栏、合并断词，按物理页分段。扫描件需要先做 OCR。 |
| 文本表征 | [multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small) 的量化 ONNX 版本。区分 `query:` 和 `passage:` 前缀，最多 320 个 token。按注意力掩码平均池化并归一化，输出 384 维向量。 |
| 排序与分类 | `localai/ranking.py` 以段落余弦相似度为主，结合最佳段落与前五段中最相关的三段，按 72% 和 28% 加权，兼顾术语匹配、所在页和密集表格等因素。按标题与前五段对主题描述的相似度加权分类，常用缩写自动展开。自定义主题直接编码。 |
| 图文匹配 | [SigLIP 2 Base](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) 的独立图像与文本编码器。图片统一为 224 × 224 RGB，文本定长 64 个 token，输出归一化的 768 维向量。 |
| 存储与服务 | SQLite 保存路径、摘要、页码、片段和 float32 向量，NumPy 精确计算相似度。ONNX Runtime 在 CPU 上推理。网页通过 Python 标准库提供服务，只监听 `127.0.0.1`。 |

论文分数含排序修正，图片分数是余弦相似度。两者均不能解释为正确概率。多主题论文只能归入给定选项中的一个主题，分类建议通过预览复核。如果库中没有匹配内容，系统仍会返回最接近的若干项。精确扫描适合课程样例和中小型个人资料库，大规模数据可换用近似最近邻索引。

## 4. 完整数据与验证

附录的 [50 篇 arXiv 论文](scripts/papers.tsv) 和 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 可用下列命令下载。脚本会复用校验通过的本地文件，可在网络中断后重跑。模型权重、原始数据、虚拟环境和本地索引均不随仓库分发。

~~~bash
python scripts/download_data.py
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
python main.py stats
python -m unittest discover -v
python scripts/evaluate.py
~~~

单元测试不下载模型，覆盖真实 PDF 提取、持久化、文件变更、重名、跨设备复制、回滚与本地网页等行为。`scripts/evaluate.py` 使用实际模型和已建立的完整参考库。十条论文问题各指定一个目标 arXiv ID，十条图像描述分别检查对应 COCO 目标类别是否出现。标注仅在评分时从原始压缩包读取。前 1 / 前 5 命中统计见[测试明细](docs/evaluation.json)。这是固定样例的功能验证，不能代表任意资料库上的准确率。

## 5. 本地配置与排错

- 缓存默认放在项目的 `.localai/models`，索引默认位于 `.localai/index.sqlite3`。可用环境变量 `FOLIO_HOME` 更换根目录，`FOLIO_THREADS` 控制 CPU 推理线程数。
- 首次联网下载失败时可以重试或设置 `HF_ENDPOINT` 指向可访问的模型镜像，仍会核对固定摘要。缓存完整后设置 `FOLIO_OFFLINE=1` 禁止程序下载模型。测试数据下载脚本需要单独联网。
- 外部编辑、删除或移动源文件后，请重新索引。尚未更新的路径不会参与搜索。加密 PDF 需要先解密，缺少文字层的扫描版需先做 OCR。个别坏文件会单独报错，批量处理出现失败时退出码为 1。
- 服务端口被占用时可运行 `python main.py serve --port 8766 --open`。本地索引含原文片段与路径，请勿共享索引或将服务转发到公网。
