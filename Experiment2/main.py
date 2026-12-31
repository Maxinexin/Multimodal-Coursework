"""拾页 Folio · 作业统一命令行入口。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys

from localai.library import Library, display, scan
from localai.models import DIGESTS, ModelError, asset
from localai.organize import Organizer, parse_topics


def parser():
    top = argparse.ArgumentParser(description="拾页 Folio · 本地论文与图像管理")
    commands = top.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, help="指定 SQLite 索引文件")
    common.add_argument("--json", action="store_true", help="输出 JSON")
    for name, label in [("papers", "PDF 论文"), ("images", "图片")]:
        cmd = commands.add_parser("index_" + name, parents=[common], help="递归导入" + label)
        cmd.add_argument("directory", type=Path)
        cmd.set_defaults(kind=name[:-1])
        cmd = commands.add_parser("search_" + name[:-1], parents=[common], help="语义检索" + label)
        cmd.add_argument("query")
        cmd.add_argument("-k", "--top-k", "--limit", type=int, default=5, metavar="K")
        cmd.add_argument("--files-only", action="store_true", help="只打印命中的文件路径")
        cmd.set_defaults(kind=name[:-1])
    for name, label in [("add_paper", "添加并归档单篇论文"), ("organize_papers", "批量整理目录中的论文")]:
        cmd = commands.add_parser(name, parents=[common], help=label)
        cmd.add_argument("path", type=Path)
        cmd.add_argument("--topics", required=True, help="英文或中文逗号分隔，例如 CV,NLP,RL")
        cmd.add_argument("--output", type=Path, help="归档的根目录，默认就地整理")
        cmd.add_argument("--dry-run", action="store_true", help="仅预览，不移动文件、不保存向量")
        cmd.add_argument("--report", type=Path, help="另存 HTML 归档清单，须为新文件")
    commands.add_parser("stats", parents=[common], help="统计有效索引")
    cmd = commands.add_parser("serve", help="启动本地检索网页")
    cmd.add_argument("--db", type=Path)
    cmd.add_argument("--port", type=int, default=8765)
    cmd.add_argument("--open", action="store_true", help="启动后在默认浏览器打开")
    commands.add_parser("download_models", help="提前缓存模型供离线使用")
    return top


def as_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def search(lib, args):
    results = lib.search(args.kind, args.query, args.top_k)
    if args.files_only:
        paths = [r["path"] for r in results]
        if args.json:
            as_json(paths)
        else:
            for path in paths:
                print(path)
    elif args.json:
        as_json(results)
    elif not results:
        print(f"暂无可搜索文件，请先运行 index_{args.kind}s 建立索引。", file=sys.stderr)
    else:
        for i, r in enumerate(results, 1):
            page = f"  ·  第 {r['page']} 页" if r["page"] else ""
            print(f"{i:02}  {r['title']}{page}  ·  {r['score']:.4f}")
            print(f"    {r['path']}")
            if r["text"]:
                print(f"    {r['text'][:340]}{'…' if len(r['text']) > 340 else ''}\n")
    return 0


def batch(lib, args):
    indexing = args.action.startswith("index_")
    if indexing:
        paths = scan(args.directory, args.kind)
    else:
        path = args.path.expanduser()
        topics = parse_topics(args.topics)
        if args.report and (args.report.suffix.lower() != ".html" or args.report.exists()
                            or not args.report.parent.is_dir()):
            raise ValueError("请指定现有目录中尚不存在的 .html 报告路径")
        if args.action == "add_paper":
            if not path.is_file() or path.suffix.lower() != ".pdf" or path.is_symlink():
                raise ValueError(f"请输入有效 PDF 路径：{path}")
            paths, root = [path], path.resolve().parent
            if any(root == root.parent / label for label in topics):
                root = root.parent
        else:
            paths, root = scan(path, "paper"), path
        if paths:
            organizer = Organizer(lib, args.topics, args.output or root, args.dry_run)
    counts, moves, errors = Counter(), [], []
    for i, path in enumerate(paths, 1):
        try:
            if indexing:
                if sys.stderr.isatty() and not args.json:
                    print(f"\r正在检查 {i}/{len(paths)}", end="", flush=True, file=sys.stderr)
                counts[lib.index(path, args.kind)] += 1
            else:
                item = organizer.process(path)
                item["source"], item["target"] = display(item["source"]), display(item["target"])
                moves.append(item)
                counts[item["action"]] += 1
                if not args.json:
                    print(f"{item['action']}  {item['topic']}  {item['source']}  →  {item['target']}")
        except ModelError:
            raise  # e.g. a missing model blocks the entire run
        except Exception as error:
            errors.append({"path": display(path.resolve()), "error": str(error)})
            if not args.json:
                print(f"\n跳过 {path.name}：{error}", file=sys.stderr)
    if indexing:
        counts["pruned"] = lib.prune(args.directory, args.kind)
    elif args.report:
        from localai.report import write_report
        write_report(args.report, moves, errors, args.dry_run)
    if args.json:
        as_json(dict(total=len(paths), counts=counts, moves=moves, errors=errors))
    elif indexing:
        print(f"\n扫描 {len(paths)} 份文件  ·  新增或更新 {counts['indexed']}  ·  复用 {counts['reused']}"
              f"  ·  未变 {counts['skipped']}  ·  清理 {counts['pruned']}  ·  失败 {len(errors)}")
    else:
        print(f"共 {len(paths)} 篇  ·  {'预览' if args.dry_run else '处理'}成功 {len(moves)}  ·  失败 {len(errors)}")
    return int(bool(errors))


def main(argv=None):
    args = parser().parse_args(argv)
    if args.action == "download_models":
        for key in DIGESTS:
            print("已校验", asset(*key))
        return 0
    if args.action == "serve":
        from localai.web import serve
        serve(args.db, args.port, args.open)
        return 0
    with closing(Library(args.db)) as lib:
        if args.action.startswith("search_"):
            return search(lib, args)
        if args.action == "stats":
            stats = lib.stats()
            if args.json:
                as_json(stats)
            else:
                print(f"论文 {stats['papers']} 篇  ·  图片 {stats['images']} 张")
            return 0
        return batch(lib, args)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已停止。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
