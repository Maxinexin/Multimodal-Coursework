"""Export an offline archive receipt from the actual per-file operations."""
from collections import defaultdict
from html import escape
from pathlib import Path


def write_report(path, moves, errors, preview):
    groups = defaultdict(list)
    for item in moves:
        groups[item["topic"]].append(item)
    state = "归档预览" if preview else "论文归档记录"
    body = []
    for topic, group in sorted(groups.items()):
        folder = Path(group[0]["target"]).parent
        body.append(f'<section><h2><i></i>{escape(folder.as_posix())}/ <small>{len(group)} 篇</small></h2>')
        for item in group:
            name = escape(Path(item["target"]).name)
            title = escape(item["title"])
            origin = escape(item["source"], quote=True)
            body.append(f'<div class="file" title="源文件 {origin}"><b>{name}</b><span>{title}</span>'
                        f'<code>{item["score"]:.3f}</code><em>{item["action"]}</em></div>')
        body.append("</section>")
    for item in errors:
        body.append(f'<p>失败　{escape(item["path"])}　{escape(item["error"])}</p>')

    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>拾页 Folio</title><style>
    *{box-sizing:border-box} body{max-width:1160px;padding:30px 5%;margin:auto;
      color:#1e3040;background:#f9f8f4;font:16px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
    header,h2,.file{display:flex;align-items:center;gap:18px}
    header{border-bottom:1px solid #b9c8c2;padding-bottom:22px}
    h1{font-size:27px;margin:0} strong{font:italic 26px Georgia;color:#10625a}
    header span{margin-left:auto;font-size:15px} h2{font:600 18px/1.4 Consolas,monospace;
      color:#10625a;margin:28px 0 8px;overflow-wrap:anywhere;gap:12px}
    i{display:inline-block;width:22px;height:15px;background:currentColor;position:relative;border-radius:2px}
    i:before{content:"";position:absolute;background:currentColor;top:-4px;width:10px;height:6px;border-radius:2px}
    small{font:14px "Microsoft YaHei",sans-serif;color:#607078;white-space:nowrap}
    .file{padding:13px 0 13px 18px;border-left:1px solid #b9c8c2;margin-left:10px}
    .file+.file{border-top:1px solid #e2e4df}
    b,code{font:15px Consolas,monospace} b{min-width:144px;color:#214254}
    span{overflow-wrap:anywhere} code{margin-left:auto;color:#607078}
    em{color:#10625a;font:14px "Microsoft YaHei",sans-serif;white-space:nowrap}
    footer{margin-top:24px;color:#607078;font-size:14px}
    @media(max-width:760px){header,.file{flex-wrap:wrap;gap:8px}.file span{width:100%}code{margin-left:0}}
    </style>"""
    html += (f'<header><strong>Folio</strong><h1>{state}</h1><span>{len(moves)} 篇论文　/　'
             f'{len(groups)} 个主题　/　{len(errors)} 项失败</span></header>' + "".join(body)
             + "<footer>分数为论文前部片段与主题的加权余弦相似度。悬停可查看原路径。</footer></html>")
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(html)
