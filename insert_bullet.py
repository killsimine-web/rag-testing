# -*- coding: utf-8 -*-
"""在毕设的「知识库与评测集」条目后插入「缺陷定位与修复」条目。"""
import re
import shutil
import zipfile
from pathlib import Path

SRC = Path(r"c:\Users\killsime\Desktop\王欣语-简历.docx")
DST = Path(r"d:\MyProject\王欣语-简历-v2.docx")


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> None:
    with zipfile.ZipFile(SRC) as z:
        names = z.namelist()
        xml = z.read("word/document.xml").decode("utf-8")

    p_re = re.compile(r"<w:p[ >].*?</w:p>", re.S)
    run_re = re.compile(r"<w:r[ >].*?</w:r>", re.S)

    targets = [m for m in p_re.finditer(xml) if "知识库与评测集" in "".join(
        re.findall(r"<w:t[^>]*>([^<]*)</w:t>", m.group(0))
    )]
    print("命中的段落数：", len(targets))
    if not targets:
        raise SystemExit("未找到目标段落")

    base = targets[0].group(0)
    runs = run_re.findall(base)
    print("原段落 run 数：", len(runs))

    bold_tpl = next((r for r in runs if "<w:b/>" in r), None)
    norm_tpl = next((r for r in runs if "<w:b/>" not in r), None)
    if not bold_tpl or not norm_tpl:
        raise SystemExit("未找到加粗/常规 run 模板")

    def make_run(tpl: str, text: str) -> str:
        body = re.sub(r"(<w:t[^>]*>)(.*?)(</w:t>)", lambda m: m.group(1) + esc(text) + m.group(3), tpl, count=1, flags=re.S)
        # 去掉多余 run，仅保留第一个 w:t
        parts = re.findall(r"<w:t[^>]*>.*?</w:t>", body, re.S)
        if len(parts) > 1:
            for extra in parts[1:]:
                body = body.replace(extra, "", 1)
        return body

    segments = [
        (bold_tpl, "缺陷定位与修复："),
        (norm_tpl, "依据上下文精确率 1.0 / 0.5 / 0.333 / 0.0 的梯度，定位检索函数中 len(w) > 1 恒为假的缺陷（接口始终返回 200，功能测试无法发现），修复后精确率 "),
        (bold_tpl, "0.26 → 0.94"),
        (norm_tpl, "、召回 "),
        (bold_tpl, "0.41 → 1.00"),
    ]
    new_runs = "".join(make_run(tpl, txt) for tpl, txt in segments)

    ppr = re.search(r"<w:pPr>.*?</w:pPr>", base, re.S).group(0)
    new_p = "<w:p>" + ppr + new_runs + "</w:p>"

    # 在每一处命中后插入新段落（文档含 mc:Fallback 副本，需同步）
    out = xml
    inserted = 0
    for m in sorted(targets, key=lambda x: x.start(), reverse=True):
        out = out[: m.end()] + new_p + out[m.end():]
        inserted += 1
    print("已插入段落数：", inserted)

    with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:
        for n in names:
            if n == "word/document.xml":
                zout.writestr(n, out.encode("utf-8"))
            else:
                zout.writestr(n, zin.read(n))

    print("已生成：", DST)


if __name__ == "__main__":
    main()
