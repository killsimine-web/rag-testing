# -*- coding: utf-8 -*-
"""移除简历模板页脚的水印图片。"""
import re
import zipfile
from pathlib import Path

DESKTOP = Path(r"c:\Users\killsime\Desktop\王欣语-简历.docx")
V2 = Path(r"d:\MyProject\王欣语-简历-v2.docx")
DST = Path(r"d:\MyProject\王欣语-简历-v3.docx")

SRC = DESKTOP
with zipfile.ZipFile(SRC) as z:
    doc = z.read("word/document.xml").decode("utf-8")
    if "缺陷定位与修复" not in doc and V2.exists():
        with zipfile.ZipFile(V2) as z2:
            if "缺陷定位与修复" in z2.read("word/document.xml").decode("utf-8"):
                SRC = V2
print("使用的源文件：", SRC)

RUN_RE = re.compile(r"<w:r\b[^>]*>(?:(?!</w:r>).)*?</w:r>", re.S)


def strip_watermark(xml: str) -> tuple[str, int]:
    removed = 0
    out = []
    pos = 0
    for m in RUN_RE.finditer(xml):
        seg = m.group(0)
        if "<w:drawing>" in seg and "Watermark" in seg:
            out.append(xml[pos:m.start()])
            pos = m.end()
            removed += 1
    out.append(xml[pos:])
    return "".join(out), removed


with zipfile.ZipFile(SRC) as z:
    names = z.namelist()
    parts = {n: z.read(n) for n in names}

total = 0
for n in names:
    if re.match(r"word/(footer|header)\d*\.xml$", n):
        xml = parts[n].decode("utf-8")
        new_xml, cnt = strip_watermark(xml)
        if cnt:
            parts[n] = new_xml.encode("utf-8")
            total += cnt
            print(f"  {n}: 移除 {cnt} 处水印")

# 正文中也可能存在水印对象
xml = parts["word/document.xml"].decode("utf-8")
new_xml, cnt = strip_watermark(xml)
if cnt:
    parts["word/document.xml"] = new_xml.encode("utf-8")
    total += cnt
    print(f"  word/document.xml: 移除 {cnt} 处水印")

print("合计移除：", total)

with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:
    for n in names:
        zout.writestr(n, parts[n])

# 校验
with zipfile.ZipFile(DST) as z:
    left = sum(
        z.read(n).decode("utf-8", errors="ignore").count("Watermark")
        for n in z.namelist()
        if n.endswith(".xml")
    )
    has_bullet = "缺陷定位与修复" in z.read("word/document.xml").decode("utf-8")
print("残留 Watermark 标记：", left, "| 缺陷条仍在：", has_bullet)
print("已生成：", DST)
