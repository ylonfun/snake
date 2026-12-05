"""看板 HTML 的结构检查：标签是否配对、必需的区块是否都在、有没有「—」以外的占位残留。

用法（项目根目录）：
    .venv\\Scripts\\python.exe _scratch\\check_dashboard.py
"""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "artifacts" / "pursuit_dashboard.html"
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
        "param", "source", "track", "wbr", "circle", "line", "path", "polyline", "rect"}


class Balance(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.headings: list[str] = []
        self._in_heading = False

    def handle_starttag(self, tag, attrs):
        if tag in ("h1", "h2"):
            self._in_heading = True
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"</{tag}> 对不上，当前栈顶是 {self.stack[-1] if self.stack else '空'}")
        else:
            self.stack.pop()

    def handle_data(self, data):
        if self._in_heading and data.strip():
            self.headings.append(data.strip())

    def handle_startendtag(self, tag, attrs):
        pass


def main() -> int:
    text = PAGE.read_text(encoding="utf-8")
    parser = Balance()
    parser.feed(text)
    parser.close()
    ok = True
    if parser.errors:
        ok = False
        print("标签配对问题：")
        for error in parser.errors[:10]:
            print("  ", error)
    if parser.stack:
        ok = False
        print("没有闭合的标签：", parser.stack[:10])
    print(f"文件 {PAGE.stat().st_size / 1024:.1f} KB，标签配对{'正常' if ok else '有问题'}")
    print("小节：", " | ".join(dict.fromkeys(parser.headings)))
    for name in ("id=\"selected", "class=\"kpis\"", "<svg", "catmouse_generalization"):
        print(f"  含 {name}: {name in text}")
    # 两个大括号或 None / nan 之类的字符串混进页面，说明格式化出了错。
    for pattern in (r"\bNone\b", r"\bnan\b", r"\{[a-z_]+\}", r"%"):
        hits = [text[max(0, m.start() - 30): m.end() + 30].replace("\n", " ")
                for m in re.finditer(pattern, text)]
        if pattern == r"%":
            continue  # 百分号是正常内容
        if hits:
            ok = False
            print(f"可疑片段 {pattern}: {hits[:3]}")
    print("ALL OK" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
