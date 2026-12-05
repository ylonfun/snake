"""逐项比较两份评测 JSON，打印所有不一致的路径与数值（核对「并行 = 串行」用，只读）。

用法（项目根目录）：
    .venv\\Scripts\\python.exe _scratch\\compare_json.py A.json B.json [--tol 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def walk(prefix: str, left: Any, right: Any, tol: float, out: list[str]) -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                out.append(f"{prefix}/{key}: 只在{'右' if key not in left else '左'}边")
                continue
            walk(f"{prefix}/{key}", left[key], right[key], tol, out)
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            out.append(f"{prefix}: 长度 {len(left)} vs {len(right)}")
        for index, (a, b) in enumerate(zip(left, right)):
            walk(f"{prefix}[{index}]", a, b, tol, out)
    elif isinstance(left, bool) or isinstance(right, bool) or left is None or right is None:
        if left != right:
            out.append(f"{prefix}: {left!r} vs {right!r}")
    elif isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if left != right and abs(float(left) - float(right)) > tol:
            out.append(f"{prefix}: {left!r} vs {right!r}  (差 {float(left) - float(right):.3e})")
    elif left != right:
        out.append(f"{prefix}: {left!r} vs {right!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--tol", type=float, default=0.0)
    parser.add_argument("--max", type=int, default=60, help="最多打印多少条差异")
    args = parser.parse_args(argv)
    left = json.loads(args.left.read_text(encoding="utf-8"))
    right = json.loads(args.right.read_text(encoding="utf-8"))
    out: list[str] = []
    walk("", left, right, args.tol, out)
    if not out:
        print("完全一致")
        return 0
    print(f"共 {len(out)} 处不一致：")
    for line in out[: args.max]:
        print("  " + line)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
