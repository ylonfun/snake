"""临时工具：把一张很高的截图按高度切成几片，方便逐片查看（只读原图，另存切片）。

用法（项目根目录）：
    $env:SDL_VIDEODRIVER="dummy"; .venv\\Scripts\\python.exe _scratch\\split_png.py <png> <片高像素> <输出前缀>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame as pg  # noqa: E402


def main() -> int:
    source = Path(sys.argv[1])
    slice_h = int(sys.argv[2])
    prefix = Path(sys.argv[3])
    image = pg.image.load(str(source))
    width, height = image.get_size()
    print(f"source {width}x{height}")
    top = 0
    index = 0
    while top < height:
        bottom = min(height, top + slice_h)
        part = image.subsurface((0, top, width, bottom - top)).copy()
        target = f"{prefix}_{index}.png"
        pg.image.save(part, target)
        print(f"slice {index}: y {top}-{bottom} -> {target}")
        top = bottom
        index += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
