"""生成等比例尺寸直观图：所有条带按同一厘米比例尺绘制，附常见参照物。

输出 artifacts/尺寸直观图.png。纯 pygame 绘制，无头可跑。
"""
import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pygame as pg

PX_PER_CM = 14          # 比例尺：1 cm = 14 px
ORIGIN_X = 250           # 条带起点
W, H = 1180, 860

BG = (246, 247, 249)
INK = (28, 33, 42)
MUTED = (104, 114, 128)
RULER = (70, 80, 96)
GREEN = (28, 128, 74)
ORANGE = (214, 128, 28)
BROWN = (150, 96, 48)
RED = (204, 64, 64)
BLUE = (64, 110, 200)
GRAY = (150, 156, 166)


def font(size, bold=False):
    return pg.font.SysFont("microsoftyahei,simhei,arial", size, bold=bold)


def main():
    pg.init()
    surf = pg.Surface((W, H))
    surf.fill(BG)
    f_s, f_m, f_b = font(15), font(18), font(24, True)

    surf.blit(f_b.render("尺寸直观图（所有色块按真实比例，1 cm = 14 px）", True, INK), (24, 18))
    surf.blit(f_s.render("场地为 16 m × 16 m = 1600 cm；下图只画 0–50 cm 的一段", True, MUTED), (24, 52))

    # ---- 厘米标尺（0–50 cm）----
    ruler_y = 96
    pg.draw.line(surf, RULER, (ORIGIN_X, ruler_y), (ORIGIN_X + 50 * PX_PER_CM, ruler_y), 2)
    for cm in range(0, 51, 5):
        x = ORIGIN_X + cm * PX_PER_CM
        pg.draw.line(surf, RULER, (x, ruler_y - 7), (x, ruler_y + 7), 2)
        surf.blit(f_s.render(str(cm), True, MUTED), (x - 8, ruler_y + 10))
    surf.blit(f_m.render("厘米标尺", True, INK), (24, ruler_y - 12))

    # ---- 等比例条带：(标签, 宽度cm, 颜色, 参照物说明) ----
    rows = [
        ("一元硬币（参照）", 2.5, GRAY, "直径 2.5 cm"),
        ("真实老鼠（参照）", 8.0, GRAY, "体长约 8 cm"),
        ("新老鼠（方案）", 16.0, BROWN, "直径 16 cm ≈ 大屏手机长度（16 cm）"),
        ("鼠道缝宽（方案）", 20.0, ORANGE, "20 cm ≈ A4 纸短边（21 cm）"),
        ("猫身宽（方案）", 24.0, GREEN, "24 cm ≈ 篮球直径（24 cm）/ 14 寸笔记本宽"),
        ("现在的老鼠（待改）", 44.0, RED, "44 cm，比篮球还大一圈，明显不合理"),
    ]
    y = 168
    bar_h = 34
    for label, cm_w, color, note in rows:
        bw = round(cm_w * PX_PER_CM)
        surf.blit(f_m.render(label, True, INK), (24, y + 6))
        pg.draw.rect(surf, color, (ORIGIN_X, y, bw, bar_h), border_radius=5)
        pg.draw.rect(surf, INK, (ORIGIN_X, y, bw, bar_h), 1, border_radius=5)
        surf.blit(f_s.render(f"{cm_w:g} cm", True, INK), (ORIGIN_X + bw + 10, y + 2))
        surf.blit(f_s.render(note, True, MUTED), (ORIGIN_X + bw + 10, y + 19))
        y += 58

    # ---- 右下角：场地与巢穴的迷你示意（16 m 场地缩成 300 px）----
    map_x, map_y, map_px = 830, 530, 300
    surf.blit(f_s.render("16 m × 16 m 场地；棕圆 = 巢穴（半径 0.8 m）", True, MUTED),
              (map_x - 10, map_y - 26))
    pg.draw.rect(surf, (228, 234, 226), (map_x, map_y, map_px, map_px), border_radius=6)
    pg.draw.rect(surf, INK, (map_x, map_y, map_px, map_px), 2, border_radius=6)
    # 巢穴半径 0.8 m，按场地比例 1 m = 18.75 px
    nr = round(0.8 * map_px / 16)
    nx, ny = map_x + map_px - nr - 6, map_y + 6
    pg.draw.circle(surf, (216, 178, 138), (nx, ny), nr)
    pg.draw.circle(surf, INK, (nx, ny), nr, 2)
    surf.blit(f_s.render("猫身宽 24 cm ≈ 场地边长的 1.5%", True, MUTED),
              (map_x - 10, map_y + map_px + 8))

    out = os.path.join(ROOT, "artifacts", "尺寸直观图.png")
    pg.image.save(surf, out)
    print("saved:", out)


if __name__ == "__main__":
    main()
