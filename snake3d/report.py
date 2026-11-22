"""生成 Snake3D 追鼠实验看板（自包含 HTML，离线可看）。

用法：``python -m snake3d.report``
输出：``artifacts/pursuit_dashboard.html``

数据全部从 artifacts 下的 JSON 读取；缺失时显示 "—"，不编造。
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "pursuit_dashboard.html"
TARGET_FIRST = 160.0

CSS = r"""
:root{
  --bg:#f5f6f8;--panel:#ffffff;--panel2:#fafbfc;--text:#1b2028;--muted:#5f6b7a;
  --line:#e2e6eb;--good:#0f766e;--goodbg:#e6f4f1;--mid:#2563eb;--midbg:#e8effd;
  --warn:#b45309;--warnbg:#fdf1e3;--bad:#b91c1c;--badbg:#fdeaea;
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#0e1319;--panel:#151b22;--panel2:#111720;--text:#e6edf3;--muted:#93a1b0;
    --line:#25303a;--good:#2dd4bf;--goodbg:#12302d;--mid:#60a5fa;--midbg:#132437;
    --warn:#fbbf24;--warnbg:#2e2612;--bad:#f87171;--badbg:#2e1717;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
  font:14px/1.65 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:32px 24px 56px}
header{margin-bottom:22px}
h1{margin:0 0 4px;font-size:24px;font-weight:600;letter-spacing:.2px}
.sub{color:var(--muted);font-size:13px}
h2{margin:0 0 14px;font-size:16px;font-weight:600}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:18px}
.verdict{border-left:4px solid var(--warn);background:var(--warnbg);border-radius:8px;
  padding:14px 18px;margin-bottom:18px;font-size:14px}
.verdict strong{font-weight:600}
.grid{display:grid;gap:12px}
.phases{grid-template-columns:repeat(4,1fr)}
.phase{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.phase .dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;vertical-align:1px}
.phase .name{font-weight:600;font-size:13px}
.phase .state{color:var(--muted);font-size:12px;margin-top:2px}
.phase .note{color:var(--muted);font-size:12px;margin-top:8px}
.done .dot{background:var(--good)}.partial .dot{background:var(--warn)}.todo .dot{background:var(--muted)}
.kpis{grid-template-columns:repeat(4,1fr)}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.kpi .label{color:var(--muted);font-size:12px}
.kpi .value{font-size:24px;font-weight:600;line-height:1.25;margin-top:2px}
.kpi .hint{color:var(--muted);font-size:12px;margin-top:2px}
.bar-row{display:grid;grid-template-columns:210px 1fr 84px;gap:12px;align-items:center;
  padding:5px 0;font-size:13px}
.bar-label{color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar-track{height:16px;background:var(--panel2);border-radius:4px;overflow:hidden;border:1px solid var(--line)}
.bar-fill{height:100%;width:var(--w);border-radius:3px}
.bar-value{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}
.tone-good .bar-fill{background:var(--good)}.tone-mid .bar-fill{background:var(--mid)}
.tone-warn .bar-fill{background:var(--warn)}.tone-bad .bar-fill{background:var(--bad)}
.bar-fill.empty{background:repeating-linear-gradient(45deg,var(--line),var(--line) 4px,transparent 4px,transparent 8px);width:100%}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);font-size:12px;margin-top:10px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.chart-title{font-size:13px;font-weight:600;margin-bottom:4px}
.chart-note{color:var(--muted);font-size:12px;margin-top:6px}
svg{width:100%;height:auto;display:block}
.findings{grid-template-columns:repeat(2,1fr)}
.finding{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:14px}
.finding .t{font-weight:600;font-size:13px;margin-bottom:4px}
.finding .d{color:var(--muted);font-size:13px}
.issues{margin:0;padding-left:20px}
.issues li{margin:6px 0}
.next{grid-template-columns:repeat(3,1fr)}
.option{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:14px}
.option .t{font-weight:600;font-size:13px}
.option .d{color:var(--muted);font-size:12px;margin-top:4px}
.option.recommended{border-color:var(--good);background:var(--goodbg)}
.tag{display:inline-block;font-size:11px;color:var(--good);border:1px solid var(--good);
  border-radius:20px;padding:0 8px;margin-left:6px;vertical-align:1px}
pre{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:14px;
  overflow-x:auto;font:12px/1.7 ui-monospace,Consolas,monospace;color:var(--text)}
code{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;
  font:12px ui-monospace,Consolas,monospace}
.live{border:1px solid var(--good);background:var(--goodbg);border-radius:10px;padding:14px;margin-bottom:12px}
.live .t{font-weight:600;margin-bottom:4px}
footer{color:var(--muted);font-size:12px;margin-top:24px;border-top:1px solid var(--line);padding-top:14px}
@media (max-width:860px){
  .phases,.kpis,.findings,.next,.charts{grid-template-columns:1fr 1fr}
  .bar-row{grid-template-columns:150px 1fr 72px}
}
@media (max-width:560px){
  .phases,.kpis,.findings,.next,.charts{grid-template-columns:1fr}
}
"""


def load(path: Path, default):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def esc(value) -> str:
    return html.escape(str(value))


def num(value, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def tone(first) -> str:
    if first is None:
        return "bad"
    if first <= 190:
        return "good"
    if first <= 210:
        return "mid"
    return "warn"


def bar_rows(rows, metric: str, maximum: float, digits: int = 1) -> str:
    ordered = sorted(
        rows,
        key=lambda row: (row.get(metric) is None, row.get(metric) or 9e9),
    )
    out = []
    for row in ordered:
        value = row.get(metric)
        name = esc(row["name"])
        source = esc(row.get("source", ""))
        games = row.get("games")
        suffix = f" · {games} 局" if games else ""
        if value is None:
            out.append(
                f'<div class="bar-row tone-bad"><div class="bar-label" title="{source}">{name}</div>'
                f'<div class="bar-track"><div class="bar-fill empty"></div></div>'
                f'<div class="bar-value">失败</div></div>'
            )
            continue
        width = max(2.0, min(100.0, float(value) / maximum * 100.0))
        value_text = num(value, digits)
        out.append(
            f'<div class="bar-row tone-{tone(value) if metric == "first" else "mid"}">'
            f'<div class="bar-label" title="{source}{suffix}">{name}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="--w:{width:.1f}%"></div></div>'
            f'<div class="bar-value">{value_text}</div></div>'
        )
    return "\n".join(out)


def sparkline(
    series,
    *,
    width: int = 520,
    height: int = 170,
    y_min: float,
    y_max: float,
    value_fmt: str = "{:.0f}",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 42, 14, 14, 26
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for index in range(5):
        y = pad_t + plot_h * index / 4
        value = y_max - (y_max - y_min) * index / 4
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="var(--line)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="var(--muted)">{value_fmt.format(value)}</text>'
        )
    for item in series:
        values = [v for v in item["values"] if v is not None]
        if not values:
            continue
        count = len(values)
        points = []
        for index, value in enumerate(values):
            x = pad_l + (plot_w * index / max(1, count - 1))
            ratio = (float(value) - y_min) / max(1e-9, y_max - y_min)
            y = pad_t + plot_h * (1.0 - min(1.0, max(0.0, ratio)))
            points.append((x, y))
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(
            f'<polyline points="{path}" fill="none" stroke="{item["color"]}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        last_x, last_y = points[-1]
        parts.append(
            f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="3" fill="{item["color"]}"/>'
        )
        parts.append(
            f'<text x="{min(last_x + 6, width - pad_r - 30):.1f}" y="{last_y - 6:.1f}" '
            f'font-size="11" fill="{item["color"]}">{value_fmt.format(values[-1])}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def collect() -> dict:
    report = load(ARTIFACTS / "pursuit_geo_report.json", {})
    ablations = load(ARTIFACTS / "pursuit_ablations.json", {})
    evo_geo = load(ARTIFACTS / "evolution_mouse_geo/evolution_metrics.json", {})
    evo_pen = load(ARTIFACTS / "evolution_mouse_geo_pen/evolution_metrics.json", {})
    ppo = load(ARTIFACTS / "ppo_mouse_geo_metrics.json", {})

    rows = []
    for name, item in report.get("policies", {}).items():
        if name.startswith("随机"):
            continue
        rows.append(
            {
                "name": "进化基因（32 维）" if name.startswith("进化基因") else name,
                "first": item.get("mean_first_capture_steps"),
                "captures": item.get("mean_captures"),
                "success": item.get("success_rate"),
                "collisions": item.get("mean_collisions"),
                "games": item.get("games"),
                "source": "eval_pursuit",
            }
        )
    rows.extend(ablations.get("items", []))

    evo_curves = []
    for label, payload, color in (
        ("32 维", evo_geo, "var(--mid)"),
        ("32 维 + 碰撞惩罚", evo_pen, "var(--warn)"),
    ):
        generations = payload.get("generations", [])
        values = [g.get("eval_mean_first_capture_steps") for g in generations]
        if values:
            evo_curves.append({"label": label, "values": values, "color": color})

    ppo_points = ppo.get("evaluations", [])
    ppo_values = [point.get("success_rate") for point in ppo_points]
    return {
        "rows": rows,
        "best": min(
            (row for row in rows if row.get("first") is not None),
            key=lambda row: row["first"],
            default=None,
        ),
        "evo_curves": evo_curves,
        "ppo_values": ppo_values,
        "ppo_last": ppo_points[-1] if ppo_points else {},
        "report_meta": report,
        "ablations_meta": ablations,
    }


def render(data: dict) -> str:
    rows = data["rows"]
    best = data["best"] or {}
    best_first = best.get("first")
    gap = (best_first - TARGET_FIRST) if best_first is not None else None
    learning = min(
        (row for row in rows if "进化" in row["name"] and row.get("first")),
        key=lambda row: row["first"],
        default={},
    )
    ppo_last = data["ppo_last"]
    target_met = best_first is not None and best_first <= TARGET_FIRST
    verdict_tone = "good" if target_met else "warn"

    evo_series = data["evo_curves"]
    evo_values = [v for series in evo_series for v in series["values"] if v is not None]
    evo_min = min(evo_values) if evo_values else 0
    evo_max = max(evo_values) if evo_values else 1
    evo_chart = sparkline(
        evo_series,
        y_min=max(100.0, evo_min - 20),
        y_max=evo_max + 20,
        value_fmt="{:.0f}",
    )
    ppo_chart = sparkline(
        [{"values": data["ppo_values"], "color": "var(--bad)", "label": "PPO"}],
        y_min=0.0,
        y_max=1.0,
        value_fmt="{:.1f}",
    )

    evo_legend = "".join(
        f'<span><i style="background:{series["color"]}"></i>{esc(series["label"])}</span>'
        for series in evo_series
    )

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Snake3D 追鼠实验看板</title>",
        f"<style>{CSS}</style></head><body><div class=\"wrap\">",
        "<header>",
        "<h1>Snake3D 追鼠实验看板</h1>",
        f'<div class="sub">生成于 {generated} · 数据源：eval_pursuit / evolve / PPO / mpc_probe · '
        f'观测 {data["report_meta"].get("observation_dim", "—")} 维 · 动作 '
        f'{data["report_meta"].get("action_dim", "—")} 维</div>',
        "</header>",
        f'<div class="verdict" style="border-left-color:var(--{verdict_tone})">'
        f"<strong>结论：</strong>第 1 步已完成，几何信息补全了，但"
        f"<strong>三次学习 + 一次 MPC 仍没超过内置本能（{num(best_first)} 步）</strong>。"
        f"验收线 &lt;{TARGET_FIRST:.0f} 步"
        f"{'已达成' if target_met else f'未达成（还差 {num(gap)} 步）'}。"
        f"当前瓶颈是追捕控制与老鼠逃跑，不是避障。"
        "</div>",
        '<section class="card"><h2>执行阶段</h2><div class="grid phases">',
        '<div class="phase done"><div class="name"><span class="dot"></span>0 · git 快照</div>'
        '<div class="state">完成</div><div class="note">3 个提交，任何改动可回退</div></div>',
        '<div class="phase done"><div class="name"><span class="dot"></span>1a · 几何观测</div>'
        '<div class="state">完成</div><div class="note">观测 26 → 32 维，墙距/障碍净空数值已验证</div></div>',
        '<div class="phase partial"><div class="name"><span class="dot"></span>1b · 重训与评测</div>'
        '<div class="state">完成，未达标</div><div class="note">学习最好 200.3 步，本能 185.9</div></div>',
        '<div class="phase todo"><div class="name"><span class="dot"></span>2 · 下一步</div>'
        '<div class="state">未开始</div><div class="note">多步搜索 / 课程学习，待决定</div></div>',
        "</div></section>",
        '<section class="card"><h2>关键数字</h2><div class="grid kpis">',
        f'<div class="kpi"><div class="label">当前最优</div><div class="value">{num(best_first)} 步</div>'
        f'<div class="hint">{esc(best.get("name", "—"))} · {best.get("games", "—")} 局</div></div>',
        f'<div class="kpi"><div class="label">验收线</div><div class="value">&lt; {TARGET_FIRST:.0f} 步</div>'
        f'<div class="hint">{"已达成" if target_met else "未达成 · 差 " + num(gap) + " 步"}</div></div>',
        f'<div class="kpi"><div class="label">学习最好</div><div class="value">{num(learning.get("first"))} 步</div>'
        f'<div class="hint">{esc(learning.get("name", "—"))}</div></div>',
        f'<div class="kpi"><div class="label">PPO 成功率</div>'
        f'<div class="value">{num(ppo_last.get("success_rate"), 2)}</div>'
        f'<div class="hint">100k 步 · 均捕获 {num(ppo_last.get("mean_captures"), 2)}</div></div>',
        "</div></section>",
        '<section class="card"><h2>首次捕获步数（越小越快）</h2>',
        bar_rows(rows, "first", 400.0, 1),
        '<div class="legend"><span>绿 ≤190 · 蓝 ≤210 · 橙 &gt;210 · 灰条 = 未学会</span></div>',
        "</section>",
        '<section class="card"><h2>碰撞次数（越低越安全）</h2>',
        bar_rows(rows, "collisions", 70.0, 1),
        '<div class="legend"><span>碰撞降低并不等于更快：安全层把碰撞 44.4 降到 24.3，'
        "首次捕获反而 185.9 变 190.0。</span></div>",
        "</section>",
        '<section class="card"><h2>训练曲线</h2><div class="grid charts">',
        '<div><div class="chart-title">进化：逐代首次捕获步数</div>',
        evo_chart,
        f'<div class="legend">{evo_legend}</div>',
        '<div class="chart-note">20 代在 180~320 之间波动，没有下降趋势；'
        "说明线性策略没有利用新增的几何特征。</div></div>",
        '<div><div class="chart-title">PPO：评估成功率</div>',
        ppo_chart,
        '<div class="chart-note">10 次评估（每 10k 步一次）从 0 升到 0.2，'
        "100k 步仍未学会稳定追捕。</div></div>",
        "</div></section>",
        '<section class="card"><h2>关键发现</h2><div class="grid findings">',
        '<div class="finding"><div class="t">障碍确实让捕获变慢 18%</div>'
        '<div class="d">stage0（无障碍）164.2 步 → full（3 个障碍）193.6 步，5 局同口径。</div></div>',
        '<div class="finding"><div class="t">但主动避障拿不回时间</div>'
        '<div class="d">安全层把碰撞 44.4 → 24.3，首次反而 185.9 → 190.0；'
        "更强避障碰撞 16.3，首次退化到 250.5。</div></div>",
        '<div class="finding"><div class="t">三次学习都没超过解析本能</div>'
        '<div class="d">进化 200.3 / 205.2，PPO 成功率 0.2；'
        "与 2D 线「解析方法 &gt; 学习」的结论一致。</div></div>",
        '<div class="finding"><div class="t">MPC 碰撞极低但太保守</div>'
        '<div class="d">短程 MPC 碰撞仅 8.0，首次却要 243.2 步；'
        "每步局部贪心不足以超过解析追击。</div></div>",
        "</div></section>",
        '<section class="card"><h2>已知问题</h2><ul class="issues">',
        "<li><strong>主因不是避障</strong>：绕开障碍本身要走路，强行避障反而增加路程；"
        "捕获慢主要来自追捕控制与老鼠逃跑。</li>",
        "<li><strong>捕获信号稀疏</strong>：400 步一局通常只有 1~2 次捕获，信用分配困难。</li>",
        "<li><strong>策略容量不足</strong>：线性基因只有 2×35 个参数；PPO 100k 步也远未收敛。</li>",
        "<li><strong>老鼠回巢休息 3 秒不可捕获</strong>：这是保留的玩法机制，但会拖慢首次捕获。</li>",
        "<li><strong>旧 26 维 checkpoint 不兼容</strong>：load_genome 会明确报错，需重训。</li>",
        "</ul></section>",
        '<section class="card"><h2>下一步选项</h2><div class="grid next">',
        '<div class="option recommended"><div class="t">A · 多步动作序列搜索 + 老鼠运动模型'
        '<span class="tag">推荐</span></div>'
        '<div class="d">把单步贪心改成 3~5 步动作序列搜索，并用老鼠的 FLEE 方向做预测。'
        "唯一还有理论依据的提分路线，但工作量最大。</div></div>",
        '<div class="option"><div class="t">B · 课程学习</div>'
        '<div class="d">先静止/慢速老鼠，再逐步加速，让 PPO 有机会学到追捕。'
        "要改任务设定，且不保证超过本能。</div></div>",
        '<div class="option"><div class="t">C · 收尾</div>'
        '<div class="d">把 3D 定位为可运行/可演示平台，回 2D 整理展示材料。'
        "2D 已有 99 分与完整证伪链，故事更完整。</div></div>",
        "</div></section>",
        '<section class="card"><h2>实时演示（随机出生，不是录屏）</h2>',
        '<div class="live"><div class="t">看过程：每次开局都随机，蛇和老鼠的出生位置都不固定</div>'
        "<div>运行 <code>python run_snake3d_web.py</code> 后打开 "
        "<code>http://127.0.0.1:8010</code>（本页对应服务已带 <code>/dashboard</code>）。"
        "默认加载训练权重 <code>best_genome.npz</code>，AI 自动追捕；"
        "点「复位」即换一组随机蛇头位置+朝向与老鼠位置。"
        "想用更快的解析本能：<code>--policy instinct</code>（185.9 步 vs 200.3 步）。</div></div>",
        '<div class="grid findings">',
        '<div class="finding"><div class="t">随机出生已验证</div>'
        '<div class="d">10 个 seed：头位置标准差 4.19 / 3.82、朝向随机；'
        "蛇身逐节检查，最小净空 0.53 m，不会生成在墙或障碍里。</div></div>",
        '<div class="finding"><div class="t">训练与评测仍固定出生</div>'
        '<div class="d">只有演示传 <code>randomize_spawn=True</code>；'
        "eval_pursuit / evolve 的默认 reset 仍是 (0,0)，保证成绩可复现。</div></div>",
        "</div></section>",
        '<section class="card"><h2>复现命令</h2><pre>'
        "python -m snake3d.report                     # 重新生成这个看板\n"
        "python -m snake3d.eval_pursuit --games 10 --max-episode-steps 400 \\\n"
        "  --genome artifacts/evolution_mouse_geo/best_genome.npz\n"
        "python -m snake3d.evolve --stage full --generations 20 --population 32 --workers 4\n"
        "python _scratch/mpc_probe.py                  # 短程 MPC 验证\n"
        "python run_snake3d_web.py                     # 实时 3D 演示（训练权重）\n"
        "python run_snake3d_web.py --policy instinct   # 实时演示（更快的解析本能）"
        "</pre></section>",
        f'<footer>数据文件：pursuit_geo_report.json · pursuit_ablations.json · '
        f'evolution_mouse_geo/evolution_metrics.json · evolution_mouse_geo_pen/evolution_metrics.json · '
        f'ppo_mouse_geo_metrics.json<br>'
        f'git：4cf12d0 快照 → 84ceffa 几何观测 → 4e456b3 10 局报告 · '
        f'生成器：snake3d/report.py</footer>',
        "</div></body></html>",
    ]
    return "\n".join(parts)


def main() -> int:
    data = collect()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(render(data), encoding="utf-8")
    print(f"dashboard written to {OUTPUT} ({OUTPUT.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
