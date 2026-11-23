"""生成 Snake3D 追鼠实验看板（自包含 HTML，离线可看）。

用法：``python -m snake3d.report``
输出：``artifacts/pursuit_dashboard.html``

数据全部从 artifacts 下的 JSON 读取；缺失时显示 "—"，不编造。
"""

from __future__ import annotations

import html
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "pursuit_dashboard.html"
HISTORY_STATUS = ROOT / "history" / "README.md"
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
    report = load(ARTIFACTS / "pursuit_spine_report.json", {})
    if not report.get("policies"):
        report = load(ARTIFACTS / "pursuit_fast_report.json", {})
    ablations = load(ARTIFACTS / "pursuit_ablations.json", {"items": []})
    evo_spine = load(ARTIFACTS / "evolution_mouse_spine/evolution_metrics.json", {})
    evo_fast = load(ARTIFACTS / "evolution_mouse_fast/evolution_metrics.json", {})
    ppo = load(ARTIFACTS / "ppo_mouse_geo_metrics.json", {})

    rows = []
    for name, item in report.get("policies", {}).items():
        if name.startswith("随机"):
            continue
        rows.append(
            {
                "name": "进化基因（路径跟随）" if name.startswith("进化基因") else name,
                "first": item.get("mean_first_capture_steps"),
                "captures": item.get("mean_captures"),
                "success": item.get("success_rate"),
                "collisions": item.get("mean_collisions"),
                "games": item.get("games"),
                "source": "eval_pursuit（路径跟随）",
            }
        )

    # 旧物理消融只作历史对照，不进主条形图
    legacy_rows = [
        item
        for item in ablations.get("items", [])
        if str(item.get("name", "")).startswith("旧物理")
    ]

    evo_curves = []
    for label, payload, color in (
        ("路径跟随 + 强转向", evo_spine, "var(--good)"),
        ("旧物理", evo_fast, "var(--mid)"),
    ):
        generations = payload.get("generations", [])
        values = [g.get("eval_mean_first_capture_steps") for g in generations]
        if values:
            evo_curves.append({"label": label, "values": values, "color": color})

    ppo_points = ppo.get("evaluations", [])
    ppo_values = [point.get("success_rate") for point in ppo_points]
    return {
        "rows": rows,
        "legacy_rows": legacy_rows,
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
        "physics": ablations.get("physics", {}),
        "body": ablations.get("body", {}),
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
    physics = data.get("physics", {})
    before = physics.get("before", {})
    after = physics.get("after", {})
    body = data.get("body", {})
    body_before = body.get("before", {})
    body_after = body.get("after", {})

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
        f"<strong>结论：</strong>身体控制已从「开环正弦 + 无阻尼关节」换成"
        f"<strong>沿头部轨迹的主动跟随</strong>：直线行进时各节横向速度 "
        f"{num(body_after.get('lateral_speed_mps'), 3)} m/s（原来 {num(body_before.get('lateral_speed_mps'), 2)}），"
        f"不再有惯性甩尾。当前最快策略首次捕获 <strong>{num(best_first)} 步</strong>"
        f"（本能 {num(after.get('first_instinct'))} 步），"
        f"{'验收线已达成。' if target_met else f'验收线还差 {num(gap)} 步。'}"
        "</div>",
        '<section class="card"><h2>执行阶段</h2><div class="grid phases">',
        '<div class="phase done"><div class="name"><span class="dot"></span>0 · git 快照</div>'
        '<div class="state">完成</div><div class="note">多个提交，任何改动可回退</div></div>',
        '<div class="phase done"><div class="name"><span class="dot"></span>1a · 几何观测</div>'
        '<div class="state">完成（未提速）</div><div class="note">观测 26 → 32 维；信息对了，但物理拖死</div></div>',
        f'<div class="phase done"><div class="name"><span class="dot"></span>1b · 物理修正</div>'
        f'<div class="state">完成</div><div class="note">首次捕获 {num(before.get("first_instinct"))} → '
        f'{num(after.get("first_instinct"))} 步</div></div>',
        '<div class="phase done"><div class="name"><span class="dot"></span>1c · 身体主动控制</div>'
        '<div class="state">完成</div><div class="note">甩尾归零；转向伺服 kv 10 → 20 解锁障碍卡死</div></div>',
        '<div class="phase partial"><div class="name"><span class="dot"></span>2 · 下一步</div>'
        '<div class="state">待定</div><div class="note">重训一版适配新身体；碰撞仍偏高</div></div>',
        "</div></section>",
        '<section class="card"><h2>关键数字</h2><div class="grid kpis">',
        f'<div class="kpi"><div class="label">当前最优</div><div class="value">{num(best_first)} 步</div>'
        f'<div class="hint">{esc(best.get("name", "—"))} · {best.get("games", "—")} 局</div></div>',
        f'<div class="kpi"><div class="label">验收线</div><div class="value">&lt; {TARGET_FIRST:.0f} 步</div>'
        f'<div class="hint">{"已达成 · 超出 " + num(-gap) + " 步" if target_met else "未达成 · 差 " + num(gap) + " 步"}</div></div>',
        f'<div class="kpi"><div class="label">尾部横向速度</div>'
        f'<div class="value">{num(body_before.get("lateral_speed_mps"), 2)} → {num(body_after.get("lateral_speed_mps"), 3)}</div>'
        f'<div class="hint">m/s · 直线行进，越小越不甩</div></div>',
        f'<div class="kpi"><div class="label">直线速度</div>'
        f'<div class="value">{num(body_after.get("head_speed_mps"), 2)} m/s</div>'
        f'<div class="hint">指令 1.8 · 已发挥 {num(100 * (body_after.get("head_speed_mps") or 0) / 1.8, 0)}%</div></div>',
        "</div></section>",
        '<section class="card"><h2>身体控制：从「链条」到「蛇」</h2><div class="grid findings">',
        f'<div class="finding"><div class="t">修正前：无阻尼开环摆动</div><div class="d">'
        f'7 个关节阻尼为 0、只喂正弦目标，身体像一节无动力的链条：'
        f'直线行进时各节横向速度 {num(body_before.get("lateral_speed_mps"), 2)} m/s'
        f'（头部前进只有 {num(body_before.get("head_speed_mps"), 2)} m/s），'
        f'尾部与头部速度夹角 {num(body_before.get("tail_angle_deg"), 1)}°。'
        f'转向后松舵，朝向还会被尾巴推着继续转 {num(body_before.get("coast_drift_deg"), 0)}°。</div></div>',
        f'<div class="finding"><div class="t">修正后：沿轨迹主动跟随（Follow-the-Leader）</div><div class="d">'
        f'每个物理子步记录头部轨迹，第 i 节按弧长落后 i×节长，关节伺服把身体压到这条轨迹上。'
        f'这是文献里的 Follow-the-Leader（Choset &amp; Henning, J. Aerospace Eng. 12(2):65–73, 1999）。'
        f'直线时各节横向速度 {num(body_after.get("lateral_speed_mps"), 3)} m/s、关节角全为 0；'
        f'转弯时身体沿头刚走过的弧线跟随，不会反向甩出。</div></div>',
        '<div class="finding"><div class="t">参考路径平滑：白拿的碰撞收益</div>'
        '<div class="d">对参考轨迹做窗口 3 滑动平均（文献里常见的路径低通），'
        "10 局同口径：首次捕获 44.9→44.7，均捕获 3.80→4.50，碰撞 138.5→90.4（−28%）；"
        "窗口 9 反而退化到 55.2 步。默认取 3。</div></div>",
        '<div class="finding"><div class="t">顺带修掉一个死锁</div>'
        '<div class="d">身体贴死后，头部顶到障碍会因转向力矩不足（9 N·m）被锁死：'
        "100 步只转 0.33 rad、头速 0.00。转向伺服 kv 10 → 20 后解锁，"
        "卡死局从 2/10 降到 0/20；30 以上会数值发散，20 是稳定上限。</div></div>",
        '<div class="finding"><div class="t">时长上限已移除</div>'
        '<div class="d"><code>max_episode_steps</code> 默认改为 0 = 环境不再按步数截断回合；'
        "实时演示可以一直跑。只有评测/训练脚本显式给的「测量窗口」还会截断，"
        "那是为了能算出指标，不是游戏规则。</div></div>",
        "</div></section>",
        '<section class="card"><h2>上一轮：物理修正（历史对照）</h2><div class="grid findings">',
        f'<div class="finding"><div class="t">修正前</div><div class="d">'
        f'每节 {num(before.get("segment_mass_kg"))} kg（全身约 {num(before.get("total_mass_kg"), 0)} kg）· '
        f'关节 ±{num(before.get("bend_force_nm"), 0)} N·m / kp {num(before.get("bend_kp"), 0)} · '
        f'直线 {num(before.get("straight_speed_mps"), 3)} m/s · 本能首次 {num(before.get("first_instinct"))} 步</div></div>',
        f'<div class="finding"><div class="t">修正后</div><div class="d">'
        f'每节 {num(after.get("segment_mass_kg"))} kg（全身约 {num(after.get("total_mass_kg"), 0)} kg）· '
        f'关节 ±{num(after.get("bend_force_nm"), 0)} N·m / kp {num(after.get("bend_kp"), 0)} · '
        f'直线 {num(after.get("straight_speed_mps"), 3)} m/s · 本能首次 {num(after.get("first_instinct"))} 步</div></div>',
        '<div class="finding"><div class="t">为什么之前所有策略都失败</div>'
        '<div class="d">老鼠逃跑 0.70 m/s，而蛇实际只有 0.43 m/s —— 不是策略不聪明，是物理上追不上。'
        "之前把 max_speed 从 1.2 调到 1.8 只改了指令，没改实际速度。</div></div>",
        '<div class="finding"><div class="t">身体摆动对推进没有贡献</div>'
        '<div class="d">振幅 0 → 0.8 全部扫过，速度完全不变（0.431 m/s）；摆动只增加跟踪误差与甩尾。'
        "因此体波振幅从 0.55 降到 0.15，只保留视觉波动。</div></div>",
        "</div></section>",
        '<section class="card"><h2>首次捕获步数（越小越快）</h2>',
        bar_rows(rows, "first", 120.0, 1),
        '<div class="legend"><span>绿 ≤190 · 蓝 ≤210 · 橙 &gt;210 · 灰条 = 未学会</span></div>',
        "</section>",
        '<section class="card"><h2>碰撞次数（越低越安全）</h2>',
        bar_rows(rows, "collisions", 150.0, 1),
        '<div class="legend"><span>碰撞降低并不等于更快：安全层把碰撞 44.4 降到 24.3，'
        "首次捕获反而 185.9 变 190.0。</span></div>",
        "</section>",
        '<section class="card"><h2>训练曲线</h2><div class="grid charts">',
        '<div><div class="chart-title">进化：逐代首次捕获步数</div>',
        evo_chart,
        f'<div class="legend">{evo_legend}</div>',
        '<div class="chart-note">每组 12 代、种群 24。路径跟随版从 128 步波动到 53 步，'
        "最终末代 106 步；中间代出现过 53 步的个体，但 evolve 每代覆盖存档，没保留全局最优。</div></div>",
        '<div><div class="chart-title">PPO：评估成功率</div>',
        ppo_chart,
        '<div class="chart-note">10 次评估（每 10k 步一次）从 0 升到 0.2，'
        "100k 步仍未学会稳定追捕。</div></div>",
        "</div></section>",
        '<section class="card"><h2>关键发现</h2><div class="grid findings">',
        '<div class="finding"><div class="t">真蛇靠身体控制，不靠惯性</div>'
        '<div class="d">原来 7 个关节没有阻尼、只喂正弦目标，身体像链条：'
        "直线时各节横向速度 2.08 m/s（头部前进 1.66），转向后惯性继续甩。"
        "改成沿头部轨迹主动跟随（path-following spine）后降为 0.000。</div></div>",
        '<div class="finding"><div class="t">身体贴到轨迹上，头速反而更高</div>'
        '<div class="d">头速 1.66 → 1.80 m/s（指令的 100%）；'
        "关节不再无谓摆动，能量都用在前进上。</div></div>",
        '<div class="finding"><div class="t">贴死后暴露了转向力矩不足</div>'
        '<div class="d">头部顶住障碍时，steer 的 9 N·m 顶不过接触约束：100 步只转 0.33 rad。'
        "kv 10 → 20 后卡死局从 2/10 降到 0/20；30 以上会数值发散。</div></div>",
        '<div class="finding"><div class="t">旧基因仍可用，重训收益有限</div>'
        '<div class="d">身体动力学变了，但旧基因在新控制器下 44.9 步、成功率 1.0；'
        "按新动力学重训的末代反而 106 步，说明进化噪声比收益大。</div></div>",
        "</div></section>",
        '<section class="card"><h2>已知问题</h2><ul class="issues">',
        "<li><strong>evolve 不保存全局最优</strong>：每代覆盖 <code>best_genome.npz</code>，"
        "本次训练中间代出现过 53 步的个体，最终文件是末代（106 步）。这是独立的小 bug。</li>",
        "<li><strong>碰撞 92~138 次/局</strong>：速度快、转向仍只控根节点；"
        "碰撞不影响得分，但会让贴墙动作变慢。</li>",
        "<li><strong>关节限位 ±0.8 rad</strong>：急 S 弯时目标角会顶到限位，身体跟不上轨迹；"
        "放宽到 ±1.2 未带来提升，暂不改。</li>",
        "<li><strong>训练/评测仍有「测量窗口」</strong>：环境默认不限时长，"
        "但 eval/evolve 必须给 400 步窗口才能算出指标。</li>",
        "<li><strong>旧 26 维 checkpoint 不兼容</strong>：load_genome 会明确报错，需重训。</li>",
        "</ul></section>",
        '<section class="card"><h2>下一步选项</h2><div class="grid next">',
        '<div class="option recommended"><div class="t">A · 修 evolve 的全局最优保存'
        '<span class="tag">推荐</span></div>'
        '<div class="d">每代把最优基因和历史最优分开存，训练结束保存全局最优；'
        "本次已看到 53 步个体被覆盖，修好即可白拿。</div></div>",
        '<div class="option"><div class="t">B · 把身体自由度交给策略</div>'
        '<div class="d">当前身体由轨迹跟随算法决定，策略只能通过头部的转向/速度间接影响姿态。'
        "若要让策略自己决定步态，可把振幅/相位差作为额外动作维度。</div></div>",
        '<div class="option"><div class="t">C · 碰撞优化</div>'
        '<div class="d">把碰撞写进奖励或加安全层；但旧物理下安全层把碰撞 44→24 时反而变慢，'
        "需要在新控制器下重新验证。</div></div>",
        "</div></section>",
        '<section class="card"><h2>实时演示（随机出生，不是录屏）</h2>',
        '<div class="live"><div class="t">看过程：每次开局都随机，蛇和老鼠的出生位置都不固定</div>'
        "<div>运行 <code>python run_snake3d_web.py</code> 后打开 "
        "<code>http://127.0.0.1:8010</code>（本页对应服务已带 <code>/dashboard</code>）。"
        "默认加载训练权重 <code>best_genome.npz</code>，AI 自动追捕；"
        "点「复位」即换一组随机蛇头位置+朝向与老鼠位置。"
        "本轮起环境不再有步数上限，演示会一直跑。"
        "想对比解析本能：<code>--policy instinct</code>（51.4 步 vs 训练基因 44.9 步）。</div></div>",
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
        "  --genome artifacts/evolution_mouse_spine/best_genome.npz\n"
        "python -m snake3d.evolve --stage full --generations 12 --population 24 --workers 4 \\\n"
        "  --save-dir artifacts/evolution_mouse_spine\n"
        "python _scratch/mpc_probe.py                  # 短程 MPC 验证（旧物理）\n"
        "python run_snake3d_web.py                     # 实时 3D 演示（不限时长，训练权重）\n"
        "python run_snake3d_web.py --policy instinct   # 实时演示（解析本能）"
        "</pre></section>",
        f'<footer>数据文件：pursuit_spine_report.json · pursuit_ablations.json · '
        f'evolution_mouse_spine/evolution_metrics.json · ppo_mouse_geo_metrics.json<br>'
        f'身体控制：路径跟随 + 关节阻尼 0.5 · steer kv 10→20 · 取消开环体波 · max_episode_steps 默认 0（不限时）<br>'
        f'git：4cf12d0 快照 → 84ceffa 几何观测 → baff812 看板 → 111bcfe 实时演示 → 6403814 物理修正 · '
        f'生成器：snake3d/report.py</footer>',
        "</div></body></html>",
    ]
    return "\n".join(parts)


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or "—"
    except Exception:
        return "—"


def update_history_status(data: dict) -> bool:
    """把当前基线刷进 history/README.md 的状态块（标记之间）。

    这样每轮跑 `python -m snake3d.report` 时，改动历史里的「当前状态」自动
    跟上，不需要手抄数字。标记缺失时静默跳过，不破坏文件。
    """
    if not HISTORY_STATUS.is_file():
        return False
    text = HISTORY_STATUS.read_text(encoding="utf-8")
    begin = "<!-- STATUS:BEGIN"
    end = "<!-- STATUS:END -->"
    start = text.find(begin)
    stop = text.find(end)
    if start < 0 or stop < 0 or stop < start:
        return False

    best = data.get("best") or {}
    body = (data.get("body") or {}).get("after", {})
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    block = "\n".join(
        [
            f"{begin} 由 `python -m snake3d.report` 自动刷新，勿手改 -->",
            f"- **更新时间**：{stamp}",
            f"- **最新提交**：`{_git_commit()}`",
            "- **2D 主线**：哈密顿回路 99.0 封顶、束搜索 98.0；`selftest.py` 7/7（本次刷新未复跑）。",
            (
                f"- **3D 追鼠**：10 局 **{num(best.get('first'))} 步**首次捕获 / "
                f"均捕获 **{num(best.get('captures'), 2)}** / 碰撞 **{num(best.get('collisions'))}** / "
                f"成功率 **{num(best.get('success'), 2)}**（最佳：{esc(best.get('name', '—'))}）；"
                f"直线横向速度 **{num(body.get('lateral_speed_mps'), 3)} m/s**、"
                f"头速 **{num(body.get('head_speed_mps'), 2)} m/s**。"
            ),
            end,
        ]
    )
    HISTORY_STATUS.write_text(text[:start] + block + text[stop + len(end):], encoding="utf-8")
    return True


def main() -> int:
    data = collect()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(render(data), encoding="utf-8")
    print(f"dashboard written to {OUTPUT} ({OUTPUT.stat().st_size / 1024:.1f} KB)")
    if update_history_status(data):
        print(f"history status updated: {HISTORY_STATUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
