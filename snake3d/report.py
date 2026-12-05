"""生成 猫抓老鼠 实验看板（自包含 HTML，离线可看），并刷新 history/README.md 的状态块。

用法（项目根目录）：
    .venv\\Scripts\\python.exe -m snake3d.report
输出：
    artifacts/pursuit_dashboard.html（3D 网页演示顶栏的「实验看板」指向它）

数据全部从 artifacts 下的 JSON 读，缺哪份就写「还没有数据」，不编造：
    catmouse_report.json                            eval_pursuit：各策略对脚本鼠 / 学习鼠的多局胜率
    evolution_catmodel_v2/evolution_metrics.json    只训猫：逐代评估胜率、入选代（旧目录 evolution_catmouse 作兜底）
    coevolution_catmodel_v2/coevolution_metrics.json 共进化：对固定基线的成绩、入选的猫/鼠基因（旧目录 coevolution_catmouse 作兜底）
    catmouse_generalization.json                    不同速度下的胜率（eval_generalization，可选）
"""

from __future__ import annotations

import html
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "pursuit_dashboard.html"
HISTORY_STATUS = ROOT / "history" / "README.md"
EVAL_REPORT = ARTIFACTS / "catmouse_report.json"
EVOLUTION_METRICS_DIRS = ("evolution_catmodel_v2", "evolution_catmouse")
# 共进化只认紧凑猫目录：旧链式的 coevolution_catmouse 是另一种身体物理，数字和现行规则对不上，
# 没有紧凑猫的共进化产物时看板显示「还没训练」，不拿旧数字充数。
COEVOLUTION_METRICS_DIRS = ("coevolution_catmodel_v2",)


def _run_metrics(directories: tuple[str, ...], name: str) -> Path:
    """训练指标文件：按顺序取第一个存在的目录；都没有就返回第一个（load 会给空字典）。"""
    for directory in directories:
        candidate = ARTIFACTS / directory / name
        if candidate.is_file():
            return candidate
    return ARTIFACTS / directories[0] / name


EVOLUTION_METRICS = _run_metrics(EVOLUTION_METRICS_DIRS, "evolution_metrics.json")
COEVOLUTION_METRICS = _run_metrics(COEVOLUTION_METRICS_DIRS, "coevolution_metrics.json")
GENERALIZATION = ARTIFACTS / "catmouse_generalization.json"

# 评测与训练里的每步时长（秒）。回合规则只记了步数，换算成秒给不熟悉步长的人看。
DT = 0.1
# 表格里算作「训练出来的猫」的行。对手是脚本鼠，胜率可以直接互相对比。
# 「进化猫·记忆」这种带后缀的变体也算训练猫。
TRAINED_LABELS = ("进化猫", "共进化猫", "指定猫基因")


def is_trained(label: str) -> bool:
    return any(label == item or label.startswith(item + "·") for item in TRAINED_LABELS)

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
h3{margin:24px 0 10px;font-size:14px;font-weight:600}
h3:first-child{margin-top:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;margin-bottom:18px}
.verdict{border-left:4px solid var(--warn);background:var(--warnbg);border-radius:8px;
  padding:14px 18px;margin-bottom:18px}
.verdict strong{font-weight:600}
.grid{display:grid;gap:12px}
.kpis{grid-template-columns:repeat(4,1fr)}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.kpi .label{color:var(--muted);font-size:12px}
.kpi .value{font-size:24px;font-weight:600;line-height:1.25;margin-top:2px}
.kpi .hint{color:var(--muted);font-size:12px;margin-top:2px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:6px 12px;font-size:13px}
.chip b{font-weight:600;margin-right:6px}
.chip span{color:var(--muted)}
.table-scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--muted);font-weight:500;font-size:12px}
th.n,td.n{text-align:right;font-variant-numeric:tabular-nums}
td.name{font-weight:600}
.detail{color:var(--muted);font-size:12px;font-weight:400;margin-left:6px}
table.gen th .detail{display:block;margin-left:0}
table.gen td.name .detail{display:block;margin-left:2px;max-width:300px;white-space:normal}
.rate{min-width:200px}
.rate-track{display:flex;align-items:center;gap:10px}
.bar{flex:1;min-width:70px;height:14px;background:var(--panel2);border:1px solid var(--line);
  border-radius:4px;overflow:hidden}
.bar i{display:block;height:100%;width:var(--w);background:var(--good);border-radius:3px}
.bar.ref i{background:var(--mid)}
.se{color:var(--muted);font-weight:400}
.empty{color:var(--muted);padding:8px 0}
.charts{grid-template-columns:1fr 1fr}
.chart-title{font-size:13px;font-weight:600;margin-bottom:4px}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);font-size:12px;margin-top:8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.chart-note{color:var(--muted);font-size:12px;margin-top:6px}
svg{width:100%;height:auto;display:block}
ul.issues{margin:0;padding-left:20px}
ul.issues li{margin:8px 0}
pre{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:14px;
  overflow-x:auto;font:12px/1.7 ui-monospace,Consolas,monospace;color:var(--text)}
code{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;
  font:12px ui-monospace,Consolas,monospace}
footer{color:var(--muted);font-size:12px;margin-top:24px;border-top:1px solid var(--line);padding-top:14px}
@media (max-width:860px){.kpis,.charts{grid-template-columns:1fr 1fr}}
@media (max-width:560px){.kpis,.charts{grid-template-columns:1fr}}
"""


# ---------------------------------------------------------------- 读取与小工具

def load(path: Path, default):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError):
        return default


def esc(value) -> str:
    return html.escape(str(value))


def pct(value, digits: int = 1) -> str:
    """0.34 → '34.0%'；None → '—'。"""
    if value is None:
        return "—"
    try:
        return f"{100.0 * float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def num(value, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def g(value) -> str:
    """数字用最短写法（1.8、240）；不是数字就写「—」。"""
    return f"{float(value):g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def standard_error(rate, games) -> float | None:
    """比例的标准误 sqrt(p(1-p)/n)。100 局、胜率 50% 时约 0.05。"""
    if rate is None or not games:
        return None
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        return None
    return math.sqrt(max(rate, 0.0) * max(1.0 - rate, 0.0) / float(games))


def find(rows: list[dict], label: str, *, learned_mouse: bool = False) -> dict | None:
    for row in rows:
        if row["label"] == label and row["learned_mouse"] == learned_mouse:
            return row
    return None


def collect() -> dict:
    evaluation = load(EVAL_REPORT, {})
    rows = []
    for name, item in (evaluation.get("policies") or {}).items():
        if not isinstance(item, dict):
            continue
        # eval_pursuit 的行名形如「进化猫(evolution_catmouse)」：括号前是策略名，括号里是来源目录。
        label, _, rest = str(name).partition("(")
        rows.append(
            {
                "label": label.strip(),
                "detail": rest.rstrip(")").strip(),
                "full": str(name),
                "learned_mouse": "对学习鼠" in str(name),
                "games": item.get("games"),
                "win": item.get("win_rate"),
                "se": standard_error(item.get("win_rate"), item.get("games")),
                "win_steps": item.get("mean_win_steps"),
                "collisions": item.get("mean_collisions"),
                "visible": item.get("mean_visible_ratio"),
            }
        )
    return {
        "rules": evaluation.get("rules") or {},
        "games": next((row["games"] for row in rows if row["games"]), None),
        "rows": rows,
        "evolution": load(EVOLUTION_METRICS, {}),
        "coevolution": load(COEVOLUTION_METRICS, {}),
        "generalization": load(GENERALIZATION, {}),
    }


# ---------------------------------------------------------------- 结论与关键数字

def trained_rows(rows: list[dict]) -> list[dict]:
    return [
        row
        for row in rows
        if not row["learned_mouse"] and is_trained(row["label"]) and row["win"] is not None
    ]


def verdict(data: dict) -> tuple[str, str]:
    """一句话结论：训练猫相对内置本能有没有超过噪声的进步。返回 (色调, HTML)。"""
    rows = data["rows"]
    instinct = find(rows, "内置追捕本能")
    if instinct is None or instinct["win"] is None:
        return "warn", (
            "还没有评测数据。在项目根目录运行 "
            "<code>python -m snake3d.eval_pursuit --games 300</code>，"
            "再运行 <code>python -m snake3d.report</code>。"
        )
    parts = [
        f"对手为脚本鼠、{instinct['games']} 局一组：内置追捕本能的猫胜率是 "
        f"<strong>{pct(instinct['win'])}</strong>"
    ]
    candidates = trained_rows(rows)
    gap = 0.0
    noise = 0.0
    if candidates:
        best = max(candidates, key=lambda row: row["win"])
        gap = 100.0 * (best["win"] - instinct["win"])
        # 两组比例之差的标准误 ×2：差距超过它才算「不是抽样波动」。
        noise = 200.0 * math.sqrt(best["se"] ** 2 + instinct["se"] ** 2)
        if gap > noise:
            relation = (
                f"高出 <strong>{gap:.0f} 个百分点</strong>，"
                f"超过噪声范围（±{noise:.0f}），这个差距可信"
            )
        elif gap < -noise:
            relation = f"反而低 {abs(gap):.0f} 个百分点，超过噪声范围（±{noise:.0f}）"
        else:
            relation = f"只差 {gap:+.0f} 个百分点，在噪声范围内（±{noise:.0f}），分不出高下"
        parts.append(
            f"；最好的训练猫「{esc(best['label'])}」是 <strong>{pct(best['win'])}</strong>，{relation}"
        )
        patrol = find(rows, "巡游搜索·本能追击")
        if patrol is not None and patrol["win"] is not None:
            # 训练猫的高出有多少来自「看不见鼠时的巡游搜索脚本」而不是权重：拿「搜索脚本 + 手写本能」
            # 这一设计基线对照，两者在噪声内就明说。
            trained_gap = 100.0 * (best["win"] - patrol["win"])
            patrol_noise = 200.0 * math.sqrt(best["se"] ** 2 + patrol["se"] ** 2)
            if abs(trained_gap) <= patrol_noise:
                parts.append(
                    f"。注意：「巡游搜索·本能追击」（看不见鼠时用巡游搜索脚本，看见后仍是手写本能）"
                    f"也是 <strong>{pct(patrol['win'])}</strong>——训练猫高出的部分来自搜索脚本，"
                    f"不是权重；权重的作用体现在赢局均步 {best['win_steps']:.0f} 对 {patrol['win_steps']:.0f}、"
                    f"碰撞 {best['collisions']:.1f} 对 {patrol['collisions']:.1f} 次/局"
                    if best["win_steps"] is not None and patrol["win_steps"] is not None
                    else f"。「巡游搜索·本能追击」也是 <strong>{pct(patrol['win'])}</strong>：高出的部分来自搜索脚本，不是权重"
                )
            else:
                parts.append(
                    f"。「巡游搜索·本能追击」（搜索脚本 + 手写本能）是 {pct(patrol['win'])}，"
                    f"训练权重比它{'高' if trained_gap > 0 else '低'} {abs(trained_gap):.0f} 个百分点"
                )
    else:
        parts.append("；artifacts 下还没有训练出来的猫基因")

    selected = data["coevolution"].get("selected") or {}
    versus_learned = find(rows, "本能猫对学习鼠", learned_mouse=True)
    if versus_learned is not None and versus_learned["win"] is not None:
        # 结论里用同一组多局重测量出来的数，不用训练时的 10 局评估（那个噪声太大）。
        parts.append(
            f"。共进化入选的鼠（第 {selected.get('mouse_generation', '—')} 代）对同一只本能猫的存活率是 "
            f"<strong>{pct(1.0 - versus_learned['win'])}</strong>，脚本鼠是 {pct(1.0 - instinct['win'])}"
            f"（都是 {versus_learned['games']} 局重测）"
        )
    else:
        survival = selected.get("mouse_survival_vs_instinct")
        if survival is not None and "mouse_generation" in selected:
            parts.append(
                f"。共进化入选的鼠（第 {selected['mouse_generation']} 代）对同一只本能猫的存活率是 "
                f"<strong>{pct(survival)}</strong>（这只是训练时的 10 局评估，噪声很大；"
                "运行 eval_pursuit 后这里会换成多局重测的数）"
            )
    tone = "good" if candidates and gap > noise else "warn"
    return tone, "".join(parts) + "。"


def selection_note(evolution: dict, selected_record: dict | None) -> str:
    """入选代的依据：训练末多局重评（reeval）还是旧规则（训练内 10 局评估）。"""
    selection = evolution.get("selection") or {}
    if selection.get("method") == "reeval":
        rate = selection.get("selected_stage2_rate")
        games = selection.get("stage2_episodes")
        naive = selection.get("naive_generation")
        return (
            f"训练末 {games} 局重评抓到率 {pct(rate)}（旧规则选第 {naive} 代，"
            f"重评只有 {pct(_naive_stage2_rate(selection, naive))}）"
        )
    if selected_record:
        return f"训练时 10 局评估胜率 {pct(selected_record.get('eval_success_rate'))}"
    return "还没有训练记录"


def _naive_stage2_rate(selection: dict, generation: object) -> float | None:
    for row in selection.get("table") or []:
        if isinstance(row, dict) and row.get("generation") == generation:
            return row.get("stage2_rate")
    return None


def kpi_items(data: dict) -> list[tuple[str, str, str]]:
    rows = data["rows"]
    candidates = trained_rows(rows)
    best = max(candidates, key=lambda row: row["win"]) if candidates else None
    instinct = find(rows, "内置追捕本能")
    evolution = data["evolution"]
    selected_generation = evolution.get("selected_generation")
    selected_record = next(
        (
            record
            for record in evolution.get("generations") or []
            if isinstance(record, dict) and record.get("generation") == selected_generation
        ),
        None,
    )
    selected = data["coevolution"].get("selected") or {}
    co_eval_n = (data["coevolution"].get("rules") or {}).get("eval_episodes") or 10
    return [
        (
            "最好的训练猫",
            pct(best["win"]) if best else "—",
            (
                f"{best['label']}，对脚本鼠，{best['games']} 局"
                if best
                else "artifacts 下还没有训练出来的基因"
            ),
        ),
        (
            "内置追捕本能",
            pct(instinct["win"]) if instinct else "—",
            "手写规则，没有学习成分，用来当及格线",
        ),
        (
            "只训猫的入选代",
            f"第 {selected_generation} 代" if selected_generation is not None else "—",
            selection_note(evolution, selected_record),
        ),
        (
            "共进化的入选代",
            (
                f"猫 {selected.get('cat_generation', '—')} / 鼠 {selected.get('mouse_generation', '—')}"
                if selected
                else "—"
            ),
            (
                f"入选鼠对本能猫存活率 {pct(selected.get('mouse_survival_vs_instinct'))}（训练时 {co_eval_n} 局）"
                if selected
                else "还没有训练记录"
            ),
        ),
    ]


# ---------------------------------------------------------------- 规则与表格

def _speed_text(nominal, interval) -> str:
    if isinstance(interval, (list, tuple)) and len(interval) == 2:
        return f"每局在 {interval[0]:g}–{interval[1]:g} 米/秒里随机取一个"
    return f"{float(nominal):g} 米/秒" if nominal is not None else "—"


def rule_chips(rules: dict) -> list[tuple[str, str]]:
    if not rules:
        return []
    steps = rules.get("episode_steps")
    prep = rules.get("prep_steps")
    chips = []
    if steps:
        chips.append(
            (
                "回合",
                f"{steps} 步 × {DT:g} 秒 = {steps * DT:.0f} 秒；抓到 = 猫胜，到时没抓到 = 鼠胜",
            )
        )
    if steps and prep is not None:
        chips.append(
            ("准备阶段", f"前 {prep} 步（{100.0 * prep / steps:.0f}%）：猫不能动，鼠可以先跑开")
        )
    if rules.get("fov_deg") is not None:
        chips.append(
            (
                "猫的视野",
                f"{rules['fov_deg']:.0f}° / {rules['view_range']:g} 米；身后和墙后看不见",
            )
        )
    if rules.get("mouse_fov_deg") is not None:
        chips.append(
            (
                "鼠的视野",
                f"{rules['mouse_fov_deg']:.0f}° / {rules['mouse_view_range']:g} 米，正后方是盲区；"
                f"猫跑出视野后还会朝原方向逃 {rules.get('mouse_threat_memory', 0):g} 秒",
            )
        )
    chips.append(("猫速", _speed_text(rules.get("cat_speed"), rules.get("cat_speed_range"))))
    chips.append(("鼠速", _speed_text(rules.get("mouse_flee_speed"), rules.get("mouse_speed_range"))))
    if rules.get("capture_distance") is not None:
        chips.append(("捕获距离", f"猫头离鼠 {100.0 * rules['capture_distance']:.0f} 厘米以内"))
    if rules.get("nest_max_stay") is not None:
        chips.append(
            (
                "巢穴",
                f"猫进不去；鼠在里面最多待 {rules['nest_max_stay']:g} 秒，"
                f"出来 {rules.get('nest_min_outside', 0):g} 秒后才能再进",
            )
        )
    if rules.get("map"):
        chips.append(("地图", str(rules["map"])))
    if rules.get("observation_dim") is not None:
        chips.append(
            ("观测 / 动作", f"猫 {rules['observation_dim']} 维 / 2 维（转向、油门）")
        )
    return chips


def table_rows(rows: list[dict]) -> str:
    """一行策略。训练出来的猫用绿色条，其余（解析追击、本能、随机）用蓝色条做参照。"""
    out = []
    for row in rows:
        rate = row["win"]
        bar = ""
        value = "—"
        if rate is not None and row["se"] is not None:
            trained = is_trained(row["label"]) and not row["learned_mouse"]
            width = max(1.5, 100.0 * float(rate))
            bar = f'<div class="bar{"" if trained else " ref"}"><i style="--w:{width:.1f}%"></i></div>'
            value = f"{pct(rate)} <span class=\"se\">± {100.0 * row['se']:.1f}</span>"
        detail = (
            f'<span class="detail">{esc(row["detail"])}</span>' if row["detail"] else ""
        )
        out.append(
            f'<tr title="{esc(row["full"])}">'
            f'<td class="name">{esc(row["label"])}{detail}</td>'
            f'<td class="n">{row["games"] if row["games"] is not None else "—"}</td>'
            f'<td class="rate"><div class="rate-track">{bar}<span>{value}</span></div></td>'
            f'<td class="n">{num(row["win_steps"], 1, " 步")}</td>'
            f'<td class="n">{num(row["collisions"])}</td>'
            f'<td class="n">{pct(row["visible"], 0)}</td></tr>'
        )
    return "\n".join(out)


TABLE_HEAD = (
    "<thead><tr><th>猫的策略</th><th class=\"n\">局数</th><th>猫胜率（± 标准误，百分点）</th>"
    "<th class=\"n\">赢局平均步数</th><th class=\"n\">碰撞 / 局</th>"
    "<th class=\"n\">看得见鼠的时间</th></tr></thead>"
)


# ---------------------------------------------------------------- 折线图

def line_chart(series: list[dict], marks: list[dict] = (), *, width: int = 560, height: int = 210) -> str:
    """多条 0–100% 的折线，画成 SVG。

    `series[i] = {"label", "color", "points": [(横坐标, 值或 None)]}`；值缺失处断线，
    不把缺失前后的两点连起来。`marks` = [{"x", "label", "color"}]，用竖虚线标出入选代。
    """
    pad_l, pad_r, pad_t, pad_b = 46, 18, 24, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    xs = [point[0] for item in series for point in item["points"]]
    if not xs:
        return '<div class="empty">还没有数据</div>'
    x_min, x_max = min(xs), max(xs)
    if x_max == x_min:
        x_min, x_max = x_min - 0.5, x_max + 0.5

    def px(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * plot_w

    def py(value: float) -> float:
        return pad_t + (1.0 - min(1.0, max(0.0, value))) * plot_h

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for index in range(5):
        y = pad_t + plot_h * index / 4
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="var(--line)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10" '
            f'fill="var(--muted)">{100 - 25 * index}%</text>'
        )
    for x, anchor in ((x_min, "start"), (x_max, "end")):
        parts.append(
            f'<text x="{px(x):.1f}" y="{height - 8}" text-anchor="{anchor}" font-size="10" '
            f'fill="var(--muted)">第 {x:g} 代</text>'
        )
    for mark in marks:
        x = px(mark["x"])
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="{mark["color"]}" stroke-width="1" stroke-dasharray="4 4" opacity=".7"/>'
        )
        anchor = "end" if mark["x"] > (x_min + x_max) / 2 else "start"
        parts.append(
            f'<text x="{x + (-5 if anchor == "end" else 5):.1f}" y="{pad_t - 9}" '
            f'text-anchor="{anchor}" font-size="11" fill="{mark["color"]}">{esc(mark["label"])}</text>'
        )
    for item in series:
        run: list[tuple[float, float]] = []

        def flush() -> None:
            if len(run) >= 2:
                path = " ".join(f"{x:.1f},{y:.1f}" for x, y in run)
                parts.append(
                    f'<polyline points="{path}" fill="none" stroke="{item["color"]}" '
                    f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
                )
            for x, y in run:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="{item["color"]}"/>')
            run.clear()

        for x, value in item["points"]:
            if value is None:
                flush()
                continue
            run.append((px(x), py(float(value))))
        flush()
    parts.append("</svg>")
    return "".join(parts)


def chart_series(payload: dict, keys: list[tuple[str, str, str]]) -> list[dict]:
    series = []
    for key, label, colour in keys:
        points = [
            (record["generation"], record.get(key))
            for record in payload.get("generations") or []
            if isinstance(record, dict)
            and isinstance(record.get("generation"), (int, float))
        ]
        series.append({"label": label, "color": colour, "points": points})
    return series


def legend_of(series: list[dict]) -> str:
    return "".join(
        f'<span><i style="background:{item["color"]}"></i>{esc(item["label"])}</span>'
        for item in series
    )


def training_rules_text(payload: dict) -> str:
    rules = payload.get("rules") or {}
    cat = _speed_text(rules.get("cat_speed"), rules.get("cat_speed_range"))
    mouse = _speed_text(rules.get("mouse_flee_speed"), rules.get("mouse_speed_range"))
    return f"训练时猫速{cat}，鼠速{mouse}。"


DEFAULT_SEARCH_PLAN = "spin 6.283; steer auto"  # 与 evolve.DEFAULT_SEARCH_PLAN 相同；report 不 import 训练模块


def search_plan_text(payload: dict) -> str:
    """训练记录里的搜索计划与默认不同时才写出来（只训猫在 search.plan，共进化在 rules.cat_search_plan）。"""
    rules = payload.get("rules") or {}
    plan = rules.get("cat_search_plan") or (payload.get("search") or {}).get("plan")
    return f"搜索计划「{plan}」。" if plan and plan != DEFAULT_SEARCH_PLAN else ""


# ---------------------------------------------------------------- 页面

def render(data: dict) -> str:
    rows = data["rows"]
    tone, conclusion = verdict(data)
    versus_script = [row for row in rows if not row["learned_mouse"]]
    versus_learned = [row for row in rows if row["learned_mouse"]]

    evolution = data["evolution"]
    coevolution = data["coevolution"]
    evolution_series = chart_series(
        evolution,
        [("eval_success_rate", "猫胜率（对脚本鼠）", "var(--good)")],
    )
    evo_selected = evolution.get("selected_generation")
    evo_marks = (
        [{"x": evo_selected, "label": f"入选 第 {evo_selected} 代", "color": "var(--good)"}]
        if isinstance(evo_selected, (int, float))
        and any(x == evo_selected for x, _ in evolution_series[0]["points"])
        else []
    )
    coevolution_series = chart_series(
        coevolution,
        [
            ("cat_win_vs_scripted", "猫胜率（对脚本鼠）", "var(--good)"),
            ("mouse_survival_vs_instinct", "鼠存活率（对本能猫）", "var(--mid)"),
            ("cat_win_vs_best_mouse", "互搏猫胜率（参考）", "var(--warn)"),
        ],
    )
    selected = coevolution.get("selected") or {}
    co_marks = [
        {
            "x": selected[key],
            "label": f"入选{label} 第 {selected[key]} 代",
            "color": colour,
        }
        for key, label, colour in (
            ("cat_generation", "猫", "var(--good)"),
            ("mouse_generation", "鼠", "var(--mid)"),
        )
        if isinstance(selected.get(key), (int, float))
    ]

    chips = "".join(
        f'<div class="chip"><b>{esc(label)}</b><span>{esc(text)}</span></div>'
        for label, text in rule_chips(data["rules"])
    )
    kpis = "".join(
        f'<div class="kpi"><div class="label">{esc(label)}</div>'
        f'<div class="value">{esc(value)}</div><div class="hint">{esc(hint)}</div></div>'
        for label, value, hint in kpi_items(data)
    )

    def chart_block(title: str, chart: str, series: list[dict], note: str) -> str:
        return (
            f'<div><div class="chart-title">{esc(title)}</div>{chart}'
            f'<div class="legend">{legend_of(series)}</div>'
            f'<div class="chart-note">{note}</div></div>'
        )

    evo_note = (
        f"共 {len(evolution_series[0]['points'])} 代，每代取当代最好的个体评估 10 局（对脚本鼠）。"
        if evolution_series[0]["points"]
        else "还没有只训猫的训练记录。"
    )
    if evolution:
        evo_note += training_rules_text(evolution) + search_plan_text(evolution)
    co_points = coevolution_series[0]["points"]
    co_eval_n = (coevolution.get("rules") or {}).get("eval_episodes") or 10
    co_note = (
        "偶数代只进化猫、奇数代只进化鼠，所以每条线都是「一方更新、另一方原地重复」的阶梯形；"
        f"每个点 {co_eval_n} 局。" if co_points else "还没有共进化的训练记录。"
    )
    if coevolution:
        co_note += training_rules_text(coevolution)
        co_rules = coevolution.get("rules") or {}
        if "cat_optimizer" in co_rules:
            # 2026-12-04 起共进化的猫默认 CMA-ES + 巡游；旧记录没有这两个字段就什么都不写。
            optimizer = "CMA-ES" if co_rules.get("cat_optimizer") == "cma" else "精英 + 高斯变异"
            search = "巡游搜索脚本" if co_rules.get("cat_search") == "patrol" else "纯基因"
            co_note += (
                f"猫用 {optimizer}（λ {co_rules.get('cat_lambda')}，看不见鼠时用{search}），"
                "鼠用精英 + 高斯变异。"
            )
        co_note += search_plan_text(coevolution)

    generalization = data["generalization"]
    generalization_html = ""
    settings = generalization.get("settings") or []
    gen_rows = [row for row in generalization.get("rows") or [] if isinstance(row, dict)]
    if settings and gen_rows:
        # 表头分两行（昵称 / 速度），否则四列加起来比 1080 像素的版心宽，最难的一列要横向滚动才看得到。
        head = "".join(
            f'<th class="n">{esc(str(setting.get("label", "")).split(" ", 1)[0])}'
            f'<span class="detail">猫 {g(setting.get("cat_speed"))} / 鼠 '
            f'{g(setting.get("mouse_speed"))} 米/秒</span></th>'
            for setting in settings
        )
        body = ""
        for row in gen_rows:
            rates = row.get("win_rates") or []
            cells = "".join(
                f'<td class="n">{pct(rate)} <span class="se">± '
                f'{100.0 * standard_error(rate, generalization.get("games")):.0f}</span></td>'
                if standard_error(rate, generalization.get("games")) is not None
                else "<td class=\"n\">—</td>"
                for rate in rates
            )
            body += (
                f'<tr><td class="name">{esc(row.get("name", ""))}'
                f'<span class="detail">{esc(row.get("source", ""))}</span></td>{cells}</tr>'
            )
        generalization_html = (
            '<section class="card"><h2>换个速度还灵不灵（泛化）</h2>'
            '<div class="table-scroll"><table class="gen">'
            f"<thead><tr><th>猫的策略</th>{head}</tr></thead><tbody>{body}</tbody></table></div>"
            f'<div class="chart-note">每格 {generalization.get("games", "—")} 局。'
            f'{esc(generalization.get("note", ""))}</div></section>'
        )

    games = data["games"] or 100
    half_width = 100.0 * math.sqrt(0.25 / games)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>猫抓老鼠 3D 实验看板</title>",
        f"<style>{CSS}</style></head><body><div class=\"wrap\">",
        "<header><h1>猫抓老鼠 3D 实验看板</h1>",
        f'<div class="sub">生成于 {generated} · 数据源：eval_pursuit / evolve / coevolve · '
        f'观测 {data["rules"].get("observation_dim", "—")} 维 · 动作 2 维</div></header>',
        f'<div class="verdict" style="border-left-color:var(--{tone})">'
        f"<strong>结论：</strong>{conclusion}</div>",
        '<section class="card"><h2>规则（下面所有数字都是这一套规则下量的）</h2>'
        f'<div class="chips">{chips or "<div class=\"empty\">还没有评测数据。</div>"}</div></section>',
        f'<section class="card"><h2>关键数字</h2><div class="grid kpis">{kpis}</div></section>',
        '<section class="card"><h2>猫胜率（对手 = 脚本鼠，同一只鼠，各行可直接比较）</h2>',
        '<div class="table-scroll"><table>',
        TABLE_HEAD,
        f"<tbody>{table_rows(versus_script) or '<tr><td colspan=\"6\" class=\"empty\">还没有评测数据。</td></tr>'}</tbody>",
        "</table></div>",
        '<div class="chart-note">胜率 = 这组局里猫在时限内抓到老鼠的比例。'
        "「赢局平均步数」只统计抓到的那几局，越小越快。"
        f"± 后面是标准误：{games} 局、胜率在 50% 附近时约 {half_width:.0f} 个百分点。</div></section>",
        '<section class="card"><h2>训练曲线</h2><div class="grid charts">',
        chart_block("只训猫：逐代评估胜率", line_chart(evolution_series, evo_marks),
                    evolution_series, evo_note),
        chart_block("猫鼠共进化：各自对固定基线的成绩",
                    line_chart(coevolution_series, co_marks), coevolution_series, co_note),
        "</div></section>",
        generalization_html,
    ]
    if versus_learned:
        parts.append(
            '<section class="card"><h2>对手换成学习型鼠</h2>'
            '<div class="table-scroll"><table>'
            "<thead><tr><th>猫的策略</th><th class=\"n\">局数</th>"
            "<th>猫胜率（100% − 它 = 鼠存活率）</th>"
            "<th class=\"n\">赢局平均步数</th><th class=\"n\">碰撞 / 局</th>"
            "<th class=\"n\">看得见鼠的时间</th></tr></thead>"
            f"<tbody>{table_rows(versus_learned)}</tbody></table></div>"
            '<div class="chart-note">这一张表的对手是共进化训练出来的鼠，和上一张不是同一个对手，'
            "两表的胜率不能互相比。其中「共进化猫对学习鼠」是互搏：双方胜率此消彼长，"
            "只说明它们互相适应到了什么程度，不是进步指标。</div></section>"
        )
    parts += [
        '<section class="card"><h2>怎么读这些数字</h2><ul class="issues">',
        f"<li><strong>先看噪声</strong>：每组 {games} 局，胜率在 50% 附近时标准误约 "
        f"{half_width:.0f} 个百分点；两行相差不到约 {2 * half_width:.0f} 个百分点时，"
        "不能说谁更强。表里的「±」就是按这个公式算的。</li>",
        "<li><strong>「入选代」是挑出来的最大值</strong>：训练时每代只评估 10 局，单点标准误最高约 "
        f"16 个百分点；从几十代里挑最大的一代，训练时看到的数字通常比这里的 {games} 局重测高"
        "（赢家诅咒）。要看真实水平，以本页表格为准。</li>",
        "<li><strong>对手不同就不能比</strong>：对脚本鼠的几行可以互相比，也可以和内置本能比；"
        "对学习型鼠的两行只能自己和自己比。</li>",
        "<li><strong>线性策略的边界</strong>：猫、鼠都是「观测 × 权重」的线性策略，没有记忆。"
        "猫看不见老鼠时没有搜索能力，只能靠持续转向扫视碰运气；"
        "「看得见鼠的时间」这一列越低，说明越多时间花在盲目找上。</li>",
        "<li><strong>速度</strong>：训练默认做速度域随机化（每局在区间里随机取速度），"
        "评测固定在标称速度（猫 1.8、鼠 0.7 米/秒），这样不同策略才可比。</li>",
        "</ul></section>",
        '<section class="card"><h2>复现命令（项目根目录）</h2><pre>',
        ".venv\\Scripts\\python.exe -m snake3d.eval_pursuit --games 300      # 策略对比：每个策略一个进程并行，约 3 分钟\n",
        ".venv\\Scripts\\python.exe -m snake3d.eval_generalization --games 60  # 换速度泛化：4 档 × 4 只猫，约 1 分钟\n",
        ".venv\\Scripts\\python.exe -m snake3d.evolve                          # 只训猫，约 15 分钟\n",
        ".venv\\Scripts\\python.exe -m snake3d.coevolve                        # 猫鼠共进化，约 5 分钟\n",
        ".venv\\Scripts\\python.exe -m snake3d.report                          # 重新生成这个看板\n",
        "双击项目根目录的「猫抓老鼠.lnk」→「3D 网页演示」                      # 边看边玩",
        "</pre></section>",
        f"<footer>数据文件：catmouse_report.json · {EVOLUTION_METRICS.parent.name}/evolution_metrics.json · "
        f"{COEVOLUTION_METRICS.parent.name}/coevolution_metrics.json"
        + (" · catmouse_generalization.json" if generalization_html else "")
        + f"<br>git：{_git_commit()}（工作区可能有未提交改动）· 生成器：snake3d/report.py</footer>",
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


def history_line(data: dict) -> str:
    """history/README.md 状态块里 3D 这一行。"""
    rows = data["rows"]
    instinct = find(rows, "内置追捕本能")
    if instinct is None or instinct["win"] is None:
        return "- **3D 猫抓老鼠**：还没有评测数据（`python -m snake3d.eval_pursuit --games 300`）。"
    order = ["进化猫", "共进化猫", "指定猫基因", "巡游搜索·本能追击", "解析追击", "内置追捕本能", "随机动作"]
    found = [row for row in rows if not row["learned_mouse"] and row["win"] is not None]

    def rank(row: dict) -> int:
        label = row["label"].split("(")[0]
        for index, prefix in enumerate(order):
            if label == prefix or label.startswith(prefix + "·"):
                return index
        return len(order)

    scores = "、".join(
        f"{row['label']} **{pct(row['win'], 0)}**"
        for row in sorted(found, key=rank)
        if rank(row) < len(order)
    )
    selected = data["coevolution"].get("selected") or {}
    text = f"- **3D 猫抓老鼠**：{instinct['games']} 局对脚本鼠——{scores}"
    versus_learned = find(rows, "本能猫对学习鼠", learned_mouse=True)
    if versus_learned is not None and versus_learned["win"] is not None:
        # 用多局重测的数，不用训练时 10 局评估的那个。
        text += (
            f"；学习鼠对本能猫存活率 **{pct(1.0 - versus_learned['win'], 0)}**"
            f"（脚本鼠 {pct(1.0 - instinct['win'], 0)}）"
        )
    if "cat_generation" in selected:
        text += f"；共进化入选 猫第 {selected['cat_generation']} 代 / 鼠第 {selected['mouse_generation']} 代"
    evo_selected = data["evolution"].get("selected_generation")
    if evo_selected is not None:
        selection = data["evolution"].get("selection") or {}
        how = "重评入选" if selection.get("method") == "reeval" else "训练内评估入选"
        text += f"；只训猫入选第 {evo_selected} 代（{how}）"
    generalization = data["generalization"]
    gen_rows = [
        row for row in generalization.get("rows") or []
        if isinstance(row, dict) and row.get("win_rates")
    ]
    if gen_rows:
        def span(row: dict) -> str:
            rates = [float(rate) for rate in row["win_rates"]]
            return f"{pct(min(rates), 0)}–{pct(max(rates), 0)}"

        best = max(gen_rows, key=lambda row: sum(float(rate) for rate in row["win_rates"]))
        instinct_row = next((row for row in gen_rows if row.get("name") == "内置追捕本能"), None)
        text += (
            f"；换 {len(generalization.get('settings') or [])} 档速度（各 {generalization.get('games')} 局）："
            f"{best['name']} {span(best)}"
        )
        if instinct_row is not None:
            text += f"，内置本能 {span(instinct_row)}"
    return text + "。"


def update_history_status(data: dict) -> bool:
    """把当前基线刷进 history/README.md 的状态块（标记之间）。

    这样每轮跑 `python -m snake3d.report` 时，「当前状态」自动跟上，不用手抄数字。
    标记缺失时静默跳过，不破坏文件。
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

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    block = "\n".join(
        [
            f"{begin} 由 `python -m snake3d.report` 自动刷新，勿手改 -->",
            f"- **更新时间**：{stamp}",
            f"- **最新提交**：`{_git_commit()}`",
            "- **2D 主线**：哈密顿回路 99.0 封顶、束搜索 98.0；`selftest.py` 7/7（本次刷新未复跑）。",
            history_line(data),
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
