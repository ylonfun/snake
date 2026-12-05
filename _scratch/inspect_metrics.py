"""打印四份训练指标 JSON 的关键字段（写 history 时核对数字用，只读）。

用法（项目根目录）：.venv\\Scripts\\python.exe _scratch\\inspect_metrics.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

FIELDS = (
    "generation",
    "side",
    "eval_success_rate",
    "mouse_survival_vs_instinct",
    "head_to_head_cat_win",
    "eval_mean_win_steps",
    "eval_mean_collisions",
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def show_evolution(name: str) -> None:
    data = load(ARTIFACTS / name / "evolution_metrics.json")
    print("==", name)
    for key, value in data.items():
        if key != "generations" and not isinstance(value, (list, dict)):
            print("  ", key, "=", value)
        elif key != "generations":
            print("  ", key, "->", type(value).__name__, list(value)[:14] if isinstance(value, dict) else len(value))
    generations = data.get("generations") or []
    print("   generations:", len(generations), "selected_generation:", data.get("selected_generation"))
    if generations:
        print("   record keys:", sorted(generations[0].keys()))
        print("   eval rates:", [record.get("eval_success_rate") for record in generations])
        selected = data.get("selected_generation")
        for record in generations:
            if record.get("generation") == selected:
                print("   selected record:", {k: record.get(k) for k in FIELDS if k in record})


def show_coevolution(name: str) -> None:
    data = load(ARTIFACTS / name / "coevolution_metrics.json")
    print("==", name)
    for key, value in data.items():
        if key == "generations":
            continue
        if isinstance(value, dict):
            print("  ", key, "->", value)
        elif isinstance(value, list):
            print("  ", key, "-> list", len(value))
        else:
            print("  ", key, "=", value)
    generations = data.get("generations") or []
    print("   generations:", len(generations))
    if generations:
        print("   record keys:", sorted(generations[0].keys()))
        for record in generations:
            print("   ", {k: record.get(k) for k in FIELDS if k in record})


def main() -> int:
    for name in ("evolution_catmouse_fixedspeed", "evolution_catmouse"):
        show_evolution(name)
    for name in ("coevolution_catmouse_fixedspeed", "coevolution_catmouse"):
        show_coevolution(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
