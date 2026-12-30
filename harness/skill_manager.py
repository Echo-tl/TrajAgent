"""Load phase-specific project knowledge."""
import json
import re

from .profile import SKILL, load_catalog
from .schemas import Stage


def document(relative):
    path = (SKILL / relative).resolve()
    if SKILL.resolve() not in path.parents or path.suffix != ".md":
        raise ValueError("Invalid Skill document.")
    return path.read_text(encoding="utf-8-sig")


def stage_knowledge(task, stage):
    entry = load_catalog()["models"].get(task.model)
    if not entry or not entry["harness"]:
        return {}
    card = entry["card"]
    content = document(card).split("## 上游对照")[0]
    if task.model in ("MHSA", "S2TUL", "STHR"):
        defaults = json.loads((SKILL.parents[1] / entry["parameter_source"]).read_text(encoding="utf-8"))
        for name, value in defaults.items():
            pattern = rf"(?m)^(\| `{re.escape(name)}` \| `[^`]+` \| `)[^`]+`"
            content = re.sub(pattern, lambda match: f"{match[1]}{value}`", content)
            content = re.sub(rf"`{re.escape(name)}=[0-9.eE+-]+`", f"`{name}={value}`", content)
    if stage == Stage.OPTIMIZE_DA:
        da = "references/da_operators.md"
        return {card: content.split("## 三、")[0], da: document(da).split("## 其他模型参考")[0]}
    return {card: content}
