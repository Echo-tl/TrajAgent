"""Load phase-specific project knowledge."""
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
    if stage == Stage.OPTIMIZE_DA:
        da = "references/da_operators.md"
        return {card: content.split("## 三、")[0], da: document(da).split("## 其他模型参考")[0]}
    return {card: content}
