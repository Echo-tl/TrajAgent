"""Keep concrete model settings in evidence rather than executable guidance."""
import re
import unicodedata
from functools import lru_cache

from eval_harness.suite import digest_json
from harness.profile import load_catalog
from harness.policy_registry import read_json
from harness.state import write_json


@lru_cache(maxsize=1)
def parameter_pattern():
    names = {"lr", "learning_rate", "batch_size", "hidden_size", "dropout", "num_heads",
             "d_embed", "d_feedforward", "num_layers", "mask_ratio", "crop_ratio", "noise_scale",
             "学习率", "批大小", "隐藏层维度", "隐藏层大小"}
    for spec in load_catalog()["models"].values():
        names.update(spec.get("parameters") or {})
    tokens = [re.escape(name).replace("_", r"[\s_-]*") for name in sorted(names, key=len, reverse=True)]
    return re.compile(r"(?<![a-z_])(?:" + "|".join(tokens) + r")(?![a-z_])", re.I)


def violations(policy):
    blocked = {}
    for field in ("system_guidance", "tool_description_hint", "da_guidance"):
        text = unicodedata.normalize("NFKC", getattr(policy, field)).lower()
        for match in parameter_pattern().finditer(text):
            tail = text[match.end():].lstrip(" `\"'")
            if (re.match(r"(?:[=:<>→\-]+\s*|(?:to|at|of|from|between|within|in|is|equals?|above|below|"
                         r"should be|set to|设为|设置为|固定为|调整为|为|取|从)\s*)?"
                         r"[\s`'\"(\[{:+-]*(?:\d|\.\d)", tail)
                    or re.match(r"(?:values?|range|schedule|ladder|sequence|取值|范围|序列)?[\s,:=]*(?:of|is|try|from|为)?"
                                r"[\s:=\[(]*(?:\d|\.\d)", tail)
                    or re.match(r"(?:to|at|=|:)\s*(?:the )?(?:maximum|minimum|largest|smallest|最高|最低)", tail)
                    or re.match(r"[:=]\s*['\"]?(?:true|false|adamw?|sgd|relu|gelu)\b", tail)
                    or re.search(r"(?:always use|always choose|固定使用).{0,20}(?:largest|smallest|最大|最小).{0,16}$",
                                 text[:match.start()])):
                blocked.setdefault(field, []).append(match.group())
    return blocked


def quarantine(registry, parent):
    blocked = violations(parent)
    if not blocked:
        return parent, {}
    path = registry / "registry.json"
    state = read_json(path)
    changes = {field: "" for field in blocked}
    version = "review-" + digest_json([state["current"], changes])[:20]
    cleaned = parent.model_copy(update={**changes, "policy_version": version,
                                        "parent_policy_version": parent.policy_version, "patch_id": None})
    state.setdefault("quarantined_policies", []).append(
        dict(original=state["current"], blocked=blocked, replacement=version, release=state.pop("release", None)))
    state["current"] = cleaned.model_dump(mode="json")
    write_json(path, state)
    return cleaned, blocked
