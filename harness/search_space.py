"""Shared, training-free checks for a concrete edit and a feasible rule action."""
from itertools import combinations, product
from math import ceil, floor, isfinite, nextafter, inf
import operator

LIMITS = {"gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le}


def memory_bundles(items, data, parent_id, limit, decision=None):
    """Only cited, measured alternatives may supersede ordinary rule restrictions."""
    rule = (decision or {}).get("source") == "rules"
    if data.get("assigned") or (not rule and (data["facts"].get("turn") != 1 or not limit)):
        return {}
    parent = data["configs"].get(parent_id, {})
    result = {}
    for item in items:
        if (item.get("source") != "distilled" or item.get("evidence_grade") != "A"
                or item.get("direction") != "positive"
                or item.get("retrieval_match", {}).get("class") != "exact"
                or ("search_mode" not in (decision or {})
                    and item["retrieval_match"].get("confidence_multiplier", 0) < 0.5)):
            continue
        action = item.get("action") or {}
        edits = action.get("changes")
        if not edits and len(action.get("tested_changes", [])) == 1:
            edits = action["tested_changes"][0]
        if not edits or len(edits) > 5 or (not rule and len(edits) <= limit):
            continue
        update = {e["parameter"]: e["after"] for e in edits if e.get("parameter") in parent
                  and "after" in e and e.get("before") == parent[e["parameter"]] != e["after"]}
        cfg = {**parent, **update}
        if not update.keys() <= data["space"].keys():
            continue
        if len(update) == len(edits) and cfg not in data["configs"].values() and legal_config(data, cfg):
            result[item["experience_id"]] = update
    return result


def cited_bundle(bundles, cited, changes):
    actual = {e["parameter"]: e["after"] for e in changes}
    return next((key for key in cited if bundles.get(key) == actual), None)


def in_range(spec, value):
    if spec["type"] in ("int", "float", "number"):
        if type(value) not in (int, float) or not isfinite(value):
            return False
        if spec["type"] == "int" and type(value) != int:
            return False
    return (("choices" not in spec or value in spec["choices"]) and
            all(compare(value, spec[k]) for k, compare in LIMITS.items() if k in spec))


def legal_config(data, config):
    """Check cross-field constraints on the realized configuration, not just overrides."""
    for name, spec in data["space"].items():
        if name not in config:  # Some backends only materialize the effective overrides.
            continue
        if not in_range(spec, config[name]):
            return False
        if spec.get("derived_from") and config[name] != config.get(spec["derived_from"]):
            return False
    for pair in data.get("divisibility", ()):
        d = config.get(pair["divisor"])
        if not d or config.get(pair["dividend"]) is None or config[pair["dividend"]] % d:
            return False
    model = data.get("model")
    if model == "GETNext":
        if sum(config.get(k + "-embed-dim", 0) for k in ("poi", "user", "time", "cat")) % 2:
            return False
    if model == "STHR":
        if any(config.get(k, 0) % 2 for k in ("st_total_key_depth", "st_total_value_depth", "global_num_hidden")):
            return False
    return True


def attach_constraints(data, model, profile):
    data["model"] = model
    data["divisibility"] = list(profile.get("divisibility", ()))
    if model == "TrajGPT":
        data["divisibility"].append(dict(dividend="d_embed", divisor="num_heads"))
    for k, spec in data["space"].items():
        derived = profile["parameters"].get(k, {}).get("derived_from")
        if derived:
            spec["derived_from"] = derived


def joint_requirements(action, categories):
    req = {}
    if action.min_changes > 1:
        req["min_changes"] = action.min_changes
    if action.required_parameters:
        req["required_parameters"] = sorted(action.required_parameters)
    if action.required_categories:
        req["required_categories"] = sorted(action.required_categories)
        req["categories"] = categories
    return req


def covers(req, keys):
    return (len(keys) >= req.get("min_changes", 1)
            and set(req.get("required_parameters", ())) <= set(keys)
            and set(req.get("required_categories", ())) <= {req.get("categories", {}).get(k) for k in keys})


def alternatives(data, key, parent, domain):
    """Discrete choices are exact. For ranges, seek legal witnesses, never prescribe these values."""
    if "choices" in domain:
        return domain["choices"]
    spec = data["space"][key]
    old = parent[key]
    direction = domain.get("direction")
    width = len(data["configs"]) + 2
    if spec["type"] == "int":
        lo = max(spec.get("ge", -inf), floor(spec["gt"]) + 1 if "gt" in spec else -inf)
        hi = min(spec.get("le", inf), ceil(spec["lt"]) - 1 if "lt" in spec else inf)
        lo = max(lo, domain.get("ge", -inf))
        hi = min(hi, domain.get("le", inf))
        if direction == "increase":
            lo = max(lo, old + 1)
        elif direction == "decrease":
            hi = min(hi, old - 1)
        coupled = any(key in (p["dividend"], p["divisor"]) for p in data.get("divisibility", ()))
        if coupled and hi - lo <= 4096:
            # A joint change can make a width legal for a different head count.
            return [v for v in range(ceil(lo), floor(hi) + 1) if v != old]
        else:
            # Two parity classes suffice for even-dimension constraints.
            pool = [old + s * i for i in range(1, 2 * width + 1) for s in (-1, 1)]
            for p in data.get("divisibility", ()):
                if key == p["dividend"] and (d := parent.get(p["divisor"])):
                    pool.extend([old + d * i for i in range(-width, width+1)])
                if key == p["divisor"] and (n := parent.get(p["dividend"])):
                    pool.extend([1, n])
                    for i in range(1, min(10000, int(abs(n)**.5)) + 1):
                        if n % i == 0:
                            pool.extend([i, n // i])
    else:
        pool = []
        for sign in (1, -1):
            v = old
            if "ge" in domain:
                lo = max(domain["ge"], spec.get("ge", -inf), nextafter(spec.get("gt", -inf), inf))
                hi = min(domain["le"], spec.get("le", inf), nextafter(spec.get("lt", inf), -inf))
                if lo > hi:
                    return []
                v = lo if sign == 1 else hi
                pool.append(v)
            for _ in range(width):
                v = nextafter(v, inf * sign)
                if "ge" in domain and not lo <= v <= hi:
                    break
                pool.append(v)
    if spec["type"] == "int" and "ge" in domain:
        pool.extend(range(ceil(lo), min(floor(hi) + 1, ceil(lo) + width * 2)))
    return list(dict.fromkeys(v for v in pool if v != old and in_range(spec, v)
                              and ("ge" not in domain or domain["ge"] <= v <= domain["le"])
                              and (direction != "increase" or v > old)
                              and (direction != "decrease" or v < old)))


def feasible_domain(data, parent, allowed, limit, req):
    """Find a witness under joint constraints. Remove infeasible choices for single edits."""
    if not allowed or not covers(req, allowed):
        return {}
    options = {k: alternatives(data, k, parent, v) for k, v in allowed.items()}
    viable = {k: allowed[k] for k, opts in options.items() if opts}
    if not covers(req, viable):
        return {}
    prior = data["configs"].values()

    def valid(update):
        cfg = {**parent, **update}
        return cfg not in prior and legal_config(data, cfg)

    maximum = min(limit or len(viable), len(viable))
    if maximum == 1:
        result = {}
        for k, spec in viable.items():
            if not covers(req, [k]):
                continue
            if "choices" in spec:
                possible = [v for v in options[k] if valid({k: v})]
                if possible:
                    result[k] = dict(choices=possible)
            elif any(valid({k: v}) for v in options[k]):
                result[k] = spec
        return result
    must = set(req.get("required_parameters", ()))
    min_size = max(req.get("min_changes", 1), len(must), len(req.get("required_categories", ())))
    if min_size > maximum:
        return {}
    if maximum == len(must):
        viable = {k: v for k, v in viable.items() if k in must}
    # Equality constraints are on effective changes. Don't enumerate impossible subsets.
    linked = [(k, s["derived_from"]) for k, s in data["space"].items() if s.get("derived_from")]
    coupled = {k for link in linked for k in link}
    for p in data.get("divisibility", ()):
        coupled.update((p["dividend"], p["divisor"]))
    if data.get("model") == "GETNext":
        coupled.update(k + "-embed-dim" for k in ("poi", "user", "time", "cat"))
    if data.get("model") == "STHR":
        coupled.update(("st_total_key_depth", "st_total_value_depth", "global_num_hidden"))
    for size in range(min_size, maximum + 1):
        for extra in combinations(sorted(set(viable) - must), size - len(must)):
            keys = sorted(must.union(extra))
            if not covers(req, keys) or any((a in keys) != (b in keys) for a, b in linked):
                continue
            # Do not multiply infeasible coupled combinations by unrelated parameter ranges.
            joint = sorted(coupled.intersection(keys), key=lambda k: (len(options[k]), k))
            free = sorted(set(keys) - coupled)
            for values in product(*(options[k] for k in joint)):
                updates = dict(zip(joint, values))
                if not legal_config(data, {**parent, **updates}):
                    continue
                # N+1 distinct witnesses on a free axis cannot all be in N previous trials.
                for others in product(*(options[k][:len(prior)+1] for k in free)):
                    if valid({**updates, **dict(zip(free, others))}):
                        return viable
    return {}
