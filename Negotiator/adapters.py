"""Input adapters: everything the Negotiator reads is a list of Formatted Intents
{id, description, services, SLO, profile_id}. Only the file changes between the ground-truth
run (isolates the Negotiator) and the end-to-end run (Translator output).
"""
import json


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def from_ground_truth(path):
    """ground_truth_reformulated.json ({"intents": [... "expected_profile"]}) -> Formatted Intents."""
    with open(path, encoding="utf-8") as f:
        gt = json.load(f)["intents"]
    return [{"id": g["id"], "description": g["description"], "services": list(g["services"]),
             "SLO": dict(g.get("SLO") or {}), "profile_id": g["expected_profile"]} for g in gt]


def load_formatted(path):
    """Translator output (formatted_*.json, {"intentions": [...]})."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["intentions"]


def clean_output(out, catalog_ids, profile_ids):
    """Minimal cleaning of ONE flat Translator output {"services","latency","bandwidth","profile_id"}.
    Never alters SLO values and never invents services: it only (1) drops services that are not in
    the catalog or duplicated, (2) normalizes a profile id by its P<n> prefix (P7 ->
    P7_contextual_adaptive_instructions), an unknown profile becoming None. Every action is
    reported so that it can be counted."""
    actions, services = [], []
    for s in out.get("services") or []:
        if s in catalog_ids and s not in services:
            services.append(s)
        else:
            actions.append("service_removed:" + str(s))
    pid = out.get("profile_id")
    if pid and pid not in profile_ids:
        match = [p for p in profile_ids if p.split("_")[0] == str(pid).split("_")[0]]
        if len(match) == 1:
            actions.append("profile_normalized:" + str(pid))
            pid = match[0]
        else:
            actions.append("profile_unknown:" + str(pid))
            pid = None
    elif not pid:
        pid = None
    slo = {k: out[k] for k in ("latency", "bandwidth") if _is_num(out.get(k))}
    usable = len(services) > 0
    if not usable:
        actions.append("no_valid_service")
    return {"services": services, "profile_id": pid, "slo": slo, "usable": usable,
            "actions": actions}


def clean_formatted(intents, catalog_ids, profile_ids):
    """Applies clean_output to Formatted Intents. Returns (cleaned intents, report).
    An intent without valid service is dropped; an unknown profile is kept with profile_id=None
    (the Negotiator then never relaxes it, K=0). report = {"actions": {id: [...]}, "counts": {...}}."""
    cleaned, actions = [], {}
    for it in intents:
        flat = {"services": it.get("services"), "profile_id": it.get("profile_id"),
                **{k: (it.get("SLO") or {}).get(k) for k in ("latency", "bandwidth")}}
        res = clean_output(flat, set(catalog_ids), list(profile_ids))
        if res["actions"]:
            actions[it["id"]] = res["actions"]
        if res["usable"]:
            cleaned.append({**{k: v for k, v in it.items() if k not in ("services", "SLO", "profile_id")},
                            "services": res["services"], "SLO": res["slo"],
                            "profile_id": res["profile_id"]})
    counts = {}
    for acts in actions.values():
        for a in acts:
            key = a.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
    return cleaned, {"actions": actions, "counts": counts,
                     "dropped": [i["id"] for i in intents if i["id"] not in {c["id"] for c in cleaned}]}
