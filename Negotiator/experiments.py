"""Experiment helpers: isolated upper bound, latency-scaling grid, summary rows, lambda study."""
import itertools
import json
import math
from copy import deepcopy

import pandas as pd

from negotiator import negotiate
from scoring import node_latencies, plan_score, select_best


def scale_latency(data, factor):
    """Same topology with every node latency multiplied by `factor` (input JSON only; the MILP
    is untouched)."""
    d = deepcopy(data)
    d["latency"] = {n: [v * factor for v in (lst if isinstance(lst, list) else [lst])]
                    for n, lst in d["latency"].items()}
    return d


# ------------------------------------------------------------------ isolated upper bound

def _min_latency_alone(data, services):
    """Smallest aggregated latency (sum of L_n over distinct nodes) with which this intent alone
    fits on the empty network; None if impossible."""
    res = list(data["services"][0]["resources"])
    S = {s["id"]: s["resources"] for s in data["services"]}
    N = {n["id"]: n["capacity"] for n in data["nodes"]}
    L = node_latencies(data)
    order = sorted(N, key=lambda n: L[n])
    best = None
    for r in range(1, min(len(services), 3) + 1):
        for sub in itertools.combinations(order, r):
            c = sum(L[n] for n in sub)
            if best is not None and c >= best:
                continue
            for a in itertools.product(sub, repeat=len(services)):
                if set(a) != set(sub):
                    continue
                if all(sum(S[s][q] for s, n in zip(services, a) if n == m) <= N[m][q]
                       for m in sub for q in res):
                    best = c
                    break
    return best


def isolated_bounds(data, intents, book):
    """For each intent ALONE on the empty network: first relaxation level (all candidate
    dimensions relaxed together) at which it becomes feasible, None if never. Upper bound of what
    the Negotiator can recover (collective conflicts only reduce it)."""
    S = {s["id"]: s["resources"] for s in data["services"]}
    rows = []
    for it in intents:
        pid, slo = it.get("profile_id"), it.get("SLO") or {}
        K = book.K(pid)
        ml = _min_latency_alone(data, it["services"])
        bw = sum(S[s]["BW"] for s in it["services"])
        first = None
        for k in range(K + 1):
            t = book.thresholds(slo, pid, k, {"latency", "bandwidth"})
            if (ml is not None and (t.get("latency") is None or ml <= t["latency"])
                    and (t.get("bandwidth") is None or bw >= t["bandwidth"])):
                first = k
                break
        rows.append({"id": it["id"], "profile": (pid or "").split("_")[0], "K": K,
                     "min_latency": ml, "sum_bw": bw, "first_feasible_level": first})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summaries

def summarize(result, label=""):
    """One row of metrics for a negotiate() result."""
    base, best, prof = result["baseline"], result["best"], result["profile_of"]
    relaxed = [i for i in best["placed"] if best["levels"][i] > 0]
    deltas = [result_delta(result, i, best["levels"][i]) for i in relaxed]
    llm = result["llm"]
    return {
        "mode": label, "n_intents": result["n_intents"],
        "placed_nominal": len(base["placed"]), "placed_best": len(best["placed"]),
        "recovered": len(best["placed"]) - len(base["placed"]),
        "score_nominal": round(base["score"], 3), "score_best": round(best["score"], 3),
        "best_iteration": best["iteration"], "iterations_run": len(result["candidates"]) - 1,
        "n_relaxed_placed": len(relaxed),
        "mean_delta_relaxed": round(sum(deltas) / len(deltas), 3) if deltas else 0.0,
        "C_lat_nominal": round(base["total_latency"], 1), "C_lat_best": round(best["total_latency"], 1),
        "llm_calls": llm["calls"], "llm_cache_hits": llm["cache_hits"],
        "llm_refused": llm["refused"], "llm_invalid": llm["invalid"], "llm_errors": llm["errors"],
        "llm_time_s": round(llm["llm_time_s"], 2), "milp_time_s": round(result["milp_time_s"], 2),
        "elapsed_s": round(result["elapsed_s"], 2),
    }


def result_delta(result, intent_id, level):
    return result["_book"].delta(result["profile_of"][intent_id], level)


def rescore(result, book, lam):
    """Re-selects the best plan among the stored candidates for another lambda (no new solve,
    no new LLM call). Returns (iteration, score, number placed)."""
    cands = []
    for c in result["candidates"]:
        c2 = dict(c)
        c2["score"] = plan_score(c["placed"], c["levels"], result["profile_of"], book, lam)
        cands.append(c2)
    b = select_best(cands)
    return b["iteration"], round(b["score"], 3), len(b["placed"])


def lambda_study(result, book, lams=(0.1, 0.3, 0.5, 0.7, 0.9)):
    return pd.DataFrame([dict(zip(("lambda", "best_iteration", "score", "placed"),
                                  (lam,) + rescore(result, book, lam))) for lam in lams])


# ------------------------------------------------------------------ grid

def run(data, intents, book, provider, lam, max_iterations=None, verbose=False):
    return negotiate(data, intents, book, provider=provider, lam=lam,
                     max_iterations=max_iterations, verbose=verbose)


def run_grid(data, intents, book, factors, providers, lam=0.5, verbose=False):
    """providers: {"rule": None, "llm": provider, ...}. For every latency factor, runs the
    no-negotiation baseline (max_iterations=0) and each provider. Returns (DataFrame, results)."""
    rows, results = [], {}
    for f in factors:
        d = scale_latency(data, f)
        for name, prov in [("none", None)] + list(providers.items()):
            r = run(d, intents, book, prov, lam, max_iterations=0 if name == "none" else None,
                    verbose=verbose)
            results[(f, name)] = r
            row = summarize(r, name)
            row["latency_factor"] = f
            rows.append(row)
    df = pd.DataFrame(rows)
    first = ["latency_factor", "mode"]
    return df[first + [c for c in df.columns if c not in first]], results


def save_result(result, path):
    """JSON-serializable dump of a negotiate() result."""
    r = {k: v for k, v in result.items() if k != "_book"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2, default=list)
