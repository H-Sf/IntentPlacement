"""Intent Negotiator (paper, "Negotiation procedure").

Takes Formatted Intents {id, services, SLO, profile_id, [description]} (Translator output, or the
ground truth converted by adapters.py), the network situation, and loops with the UNCHANGED
Placement Plan Generator (placement_generator.generate_plan):

  1. plan = generate_plan(...)               -> placed / unplaced intents with causes
  2. for each unplaced intent with k < K_p, the cause gives the candidate dimensions
  3. an LLM (or, with provider=None, the rule "relax every candidate") selects a subset
  4. only if the subset is non empty: k += 1 and D_i |= subset (cumulative); thresholds are
     recomputed from the NOMINAL SLO with the paper's formulas (relaxation.ProfileBook)
  5. stop when nothing is unplaced, nothing is relaxed, or after max_p K_p iterations
  6. return the plan maximizing S(pi) (ties: smallest C_lat, then earliest plan)

The profile of an intent is never changed. Python alone computes the thresholds.
"""
import json
import re
import time

from llm_providers import ProviderConfigError
from placement_generator import generate_plan
from scoring import node_latencies, plan_latency, plan_score, select_best


class NegotiatorError(RuntimeError):
    pass


# --------------------------------------------------------------------------- causes

def candidate_dimensions(cause, slo):
    """Dimensions that the exclusion cause makes worth relaxing (only those present in the SLO).

    pre-check (i)  service fits on no node            -> none
    pre-check (ii) latency lower bound > latency SLO  -> latency
    pre-check (iii) service bandwidth < bandwidth SLO -> bandwidth
    MILP, insufficient remaining capacity             -> none (no SLO relaxation helps)
    MILP, solver status other than Optimal            -> none
    MILP, generic conflict (capacity / latency SLO)   -> latency (bandwidth never enters the MILP)
    """
    c = str(cause).lower()
    has = lambda d: slo.get(d) is not None
    m = re.match(r"pre-check \((i|ii|iii)\)", c)
    if m:
        return {"i": [], "ii": ["latency"] if has("latency") else [],
                "iii": ["bandwidth"] if has("bandwidth") else []}[m.group(1)]
    if c.startswith("milp:"):
        if "insufficient remaining capacity" in c or "solver status" in c:
            return []
        return ["latency"] if has("latency") else []
    return []


def commit_relaxation(state, selected):
    """Applies a decision. An empty selection does NOT consume a level."""
    if not selected:
        return False
    state["level"] += 1
    state["dims"] |= set(selected)
    return True


# --------------------------------------------------------------------------- LLM

def build_prompt(view, cause, level, K, cands, current, nxt, plan, data):
    return f"""
You are the Intent Negotiator in an SLO-aware cloud-continuum placement framework.

An intent could not be placed. Decide whether relaxing one or more of the CANDIDATE numerical
SLO dimensions by one level is justified by the placement failure. You must NOT change the
intent's profile, services or meaning, nor add a new SLO dimension.

INTENT:
{json.dumps(view, ensure_ascii=False)}

PLACEMENT FAILURE CAUSE:
{cause}

RELAXATION LEVEL: {level} -> {level + 1} (maximum allowed for this profile: {K})

CANDIDATE DIMENSIONS:
{json.dumps(cands)}

THRESHOLDS IF A DIMENSION IS RELAXED TO THE NEXT LEVEL (computed by the system):
{json.dumps({d: {"current": current.get(d), "next": nxt.get(d)} for d in cands})}

CURRENT PLACEMENT PLAN:
{json.dumps({
    "placed_intentions": plan.get("placed_intentions", []),
    "unplaced_intentions": [{"id": u["id"], "cause": u["cause"]}
                            for u in plan.get("unplaced_intentions", [])],
    "service_assignments": plan.get("service_assignments", {})
}, ensure_ascii=False)}

NETWORK SITUATION:
{json.dumps({"nodes": data.get("nodes", []), "latency": data.get("latency", {})},
            ensure_ascii=False)}

RULES:
1. Choose only from the candidate dimensions listed above; an empty list is allowed.
2. Choose an empty list if the failure cannot reasonably be addressed by relaxing these dimensions.
3. Do not invent or calculate thresholds; the system applies them.
4. Do not claim that placement will become feasible; the generator will test it.
5. Safety-critical requirements must be treated conservatively.

Return JSON only:
{{"relaxed_dimensions": ["latency"], "explanation": "Short explanation grounded in the cause."}}
""".strip()


def _decide(provider, stats, view, cause, level, K, cands, current, nxt, plan, data):
    """Returns (selected dimensions, status, explanation).
    status: rule | selected | refused (empty list) | invalid (ignored) | error (ignored)."""
    if provider is None:
        return sorted(cands), "rule", "rule-based: every candidate dimension is relaxed"
    prompt = build_prompt(view, cause, level, K, cands, current, nxt, plan, data)
    t = time.perf_counter()
    try:
        decision = provider.generate_json(prompt)
    except ProviderConfigError:
        raise                                      # bad key/model/quota: stop the whole run
    except Exception as e:                         # transient failure: ignore this proposal
        stats["errors"] += 1
        return [], "error", str(e)[:200]
    finally:
        stats["calls"] += 1
        if getattr(provider, "last_from_cache", False):
            stats["cache_hits"] += 1
        else:
            stats["llm_time_s"] += time.perf_counter() - t
    expl = str(decision.get("explanation", ""))[:300]
    sel = decision.get("relaxed_dimensions")
    if not isinstance(sel, list) or not all(isinstance(x, str) for x in sel):
        stats["invalid"] += 1
        return [], "invalid", "relaxed_dimensions is not a list of strings"
    sel = sorted({x.strip().lower() for x in sel})
    if not set(sel) <= set(cands):
        stats["invalid"] += 1
        return [], "invalid", f"unsupported dimensions {sel}, allowed {cands}"
    if not sel:
        stats["refused"] += 1
        return [], "refused", expl
    return sel, "selected", expl


# --------------------------------------------------------------------------- main loop

def _silence_solver():
    try:
        import pulp
        pulp.LpSolverDefault.msg = False
    except Exception:
        pass


def negotiate(data, intents, book, provider=None, lam=0.5, max_iterations=None, verbose=True):
    """Runs the Generator <-> Negotiator loop. max_iterations=0 gives the no-negotiation baseline."""
    t_all = time.perf_counter()
    _silence_solver()
    known_services = {s["id"] for s in data["services"]}
    L = node_latencies(data)

    prepared, invalid, unknown = {}, [], []
    for it in intents:
        services = it.get("services") or []
        bad = sorted(set(services) - known_services)
        if not services or bad:
            invalid.append({"id": it.get("id"),
                            "reason": f"unknown services {bad}" if bad else "no service"})
            continue
        pid = it.get("profile_id")
        if not book.known(pid):
            unknown.append({"id": it["id"], "profile_id": pid})     # kept, never relaxed (K=0)
        prepared[it["id"]] = {"description": it.get("description", ""), "services": list(services),
                              "SLO": {k: v for k, v in (it.get("SLO") or {}).items()
                                      if v is not None},
                              "profile_id": pid}
    if not prepared:
        raise NegotiatorError("No usable intent.")

    profile_of = {i: p["profile_id"] for i, p in prepared.items()}
    services_of = {i: p["services"] for i, p in prepared.items()}
    state = {i: {"level": 0, "dims": set()} for i in prepared}
    trace = {i: {"profile_id": profile_of[i], "K": book.K(profile_of[i]), "history": []}
             for i in prepared}
    if max_iterations is None:
        max_iterations = max(book.K(p) for p in profile_of.values())
    stats = {"calls": 0, "cache_hits": 0, "refused": 0, "invalid": 0, "errors": 0,
             "llm_time_s": 0.0}
    candidates, milp_s = [], 0.0

    for it in range(max_iterations + 1):
        cur = {i: book.thresholds(p["SLO"], p["profile_id"], state[i]["level"], state[i]["dims"])
               for i, p in prepared.items()}
        plan = generate_plan(data, [{"id": i, "description": p["description"],
                                     "services": p["services"], "SLO": cur[i]}
                                    for i, p in prepared.items()])
        milp_s += plan["times"]["precheck"] + plan["times"]["solve"]
        placed = list(plan["placed_intentions"])
        levels = {i: s["level"] for i, s in state.items()}
        cand = {
            "iteration": it, "placed": placed,
            "unplaced": [u["id"] for u in plan["unplaced_intentions"]],
            "levels": levels, "dims": {i: sorted(s["dims"]) for i, s in state.items()},
            "thresholds": cur, "assignment": plan["service_assignments"],
            "solver_status": plan["solver_status"],
            "total_latency": plan_latency(placed, plan["service_assignments"], services_of, L),
            "score": plan_score(placed, levels, profile_of, book, lam),
        }
        candidates.append(cand)
        if verbose:
            print(f"[iteration {it}] placed {len(placed)}/{len(prepared)} | "
                  f"S={cand['score']:.3f} | C_lat={cand['total_latency']:.1f}")

        unplaced = {u["id"]: u["cause"] for u in plan["unplaced_intentions"]}
        if not unplaced or it >= max_iterations:
            break

        proposed = False
        for i, cause in unplaced.items():
            st, pid = state[i], profile_of[i]
            K = book.K(pid)
            rec = {"iteration": it, "cause": cause}
            if st["level"] >= K:
                rec["status"] = "max_level" if K > 0 else "not_relaxable"
                trace[i]["history"].append(rec)
                continue
            cands = candidate_dimensions(cause, cur[i])
            rec["candidates"] = cands
            if not cands:
                rec["status"] = "no_candidate"
                trace[i]["history"].append(rec)
                continue
            nxt = book.thresholds(prepared[i]["SLO"], pid, st["level"] + 1, set(cands) | st["dims"])
            view = {"id": i, "description": prepared[i]["description"],
                    "services": prepared[i]["services"], "profile_id": pid, "SLO": cur[i]}
            sel, status, expl = _decide(provider, stats, view, cause, st["level"], K, cands,
                                        cur[i], nxt, plan, data)
            rec.update({"selected": sel, "status": status, "explanation": expl})
            trace[i]["history"].append(rec)
            if commit_relaxation(st, sel):
                proposed = True
                if verbose:
                    print(f"   {i} ({pid.split('_')[0]}): level {st['level'] - 1}->{st['level']}, "
                          f"relaxed {sel} [{status}]")
        if not proposed:
            if verbose:
                print("   no relaxation proposed; stopping")
            break

    for i, s in state.items():
        trace[i].update({"final_level": s["level"], "final_dims": sorted(s["dims"])})
    return {
        "lambda": lam, "provider": getattr(provider, "provider_name", "rule-based")
        if provider is not None else "rule-based",
        "model": getattr(provider, "model", None),
        "n_intents": len(prepared), "invalid_intents": invalid, "unknown_profile": unknown,
        "candidates": candidates, "baseline": candidates[0], "best": select_best(candidates),
        "profile_of": profile_of, "trace": trace, "llm": stats,
        "milp_time_s": milp_s, "elapsed_s": time.perf_counter() - t_all,
        "_book": book,                      # not serialized (see experiments.save_result)
    }
