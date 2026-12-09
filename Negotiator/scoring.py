"""Plan score S(pi) and plan selection (paper, "Relaxation cost" and "Plan selection").

Replaces select_best_plan.py: delta is the one of relaxation.ProfileBook (k*alpha_c/alpha_max),
the same function used by the Negotiator, so the score cannot diverge from the paper.
"""


def node_latencies(data):
    """L_n = mean of the node latency list (same definition as the Placement Plan Generator)."""
    return {n: sum(v) / len(v) if isinstance(v, list) else float(v)
            for n, v in data["latency"].items()}


def plan_latency(placed, assignment, services_of, L):
    """C_lat(pi): per placed intent, sum of L_n over the DISTINCT nodes hosting its services."""
    return sum(sum(L[n] for n in {assignment[s] for s in services_of[i]}) for i in placed)


def plan_score(placed, levels, profile_of, book, lam):
    """S(pi) = sum over placed intents of (1 - lam * delta_i)."""
    return sum(1.0 - lam * book.delta(profile_of[i], levels.get(i, 0)) for i in placed)


def select_best(candidates):
    """argmax S(pi); ties broken by the smallest C_lat; remaining ties by the earliest plan
    (the one with the fewest relaxations). Each candidate has "score" and "total_latency"."""
    return max(candidates, key=lambda c: (c["score"], -c["total_latency"], -c["iteration"]))
