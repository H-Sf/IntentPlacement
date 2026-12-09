"""Placement Plan Generator: feasibility pre-check + MILP (PuLP/CBC).

generate_plan(data, intents) returns the plan as a dictionary and writes nothing to disk.
The caller (e.g. the Generator <-> Negotiator loop) decides what to display or save.
"""
import time
import json
from pulp import LpProblem, LpMinimize, LpVariable, lpSum, LpStatus


def generate_plan(data, intents=None):
    """
    data    : dict with "services", "nodes", "latency" (network situation).
    intents : list of dicts like data["intentions"]:
              {"id", "services", "SLO" (or "QoS"): {"latency", "bandwidth"}, "description"}.
              Defaults to data["intentions"]. A missing SLO key means "no constraint".
    """
    if intents is None:
        intents = data["intentions"]

    # =========================================
    # Data preparation
    # =========================================
    # R: resource types (CPU, MEM, DISK, BW)
    resources = list(data["services"][0]["resources"].keys())

    # S: services
    services = {}
    for s in data["services"]:
        services[s["id"]] = s["resources"].copy()
        services[s["id"]]["name"] = s["name"]

    # N: nodes (L_n = mean of the node latency list)
    nodes = {}
    for node in data["nodes"]:
        nid = node["id"]
        nodes[nid] = node["capacity"].copy()
        lat_list = data["latency"][nid]
        nodes[nid]["L"] = sum(lat_list) / len(lat_list)

    # I0: intentions received as input
    intentions_all = {}
    for inten in intents:
        intentions_all[inten["id"]] = {
            "services": inten["services"],
            "SLO": inten.get("SLO", inten.get("QoS")) or {},
            "description": inten.get("description", ""),
        }

    # =========================================
    # Feasibility pre-check (individual infeasibility)
    # =========================================
    t0 = time.perf_counter()

    # N_s: nodes whose resource capacities can accommodate service s
    N_s = {
        s: [n for n in nodes if all(services[s][r] <= nodes[n][r] for r in resources)]
        for s in services
    }

    intentions = {}   # I: intentions that passed the pre-check
    unplaced = {}     # unplaced intentions with their causes

    for i, inten in intentions_all.items():
        slo = inten["SLO"]
        lat_slo = slo.get("latency")
        bw_slo = slo.get("bandwidth")
        cause = None

        # (i) one of its services fits on no node
        no_fit = [s for s in inten["services"] if not N_s[s]]
        if no_fit:
            cause = f"pre-check (i): service(s) {no_fit} fit on no node"

        # (ii) lower bound on the aggregate latency exceeds the latency SLO
        elif lat_slo is not None:
            lb = max(min(nodes[n]["L"] for n in N_s[s]) for s in inten["services"])
            if lb > lat_slo:
                cause = (f"pre-check (ii): latency lower bound {lb:.2f} "
                         f"> latency SLO {lat_slo}")

        # (iii) total bandwidth required by its services < bandwidth SLO
        if cause is None and bw_slo is not None:
            total_bw = sum(services[s]["BW"] for s in inten["services"])
            if total_bw < bw_slo:
                cause = (f"pre-check (iii): bandwidth required by services {total_bw} "
                         f"< bandwidth SLO {bw_slo}")

        if cause:
            unplaced[i] = cause
        else:
            intentions[i] = inten

    precheck_time = time.perf_counter() - t0

    # =========================================
    # MILP on the remaining intentions
    # =========================================
    placed = []
    assignment = {}
    objective_value = None
    solver_status = "not run (no intention left after the pre-check)"
    solve_time = 0.0

    if intentions:
        prob = LpProblem("multi_intention_service_placement", LpMinimize)

        # Decision variables
        x = {(s, n): LpVariable(f"x_{s}_{n}", cat="Binary")
             for s in services for n in nodes}
        y = {(i, n): LpVariable(f"y_{i}_{n}", cat="Binary")
             for i in intentions for n in nodes}
        z = {i: LpVariable(f"z_{i}", cat="Binary") for i in intentions}

        # Exclusion penalty: strictly larger than sum_i sum_n L_n
        LAMBDA = len(intentions) * sum(nodes[n]["L"] for n in nodes) + 1

        # Objective
        prob += (LAMBDA * lpSum(1 - z[i] for i in intentions)
                 + lpSum(nodes[n]["L"] * y[i, n] for i in intentions for n in nodes))

        # Placement of services: at most one node
        for s in services:
            prob += lpSum(x[s, n] for n in nodes) <= 1, f"place_{s}"

        # Intention placement: placed only if all its services are placed
        for i in intentions:
            for s in intentions[i]["services"]:
                prob += lpSum(x[s, n] for n in nodes) >= z[i], f"retain_{i}_{s}"

        # No orphan services
        for s in services:
            prob += (lpSum(x[s, n] for n in nodes)
                     <= lpSum(z[i] for i in intentions if s in intentions[i]["services"])), \
                    f"orphan_{s}"

        # Linking x, y and z
        for i in intentions:
            for n in nodes:
                for s in intentions[i]["services"]:
                    prob += y[i, n] >= x[s, n] + z[i] - 1, f"link_{i}_{s}_{n}"
                prob += y[i, n] <= z[i], f"link_z_{i}_{n}"
                prob += y[i, n] <= lpSum(x[s, n] for s in intentions[i]["services"]), \
                        f"link_x_{i}_{n}"

        # Resource capacity
        for n in nodes:
            for r in resources:
                prob += (lpSum(services[s][r] * x[s, n] for s in services) <= nodes[n][r],
                         f"cap_{n}_{r}")

        # Intention-level latency SLO
        for i in intentions:
            lat_slo = intentions[i]["SLO"].get("latency")
            if lat_slo is not None:
                prob += (lpSum(nodes[n]["L"] * y[i, n] for n in nodes) <= lat_slo), f"lat_{i}"

        # Solve
        t0 = time.perf_counter()
        prob.solve()
        solve_time = time.perf_counter() - t0
        solver_status = LpStatus[prob.status]

        if solver_status == "Optimal":
            objective_value = prob.objective.value()
            for (s, n), var in x.items():
                if var.value() > 0.5:
                    assignment[s] = n
            for i in intentions:
                if z[i].value() > 0.5:
                    placed.append(i)

            # Remaining capacity after the plan (to report the cause of MILP rejections)
            remaining = {n: {r: nodes[n][r] for r in resources} for n in nodes}
            for s, n in assignment.items():
                for r in resources:
                    remaining[n][r] -= services[s][r]

            for i in intentions:
                if i in placed:
                    continue
                blocked = []
                for s in intentions[i]["services"]:
                    if s in assignment:
                        continue
                    if not any(all(services[s][r] <= remaining[n][r] for r in resources)
                               for n in N_s[s]):
                        blocked.append(s)
                if blocked:
                    unplaced[i] = ("MILP: conflict with the placed intentions, "
                                   f"insufficient remaining capacity for service(s) {blocked}")
                else:
                    unplaced[i] = ("MILP: conflict with the placed intentions "
                                   "(capacity / latency SLO)")
        else:
            for i in intentions:
                unplaced[i] = f"MILP: solver status {solver_status}"

    # =========================================
    # Result (returned, not written)
    # =========================================
    return {
        "plan": "complete" if len(placed) == len(intentions_all) else "partial",
        "placed_intentions": placed,
        "service_assignments": assignment,
        "unplaced_intentions": [
            {"id": i, "description": intentions_all[i]["description"], "cause": cause}
            for i, cause in unplaced.items()
        ],
        "objective": objective_value,
        "solver_status": solver_status,
        "times": {"precheck": precheck_time, "solve": solve_time},
        "service_names": {s: services[s]["name"] for s in services},
        "descriptions": {i: intentions_all[i]["description"] for i in intentions_all},
    }


def print_plan(result):
    """Display of a plan returned by generate_plan."""
    print(f"\nPlan: {result['plan']}")
    if result["objective"] is not None:
        print("Objective value:", result["objective"])
    print("Solver status:", result["solver_status"])
    print("Pre-check time:", round(result["times"]["precheck"], 4), "s | "
          "solve time:", round(result["times"]["solve"], 4), "s")

    print("\nPlaced intentions:")
    for i in result["placed_intentions"]:
        print(f" - {i} ({result['descriptions'][i]})")

    print("\nService placement:")
    for s, n in result["service_assignments"].items():
        print(f" - Service {s} ({result['service_names'][s]}) -> Node {n}")

    print("\nUnplaced intentions:")
    for u in result["unplaced_intentions"]:
        print(f" - {u['id']} ({u['description']}): {u['cause']}")


def save_plan(result, path="placement_plan.json"):
    """Writes the plan (the same content as before) to a JSON file."""
    keys = ("plan", "placed_intentions", "service_assignments", "unplaced_intentions")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: result[k] for k in keys}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else "dataset_4.json"
    with open(dataset, "r") as f:
        data = json.load(f)
    result = generate_plan(data)
    print_plan(result)
    save_plan(result)
    print("\nplacement_plan.json written")
