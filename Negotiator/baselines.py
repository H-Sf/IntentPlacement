"""Naive baselines (greedy best-fit and random) evaluated with the MILP semantics.

An intent counts as satisfied if all its services are placed, the sum of the latencies of the
distinct nodes hosting them is <= its latency SLO, and the bandwidth rule of the pre-check holds.
Each service is placed at most once (as in the MILP); capacities are respected.
Reported: number of satisfied intents, score S (= number of satisfied intents, since no SLO is
relaxed) and C_lat (sum, over satisfied intents, of the latencies of their distinct nodes).

Notebook usage:
    from baselines import load_network, ground_truth, translated, greedy_best_fit, random_baseline
    net = load_network("../Data/dataset_4_profiles.json")
    intents = ground_truth("../Data/ground_truth_reformulated.json")          # or translated(net, path)
    print(greedy_best_fit(net, intents))   # {'placed': .., 'S': .., 'C_lat': ..}

Command line:
    python baselines.py dataset.json ground_truth_reformulated.json formatted_translator.json
"""
import json, random, statistics as st, sys


def load_network(path):
    data = json.load(open(path))
    return {
        "R": list(data["services"][0]["resources"]),
        "S": {s["id"]: s["resources"] for s in data["services"]},
        "N": {n["id"]: n["capacity"] for n in data["nodes"]},
        "L": {n: sum(v) / len(v) for n, v in data["latency"].items()},
    }


def ground_truth(path):
    return [{"id": x["id"], "services": x["services"], "SLO": x.get("SLO") or {}}
            for x in json.load(open(path))["intents"]]


def translated(net, path):  # services outside the catalog are dropped, as in clean_formatted
    return [{"id": x["id"], "services": [s for s in x["services"] if s in net["S"]],
             "SLO": x.get("SLO") or {}}
            for x in json.load(open(path))["intentions"]]


def evaluate(net, intents, assign):
    S, L = net["S"], net["L"]
    placed, c_lat = 0, 0.0
    for it in intents:
        sv, slo = it["services"], it["SLO"]
        if any(s not in assign for s in sv):
            continue
        lat = sum(L[x] for x in set(assign[s] for s in sv))
        if slo.get("latency") is not None and lat > slo["latency"]:
            continue
        if slo.get("bandwidth") is not None and sum(S[s]["BW"] for s in sv) < slo["bandwidth"]:
            continue
        placed += 1
        c_lat += lat
    return {"placed": placed, "S": float(placed), "C_lat": c_lat}


def _fits(net, rem, n, s):
    return all(rem[n][r] >= net["S"][s][r] for r in net["R"])


def greedy_best_fit(net, intents):
    R, S, N, L = net["R"], net["S"], net["N"], net["L"]
    rem = {n: dict(c) for n, c in N.items()}
    assign = {}
    for it in intents:
        slo, tmp = it["SLO"].get("latency"), []
        for s in it["services"]:
            if s in assign:
                continue
            cand = [(sum((rem[n][r] - S[s][r]) / N[n][r] for r in R if N[n][r] > 0), n)
                    for n in N if _fits(net, rem, n, s) and (slo is None or L[n] <= slo)]
            if not cand:  # rollback this intent
                for t, n in tmp:
                    for r in R:
                        rem[n][r] += S[t][r]
                    del assign[t]
                break
            n = min(cand)[1]
            assign[s] = n
            tmp.append((s, n))
            for r in R:
                rem[n][r] -= S[s][r]
    return evaluate(net, intents, assign)


def random_baseline(net, intents, runs=1000, seed=0):
    R, S, N = net["R"], net["S"], net["N"]
    rng, res = random.Random(seed), []
    svs0 = sorted({s for it in intents for s in it["services"]})
    for _ in range(runs):
        rem = {n: dict(c) for n, c in N.items()}
        assign, svs = {}, svs0[:]
        rng.shuffle(svs)
        for s in svs:
            cand = [n for n in N if _fits(net, rem, n, s)]
            if cand:
                n = rng.choice(cand)
                assign[s] = n
                for r in R:
                    rem[n][r] -= S[s][r]
        res.append(evaluate(net, intents, assign)["placed"])
    return {"mean": st.mean(res), "std": st.stdev(res), "max": max(res)}


if __name__ == "__main__":
    net = load_network(sys.argv[1])
    for name, intents in [("ground truth", ground_truth(sys.argv[2])),
                          ("translated", translated(net, sys.argv[3]))]:
        print(name, len(intents), "greedy", greedy_best_fit(net, intents),
              "random", random_baseline(net, intents))
