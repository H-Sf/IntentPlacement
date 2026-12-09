"""Relaxation model of the paper (Subsection "SLO Profiles and Relaxation Levels").

Single source of truth: slo_profiles.json (v2). Classes, K_p and nominal SLOs are read from it;
nothing is hard-coded. Used by the Negotiator and by the plan score, so the two cannot diverge.

    L^k = ceil(L^0 (1 + k alpha_c))        B^k = floor(B^0 (1 - k beta_c))
    delta_i = k_i alpha_c / alpha_max      (option A of the paper: alpha only, for both dimensions)
"""
import json
import math

DIMENSIONS = ("latency", "bandwidth")


def _r(x):
    # guards ceil/floor against float noise, e.g. 35 * 1.4 = 48.99999999999999
    return round(x, 9)


class ProfileBook:
    def __init__(self, path="slo_profiles.json"):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        meta = raw["meta"]
        self.classes = meta["relaxation_classes"]
        bounds = meta.get("relaxation_model", {}).get("global_bounds", {})
        self.alpha_max = float(bounds.get("alpha_max", 0.4))
        self.beta_max = float(bounds.get("beta_max", 0.4))
        self.profiles = {}
        for p in raw["profiles"]:
            c = self.classes[p["relaxation_class"]]
            K = int(p["max_levels"])
            k_cap = min(math.floor(self.alpha_max / c["alpha"] + 1e-9),
                        math.floor(self.beta_max / c["beta"] + 1e-9))
            if K > k_cap:
                raise ValueError(f"{p['profile_id']}: K={K} violates K*alpha<=alpha_max, "
                                 f"K*beta<=beta_max (max {k_cap})")
            lvl0 = p["levels"][0]
            self.profiles[p["profile_id"]] = {
                "class": p["relaxation_class"], "K": K,
                "alpha": float(c["alpha"]), "beta": float(c["beta"]),
                "nominal": {d: lvl0[d] for d in DIMENSIONS if lvl0.get(d) is not None},
                "levels": p["levels"],
            }

    def known(self, profile_id):
        return profile_id in self.profiles

    def K(self, profile_id):
        """Maximum relaxation level; 0 for an unknown/missing profile (never relaxed)."""
        return self.profiles[profile_id]["K"] if self.known(profile_id) else 0

    def delta(self, profile_id, level):
        """Normalized relaxation degree of the paper: k * alpha_c / alpha_max, in [0, 1]."""
        if level <= 0 or not self.known(profile_id):
            return 0.0
        return _r(level * self.profiles[profile_id]["alpha"] / self.alpha_max)

    def thresholds(self, nominal_slo, profile_id, level, dims):
        """SLO enforced at `level`, relaxing only `dims`; the other dimensions keep their
        nominal value. Always computed from the nominal SLO (so it is cumulative and monotone)."""
        slo = dict(nominal_slo or {})
        if level <= 0 or not self.known(profile_id):
            return slo
        if level > self.K(profile_id):
            raise ValueError(f"level {level} > K={self.K(profile_id)} for {profile_id}")
        p = self.profiles[profile_id]
        if "latency" in dims and slo.get("latency") is not None:
            slo["latency"] = math.ceil(_r(slo["latency"] * (1 + level * p["alpha"])))
        if "bandwidth" in dims and slo.get("bandwidth") is not None:
            slo["bandwidth"] = math.floor(_r(slo["bandwidth"] * (1 - level * p["beta"])))
        return slo

    def check(self):
        """Compares the level tables of the JSON (latency, bandwidth, delta) with the formulas.
        Returns the list of mismatches (empty = consistent)."""
        bad = []
        for pid, p in self.profiles.items():
            for row in p["levels"]:
                k = row["level"]
                for d in DIMENSIONS:
                    if p["nominal"].get(d) is None:
                        continue
                    exp = self.thresholds(p["nominal"], pid, k, {d})[d]
                    if row.get(d) != exp:
                        bad.append((pid, k, d, row.get(d), exp))
                if abs(row.get("delta", 0.0) - self.delta(pid, k)) > 1e-9:
                    bad.append((pid, k, "delta", row.get("delta"), self.delta(pid, k)))
        return bad
