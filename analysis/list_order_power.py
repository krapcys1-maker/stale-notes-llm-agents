"""Power and type-I error of SCOMP-LIST-ORDER on synthetic outcomes (protocol section 9), before any data.

    python analysis/list_order_power.py --out results/analysis/list-order-power-2026-12-12/power.json

Synthetic design: `families` families of 2 units; each unit has a paired binary outcome in the two orders from a
Gaussian latent variable with a family effect (correlation RHO_FAMILY between the two units of a family) and a
correlation RHO_ARMS between the two arms of a unit. The frozen test (`clustered.paired_contrast`, fewer draws than
the analysis to keep the simulation short) and the decision rule of ANALYSIS-STANDARD 4.1 are applied to each draw.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import clustered  # noqa: E402

RHO_FAMILY = 0.2
RHO_ARMS = 0.5
MARGIN = clustered.MIN_EFFECT
SIMS = 300
DRAWS = {"bootstrap_draws": 1000, "randomisation_draws": 2000}


def simulate(rng: random.Random, families: int, p_second: float, delta: float) -> tuple[dict, dict, dict]:
    nd = NormalDist()
    t_first, t_second = nd.inv_cdf(min(max(p_second + delta, 1e-9), 1 - 1e-9)), nd.inv_cdf(p_second)
    first, second, cluster = {}, {}, {}
    for f in range(families):
        fam = rng.gauss(0, 1)
        for u in range(2):
            unit = math.sqrt(RHO_FAMILY) * fam + math.sqrt(RHO_ARMS - RHO_FAMILY) * rng.gauss(0, 1)
            z1 = unit + math.sqrt(1 - RHO_ARMS) * rng.gauss(0, 1)
            z2 = unit + math.sqrt(1 - RHO_ARMS) * rng.gauss(0, 1)
            key = (f, u)
            first[key], second[key], cluster[key] = int(z1 < t_first), int(z2 < t_second), f
    return first, second, cluster


def scenario(families: int, p_second: float, delta: float, sims: int = SIMS, draws: dict | None = None,
             seed: str = "list-order-power") -> dict:
    """Shares of simulated experiments with each result. `support`: Holm family of two, so the smaller p must pass
    0.025 (worst case, reported) or 0.05 (best case)."""
    rng = random.Random(f"{seed}:{families}:{p_second}:{delta}")
    n = {"support_alpha_0.025": 0, "support_alpha_0.05": 0, "reject": 0, "harm": 0, "bounded": 0, "p_below_0.05": 0}
    for i in range(sims):
        first, second, cluster = simulate(rng, families, p_second, delta)
        c = clustered.paired_contrast(first, second, cluster, f"{seed}:{i}", **(draws or DRAWS))
        lo_, hi = c["ci95"]
        for alpha in (0.025, 0.05):
            n[f"support_alpha_{alpha}"] += int(c["p"] < alpha and c["estimate"] >= MARGIN - 1e-9 and lo_ > 0)
        n["harm"] += int(hi < 0)
        n["reject"] += int(hi < MARGIN)
        n["bounded"] += int(lo_ > -MARGIN and hi < MARGIN)
        n["p_below_0.05"] += int(c["p"] < 0.05)
    return {"families": families, "units": 2 * families, "p_viable_second": p_second, "delta": delta, "sims": sims,
            **{k: v / sims for k, v in n.items()}}


# (families, correct first commit with the viable alternative second, true order effects)
SCENARIOS = (
    (48, 0.45, (0.0, 0.10, 0.15, 0.20, 0.30, 0.45)),   # O1, Qwen3.5 9B
    (96, 0.50, (0.0, 0.10, 0.15, 0.20, 0.30)),         # O1, Gemma 4 12B
    (48, 0.85, (0.0, 0.05, 0.10)),                     # O2, Qwen3.5 9B (symmetric list)
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sims", type=int, default=SIMS)
    args = ap.parse_args(argv)
    rows = [scenario(f, p, d, args.sims) for f, p, deltas in SCENARIOS for d in deltas]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rho_family": RHO_FAMILY, "rho_arms": RHO_ARMS, "draws": DRAWS, "rows": rows},
                              indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
