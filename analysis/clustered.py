"""Family-clustered paired analysis of ANALYSIS-STANDARD.md (sections 1-4), shared by every new SCOMP experiment.

Standard library only. Inputs are per-unit paired values (normally d_u = solved(treatment) - solved(control), or any
other per-unit linear statistic) and the cluster of each unit. Designs are balanced (equal units per cluster), so the
estimand, the mean over units, equals the mean of cluster means.

- `sign_flip_p`: two-sided sign-flip randomisation test on cluster sums (exact when at most 20 clusters are non-zero,
  otherwise seeded Monte Carlo, p = (1 + hits) / (1 + draws)).
- `bootstrap_ci`: percentile interval of the unit mean, resampling clusters (seeded).
- `t_ci`: Student t interval on cluster means, df = clusters - 1.
- `union_ci`: the wider bound on each side of the two.
- `holm`, `decide` (section 4.1), `hypothesis_verdict` (4.2), `final_verdict` (4.3), `reading_symbol` (4.4).
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Hashable, Iterable, Mapping, Sequence

BOOTSTRAP_DRAWS = 20_000
RANDOMISATION_DRAWS = 200_000
EXACT_MAX_NONZERO = 20
MIN_EFFECT = 0.10          # smallest effect of interest (support threshold and reject margin)
CEILING = 0.90
FLOOR = 0.10
ALPHA = 0.05
_TOL = 1e-9


def seeded(label: str) -> random.Random:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# ----------------------------------------------------------------------------------------------- clusters

def cluster_sums(values: Mapping[Hashable, float], cluster_of: Mapping[Hashable, Hashable]) -> tuple[list[float], int]:
    """Sum of unit values per cluster (sorted by cluster key) and the common cluster size.

    Raises ValueError if the design is not balanced or a unit has no cluster."""
    sums: dict[Hashable, float] = {}
    sizes: dict[Hashable, int] = {}
    for unit, v in values.items():
        c = cluster_of[unit]
        sums[c] = sums.get(c, 0.0) + float(v)
        sizes[c] = sizes.get(c, 0) + 1
    if not sums:
        raise ValueError("no units")
    if len(set(sizes.values())) != 1:
        raise ValueError(f"unbalanced clusters: sizes {sorted(set(sizes.values()))}")
    keys = sorted(sums, key=repr)
    return [sums[k] for k in keys], next(iter(sizes.values()))


# ----------------------------------------------------------------------------------------------- test

def sign_flip_p(cluster_totals: Sequence[float], draws: int = RANDOMISATION_DRAWS, seed: str = "sign-flip") -> dict:
    """Two-sided sign-flip randomisation test of mean = 0 on cluster totals."""
    nz = [x for x in cluster_totals if abs(x) > _TOL]
    obs = abs(sum(nz))
    if not nz or obs <= _TOL:
        return {"p": 1.0, "method": "trivial", "nonzero_clusters": len(nz), "draws": 0}
    k = len(nz)
    if k <= EXACT_MAX_NONZERO:
        # Gray-code enumeration of all 2^k sign patterns, O(1) per pattern.
        s = sum(nz)
        hits = 1 if abs(s) >= obs - _TOL else 0
        signs = [1] * k
        for i in range(1, 1 << k):
            j = (i & -i).bit_length() - 1
            s -= 2 * signs[j] * nz[j]
            signs[j] = -signs[j]
            if abs(s) >= obs - _TOL:
                hits += 1
        return {"p": hits / (1 << k), "method": "exact", "nonzero_clusters": k, "draws": 1 << k}
    # Monte Carlo with 8-bit lookup tables of partial sums.
    rng = seeded(seed)
    chunks = [nz[i:i + 8] for i in range(0, k, 8)]
    tables = []
    for ch in chunks:
        t = []
        for mask in range(1 << len(ch)):
            t.append(sum(-x if (mask >> b) & 1 else x for b, x in enumerate(ch)))
        tables.append((t, len(ch)))
    hits = 0
    for _ in range(draws):
        s = 0.0
        for t, n in tables:
            s += t[rng.getrandbits(n)]
        if abs(s) >= obs - _TOL:
            hits += 1
    return {"p": (1 + hits) / (1 + draws), "method": "monte_carlo", "nonzero_clusters": k, "draws": draws}


# ----------------------------------------------------------------------------------------------- intervals

def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def bootstrap_ci(cluster_totals: Sequence[float], size: int, draws: int = BOOTSTRAP_DRAWS,
                 seed: str = "cluster-bootstrap", level: float = 0.95) -> tuple[float, float]:
    k = len(cluster_totals)
    rng = seeded(seed)
    n_units = k * size
    stats = []
    for _ in range(draws):
        stats.append(sum(cluster_totals[rng.randrange(k)] for _ in range(k)) / n_units)
    stats.sort()
    a = (1.0 - level) / 2.0
    return (_quantile(stats, a), _quantile(stats, 1.0 - a))


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    y = t * t / (df + t * t)
    if y < 0.5:  # small |t|: avoid the cancellation of 1 - y
        tail = 0.5 * (1.0 - _betainc(0.5, df / 2.0, y))
    else:
        tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t by bisection (|error| < 1e-10)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2.0


def t_ci(cluster_totals: Sequence[float], size: int, level: float = 0.95) -> tuple[float, float]:
    k = len(cluster_totals)
    means = [x / size for x in cluster_totals]
    m = sum(means) / k
    if k < 2:
        return (-math.inf, math.inf)
    sd = math.sqrt(sum((x - m) ** 2 for x in means) / (k - 1))
    q = t_ppf(1.0 - (1.0 - level) / 2.0, k - 1)
    half = q * sd / math.sqrt(k)
    return (m - half, m + half)


def union_ci(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return (min(a[0], b[0]), max(a[1], b[1]))


# ----------------------------------------------------------------------------------------------- descriptive

def mcnemar_exact_p(wins: int, losses: int) -> float:
    """Two-sided exact McNemar (binomial) p on discordant units; ignores clustering (descriptive only)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


# ----------------------------------------------------------------------------------------------- contrast

def analyse(values: Mapping[Hashable, float], cluster_of: Mapping[Hashable, Hashable], label: str,
            bootstrap_draws: int = BOOTSTRAP_DRAWS, randomisation_draws: int = RANDOMISATION_DRAWS) -> dict:
    """Clustered estimate, union CI and randomisation p for any per-unit linear statistic."""
    totals, size = cluster_sums(values, cluster_of)
    n_units = len(totals) * size
    est = sum(totals) / n_units
    ci_b = bootstrap_ci(totals, size, draws=bootstrap_draws, seed=f"{label}:bootstrap")
    ci_t = t_ci(totals, size)
    test = sign_flip_p(totals, draws=randomisation_draws, seed=f"{label}:sign-flip")
    return {
        "estimate": est,
        "ci95": list(union_ci(ci_b, ci_t)),
        "ci95_bootstrap": list(ci_b),
        "ci95_t": list(ci_t),
        "p": test["p"],
        "p_method": test["method"],
        "nonzero_clusters": test["nonzero_clusters"],
        "units": n_units,
        "clusters": len(totals),
        "cluster_size": size,
    }


def paired_contrast(treatment: Mapping[Hashable, int], control: Mapping[Hashable, int],
                    cluster_of: Mapping[Hashable, Hashable], label: str, **kw) -> dict:
    """treatment - control on solved indicators of the same units."""
    if set(treatment) != set(control):
        raise ValueError("treatment and control must cover the same units")
    d = {u: int(treatment[u]) - int(control[u]) for u in treatment}
    out = analyse(d, cluster_of, label, **kw)
    wins = sum(1 for v in d.values() if v > 0)
    losses = sum(1 for v in d.values() if v < 0)
    n = len(d)
    out.update({
        "treatment_rate": sum(int(v) for v in treatment.values()) / n,
        "control_rate": sum(int(v) for v in control.values()) / n,
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "mcnemar_exact_p_unclustered": mcnemar_exact_p(wins, losses),
    })
    return out


# ----------------------------------------------------------------------------------------------- decisions

def holm(pvalues: Mapping[Hashable, float]) -> dict:
    """Holm step-down adjusted p values."""
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], repr(kv[0])))
    m = len(items)
    out: dict = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def decide(c: Mapping, p_adjusted: float, valid: bool = True) -> str:
    """Section 4.1, in order. `c` is a paired_contrast result."""
    lo, hi = c["ci95"]
    if not valid:
        return "measurement_problem"
    if hi < 0:
        return "harm"
    if hi < MIN_EFFECT:
        return "reject"
    if c["control_rate"] > CEILING:
        return "ceiling"
    if c["control_rate"] < FLOOR and c["treatment_rate"] < FLOOR:
        return "floor"
    if p_adjusted < ALPHA and c["estimate"] >= MIN_EFFECT - _TOL and lo > 0:
        return "support"
    return "inconclusive"


def _is_reject(outcome: str) -> bool:
    return outcome in ("reject", "harm")


def hypothesis_verdict(outcomes: Mapping[str, str]) -> str:
    """Section 4.2 over the primary models of cohort A (model -> outcome of 4.1)."""
    sup = sum(1 for o in outcomes.values() if o == "support")
    rej = sum(1 for o in outcomes.values() if _is_reject(o))
    if len(outcomes) == 1:
        if sup == 1:
            return "partially supported"
        return "inconclusive"
    if sup >= 2 and rej == 0:
        return "supported"
    if sup == 1 and rej == 0:
        return "partially supported"
    if rej >= 2 and sup == 0:
        return "rejected"
    return "inconclusive"


def replicates(outcome_a: str, cohort_b: Mapping) -> bool:
    """Section 4.3: does an A outcome replicate in B (B is a paired_contrast result, no Holm)?"""
    lo, hi = cohort_b["ci95"]
    if outcome_a == "support":
        return lo > 0
    if _is_reject(outcome_a):
        return hi < MIN_EFFECT
    return False


def final_verdict(verdict_a: str, outcomes_a: Mapping[str, str], outcomes_b: Mapping[str, str],
                  cohort_b: Mapping[str, Mapping]) -> str:
    """Section 4.3. `outcomes_b` are the 4.1 outcomes in B (used only for the 'no reject in A or B' condition)."""
    if verdict_a in ("supported", "partially supported"):
        if any(_is_reject(o) for o in outcomes_a.values()) or any(_is_reject(o) for o in outcomes_b.values()):
            return "inconclusive (reject in A or B)"
        rep = sum(1 for m, o in outcomes_a.items() if o == "support" and m in cohort_b and replicates(o, cohort_b[m]))
        if rep >= 2:
            return "supported"
        if rep == 1:
            return "partially supported"
        return "inconclusive (not replicated)"
    if verdict_a == "rejected":
        rep = sum(1 for m, o in outcomes_a.items() if _is_reject(o) and m in cohort_b and replicates(o, cohort_b[m]))
        return "rejected" if rep >= 2 else "inconclusive (not replicated)"
    return "inconclusive"


def reading_symbol(ci: Sequence[float]) -> str:
    """Section 4.4."""
    if ci[0] > 0:
        return "+"
    if ci[1] < 0:
        return "−"
    return "0"
