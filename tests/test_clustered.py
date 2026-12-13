"""analysis/clustered.py: exactness of the randomisation test, intervals, Holm and the decision tables."""
import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import clustered as cl  # noqa: E402


def _brute_p(values):
    obs = abs(sum(values))
    hits = sum(1 for signs in itertools.product((1, -1), repeat=len(values))
               if abs(sum(s * v for s, v in zip(signs, values))) >= obs - 1e-9)
    return hits / 2 ** len(values)


def test_exact_sign_flip_matches_brute_force():
    rng = random.Random(1)
    for _ in range(30):
        k = rng.randint(1, 12)
        vals = [rng.choice((-2, -1, -0.5, 0.5, 1, 2)) for _ in range(k)]
        assert cl.sign_flip_p(vals)["p"] == pytest.approx(_brute_p(vals))


def test_zero_clusters_do_not_count_and_trivial_case():
    assert cl.sign_flip_p([0, 0, 0])["p"] == 1.0
    assert cl.sign_flip_p([1, 0, 0, 1])["p"] == pytest.approx(_brute_p([1, 1]))


def test_monte_carlo_close_to_exact():
    vals = [1] * 16 + [-1] * 6  # 22 non-zero clusters -> Monte Carlo
    mc = cl.sign_flip_p(vals, draws=100_000)
    assert mc["method"] == "monte_carlo"
    # exact: two-sided binomial tail of 22 fair signs with |sum| >= 10, i.e. <= 6 or >= 16 heads
    import math
    exact = 2 * sum(math.comb(22, i) for i in range(7)) / 2 ** 22
    assert mc["p"] == pytest.approx(exact, abs=0.004)


def test_t_quantiles():
    assert cl.t_ppf(0.975, 35) == pytest.approx(2.0301079, abs=1e-6)
    assert cl.t_ppf(0.975, 1) == pytest.approx(12.7062047, abs=1e-5)
    assert cl.t_ppf(0.975, 95) == pytest.approx(1.9852510, abs=1e-6)
    assert cl.t_ppf(0.5, 10) == pytest.approx(0.0, abs=1e-9)


def test_analyse_balanced_and_union():
    units = {f"u{i}": v for i, v in enumerate([1, 0, 1, 1, 0, -1, 1, 0])}
    clusters = {f"u{i}": i // 2 for i in range(8)}
    r = cl.analyse(units, clusters, "x", bootstrap_draws=2000, randomisation_draws=2000)
    assert r["estimate"] == pytest.approx(3 / 8)
    assert r["clusters"] == 4 and r["cluster_size"] == 2
    assert r["ci95"][0] <= min(r["ci95_bootstrap"][0], r["ci95_t"][0]) + 1e-12
    assert r["ci95"][1] >= max(r["ci95_bootstrap"][1], r["ci95_t"][1]) - 1e-12
    with pytest.raises(ValueError):
        cl.analyse({"a": 1, "b": 0, "c": 1}, {"a": 0, "b": 0, "c": 1}, "y")


def test_holm():
    adj = cl.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}


def _c(est, lo, hi, ctrl=0.5, trt=0.6):
    return {"estimate": est, "ci95": [lo, hi], "control_rate": ctrl, "treatment_rate": trt}


def test_decision_order():
    assert cl.decide(_c(0.2, 0.1, 0.3), 0.01, valid=False) == "measurement_problem"
    assert cl.decide(_c(-0.2, -0.3, -0.1, ctrl=0.95), 0.01) == "harm"  # harm before ceiling
    assert cl.decide(_c(-0.2, -0.3, -0.1, ctrl=0.05, trt=0.01), 0.01) == "harm"  # harm before floor
    assert cl.decide(_c(0.0, -0.05, 0.09), 0.5) == "reject"
    assert cl.decide(_c(0.2, 0.05, 0.3, ctrl=0.95), 0.01) == "ceiling"
    assert cl.decide(_c(0.05, -0.02, 0.12, ctrl=0.05, trt=0.08), 0.5) == "floor"
    assert cl.decide(_c(0.15, 0.05, 0.25), 0.01) == "support"
    assert cl.decide(_c(0.08, 0.01, 0.15), 0.01) == "inconclusive"  # estimate below +10 pp
    assert cl.decide(_c(0.15, 0.05, 0.25), 0.06) == "inconclusive"  # Holm p not < 0.05


def test_hypothesis_and_final_verdicts():
    assert cl.hypothesis_verdict({"a": "support", "b": "support"}) == "supported"
    assert cl.hypothesis_verdict({"a": "support", "b": "inconclusive"}) == "partially supported"
    assert cl.hypothesis_verdict({"a": "support", "b": "reject"}) == "inconclusive"
    assert cl.hypothesis_verdict({"a": "harm", "b": "reject"}) == "rejected"
    assert cl.hypothesis_verdict({"a": "support"}) == "partially supported"
    assert cl.hypothesis_verdict({"a": "reject"}) == "inconclusive"
    a = {"a": "support", "b": "support"}
    b_ok = {"a": {"ci95": [0.01, 0.3]}, "b": {"ci95": [0.02, 0.3]}}
    b_one = {"a": {"ci95": [0.01, 0.3]}, "b": {"ci95": [-0.02, 0.3]}}
    assert cl.final_verdict("supported", a, {"a": "support", "b": "support"}, b_ok) == "supported"
    assert cl.final_verdict("supported", a, {"a": "support", "b": "inconclusive"}, b_one) == "partially supported"
    assert cl.final_verdict("supported", a, {"a": "reject", "b": "support"}, b_ok).startswith("inconclusive")
    r = {"a": "reject", "b": "harm"}
    assert cl.final_verdict("rejected", r, {}, {"a": {"ci95": [-0.1, 0.05]}, "b": {"ci95": [-0.2, -0.01]}}) == "rejected"
    assert cl.reading_symbol([0.01, 0.2]) == "+" and cl.reading_symbol([-0.2, -0.01]) == "−"
    assert cl.reading_symbol([-0.1, 0.1]) == "0"


def test_paired_contrast_counts():
    t = {"u1": 1, "u2": 1, "u3": 0, "u4": 0}
    c = {"u1": 0, "u2": 1, "u3": 1, "u4": 0}
    r = cl.paired_contrast(t, c, {"u1": 1, "u2": 1, "u3": 2, "u4": 2}, "pc", bootstrap_draws=500,
                           randomisation_draws=500)
    assert (r["wins"], r["losses"], r["ties"]) == (1, 1, 2)
    assert r["treatment_rate"] == 0.5 and r["control_rate"] == 0.5 and r["estimate"] == 0.0
