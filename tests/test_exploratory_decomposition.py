"""The P3 decomposition is an exact split of gate - cue (analysis/exploratory_decomposition.py)."""
import random

from analysis.exploratory_decomposition import KINDS, split


def _eps(rng, n):
    return [{"branch": rng.choice(KINDS), "solved": rng.random() < 0.6} for _ in range(n)]


def test_terms_sum_to_delta():
    rng = random.Random(1)
    for _ in range(50):
        r = split(_eps(rng, 40), _eps(rng, 40))
        assert abs(r["commit_term"] + r["execution_term"] - r["delta"]) < 1e-12


def test_pure_capture_is_commit_term():
    cue = [{"branch": "a", "solved": True}] * 8 + [{"branch": "n", "solved": False}] * 2
    gate = [{"branch": "a", "solved": True}] * 5 + [{"branch": "n", "solved": False}] * 5
    r = split(gate, cue)
    assert abs(r["commit_term"] - (-0.3)) < 1e-12 and r["execution_term"] == 0
