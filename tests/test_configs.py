"""Experiment configs (configs/<id>.yaml): schema, links to the registry and protocols, pinned hashes.

Offline, read-only.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import registry  # noqa: E402

CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def load(path: Path) -> dict:
    return registry.yload(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_there_are_configs():
    assert CONFIGS, "no configs/*.yaml found"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_is_valid(path):
    schema = json.loads((registry.SCHEMAS / "config.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, registry=registry.schema_registry())
    cfg = load(path)
    errors = [f"{'/'.join(map(str, e.path))}: {e.message}" for e in validator.iter_errors(cfg)]
    assert errors == []
    assert cfg["id"] == path.stem

    data = registry.load_all()
    X = {x["id"]: x for x in data["experiments"]["experiments"]}
    H = {h["id"] for h in data["hypotheses"]["hypotheses"]}
    x = X.get(cfg["id"])
    assert x is not None, f"{cfg['id']} is not in registry/experiments.yaml"
    assert x.get("config") == f"configs/{path.name}"
    assert x.get("protocol") == cfg["protocol"]
    assert (ROOT / cfg["protocol"]).exists()
    assert set(cfg["hypotheses"]) <= H
    assert set(x["hypotheses"]) <= set(cfg["hypotheses"])
    if cfg["environment"].get("reference"):
        assert (ROOT / cfg["environment"]["reference"]).exists()

    # A hash, where given, must match the file; a frozen config must have every pinned file present.
    pins = list(cfg["runner"]["pins"])
    if cfg["environment"].get("generator"):
        pins.append(cfg["environment"]["generator"])
    for pin in pins:
        f = ROOT / pin["path"]
        if pin["sha256"] is not None or cfg["status"] == "frozen":
            assert f.exists(), f"pinned file missing: {pin['path']}"
            assert sha256(f) == pin["sha256"], f"hash mismatch: {pin['path']}"
    units_files = [cfg["units"]] + list(cfg.get("cohorts", []))
    for u in units_files:
        if u["sha256"] is not None or cfg["status"] == "frozen":
            assert sha256(ROOT / u["file"]) == u["sha256"], f"hash mismatch: {u['file']}"
    assert len({u["file"] for u in units_files}) == len(units_files), "a units file is listed twice"

    if cfg.get("standard"):
        assert (ROOT / cfg["standard"]).exists()
    for dep in cfg.get("depends_on", []):
        assert dep in X, f"{cfg['id']} depends on unknown experiment {dep}"
        assert dep != cfg["id"]

    # A paid model must say so; a model on the API lane must be a paid provider.
    for m in cfg["models"]:
        if m["provider"] in ("anthropic", "openrouter"):
            assert m.get("requires_owner_approval") is True, f"{m['tag']}: paid model without requires_owner_approval"
            assert cfg["cost"]["usd_max"] > 0, f"{cfg['id']}: paid model but cost.usd_max is 0"
        if m.get("lane") == "api":
            assert m["provider"] in ("anthropic", "openrouter")


def test_primary_contrasts_name_real_arms():
    for path in CONFIGS:
        cfg = load(path)
        arms = {a["name"] for a in cfg["arms"]}
        for p in cfg["analysis"]["primary"]:
            for side in ("treatment", "control"):
                if p.get(side):
                    assert p[side] in arms, f"{path.name}: {p['id']} {side} {p[side]!r} is not an arm"
