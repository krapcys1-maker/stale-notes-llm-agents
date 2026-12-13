"""Compare the released task files with the SHA-256 values frozen in configs/*.yaml: python check_units.py"""
import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def entries(x):
    if isinstance(x, dict):
        name = x.get("file") or x.get("path")
        if isinstance(name, str) and name.endswith(".units.jsonl") and x.get("sha256"):
            yield name, x["sha256"]
        for v in x.values():
            yield from entries(v)
    elif isinstance(x, list):
        for v in x:
            yield from entries(v)


seen, bad = {}, 0
for cfg in sorted((ROOT / "configs").glob("SCOMP-*.yaml")):
    for name, want in entries(yaml.safe_load(cfg.read_text(encoding="utf-8"))):
        path = ROOT / name
        got = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"
        seen[name] = got
        if got != want:
            bad += 1
            print(f"{cfg.name}: {name}: expected {want}, found {got}")
unlisted = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "configs/units").glob("*.units.jsonl") if p.relative_to(ROOT).as_posix() not in seen)
print(f"{len(seen)} task files compared, {bad} mismatches; without a frozen value: {unlisted}")
sys.exit(1 if bad else 0)
