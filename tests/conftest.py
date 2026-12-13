"""Shared test setup: the repository root on sys.path, and no bytecode written anywhere.

Some tests import frozen modules from `code/**` (read-only records); `dont_write_bytecode` keeps those folders
byte-identical (no `__pycache__`), and keeps the tree untouched when the lab mounts it read-only.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
