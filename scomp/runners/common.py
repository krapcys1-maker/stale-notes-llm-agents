"""Run-directory infrastructure shared by the SCOMP runners (docs/LAB_INTEGRATION.md, sections 2.3-2.5).

- `freeze.json`: frozen commit, sha256 of pinned files, full config, models with digests, design-check hash.
- `main.jsonl`: one record per episode, appended and fsynced; resume skips episode keys already present.
- `status.json`: lab state vocabulary, atomic writes, heartbeat and throughput.
- `errors.jsonl`: infrastructure errors and deviations.
- `active.lock`: PID of the running process; a lock whose PID is not alive is stale and replaced (noted).
- `STOP` file: checked between episodes; the run writes `state: paused` and exits cleanly.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # A torn last line after a hard kill: ignored here, reported by the caller's error log.
                continue
    return out


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def git_head(root: Path = ROOT) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def git_dirty(paths: Iterable[str], root: Path = ROOT) -> list[str]:
    """Pinned paths that differ from HEAD (modified, staged or untracked)."""
    out = subprocess.check_output(["git", "status", "--porcelain", "--", *paths], cwd=root, text=True)
    return [line[3:] for line in out.splitlines() if line.strip()]


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunDir:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.freeze = self.root / "freeze.json"
        self.main = self.root / "main.jsonl"
        self.status = self.root / "status.json"
        self.errors = self.root / "errors.jsonl"
        self.lock = self.root / "active.lock"
        self.stop = self.root / "STOP"
        self.result = self.root / "result.json"

    def log_error(self, kind: str, message: str, unit: str | None = None, **extra) -> None:
        append_jsonl(self.errors, {"utc": utc(), "kind": kind, "unit": unit, "message": message, **extra})

    def acquire(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.lock.exists():
            try:
                pid = int(self.lock.read_text(encoding="utf-8").strip() or "0")
            except ValueError:
                pid = 0
            if pid_alive(pid) and pid != os.getpid():
                raise RuntimeError(f"run directory is locked by running process {pid}: {self.lock}")
            self.log_error("stale_lock", f"replaced stale lock of PID {pid}")
            self.lock.unlink()
        fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))

    def release(self) -> None:
        try:
            if self.lock.exists() and self.lock.read_text(encoding="utf-8").strip() == str(os.getpid()):
                self.lock.unlink()
        except OSError:
            pass

    def stop_requested(self) -> bool:
        return self.stop.exists()

    def write_status(self, state: str, done: int, total: int, errors: int, started: float, done_at_start: int,
                     **extra) -> None:
        elapsed = max(time.time() - started, 1e-9)
        rate = (done - done_at_start) / elapsed * 3600.0
        write_json_atomic(self.status, {
            "state": state, "done": done, "total": total, "errors": errors, "heartbeat_at": utc(),
            "episodes_per_hour": round(rate, 1), "pid": os.getpid(), **extra,
        })


# ----------------------------------------------------------------------------------------------- Ollama

def ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def ollama_request(endpoint: str, payload: dict | None = None, timeout: float = 600) -> dict:
    opener = build_opener(ProxyHandler({}))
    url = f"{ollama_host()}/api/{endpoint}"
    req = (
        Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"},
                method="POST")
        if payload is not None else Request(url, method="GET")
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_metadata(tag: str) -> dict:
    """Server version and the installed digest of `tag` (no model call)."""
    ver = ollama_request("version", timeout=30)["version"]
    models = {m["name"]: m for m in ollama_request("tags", timeout=30)["models"]}
    if tag not in models:
        raise RuntimeError(f"model {tag} is not installed in Ollama at {ollama_host()}")
    return {"ollama_version": ver, "model": tag, "digest": models[tag]["digest"]}


def ollama_unload(tag: str) -> None:
    """Unload the model (keep_alive 0) so the next call starts without any cached prompt state."""
    ollama_request("generate", {"model": tag, "keep_alive": 0}, timeout=120)


INFRA_ERRORS = (OSError, URLError, HTTPError, KeyError, ValueError, TypeError, TimeoutError)


def check_pins(pins: list[dict], root: Path = ROOT) -> list[str]:
    """Pinned files whose sha256 differs from the config (or is not filled)."""
    bad = []
    for p in pins:
        path = root / p["path"]
        if p.get("sha256") is None or not path.exists() or sha256_file(path) != p["sha256"]:
            bad.append(p["path"])
    return bad


ChatFn = Callable[[dict], dict]
