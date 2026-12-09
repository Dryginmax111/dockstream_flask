"""
Server-side state management for DocStream Flask port.
"""
import os
import threading
import time
import uuid
import json
import hashlib
import shutil
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional


_LOCK = threading.RLock()
_JOBS: Dict[str, "Job"] = {}
_USER_SESSIONS: Dict[str, Dict[str, Any]] = {}

_MAX_KEPT_JOBS = 200


class Job:
    def __init__(self, kind: str, name: str = "", meta: Optional[Dict] = None):
        self.id = uuid.uuid4().hex[:16]
        self.kind = kind
        self.name = name
        self.meta = meta or {}
        self.status = "pending"
        self.progress = 0.0
        self.status_text = ""
        self.logs: deque = deque(maxlen=5000)
        self.result: Dict[str, Any] = {}
        self.error: Optional[str] = None
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        self.cancel_flag = threading.Event()
        self._lock = threading.RLock()

    def to_dict(self, include_logs: int = 200) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "name": self.name,
                "status": self.status,
                "progress": self.progress,
                "status_text": self.status_text,
                "logs": list(self.logs)[-include_logs:] if include_logs else [],
                "result": self.result,
                "error": self.error,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "meta": self.meta,
            }

    def log(self, message: str, level: str = "info"):
        with self._lock:
            self.logs.append({
                "ts": time.time(),
                "level": level,
                "msg": message,
            })

    def set_progress(self, value: float, text: str = ""):
        with self._lock:
            self.progress = max(0.0, min(1.0, float(value)))
            if text:
                self.status_text = text

    def set_status(self, status: str, text: str = ""):
        with self._lock:
            self.status = status
            if text:
                self.status_text = text
            if status in ("done", "error", "cancelled") and self.finished_at is None:
                self.finished_at = time.time()

    def cancel(self):
        self.cancel_flag.set()
        with self._lock:
            if self.status == "running":
                self.status_text = "Остановка по запросу пользователя..."

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_flag.is_set()


def create_job(kind: str, name: str = "", meta: Optional[Dict] = None) -> Job:
    with _LOCK:
        job = Job(kind=kind, name=name, meta=meta)
        _JOBS[job.id] = job
        if len(_JOBS) > _MAX_KEPT_JOBS:
            finished = [jid for jid, j in _JOBS.items()
                        if j.status in ("done", "error", "cancelled")]
            for jid in finished[: len(finished) - _MAX_KEPT_JOBS // 2]:
                _JOBS.pop(jid, None)
        return job


def get_job(job_id: str) -> Optional[Job]:
    with _LOCK:
        return _JOBS.get(job_id)


def list_jobs(kind: Optional[str] = None) -> List[Job]:
    with _LOCK:
        if kind:
            return [j for j in _JOBS.values() if j.kind == kind]
        return list(_JOBS.values())


# ---------------------------------------------------------------------------
# Per-user session state
# ---------------------------------------------------------------------------
def get_session(sid: str) -> Dict[str, Any]:
    with _LOCK:
        if sid not in _USER_SESSIONS:
            _USER_SESSIONS[sid] = {}
        return _USER_SESSIONS[sid]


def set_session_value(sid: str, key: str, value: Any):
    with _LOCK:
        s = _USER_SESSIONS.setdefault(sid, {})
        s[key] = value


def get_session_value(sid: str, key: str, default: Any = None) -> Any:
    with _LOCK:
        s = _USER_SESSIONS.get(sid, {})
        return s.get(key, default)


def clear_session_value(sid: str, key: str):
    with _LOCK:
        s = _USER_SESSIONS.get(sid, {})
        s.pop(key, None)


# ---------------------------------------------------------------------------
# Session ID helper
# ---------------------------------------------------------------------------
def get_sid() -> str:
    from flask import session as _session
    sid = _session.get("_sid")
    if not sid:
        sid = uuid.uuid4().hex
        _session["_sid"] = sid
        _session.permanent = True
    return sid


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def checkpoint_key(folder_path, config: dict) -> str:
    payload = str(Path(folder_path).resolve()) + "|" + json.dumps(
        {k: v for k, v in sorted(config.items()) if not k.startswith("_")},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def checkpoint_dir_for(results_base, key: str) -> Path:
    return Path(results_base) / "_checkpoints" / key


def _atomic_write_feather(df, target: Path):
    tmp = target.with_suffix(target.suffix + ".tmp")
    df.reset_index(drop=True).to_feather(tmp)
    os.replace(tmp, target)


def checkpoint_save(ckpt_dir: Path, idx: int, file_relpath: str, record: dict):
    import pandas as _pd
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{idx:06d}"
    feather_path = ckpt_dir / f"{stem}.feather"
    manifest_path = ckpt_dir / f"{stem}.json"

    df = _pd.DataFrame([record])
    _atomic_write_feather(df, feather_path)

    manifest = {
        "idx": idx,
        "file_relpath": file_relpath,
        "saved_at": time.time(),
        "rows": len(df),
        "size_bytes": feather_path.stat().st_size,
        "status": record.get("processing_status") or record.get("status"),
        "error": record.get("error"),
    }
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp_manifest, manifest_path)
    return feather_path, manifest_path


def checkpoint_load_all(ckpt_dir: Path) -> dict:
    import pandas as _pd
    ckpt_dir = Path(ckpt_dir)
    out = {"records": [], "done_relpaths": set(), "done_indices": set(), "bad": []}
    if not ckpt_dir.exists():
        return out

    pairs = []
    for manifest in sorted(ckpt_dir.glob("*.json")):
        try:
            with open(manifest, "r", encoding="utf-8") as f:
                m = json.load(f)
            idx = int(m.get("idx", -1))
            feather_path = ckpt_dir / f"{idx:06d}.feather"
            if idx < 0 or not feather_path.exists():
                out["bad"].append((idx, "feather отсутствует"))
                continue
            if feather_path.stat().st_size <= 0:
                out["bad"].append((idx, "feather пуст"))
                continue
            df = _pd.read_feather(feather_path)
            if df.empty:
                out["bad"].append((idx, "feather без строк"))
                continue
            record = df.iloc[0].to_dict()
            rel = m.get("file_relpath") or record.get("relative_path") or record.get("file_path")
            pairs.append((idx, rel, record))
        except Exception as e:
            out["bad"].append((manifest.stem, f"manifest/feather: {e}"))

    pairs.sort(key=lambda x: x[0])
    for idx, rel, record in pairs:
        out["records"].append(record)
        out["done_indices"].add(idx)
        if rel:
            out["done_relpaths"].add(str(rel))
    return out


def checkpoint_cleanup(ckpt_dir: Path):
    try:
        shutil.rmtree(Path(ckpt_dir), ignore_errors=True)
    except Exception:
        pass
