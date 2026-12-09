# plugins/utils.py
"""Общие утилиты DocStream.

ВАЖНО: пути берутся из plugins/config.py (единый источник истины).
Раньше здесь были жёсткие литералы /home/datalab/nfs/... — из-за чего
install.py читал токен из неправильного CONFIG_PATH, а изменения
DOCSTREAM_DATA_ROOT / .local_root игнорировались.
"""
import json
import os
import datetime
from pathlib import Path

from .config import (
    CONFIG_PATH,
    BASE_MODELS_DIR,
    BASE_PATH as TARGET_FILES_DIR,
)


def load_token() -> str:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("token", "").strip()
    except Exception:
        return ""


def get_free_gb(path: Path) -> float:
    try:
        s = os.statvfs(path)
        return (s.f_frsize * s.f_bavail) / (1024**3)
    except Exception:
        return 0.0


def log_to_container(container, msg: str, level="info"):
    """Лог в Streamlit-контейнер (или в stdout, если контейнер не поддерживает markdown)."""
    icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅"}.get(level, "🔹")
    line = f"{icon} [{datetime.datetime.now():%H:%M:%S}] {msg}"
    try:
        container.markdown(
            f'<div style="font-family:monospace;font-size:14px">{line}</div>',
            unsafe_allow_html=True,
        )
    except Exception:
        print(line)
