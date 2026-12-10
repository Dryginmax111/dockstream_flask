"""DocStream plugins package.

Inserts the local _vendor directory on sys.path so the original Streamlit-based
plugin files can `import streamlit as st` even when Streamlit is not installed.
"""
import sys as _sys
from pathlib import Path as _Path

_VENDOR = _Path(__file__).resolve().parent.parent / "_vendor"
if str(_VENDOR) not in _sys.path:
    _sys.path.insert(0, str(_VENDOR))

# Применяем фикс transformers↔kernels (идемпотентно, на диске).
# Субпроцесс vLLM читает пропатченные файлы → фикс применяется и к нему.
try:
    import plugins._fix_kernels  # noqa: F401  — apply() срабатывает при импорте
except Exception:
    pass
