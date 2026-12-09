"""DocStream plugins package.

Inserts the local _vendor directory on sys.path so the original Streamlit-based
plugin files can `import streamlit as st` even when Streamlit is not installed.
"""
import sys as _sys
from pathlib import Path as _Path

_VENDOR = _Path(__file__).resolve().parent.parent / "_vendor"
if str(_VENDOR) not in _sys.path:
    _sys.path.insert(0, str(_VENDOR))
