#!/usr/bin/env python3
"""DocStream Flask launcher.

Порядок выбора DOCSTREAM_DATA_ROOT (проверяется ДО импорта app):
  1. env DOCSTREAM_DATA_ROOT — если задан, используется как есть;
  2. файл .local_root рядом с run.py — если существует, его содержимое
     (одна строка с путём) используется как DATA_ROOT;
  3. иначе — sandbox-каталог .sandbox_data рядом с проектом (для запуска
     «из коробки» в чужом окружении).

Перед стартом сервера печатаются фактические пути, которые увидит
plugins/config.py, — чтобы в логах было видно, куда реально смотрит
приложение.
"""
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Определяем DOCSTREAM_DATA_ROOT (env → .local_root → sandbox).
# Делаем это ДО импорта app, чтобы plugins/config.py прочитал корректный env.
# ---------------------------------------------------------------------------
_local_root_file = ROOT / ".local_root"
if os.environ.get("DOCSTREAM_DATA_ROOT"):
    _root = os.environ["DOCSTREAM_DATA_ROOT"]
    print(f"[run] DOCSTREAM_DATA_ROOT задан через env: {_root}")
elif _local_root_file.exists():
    try:
        _root = _local_root_file.read_text(encoding="utf-8").strip()
        if not _root:
            raise ValueError("пустой .local_root")
        os.environ["DOCSTREAM_DATA_ROOT"] = _root
        print(f"[run] DOCSTREAM_DATA_ROOT взят из .local_root: {_root}")
    except Exception as _e:
        sandbox = ROOT / ".sandbox_data"
        sandbox.mkdir(parents=True, exist_ok=True)
        os.environ["DOCSTREAM_DATA_ROOT"] = str(sandbox)
        print(f"[run][WARN] Не удалось прочитать .local_root ({_e}) → sandbox: {sandbox}")
else:
    sandbox = ROOT / ".sandbox_data"
    sandbox.mkdir(parents=True, exist_ok=True)
    os.environ["DOCSTREAM_DATA_ROOT"] = str(sandbox)
    print(f"[run][WARN] DOCSTREAM_DATA_ROOT и .local_root не заданы → sandbox: {sandbox}")

from app import app  # noqa: E402  (импорт после установки env)

# ---------------------------------------------------------------------------
# Диагностика: печатаем фактические пути, которые видит config.py
# ---------------------------------------------------------------------------
def _print_paths() -> None:
    try:
        from plugins import config as cfg
    except Exception as e:  # noqa: BLE001
        print(f"[run][ERROR] Не удалось импортировать plugins.config: {e}")
        return
    print("=== DocStream paths ===")
    for name in [
        "PROJECT_ROOT",
        "DATA_ROOT",
        "DATA_DIR",
        "OUTPUT_DIR",
        "MODELS_DIR",
        "BASE_MODELS_DIR",
        "CONFIG_DIR",
        "CONFIG_PATH",
        "SEARCH_BASE_PATH",
        "SCANS_BASE_PATH",
        "RESULTS_BASE_PATH",
        "BASE_PATH",
        "TARGET_BASE",
        "TMP_DIR",
        "TEMPLATES_DIR",
    ]:
        if hasattr(cfg, name):
            print(f"  {name:18s} = {getattr(cfg, name)}")
    print(f"  {'MODE_LABEL':18s} = {getattr(cfg, 'MODE_LABEL', '?')}")
    print("=======================")


if __name__ == "__main__":
    _print_paths()
    # Порт 8501 сохранён из оригинала (Streamlit default). Это позволяет
    # Jupyter-proxy URL `proxy/8501/` работать без изменений.
    host = os.environ.get("DOCSTREAM_HOST", "0.0.0.0")
    port = int(os.environ.get("DOCSTREAM_PORT", "8501"))
    debug = os.environ.get("DOCSTREAM_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug, threaded=True)
