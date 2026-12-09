"""
DocStream configuration module — Flask port.

All filesystem paths are overridable via environment variables so the same
plugin code can run in the original Datalab environment (hard-coded
/home/datalab/nfs/...) and in the Flask sandbox (any local directory).

Env variables:
  DOCSTREAM_DATA_ROOT    — base directory for all working folders. If set,
                          all paths derive from it. Default: /home/datalab/nfs.
  DOCSTREAM_MODELS_DIR   — explicit override for models directory.
  DOCSTREAM_DATA_DIR     — explicit override for feather input dir.
  DOCSTREAM_OUTPUT_DIR   — explicit override for xlsx output dir.
  DOCSTREAM_TEMPLATES_DIR— explicit override for prompt templates dir.
  DOCSTREAM_CONFIG_DIR   — explicit override for app config dir.
  DOCSTREAM_FILES_DIR    — explicit override for uploaded archives / source files.
  DOCSTREAM_SCANS_DIR    — explicit override for extracted scans.
  DOCSTREAM_SEARCH_DIR   — explicit override for search-result zip archives.
  DOCSTREAM_RESULTS_DIR  — explicit override for results (.feather) dir.
  DOCSTREAM_TMP_DIR      — explicit override for tmp dir.
  DOCSTREAM_MODE         — "api" (GigaChat only) or "full" (local LLM). Auto if unset.
  DOCSTREAM_STRICT_PATHS — "1" — падать с RuntimeError, если какую-то папку
                          не удалось создать (вместо предупреждения в лог).

Path semantics are preserved 1:1 from the original Streamlit config — the same
keys (BASE_PATH, SCANS_BASE_PATH, etc.) are exported and consumed by the rest
of the plugin package, so all backend logic continues to work unchanged.

NOTE: В отличие от предыдущей версии, модуль БОЛЬШЕ НЕ перепривязывает пути
к .sandbox_data молча. Если какую-то директорию создать не удалось —
печатается предупреждение с фактическим путём, и работа продолжается с
РЕАЛЬНЫМ путём (а не с подменой). При DOCSTREAM_STRICT_PATHS=1 — бросается
RuntimeError.
"""
import json
import os
import importlib.util
from pathlib import Path

# Optional: load Streamlit stub so `import streamlit as st` works in any context
try:
    import streamlit as st  # noqa: F401
except ImportError:
    # Provide a no-op stand-in so the original plugin files can import this module
    import sys
    _vendor = Path(__file__).resolve().parent.parent / "_vendor"
    if str(_vendor) not in sys.path:
        sys.path.insert(0, str(_vendor))
    import streamlit as st  # type: ignore  noqa: F401

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent  # .../docstream_flask
_PROJECT_ROOT_ONE = _PROJECT_ROOT  # In the Flask layout, project root == web_ui root

# Default Datalab root — preserved for parity with the original project.
_DEFAULT_DATA_ROOT = Path("/home/datalab/nfs")

# Приоритет выбора DATA_ROOT:
#  1. env DOCSTREAM_DATA_ROOT (задаётся run.py или администратором);
#  2. файл .local_root рядом с проектом (одна строка с путём);
#  3. дефолт /home/datalab/nfs (для обратной совместимости с оригиналом).
_env_root = os.environ.get("DOCSTREAM_DATA_ROOT")
if _env_root:
    DATA_ROOT = Path(_env_root)
else:
    _local_marker = _PROJECT_ROOT / ".local_root"
    if _local_marker.exists():
        try:
            _marker_value = _local_marker.read_text(encoding="utf-8").strip()
            DATA_ROOT = Path(_marker_value) if _marker_value else _DEFAULT_DATA_ROOT
        except Exception:
            DATA_ROOT = _DEFAULT_DATA_ROOT
    else:
        DATA_ROOT = _DEFAULT_DATA_ROOT

# Models dir has historically lived outside the lm_files tree.
MODELS_DIR = Path(os.environ.get("DOCSTREAM_MODELS_DIR", str(DATA_ROOT / "models")))
BASE_MODELS_DIR = MODELS_DIR  # alias used in install_models.py

DATA_DIR = Path(os.environ.get("DOCSTREAM_DATA_DIR", str(DATA_ROOT / "lm_files" / "data")))
OUTPUT_DIR = Path(os.environ.get("DOCSTREAM_OUTPUT_DIR", str(DATA_ROOT / "lm_files" / "output")))
TEMPLATES_DIR = Path(os.environ.get("DOCSTREAM_TEMPLATES_DIR", str(_PROJECT_ROOT / "templates")))
CONFIG_DIR = Path(os.environ.get("DOCSTREAM_CONFIG_DIR", str(_PROJECT_ROOT / "config")))
SEARCH_BASE_PATH = Path(os.environ.get("DOCSTREAM_SEARCH_DIR", str(DATA_ROOT / "lm_files" / "search")))
SCANS_BASE_PATH = Path(os.environ.get("DOCSTREAM_SCANS_DIR", str(DATA_ROOT / "lm_files" / "scans")))
RESULTS_BASE_PATH = Path(os.environ.get("DOCSTREAM_RESULTS_DIR", str(DATA_ROOT / "lm_files" / "data")))
BASE_PATH = Path(os.environ.get("DOCSTREAM_FILES_DIR", str(DATA_ROOT / "lm_files" / "files")))
TARGET_BASE = BASE_PATH  # original alias
TMP_DIR = Path(os.environ.get("DOCSTREAM_TMP_DIR", str(DATA_ROOT / "lm_files" / "tmp")))

# Where the global installer config lives (OSC token etc.)
CONFIG_PATH = _PROJECT_ROOT / "config" / "installer_config.json"

PROJECT_ROOT = _PROJECT_ROOT
PROJECT_ROOT_ONE = _PROJECT_ROOT_ONE
BASE_PATH = BASE_PATH

# ---------------------------------------------------------------------------
# Blacklist of directory names that must NOT be treated as installed models
# ---------------------------------------------------------------------------
SYSTEM_DIRS = {
    ".ipynb_checkpoints", "__pycache__", ".git", ".DS_Store",
    "config", "logs", "tmp", ".streamlit", ".pytest_cache",
    "installer_config.json", "app.py", ".bash_history", "__MACOSX",
    "tesseract",  # removed from the Flask port
}

# ---------------------------------------------------------------------------
# Processing settings — preserved verbatim
# ---------------------------------------------------------------------------
PROCESSING_CONFIG = {
    "request_timeout": 180,
    "retry_attempts": 2,
    "retry_delay": 10,
    "documents_per_check": 10,
    "delay_between_docs": 1,
}

# ---------------------------------------------------------------------------
# Ensure all required directories exist.
#
# ВАЖНО: пути НЕ подменяются на .sandbox_data. Если директорию создать не
# удалось — печатаем предупреждение с фактическим путём, и работа идёт с
# РЕАЛЬНЫМ путём (который может не существовать — тогда упадёт уже
# вызывающий код с понятной ошибкой, а не с молчаливой подменой).
# При DOCSTREAM_STRICT_PATHS=1 — бросаем RuntimeError сразу.
# ---------------------------------------------------------------------------
_STRICT_PATHS = os.environ.get("DOCSTREAM_STRICT_PATHS", "0") == "1"

_PATHS_TO_CREATE = [
    ("TEMPLATES_DIR", TEMPLATES_DIR),
    ("DATA_DIR", DATA_DIR),
    ("OUTPUT_DIR", OUTPUT_DIR),
    ("MODELS_DIR", MODELS_DIR),
    ("CONFIG_DIR", CONFIG_DIR),
    ("SEARCH_BASE_PATH", SEARCH_BASE_PATH),
    ("SCANS_BASE_PATH", SCANS_BASE_PATH),
    ("RESULTS_BASE_PATH", RESULTS_BASE_PATH),
    ("BASE_PATH", BASE_PATH),
    ("TARGET_BASE", TARGET_BASE),
    ("BASE_MODELS_DIR", BASE_MODELS_DIR),
    ("TMP_DIR", TMP_DIR),
]

_path_errors: list[tuple[str, Path, Exception]] = []
for _name, _dir in _PATHS_TO_CREATE:
    try:
        _dir.mkdir(parents=True, exist_ok=True)
    except Exception as _e:  # noqa: BLE001
        _path_errors.append((_name, _dir, _e))

if _path_errors:
    _msg_lines = ["[config][WARN] Не удалось создать следующие директории:"]
    for _name, _dir, _e in _path_errors:
        _msg_lines.append(f"  - {_name} = {_dir}  ({type(_e).__name__}: {_e})")
    _msg_lines.append(
        "[config][WARN] Пути НЕ подменяются на sandbox. Приложение продолжит "
        "работу с указанными реальными путями; если они недоступны — "
        "ошибка возникнет при первом обращении."
    )
    _msg = "\n".join(_msg_lines)
    print(_msg)
    if _STRICT_PATHS:
        raise RuntimeError(_msg)

# ---------------------------------------------------------------------------
# Model config (model_config.json)
# ---------------------------------------------------------------------------
MODEL_CONFIG_PATH = CONFIG_DIR / "model_config.json"
MODEL_CONFIG = {}
try:
    if MODEL_CONFIG_PATH.exists():
        with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as f:
            MODEL_CONFIG = json.load(f)
    else:
        default_config = {
            "default_host": "localhost",
            "default_port": 5000,
            "models": {
                "default": {
                    "base_args": ["--gpu-memory-utilization", "0.85", "--dtype", "auto"],
                    "variants": {
                        "default": {"name": "Стандартная", "args": []}
                    }
                }
            }
        }
        MODEL_CONFIG = default_config
        try:
            with open(MODEL_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(default_config, f, ensure_ascii=False, indent=2)
            print(f"[config] Created default {MODEL_CONFIG_PATH}")
        except Exception:
            pass
except Exception as e:
    print(f"[config] Error loading model_config.json: {e}")
    MODEL_CONFIG = {
        "default_host": "localhost",
        "default_port": 5000,
        "models": {
            "default": {
                "base_args": [],
                "variants": {"default": {"name": "Резервная", "args": []}}
            }
        }
    }

VLLM_HOST = MODEL_CONFIG.get("default_host", "localhost")
VLLM_PORT = MODEL_CONFIG.get("default_port", 5000)
DEFAULT_TEMPLATES_BASENAMES = ["act_nma", "contract", "invoice"]

SYSTEM_PROMPT = """Ты — эксперт по обработке финансовых и юридических документов Сбера.
- Извлекай ТОЛЬКО фактические данные из документа.
- Не придумывай, не интерпретируй.
- Для JSON: строго соблюдай структуру, указанную в промпте.
- При ошибке — возвращай JSON с "status": "error".""".strip()


# ---------------------------------------------------------------------------
# UI helpers preserved (called by some plugins). In Flask these become no-ops
# (the Flask layer renders titles via Jinja templates), but the original
# functions are kept here so any legacy code that calls them doesn't crash.
# ---------------------------------------------------------------------------
def title_name(text):
    """No-op in Flask — page titles are rendered by Jinja templates."""
    try:
        st.markdown(
            f"""<div style="
            text-align: center;
            font-size:25px;
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.95));
            border: 1px solid rgba(148, 163, 184, 0.3);
            border-radius: 16px;
            padding: 20px;
            margin: 0px 0;
            backdrop-filter: blur(12px);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
            ">{text}</div>
            <br>""",
            unsafe_allow_html=True
        )
    except Exception:
        pass


def sidebar_title_name(text):
    """No-op in Flask — sidebar titles are rendered by Jinja templates."""
    try:
        st.markdown(f"""
            <div style="padding: 0.1rem; text-align: center;">
                <h2 style="color: white; margin-bottom: 0.1rem;">{text}</h2>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("---")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# LOCAL_MODE_AVAILABLE — preserve the original auto-detection logic
# ---------------------------------------------------------------------------
def _detect_local_mode() -> bool:
    """Определяет, доступна ли локальная LLM (vLLM).

    Оригинал делал `import vllm` напрямую, что в Datalab может занимать
    10-20 секунд (vllm — огромный пакет с CUDA-init) или падать с
    некритическими CUDA-ошибками. Здесь используем importlib.util.find_spec
    (быстрая проверка, без фактического импорта) с fallback на полный import
    только если спецификация найдена.

    Переменные окружения:
      DOCSTREAM_MODE=api   → принудительно api (без vllm)
      DOCSTREAM_MODE=full   → принудительно full (если vllm установлен)
      (не задано)           → auto: проверяем наличие пакета vllm
    """
    mode = os.environ.get("DOCSTREAM_MODE", "").lower().strip()
    if mode == "api":
        return False
    # Быстрая проверка без фактического импорта — это безопасно и быстро.
    # importlib.util.find_spec работает за <1ms, не грузит модуль.
    try:
        spec = importlib.util.find_spec("vllm")
    except Exception:
        spec = None
    if spec is None:
        return False
    if mode == "full":
        return True
    # Auto-режим: vllm установлен (find_spec нашёл), не делаем полный import
    # — это может быть медленно или упасть из-за CUDA. Доверяем find_spec.
    return True


LOCAL_MODE_AVAILABLE: bool = _detect_local_mode()
MODE_LABEL = "full (локальная LLM)" if LOCAL_MODE_AVAILABLE else "api (только GigaChat)"


if __name__ == "__main__":
    print("📁 PROJECT_ROOT:", PROJECT_ROOT)
    print("📁 DATA_ROOT:", DATA_ROOT)
    print("📁 TEMPLATES_DIR:", TEMPLATES_DIR)
    print("📁 DATA_DIR:", DATA_DIR)
    print("📁 OUTPUT_DIR:", OUTPUT_DIR)
    print("📁 MODELS_DIR:", MODELS_DIR)
    print("📁 CONFIG_DIR:", CONFIG_DIR)
    print("📁 SEARCH_BASE_PATH:", SEARCH_BASE_PATH)
    print("📁 SCANS_BASE_PATH:", SCANS_BASE_PATH)
    print("📁 RESULTS_BASE_PATH:", RESULTS_BASE_PATH)
    print("📁 BASE_PATH:", BASE_PATH)
    print("📁 TARGET_BASE:", TARGET_BASE)
    print("📁 CONFIG_PATH:", CONFIG_PATH)
    print("📁 BASE_MODELS_DIR:", BASE_MODELS_DIR)
    print("📁 TMP_DIR:", TMP_DIR)
    print("📁 SYSTEM_DIRS:", SYSTEM_DIRS)
    print("📁 STRICT_PATHS:", _STRICT_PATHS)
    print("MODE_LABEL:", MODE_LABEL)
