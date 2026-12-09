#!/usr/bin/env python3
"""DocStream — Flask launcher.

Этот файл сохраняет **оригинальный путь запуска** `web_ui/app.py` из Streamlit-версии
проекта и **оригинальную структуру команды**:

    python -m streamlit run web_ui/app.py --server.port 8501 \
        --server.address 0.0.0.0 --server.headless true \
        --server.maxUploadSize 20000

В Flask-порте вместо `python -m streamlit run` используется `python` напрямую,
но ВСЕ Streamlit-style флаги парсятся и применяются к Flask-приложению.

ПОРЯДОК ВЫБОРА DOCSTREAM_DATA_ROOT (проверяется ДО импорта app):
  1. env DOCSTREAM_DATA_ROOT — если задан, используется как есть;
  2. файл .local_root в корне проекта — если существует, его содержимое
     (одна строка с путём) используется как DATA_ROOT;
  3. иначе — дефолт из plugins/config.py (/home/datalab/nfs для совместимости
     с оригиналом). НИКАКОГО sandbox-дефолта: если путь не задан и
     /home/datalab/nfs недоступен — приложение упадёт громко, а не тихо
     переедет в .sandbox_data и не покажет пользователю неправильные пути
     в сайдбаре.

  Если нужен sandbox-режим для локальной разработки — задайте его явно:
      DOCSTREAM_DATA_ROOT=$PWD/.sandbox_data python web_ui/app.py ...

ВАЖНО о коллизии имён:
    Когда запускаешь `python web_ui/app.py`, Python автоматически кладёт
    каталог скрипта (`web_ui/`) в sys.path[0]. Этот файл сам называется
    `app.py` — и `from app import app` сначала находит ЕГО (как модуль `app`),
    а не пакет `app/` в корне проекта. Отсюда ImportError.
    Решение: явно удаляем каталог `web_ui/` из sys.path перед импортом,
    оставляя только корень проекта — там и лежит пакет `app/`.

Если сервер не поднимается — смотрите `logs/flask_launch.log` в корне проекта:
там пишется поэтапный лог запуска (sys.path, env vars, импорты, ошибка если есть).
"""
import os
import sys
import argparse
import traceback
from pathlib import Path
from datetime import datetime

# === РАНО: определяем ROOT и чистим sys.path ===
# Это нужно делать ДО любых импортов пакета `app`.
ROOT = Path(__file__).resolve().parent.parent  # корень проекта
SCRIPT_DIR = Path(__file__).resolve().parent  # web_ui/

# Python автоматически кладёт каталог скрипта в sys.path[0] при запуске
# `python web_ui/app.py`. Это приводит к конфликту: `from app import app`
# находит сам web_ui/app.py (как модуль `app`) вместо пакета `app/` в корне.
# Решение: удаляем web_ui/ из sys.path, добавляем корень проекта.
sys.path[:] = [p for p in sys.path if Path(p).resolve() != SCRIPT_DIR]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Определяем DOCSTREAM_DATA_ROOT (env → .local_root → дефолт config.py).
# Делаем это ДО импорта app, чтобы plugins/config.py прочитал корректный env.
#
# ВАЖНО: sandbox-дефолт УБРАН. Если ничего не задано — оставляем env пустым,
# и plugins/config.py применит свой дефолт (/home/datalab/nfs). Если этот
# путь недоступен — приложение упадёт при первом обращении (громко), а не
# тихо переедет в .sandbox_data и не покажет пользователю неправильные пути.
# ---------------------------------------------------------------------------
_local_root_file = ROOT / ".local_root"
if os.environ.get("DOCSTREAM_DATA_ROOT"):
    _root_src = "env"
    _root_value = os.environ["DOCSTREAM_DATA_ROOT"]
elif _local_root_file.exists():
    try:
        _root_value = _local_root_file.read_text(encoding="utf-8").strip()
        if not _root_value:
            raise ValueError("пустой .local_root")
        os.environ["DOCSTREAM_DATA_ROOT"] = _root_value
        _root_src = ".local_root"
    except Exception as _e:  # noqa: BLE001
        _root_src = "deleted .local_root (ошибка чтения)"
        _root_value = f"<ошибка чтения .local_root: {_e}>"
else:
    _root_src = "config.py default"
    _root_value = "(не задан; будет взят дефолт из plugins/config.py)"

# Лог запуска — пишется в logs/flask_launch.log в корне проекта.
LOG_DIR = ROOT / "logs"
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
LOG_PATH = LOG_DIR / "flask_launch.log"


def _log(msg: str):
    """Пишет в лог-файл и в stdout (stdout у installer'а идёт в logs/flask_server.log,
    но при ручном запуске это видно в терминале)."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def parse_args():
    """Парсит Streamlit-style аргументы запуска.

    Имена флагов (`--server.port`, `--server.address`, `--server.headless`,
    `--server.maxUploadSize`) сохранены 1:1 из оригинальной команды
    `streamlit run web_ui/app.py ...` — чтобы installer не пришлось менять.
    """
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--server.port", dest="server_port", default="8501")
    p.add_argument("--server.address", dest="server_address", default="0.0.0.0")
    p.add_argument("--server.headless", dest="server_headless", default="true")
    p.add_argument("--server.maxUploadSize", dest="server_max_upload_size", default="20000")
    args, _ = p.parse_known_args()
    return args


def main():
    args = parse_args()

    # Прокидываем Streamlit-флаги в Flask через env
    os.environ["DOCSTREAM_PORT"] = args.server_port
    os.environ["DOCSTREAM_HOST"] = args.server_address
    os.environ["DOCSTREAM_MAX_UPLOAD_MB"] = args.server_max_upload_size

    # === Поэтапный лог запуска — для диагностики ===
    _log("=" * 60)
    _log("DocStream Flask launcher starting")
    _log(f"  ROOT = {ROOT}")
    _log(f"  SCRIPT_DIR (removed from sys.path) = {SCRIPT_DIR}")
    _log(f"  sys.path[0:5] = {sys.path[:5]}")
    _log(f"  PYTHON = {sys.executable}")
    _log(f"  DOCSTREAM_DATA_ROOT (src={_root_src}) = {_root_value}")
    _log(f"  DOCSTREAM_PORT = {os.environ['DOCSTREAM_PORT']}")
    _log(f"  DOCSTREAM_HOST = {os.environ['DOCSTREAM_HOST']}")
    _log(f"  DOCSTREAM_MAX_UPLOAD_MB = {os.environ.get('DOCSTREAM_MAX_UPLOAD_MB')}")
    _log(f"  JUPYTERHUB_USER = {os.environ.get('JUPYTERHUB_USER', '<не задан>')}")
    _log(f"  JUPYTERHUB_SERVICE_PREFIX = {os.environ.get('JUPYTERHUB_SERVICE_PREFIX', '<не задан>')}")
    _log(f"  USER = {os.environ.get('USER', '<не задан>')}")
    _log(f"  JPY_API_TOKEN = {'<задан>' if os.environ.get('JPY_API_TOKEN') else '<не задан>'}")

    # === Шаг 1: импорт plugins.config ===
    try:
        _log("Step 1/4: importing plugins.config...")
        import plugins  # noqa: F401  — выставляет _vendor на sys.path
        from plugins import config as plugin_config
        _log(f"  ✓ DATA_ROOT = {getattr(plugin_config, 'DATA_ROOT', '?')}")
        _log(f"  ✓ PROJECT_ROOT = {plugin_config.PROJECT_ROOT}")
        _log(f"  ✓ BASE_PATH = {plugin_config.BASE_PATH}")
        _log(f"  ✓ SCANS_BASE_PATH = {plugin_config.SCANS_BASE_PATH}")
        _log(f"  ✓ RESULTS_BASE_PATH = {plugin_config.RESULTS_BASE_PATH}")
        _log(f"  ✓ SEARCH_BASE_PATH = {plugin_config.SEARCH_BASE_PATH}")
        _log(f"  ✓ MODELS_DIR = {plugin_config.MODELS_DIR}")
        _log(f"  ✓ MODE_LABEL = {plugin_config.MODE_LABEL}")
    except Exception as e:
        _log(f"  ✗ FAILED: {type(e).__name__}: {e}")
        _log(traceback.format_exc())
        sys.exit(1)

    # === Шаг 2: импорт Flask-приложения ===
    # Проверяем, что `app` resolves на ПАКЕТ (app/), а не на сам web_ui/app.py
    try:
        import importlib
        app_spec = importlib.util.find_spec("app")
        _log(f"Step 2/4: resolving 'app' module → {app_spec.origin if app_spec else 'NOT FOUND'}")
        if app_spec is None:
            raise ImportError("Package 'app' not found in sys.path")
        if "web_ui" in str(app_spec.origin):
            raise ImportError(
                f"Name collision: 'app' resolves to {app_spec.origin} (the launcher itself), "
                f"not the package at {ROOT}/app/. Check sys.path: {sys.path[:5]}"
            )
        from app import app
        _log(f"  ✓ Flask app loaded; routes = {len(list(app.url_map.iter_rules()))}")
    except Exception as e:
        _log(f"  ✗ FAILED: {type(e).__name__}: {e}")
        _log(traceback.format_exc())
        sys.exit(1)

    # === Шаг 3: применяем max upload size ===
    try:
        _log("Step 3/4: applying MAX_CONTENT_LENGTH...")
        max_mb = int(args.server_max_upload_size)
        app.config["MAX_CONTENT_LENGTH"] = max_mb * 1024 * 1024
        _log(f"  ✓ MAX_CONTENT_LENGTH = {max_mb} MB ({max_mb * 1024 * 1024} bytes)")
    except Exception as e:
        _log(f"  ⚠ MAX_CONTENT_LENGTH not applied: {e}")

    # === Шаг 4: запуск Flask ===
    port = int(args.server_port)
    host = args.server_address
    debug = os.environ.get("DOCSTREAM_DEBUG", "0") == "1"

    service_prefix = os.environ.get('JUPYTERHUB_SERVICE_PREFIX', '').rstrip('/')
    if service_prefix:
        proxy_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru{service_prefix}/proxy/{port}/"
    else:
        jh_user = os.environ.get('JUPYTERHUB_USER') or os.environ.get('USER', 'datalab')
        proxy_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru/user/{jh_user}/proxy/{port}/"

    _log(f"Step 4/4: starting Flask on {host}:{port} (debug={debug})...")
    _log(f"  → Flask listening on http://0.0.0.0:{port}/")
    _log(f"  → Access via JupyterHub proxy: {proxy_url}")

    # use_reloader=False — иначе Flask запускает ДВА процесса (parent + child),
    # и installer'у сложно управлять этим; при ошибке запуска оба падают.
    app.run(host=host, port=port, debug=debug, threaded=True, use_reloader=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _log("Interrupted by user")
        sys.exit(0)
    except Exception as e:
        _log(f"FATAL: {type(e).__name__}: {e}")
        _log(traceback.format_exc())
        sys.exit(1)

