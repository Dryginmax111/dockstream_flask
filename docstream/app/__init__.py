"""DocStream Flask app factory."""
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from flask import Flask, request

# Ensure plugins package and _vendor stub are importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Определяем DOCSTREAM_DATA_ROOT (env → .local_root → дефолт config.py).
# Sandbox-дефолт УБРАН: если ничего не задано, оставляем env пустым, и
# plugins/config.py применит свой дефолт (/home/datalab/nfs). Если этот
# путь недоступен — приложение упадёт громко, а не тихо переедет в
# .sandbox_data и не покажет пользователю неправильные пути в сайдбаре.
#
# ВАЖНО: если create_app() вызывается из web_ui/app.py, env уже выставлен
# (env или .local_root) — этот блок ничего не меняет. Если create_app()
# вызывается напрямую (flask run, from app import app в тестах) — здесь
# применяется та же логика приоритета.
# ---------------------------------------------------------------------------
_local_root_file = _PROJECT_ROOT / ".local_root"
if not os.environ.get("DOCSTREAM_DATA_ROOT"):
    if _local_root_file.exists():
        try:
            _val = _local_root_file.read_text(encoding="utf-8").strip()
            if _val:
                os.environ["DOCSTREAM_DATA_ROOT"] = _val
        except Exception:
            pass

# Лог запуска — в logs/flask_launch.log в корне проекта.
_LOG_DIR = _PROJECT_ROOT / "logs"
try:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass
_LOG_PATH = _LOG_DIR / "flask_launch.log"


def _log(msg: str):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [app/__init__.py] {msg}"
    try:
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


class _JupyterHubPrefixMiddleware:
    """WSGI middleware: JupyterHub proxy prefix.

    Логика:
      - ВСЕГДА выставляем SCRIPT_NAME = prefix, чтобы url_for() генерировал
        URL'ы с префиксом.
      - Если PATH_INFO уже начинается с prefix (пользователь напрямую открыл
        /user/x/proxy/8501/...), обрезаем prefix — иначе Flask не найдёт
        маршрут и вернёт 404 HTML.
      - Если PATH_INFO БЕЗ prefix (jupyter-server-proxy strip'нул его сам),
        оставляем как есть — Flask корректно сматчит маршрут.

    Без этой обрезки любой переход по сгенерированной url_for ссылке с
    префиксом ронял Flask в 404, а `withBase` в JS ломал прямые запросы
    (см. templates/base.html — там withBase теперь context-aware).
    """
    def __init__(self, wsgi_app, prefix):
        self.wsgi_app = wsgi_app
        self.prefix = prefix.rstrip("/")
        if self.prefix and not self.prefix.startswith("/"):
            self.prefix = "/" + self.prefix

    def __call__(self, environ, start_response):
        if self.prefix:
            environ["SCRIPT_NAME"] = self.prefix
            path = environ.get("PATH_INFO", "")
            if path.startswith(self.prefix):
                environ["PATH_INFO"] = path[len(self.prefix):] or "/"
        return self.wsgi_app(environ, start_response)


def _compute_proxy_prefix():
    """Вычисляет JupyterHub proxy prefix из env vars.

    Возвращает строку вида '/user/22308900_omega-sbrf-ru/proxy/8501'
    или пустую строку, если мы НЕ в JupyterHub.
    """
    service_prefix = os.environ.get("JUPYTERHUB_SERVICE_PREFIX", "").rstrip("/")
    port = os.environ.get("DOCSTREAM_PORT", "8501")
    if service_prefix:
        return f"{service_prefix}/proxy/{port}"
    # Fallback: если есть JUPYTERHUB_USER, но нет SERVICE_PREFIX
    jh_user = os.environ.get("JUPYTERHUB_USER", "")
    if jh_user:
        return f"/user/{jh_user}/proxy/{port}"
    return ""


def create_app(config_overrides: dict = None) -> Flask:
    _log("create_app() starting")
    _log(f"  DOCSTREAM_DATA_ROOT = {os.environ.get('DOCSTREAM_DATA_ROOT', '<не задан — будет дефолт config.py>')}")
    _log(f"  DOCSTREAM_PORT = {os.environ.get('DOCSTREAM_PORT', '<default 8501>')}")
    _log(f"  JUPYTERHUB_USER = {os.environ.get('JUPYTERHUB_USER', '<не задан>')}")
    _log(f"  JUPYTERHUB_SERVICE_PREFIX = {os.environ.get('JUPYTERHUB_SERVICE_PREFIX', '<не задан>')}")

    _log("Step 1/5: creating Flask instance")
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config.update(
        SECRET_KEY=os.environ.get("DOCSTREAM_SECRET_KEY", "docstream-dev-secret-change-me"),
        MAX_CONTENT_LENGTH=20 * 1024 * 1024 * 1024,  # 20 GB upload cap (matches the original Streamlit config)
        SESSION_TYPE="filesystem",
        PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 7,
    )
    # -------------------------------------------------------------------------
    # Глобальный обработчик 500 — пишет полный traceback в logs/flask_errors.log.
    # Без этого Flask отдаёт голую страницу "Internal Server Error" и причину
    # видно только в stdout контейнера, который пользователю недоступен.
    # -------------------------------------------------------------------------
    _ERROR_LOG = _PROJECT_ROOT / "logs" / "flask_errors.log"

    @app.errorhandler(Exception)
    def _handle_uncaught(e):
        # Пропускаем HTTP-исключения (404, 403 и т.п.) — для них стандартные страницы
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return e
        import traceback as _tb
        try:
            _ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(_ERROR_LOG, "a", encoding="utf-8") as f:
                f.write("=" * 80 + "\n")
                f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] path={getattr(request, 'path', '?')}\n")
                f.write(_tb.format_exc())
                f.write("\n")
        except Exception:
            pass
        # При DEBUG — стандартный Flask debugger; иначе просто текст
        if app.debug:
            raise
        return ("Internal Server Error (см. logs/flask_errors.log)", 500,
                {"Content-Type": "text/plain; charset=utf-8"})

    
    if config_overrides:
        app.config.update(config_overrides)
    _log("  ✓ Flask instance created")

    # Step 2: Initialize plugins package (this also sets up _vendor on sys.path)
    _log("Step 2/5: importing plugins.config")
    try:
        import plugins  # noqa: F401
        from plugins import config as plugin_config  # noqa: F401
        _log("  ✓ plugins.config loaded")
        _log(f"    DATA_ROOT = {getattr(plugin_config, 'DATA_ROOT', '?')}")
        _log(f"    PROJECT_ROOT = {plugin_config.PROJECT_ROOT}")
        _log(f"    BASE_PATH = {plugin_config.BASE_PATH}")
        _log(f"    SCANS_BASE_PATH = {plugin_config.SCANS_BASE_PATH}")
        _log(f"    RESULTS_BASE_PATH = {plugin_config.RESULTS_BASE_PATH}")
        _log(f"    SEARCH_BASE_PATH = {plugin_config.SEARCH_BASE_PATH}")
        _log(f"    MODELS_DIR = {plugin_config.MODELS_DIR}")
        _log(f"    MODE_LABEL = {plugin_config.MODE_LABEL}")
        _log(f"    LOCAL_MODE_AVAILABLE = {plugin_config.LOCAL_MODE_AVAILABLE}")
    except Exception as e:
        _log(f"  ✗ FAILED: {type(e).__name__}: {e}")
        _log(traceback.format_exc())
        raise

    # Step 3: Register blueprints
    _log("Step 3/5: importing blueprints")
    try:
        from app.blueprints.main import bp as main_bp
        _log("  ✓ app.blueprints.main")
        from app.blueprints.files import bp as files_bp
        _log("  ✓ app.blueprints.files")
        from app.blueprints.llm import bp as llm_bp
        _log("  ✓ app.blueprints.llm")
        from app.blueprints.install import bp as install_bp
        _log("  ✓ app.blueprints.install")
        from app.blueprints.file_manager import bp as fm_bp
        _log("  ✓ app.blueprints.file_manager")
        from app.blueprints.enhancements import bp as enh_bp
        _log("  ✓ app.blueprints.enhancements")
    except Exception as e:
        _log(f"  ✗ FAILED: {type(e).__name__}: {e}")
        _log(traceback.format_exc())
        raise

    _log("Step 4/5: registering blueprints")
    try:
        app.register_blueprint(main_bp)
        app.register_blueprint(files_bp, url_prefix="/files")
        app.register_blueprint(llm_bp, url_prefix="/llm")
        app.register_blueprint(install_bp, url_prefix="/install")
        app.register_blueprint(fm_bp, url_prefix="/file-manager")
        app.register_blueprint(enh_bp, url_prefix="/enhancements")
        _log(f"  ✓ {len(list(app.url_map.iter_rules()))} routes registered")
    except Exception as e:
        _log(f"  ✗ FAILED: {type(e).__name__}: {e}")
        _log(traceback.format_exc())
        raise

    # Step 5: Context processor + JupyterHub prefix middleware
    _log("Step 5/5: setting up context processor + JupyterHub prefix middleware")

    @app.context_processor
    def inject_globals():
        from plugins import config as cfg
        return {
            "cfg": cfg,
            "mode_label": cfg.MODE_LABEL,
            "local_mode_available": cfg.LOCAL_MODE_AVAILABLE,
        }

    # === КЛЮЧЕВОЙ ФИКС для JupyterHub ===
    proxy_prefix = _compute_proxy_prefix()
    if proxy_prefix:
        _log(f"  ✓ JupyterHub proxy prefix detected: {proxy_prefix}")
        _log("    → url_for() will generate prefixed URLs (CSS, JS, routes)")
        app.config["APPLICATION_ROOT"] = proxy_prefix
        app.wsgi_app = _JupyterHubPrefixMiddleware(app.wsgi_app, proxy_prefix)
    else:
        _log("  → No JupyterHub prefix (local mode); url_for() generates /static/...")

    _log("create_app() complete ✓")
    return app


# Convenience: `from app import app` works for simple `flask run` invocations
# Если что-то падает на этом этапе — исключение записывается в лог.
try:
    app = create_app()
except Exception as e:
    _log(f"FATAL during create_app() at module level: {type(e).__name__}: {e}")
    _log(traceback.format_exc())
    raise
