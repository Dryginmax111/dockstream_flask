# Изменённые и новые файлы (Flask port of DocStream)

Все остальные файлы в проекте — **не изменены** относительно оригинала
`docstream_2026-11-27`.

## Что изменилось

### 1. Изменённые файлы (оригинал существовал, изменён под Flask)

| Файл | Что изменено |
|---|---|
| `core/installer.py` | `RealInstaller.launch_streamlit()` теперь запускает `python run.py` (Flask) вместо `streamlit run web_ui/app.py`. **Порт 8501 и proxy-URL `proxy/8501/` сохранены полностью.** |
| `core/main_installer_10.py` | В шаге `launch_app_auto()` — берём URL из `launch_streamlit()` (был hardcoded `proxy/8501/` в оригинале; теперь использует то, что вернул `launch_streamlit()` — структура URL та же). |
| `core/stop.py` | Обновлён пример про `session_state` → server-side Job/Session (был Streamlit-пример). |
| `core/monitoring.py` | `stop_streamlit()` теперь ищет и `streamlit`, и `run.py` процессы; комментарий обновлён — Flask слушает тот же порт 8501. |
| `core/list.py` | Переход с устаревшего `pkg_resources` на `importlib.metadata` (Python 3.12+). Формат вывода и return value сохранены. |
| `config/settings.py` | Добавлен fallback на `.sandbox_data/` если `/home/datalab` недоступен (для локальной разработки). Все оригинальные env-vars и пути сохранены. |
| `plugins/config.py` | Все пути (`MODELS_DIR`, `DATA_DIR`, `BASE_PATH`, …) вынесены в env-переменные (`DOCSTREAM_DATA_ROOT` и др.) с оригинальными дефолтами в `/home/datalab/nfs`. Логика `title_name` / `sidebar_title_name` сохранена как no-op (UI рендерится в Jinja2). |
| `plugins/__init__.py` | Добавлен `sys.path.insert(0, _vendor)` для загрузки Streamlit-stub. |
| `plugins/models.py` | `import torch` обёрнут в `try/except ImportError`, чтобы плагин загружался без torch (в api-режиме). |

### 2. Новые файлы (созданы для Flask-порта)

| Файл | Назначение |
|---|---|
| `run.py` | Flask entry point. По умолчанию слушает `0.0.0.0:8501` (оригинальный Streamlit-порт). |
| `run_.ipynb` | Jupyter-блокнот — точка входа Datalab. Структура оригинала сохранена (токен → transformers preinstall → `from core.main_installer_10 import main` → stop → monitoring → pip list → GigaChat models → torch test). |
| `README.md` | Документация Flask-порта. |
| `requirements.txt` | Полный режим (с vLLM) — Flask вместо Streamlit, добавлены `ipywidgets`/`IPython`/`psutil`. |
| `requirements-api.txt` | Минимальный режим (только GigaChat) — Flask вместо Streamlit. |
| `app/__init__.py` | Flask factory + регистрация blueprints. |
| `app/state.py` | Server-side Job/Session state (заменяет `st.session_state`). |
| `app/blueprints/main.py` | Главная страница + общие API. |
| `app/blueprints/files.py` | Работа с файлами (4 шага: upload / process / results / search). |
| `app/blueprints/llm.py` | Работа с LLM (7 разделов: start / templates / gpu-configs / scans / entity-local / gigachat / results). |
| `app/blueprints/install.py` | Установка LLM-моделей. |
| `app/blueprints/file_manager.py` | Файловый менеджер (7 разделов). |
| `app/templates/base.html` | Базовый layout с glassmorphism (без фиолетового). |
| `app/templates/redirect.html` | Страница-редирект. |
| `app/templates/files/*.html` | 4 partials для работы с файлами. |
| `app/templates/llm/*.html` | 7 partials для работы с LLM. |
| `app/templates/install/page.html` | Страница установки моделей. |
| `app/templates/file_manager/page.html` | Страница файлового менеджера. |
| `app/static/css/glass.css` | Glassmorphism дизайн-система (palette: teal/cyan/emerald, без фиолетового). |
| `app/static/css/app.css` | App-специфичные стили. |
| `app/static/js/app.js` | Toast, modal, polling, helpers. |
| `_vendor/streamlit.py` | Streamlit stub — no-op для `st.*` вызовов (позволяет оригинальным `plugins/*.py` импортировать `streamlit as st` без Streamlit). |
| `_vendor/streamlit_option_menu/__init__.py` | Stub для streamlit_option_menu. |

## Не изменённые файлы (НЕ входят в этот архив, остаются из оригинала)

- Все `web_ui/plugins/*.py` (кроме config.py, __init__.py, models.py) — перенесены как есть в `plugins/` без изменений.
- `kickstart_installer.py` — не изменён.
- Все `web_ui/templates/*.json` (11 шаблонов промптов) — не изменены.
- Все `web_ui/config/gpu_configs/*.json` (7 GPU-конфигов) — не изменены.
- Все `web_ui/config/model_configs/*` — не изменены.
- `web_ui/config/model_config.json` — не изменён.
- `config/installer_config.json` — не изменён (ваш токен сохранён).

## Установка архива изменений

1. Распакуйте основной архив `docstream_flask.zip` (содержит все файлы).
2. Если вы хотите **только применить изменения** к уже существующему проекту:
   - распакуйте `docstream_flask_changes.zip` поверх существующей копии
   - все файлы из архива изменений заменят соответствующие файлы в проекте
