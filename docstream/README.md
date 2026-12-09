# DocStream — Flask

Перенос проекта DocStream с Streamlit на Flask с **полным сохранением функционала**
(включая Jupyter-инсталлер Datalab) — вырезаны только модули Tesseract и TameLane
(по первому требованию). Интерфейс перестроен в стиле **glassmorphism** (матовое
стекло) — без фиолетового цвета.

Палитра: тёмно-синяя база + teal/cyan/emerald акценты.

## Запуск в Datalab (основной способ)

Запуск проекта в SberOSC Datalab осуществляется через Jupyter-блокнот `run_.ipynb`
(в корне проекта) — это **основной способ**, сохранённый из оригинального проекта.

### Шаги

1. В Jupyter Notebook откройте файл `run_.ipynb`.
2. Вставьте токен SberOSC в первую ячейку (`TOKEN_OSC = '...'`).
3. Запустите ячейку пред-установки `transformers` (опционально, только для локальной LLM).
4. Запустите ячейку блока «Запуск проекта»:
   ```python
   import sys; sys.path.insert(0, '.')
   import warnings; warnings.filterwarnings('ignore')
   from core.main_installer_10 import main
   controller, ui = main()
   ```
   Откроется виджет «DocStream Installer» с 5 шагами:
   - **Проверка токена** — введите OSC токен, нажмите «Применить токен».
     Токен проверяется тестовым запросом к `https://sberosc.ca.sbrf.ru/repo/pypi/simple/pip/`
     (через `core.installer.RealInstaller.validate_token`).
   - **Режим работы** — выберите «Полный» (с локальной LLM через vLLM, ~50 пакетов)
     или «Минимальный» (только GigaChat, ~15 пакетов, без vLLM/torch/transformers).
     От выбора зависит, какой `requirements*.txt` будет использоваться.
   - **Проверка системы** — установщик проверяет все пакеты из выбранного requirements,
     включая тяжёлые (vllm/torch/transformers) через изолированные субпроцесса, чтобы
     TF/CUDA-предупреждения не засоряли вывод.
   - **Установка пакетов** — запускает `KickstartInstaller.install_from_file()`,
     который сначала пробует обычный `pip install`, а при ошибке 403 — рекурсивный
     подбор совместимых версий с подменой файла requirements.txt (см. `kickstart_installer.py`).
     Лог pip стримится в live-виджет прямо во время установки.
   - **Запуск приложения** — вызывает `RealInstaller.launch_streamlit()`, который
     в Flask-порте запускает `python run.py` в daemon-потоке **на том же порту 8501,
     что и Streamlit в оригинале** (структура URL сохранена полностью).
     URL автоматически формируется как
     `https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru/user/{login}/proxy/8501/`
     и открывается в новой вкладке.

5. Чтобы остановить приложение и очистить окружение, запустите ячейку блока
   «Принудительная остановка» (`from core.stop import main; main()`) или
   «Просмотр портов» (`from core.monitoring import stop_streamlit, check_port_status; stop_streamlit(); check_port_status()`).

### Архитектура запуска

```
run_.ipynb (Jupyter)
    ↓ from core.main_installer_10 import main
    ↓
InstallerController + LinearInstallerUI (ipywidgets)
    ↓ applies token → saves to config/installer_config.json
    ↓
RealInstaller (core/installer.py)
    ↓ uses KickstartInstaller (kickstart_installer.py) for SberOSC pip
    ↓ calls launch_streamlit() → subprocess.Popen([python, 'run.py'])
    ↓                              with env DOCSTREAM_PORT=8501
    ↓
run.py → Flask app on 0.0.0.0:8501
    ↓ proxied via Jupyter /user/{login}/proxy/8501/  ← оригинальная структура URL сохранена
```

## Структура


```
docstream_flask/
├── app/
│   ├── __init__.py          # Flask factory + blueprint registration
│   ├── state.py             # Server-side job/session state (thread-safe)
│   ├── blueprints/
│   │   ├── main.py          # /                     — landing + shared APIs
│   │   ├── files.py          # /files/*              — upload / process / results / search
│   │   ├── llm.py            # /llm/*                — start / templates / gpu-configs /
│   │   │                                            #   scans / entity-local / gigachat / results
│   │   ├── install.py       # /install/*            — install LLM models with progress
│   │   └── file_manager.py   # /file-manager/*       — 7-section file browser
│   ├── templates/            # Jinja2 templates (glassmorphism, no purple)
│   │   ├── base.html
│   │   ├── redirect.html
│   │   ├── files/             # 4 partials: _upload, _process, _results, _search
│   │   ├── llm/                # 7 partials: _start, _templates, _gpu_configs, _scans,
│   │   │                    #   _entity_local, _gigachat, _results
│   │   ├── install/           # page.html
│   │   └── file_manager/      # page.html
│   └── static/
│       ├── css/
│       │   ├── glass.css      # Glassmorphism design system (no purple)
│       │   └── app.css        # App-specific widgets
│       └── js/
│           └── app.js         # Toasts, modals, polling, helpers
├── plugins/                  # Backend (preserved from Streamlit version, with stub)
│   ├── __init__.py            # Inserts _vendor on sys.path
│   ├── config.py              # Path resolution (sandbox-friendly via env vars)
│   ├── models.py             # vLLM start/stop (now optional `import torch`)
│   ├── processing.py          # Document batch processing with checkpointing
│   ├── scan_processor_v2.py   # Async OCR for scans (vLLM multimodal)
│   ├── gigachat.py            # GigaChat API integration
│   ├── templates.py           # Prompt template storage
│   ├── manage_files.py        # File readers + processing + search
│   ├── install_models.py      # Model installer (curl + unzip + verify)
│   ├── unpack_archives.py     # Multi-volume ZIP extraction
│   ├── gpu_manager.py         # GPU detection + vLLM command builder
│   ├── file_manager.py        # (helpers, imported by other plugins)
│   ├── utils.py / ui_utils.py / data.py / pdf_processor.py / ...
│   └── (table_extract / model_manager / container_gpu_cleaner / soft_gpu_cleaner /
│        model_memory_releaser / test / config_utils — preserved)
├── core/                       # Jupyter-инсталлер (запуск из run_.ipynb)
│   ├── main_installer_10.py    # InstallerController + LinearInstallerUI (ipywidgets)
│   ├── installer.py            # RealInstaller — token validation + pip install + launch
│   ├── stop.py                 # Принудительная остановка vLLM + очистка GPU + free port
│   ├── monitoring.py           # Проверка портов + stop_streamlit/Flask
│   └── list.py                 # Список установленных пакетов из requirements.txt
├── kickstart_installer.py      # SberOSC pip-installer с рекурсивным подбором версий
├── _vendor/                  # Streamlit stub (lets `import streamlit as st` work
│   ├── streamlit.py           #   without Streamlit installed)
│   └── streamlit_option_menu/
├── templates/                # Prompt template JSONs (preserved)
├── config/                    # GPU configs + model configs (preserved)
│   ├── gpu_configs/*.json
│   ├── model_configs/...
│   ├── model_config.json
│   ├── settings.py            # Settings class (paths, OSC config) — preserved
│   └── installer_config.json  # SberOSC token
├── run_.ipynb                  # Jupyter notebook — Datalab entry point
├── run.py                    # Flask entry point (launched by installer)
├── requirements.txt            # Полный режим (с vLLM)
└── requirements-api.txt        # Минимальный режим (только GigaChat)
```

## Сохранённый функционал

### Работа с файлами (/files)
- **Шаг 1.** Загрузка ZIP-архивов (включая многотомные) с распаковкой в фоне
- **Шаг 2.** Обработка папок с документами (PDF/DOC/DOCX/TXT/XLSX/CSV/PPTX/MSG/JPG/PNG/XLSB)
  с удалением дубликатов, копированием сканов в SCANS_BASE_PATH, сохранением в .feather
- **Шаг 3.** Загрузка .feather, экспорт в CSV/Excel/новый feather, подстановка OCR-текста в сканы
- **Поиск** по содержимому (точное / любое слово / все слова) с подсветкой фрагментов и
  формированием ZIP-архива + CSV-списка результатов

### Работа с LLM (/llm)
- **НАСТРОЙКИ LLM:**
  - **Запуск LM** — выбор модели из /models/, запуск/остановка vLLM, мониторинг статуса
    (idle/starting/loading/server_ready/ready/error), журнал запуска, проверка GPU,
    очистка памяти, ручная команда запуска
  - **Шаблоны промптов** — создание/редактирование/удаление шаблонов, динамические поля,
    поиск и сортировка
  - **Конфигурации видеокарт** — список GPU, редактор параметров vLLM (memory_util,
    tensor_parallel, dtype, max_model_len, swap, max_num_seqs), создание/удаление
    конфигураций, генерация команды запуска
- **РАБОТА с LLM:**
  - **Обработка сканов** — OCR через vLLM (Nanonets/Qwen-VL) с настройками DPI / max_pages /
    max_files / max_concurrent / hallucination modes / checkpoint / keywords filter
  - **Извлечение сущностей (локальная модель)** — обработка .feather с применением
    шаблона промпта, чекпоинты, partial-save, выгрузка Excel/CSV
  - **Извлечение сущностей (GigaChat)** — выбор модели из /v1/models, тот же workflow с
    пер-модельными настройками (rate_limit_delay, retries, timeout, temperature, max_tokens)
  - **Результаты обработки данных** — список файлов в OUTPUT_DIR с download/delete

### Установка LLM (/install)
- Управление установленными моделями (просмотр, удаление)
- Установка стандартных моделей: Qwen3-14B (извлечение сущностей), Nanonets-OCR2-3B (OCR)
- Установка пользовательских моделей через список ссылок SberOSC
- Прогресс-бар + журналирование (streaming через job polling)
- Проверка целостности, очистка частичных файлов

### Файловый менеджер (/file-manager)
- 7 разделов (DataFrame / LM-результаты / Папки с файлами / Сканы / Результаты поиска /
  Временные файлы / Управление моделями)
- Поиск + фильтр по расширениям + пагинация (50/страница)
- Скачивание и удаление файлов и папок с подтверждением

## Что вырезано (по требованию)
- Модуль **Tesseract** (`web_ui/tesseract/`) — OCR через tesseract CLI
- Модуль **TameLane** (`web_ui/app/`, `core/main_installer_10.py`, `kickstart_installer.py`,
  `core/installer.py`, `core/stop.py`, `core/monitoring.py`, `core/list.py`) — анализ реестра документов

## Запуск

### Требования
- Python 3.10+
- Установленные пакеты: см. `requirements.txt`

### Локальный запуск (sandbox / dev)
```bash
pip install -r requirements.txt
python3 run.py
# → http://localhost:8501  (порт 8501 сохранён из оригинала — Streamlit default)
```

В локальном режиме все пути к данным переведутся в `./.sandbox_data/` (создаётся автоматически).
Это удобно для разработки и тестирования без привязки к путям Datalab.

### Запуск в Datalab (production)
```bash
export DOCSTREAM_DATA_ROOT=/home/datalab/nfs        # оригинальные пути
export DOCSTREAM_SECRET_KEY="$(openssl rand -hex 32)"
# export DOCSTREAM_MODE=full       # если vLLM/torch доступны — включить вкладки локальной LLM
# export DOCSTREAM_MODE=api        # если нет — оставить только GigaChat
# Порт 8501 по умолчанию (соответствует оригинальному Streamlit-порту в Datalab)
export DOCSTREAM_PORT=8501
python3 run.py
```

### Переменные окружения
- `DOCSTREAM_DATA_ROOT` — корень для всех путей (по умолчанию: `/home/datalab/nfs`).
  Если не задан — используется локальная папка `.sandbox_data` внутри проекта.
- `DOCSTREAM_MODELS_DIR` / `DOCSTREAM_DATA_DIR` / `DOCSTREAM_OUTPUT_DIR` /
  `DOCSTREAM_FILES_DIR` / `DOCSTREAM_SCANS_DIR` / `DOCSTREAM_RESULTS_DIR` /
  `DOCSTREAM_SEARCH_DIR` / `DOCSTREAM_TMP_DIR` / `DOCSTREAM_TEMPLATES_DIR` /
  `DOCSTREAM_CONFIG_DIR` — точечное переопределение конкретного пути.
- `DOCSTREAM_MODE` — `api` (только GigaChat, скрывает вкладки локальной LLM) или
  `full` (показывает все вкладки; работает только если установлен vllm/torch).
  Без переменной — автоопределение.
- `DOCSTREAM_HOST` / `DOCSTREAM_PORT` — параметры запуска Flask (по умолчанию
  `0.0.0.0:8501` — тот же порт, что и у Streamlit в оригинале Datalab, чтобы
  proxy-URL `proxy/8501/` работал без изменений).
- `DOCSTREAM_DEBUG` — `1` для debug-режима Flask.
- `JPY_API_TOKEN` — токен SberOSC для GigaChat (если не задан через
  `config/installer_config.json`).
- `DOCSTREAM_SECRET_KEY` — секрет для подписи Flask-сессий (для production задать свой).

## API

Все длинные операции (загрузка, обработка, OCR, установка моделей, извлечение сущностей,
GigaChat) запускаются в фоновых потоках и возвращают `job_id`. Статус запрашивается через
`GET /api/job/<job_id>` (возвращает progress, status_text, logs, result). Отмена — `DELETE /api/job/<job_id>`.

Список доступных маршрутов:

### Main
- `GET  /` — landing (redirect to /install если нет моделей, иначе /files)
- `GET  /api/disk-free` — свободное место
- `GET  /api/token` — есть ли токен SberOSC
- `GET  /api/system-paths` — все системные пути
- `GET  /api/job/<id>` — статус фоновой задачи
- `DELETE /api/job/<id>` — отмена задачи

### Files
- `GET  /files/` или `/files/p/<page>` — страницы (upload | process | results | search)
- `GET  /files/api/folders` — список загруженных папок
- `POST /files/api/upload` — multipart upload ZIP
- `POST /files/api/upload/reset` — сброс uploader state
- `POST /files/api/process` — запуск обработки папки
- `GET  /files/api/feather-files` — список .feather в RESULTS_BASE_PATH
- `POST /files/api/load-feather` — загрузить feather в сессию
- `POST /files/api/export` — экспорт (csv | xlsx | feather)
- `POST /files/api/merge-ocr` — подстановка OCR-текста в сканы
- `POST /files/api/search` — поиск (exact | any | all)
- `GET  /files/api/search/download-zip` — скачать ZIP результатов поиска
- `GET  /files/api/search/download-file` — скачать отдельный файл из результата поиска

### LLM
- `GET  /llm/` или `/llm/p/<page>` — страницы (start | templates | gpu-configs | scans |
  entity-local | gigachat | results)
- `GET  /llm/start/api/models` — список установленных моделей
- `POST /llm/start/api/launch` — запуск vLLM
- `POST /llm/start/api/stop` — остановка vLLM
- `GET  /llm/start/api/status` — текущий статус vLLM
- `GET  /llm/start/api/gpu-summary` — сводка по GPU
- `GET  /llm/templates/api/list` — список шаблонов
- `GET  /llm/templates/api/get/<id>` — получить шаблон
- `POST /llm/templates/api/save/<id>` — сохранить
- `POST /llm/templates/api/delete/<id>` — удалить
- `GET  /llm/gpu-configs/api/list` — список GPU-конфигов
- `POST /llm/gpu-configs/api/save/<key>` — сохранить конфиг
- `POST /llm/gpu-configs/api/delete/<key>` — удалить конфиг
- `POST /llm/gpu-configs/api/new` — создать новый
- `POST /llm/gpu-configs/api/rescan` — пересканировать GPU
- `GET  /llm/scans/api/folders` — папки для OCR
- `POST /llm/scans/api/start` — запуск OCR
- `POST /llm/entity-local/api/load-feather` — загрузить DataFrame
- `POST /llm/entity-local/api/start` — запуск извлечения сущностей
- `GET  /llm/api/feather-files` — список .feather в DATA_DIR
- `GET  /llm/gigachat/api/models` — список моделей GigaChat
- `POST /llm/gigachat/api/load-feather`
- `POST /llm/gigachat/api/start`
- `POST /llm/gigachat/api/download` — скачать результат (csv | xlsx | feather)
- `GET  /llm/results/api/files` — список файлов в OUTPUT_DIR
- `GET  /llm/results/api/files/<name>/download`
- `DELETE /llm/results/api/files/<name>`

### Install
- `GET  /install/` — страница установки моделей
- `GET  /install/api/installed` — список установленных
- `GET  /install/api/standard` — стандартные модели
- `GET  /install/api/token` — есть ли токен
- `GET  /install/api/disk-free`
- `POST /install/api/install` — запуск установки (массив моделей)
- `POST /install/api/delete` — удалить модель

### File manager
- `GET  /file-manager/` или `?section=<key>` — страница (dataframe | lm-output | files |
  scans | search | tmp | models)
- `GET  /file-manager/api/list?section=...&page=...&exts=...&q=...`
- `GET  /file-manager/api/download?path=...`
- `POST /file-manager/api/delete-file` (path в body)
- `POST /file-manager/api/delete-folder`
- `GET  /file-manager/api/disk-free`

## Технические решения

1. **Backend без изменений.** Все файлы `plugins/*.py` сохранены как есть. Streamlit-импорты
   работают через stub в `_vendor/streamlit.py`, который реализует no-op для всех `st.*` вызовов
   и предоставляет thread-local `session_state` (его использует только бэкенд-логика, не UI).
2. **Чистый фронтенд.** Все Streamlit-виджеты переписаны в HTML+CSS+JS:
   - `st.expander` → `.collapsible`
   - `st.columns` → CSS Grid
   - `st.progress` → `.progress-bar` (обновляется через polling)
   - `st.spinner` → `.spinner` / overlay
   - `st.button` → `.btn`
   - `st.dataframe` → `<table class="data-table">`
   - `st.file_uploader` → dropzone с multipart upload
   - `st.download_button` → `<a href="..." download>` / `send_file`
   - `st.markdown` → Jinja2 template
   - `@st.fragment(run_every=N)` → `setInterval` на клиенте + `pollJob` helper
3. **Асинхронные задачи.** Все длинные операции (обработка папки, OCR, извлечение сущностей,
   GigaChat worker, установка моделей, распаковка ZIP) выполняются в `threading.Thread`.
   Состояние хранится в `app/state.py` (job dict, thread-safe через RLock).
   Прогресс и логи отдаются через `GET /api/job/<id>`.
4. **Пути.** Все пути к файловой системе в `plugins/config.py` вынесены в env-переменные
   (DOCSTREAM_DATA_ROOT и т.д.). Это позволяет запускать проект локально
   (с путями в `.sandbox_data/`) или в Datalab (с путями в `/home/datalab/nfs/...`).
5. **Дизайн.** Glassmorphism: полупрозрачные карточки с `backdrop-filter: blur()`, на фоне
   анимированные aurora-blob'ы (teal/cyan/emerald радиальные градиенты). Никакого фиолетового.
