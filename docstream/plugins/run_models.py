# plugins/run_models.py
import os
import re
import streamlit as st
import sys
from streamlit_option_menu import option_menu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time
from datetime import datetime
import subprocess
import json
import uuid
import pandas as pd
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional, Any

from .gigachat import (
    fetch_available_models,
    get_model_config as get_gigachat_model_config,
    FALLBACK_CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    HEAVY_COLS as GIGACHAT_HEAVY_COLS
)

from .ui_utils import log, inject_custom_css, get_unique_key, auto_rerun_if_loading
from .models import (
    get_qwen_models, get_model_run_config, is_vllm_running, get_running_model_name, start_vllm, stop_vllm, reset_gpu_memory, ensure_model_loaded, check_vllm_status, update_vllm_status_from_server, start_vllm_correct
)
from .data import get_feather_files, load_feather, create_styled_excel
from .templates import (
    load_templates, save_template, delete_template, generate_prompt_from_template,
    initialize_template_fields, add_template_field, remove_template_field,
    get_template_fields_dict, render_template_management, render_template_editor,
    SYSTEM_PROMPT
)
from .processing import process_documents_with_checkpoint

from .gigachat import *

# from .config import VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR, MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH, RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE, PROCESSING_CONFIG, title_name, sidebar_title_name

from .config import (
    VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR,
    MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH,
    RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE,
    PROCESSING_CONFIG, title_name, sidebar_title_name,
    LOCAL_MODE_AVAILABLE, MODE_LABEL,
)

from .scan_processor_v2 import EnhancedOCRProcessor

import requests

from .file_manager import folder_data, set_sidebar_width, folder_manager, system_path, info_blok

from .gpu_manager import GPUDetector, ConfigManager

from packaging import version as pkg_version

import importlib.util
if importlib.util.find_spec("vllm") is None:
    log("⚠️ vLLM не установлен в окружении Python, но сервер может быть запущен отдельно", "warning")

def init_state():
    if "vllm_process" not in st.session_state:
        st.session_state.vllm_process = None
    if "vllm_status" not in st.session_state:
        st.session_state.vllm_status = "idle"
    if "vllm_model_name" not in st.session_state:
        st.session_state.vllm_model_name = None
    if "vllm_start_time" not in st.session_state:
        st.session_state.vllm_start_time = 0
    if "last_status_check_time" not in st.session_state:
        st.session_state.last_status_check_time = 0
    if "log_lines" not in st.session_state:
        st.session_state.log_lines = []
    if "input_df" not in st.session_state:
        st.session_state.input_df = None
    if "last_result_df" not in st.session_state:
        st.session_state.last_result_df = None
    if "templates" not in st.session_state:
        st.session_state.templates = load_templates()
    if "template_fields" not in st.session_state:
        st.session_state.template_fields = {}
    if "editing_template" not in st.session_state:
        st.session_state.editing_template = None
    if "current_tab" not in st.session_state:
        st.session_state.current_tab = "📄 Обработка"
    if "temp_applied_template" not in st.session_state:
        st.session_state.temp_applied_template = None
    if "last_scan_results" not in st.session_state:
        st.session_state.last_scan_results = None
    if "last_scan_stats" not in st.session_state:
        st.session_state.last_scan_stats = None
    if "last_scan_path" not in st.session_state:
        st.session_state.last_scan_path = None
    if "show_template_editor" not in st.session_state:
        st.session_state.show_template_editor = False
    if "vllm_error_logs" not in st.session_state:
        st.session_state.vllm_error_logs = []
        

    
def get_gpu_memory() -> List[dict]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0:
            gpus = []
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    parts = line.split(", ")
                    if len(parts) == 3:
                        idx, used, total = parts
                        gpus.append({
                            "gpu_id": int(idx),
                            "used_gb": int(used) / 1024,
                            "total_gb": int(total) / 1024
                        })
            return gpus
    except Exception as e:
        log(f"Ошибка получения GPU info: {e}", "debug")
    return []

 
def tab1_model():
    """Вкладка запуска и управления LM-моделями"""

    # Инициализируем менеджеры
    from .gpu_manager import GPUDetector, ConfigManager

    from .models import get_vllm_version
    #vllm_version = get_vllm_version()
    #if vllm_version:
       # if pkg_version.parse(vllm_version) >= pkg_version.parse("0.19"):
            #st.success(f"✅ vLLM {vllm_version} — полная поддержка Qwen3 (122K контекст)")
       # else:
            #st.warning(f"⚠️ vLLM {vllm_version} — ограниченный контекст (8K), рекомендуется обновить до 0.19+")

    gpu_detector = GPUDetector()
    config_manager = ConfigManager()

    # Автоматическое определение GPU
    gpu_info = gpu_detector.get_system_gpu_summary()

    # Получаем доступные модели
    qwen_models = get_qwen_models()

    if not qwen_models:
        st.error("❌ Модели не найдены в папке `models/`")
        st.info(f"📁 Поместите модели в папку: `{MODELS_DIR}`")
        st.info(f"💡 Модели должны содержать файлы: config.json, model.safetensors, tokenizer.json")
        return

    model_names = [Path(p).name for p in qwen_models]

    # Показываем текущий статус
    current_status = st.session_state.get('vllm_status', 'idle')
    current_model = st.session_state.get('vllm_model_name', None)

    # Основной контейнер
    with st.expander("⚡ Состояние LM-модели", expanded=True):
        status_container = st.empty()

        with status_container.container():
            if current_status == "idle":
                st.info("🟡 **Статус:** Ожидание загрузки")
            elif current_status == "starting":
                st.info("🟡 **Статус:** Запуск сервера vLLM...")
            elif current_status == "loading":
                st.info("🟡 **Статус:** Загрузка модели в GPU...")
            elif current_status == "server_ready":
                st.success("🟢 **Статус:** Сервер запущен, ожидание загрузки модели...")
            elif current_status == "ready":
                if current_model:
                    st.success(f"🟢 **Статус:** Модель **{current_model}** активна")
                else:
                    st.success("🟢 **Статус:** Модель активна")
            elif current_status == "error":
                st.error("🔴 **Статус:** Ошибка запуска")
                error_logs = st.session_state.get('vllm_error_logs') or []
                if error_logs:
                    # Вложенный expander внутри expander запрещён в Streamlit
                    st.text_area(
                        "📋 Логи ошибок:",
                        value='\n'.join(error_logs[-80:]),
                        height=250,
                        key="vllm_error_logs_area",
                    )

        # Автоопрос статуса каждые 3 с, пока модель грузится
        @st.fragment(run_every=3)
        def _vllm_status_poller():
            before = st.session_state.get("vllm_status")
            if before in ("starting", "loading", "server_ready"):
                update_vllm_status_from_server()
                if st.session_state.get("vllm_status") != before:
                    st.rerun()   # статус сменился: перерисовать всю страницу

        _vllm_status_poller()

        # Таймаут для зависших состояний
        if current_status in ["starting", "loading", "server_ready"]:
            current_time = time.time()
            start_time = st.session_state.get('vllm_start_time', 0)

            # Если статус висит больше 15 минут - сбрасываем в ошибку
            if start_time > 0 and current_time - start_time > 900:
                st.session_state.vllm_status = "error"
                st.session_state.vllm_error_logs = ["❌ Таймаут: сервер не отвечает более 15 минут"]
                st.rerun()

        # Выбор модели и кнопки управления
        col_select, col_run = st.columns([3, 1])

        with col_select:
            # Сохраняем выбранный индекс в session_state
            if 'selected_model_idx' not in st.session_state:
                st.session_state.selected_model_idx = 0
            if st.session_state.selected_model_idx >= len(qwen_models):
                st.session_state.selected_model_idx = 0

            selected_idx = st.selectbox(
                "Выберите модель для запуска",
                range(len(qwen_models)),
                format_func=lambda i: f"{model_names[i]}",
                key="model_select_quick",
                help="Выберите модель из списка доступных",
                index=st.session_state.selected_model_idx
            )

            # Обновляем сохраненный индекс
            st.session_state.selected_model_idx = selected_idx
            st.warning("Не покидайте и не обновляйте страницу до полной загрузки выбранной модели. Проверить состояние загрузки можно кнопкой `Обновить статус`. В среднем для запуска модели может потребоваться около 5 минут")

        with col_run:
            st.markdown("<br>", unsafe_allow_html=True)

            # Основная кнопка запуска
            if st.button(
                "🚀 **Запустить**",
                type="primary",
                use_container_width=True,
                key="start_model_main_btn",
                disabled=current_status in ["starting", "loading", "server_ready"],
                help="Запустить модель с оптимальными параметрами"
            ):
                selected_model_path = qwen_models[selected_idx]
                selected_model_name = model_names[selected_idx]

                # Сохраняем время запуска
                st.session_state.vllm_start_time = time.time()
                st.session_state.vllm_error_logs = []

                # Определяем конфигурацию GPU
                recommended_config = gpu_detector.get_recommended_config_for_model(
                    selected_model_name,
                    gpu_info
                )

                # Получаем оптимизированную конфигурацию
                optimized_config = config_manager.get_optimized_command(
                    selected_model_name,
                    recommended_config
                )

                # Детали запуска (container вместо вложенного expander)
                with st.container(border=True):
                    st.markdown("**📋 Детали запуска**")
                    st.info(f"**Модель:** `{selected_model_name}`")
                    st.info(f"**Конфигурация GPU:** `{optimized_config.get('gpu_config_name', recommended_config)}`")
                    full_path = MODELS_DIR / selected_model_path
                    st.info(f"**Путь к модели:** `{full_path}`")

                    # Показываем команду
                    if optimized_config.get("command"):
                        st.code(optimized_config["command"], language="bash")

                    # Показываем совместимость
                    compatibility = optimized_config.get("compatibility", {})
                    if compatibility.get("compatible"):
                        st.success("✅ Конфигурация совместима")
                    else:
                        st.error("❌ Конфигурация несовместима")
                        if compatibility.get("issues"):
                            for issue in compatibility["issues"]:
                                st.warning(f"⚠️ {issue}")

                # Запускаем модель
                with st.spinner(f"Запуск {selected_model_name}..."):
                    try:
                        process = start_vllm_correct(
                            selected_model_path,
                            recommended_config
                        )

                        if process:
                            st.success(f"✅ Процесс запущен (PID: {process.pid})")
                            st.session_state.vllm_process = process
                            st.session_state.vllm_status = "starting"
                            st.session_state.last_status_check_time = time.time()
                            time.sleep(3)
                            st.rerun()
                        else:
                            st.error("❌ Не удалось запустить процесс")
                            st.session_state.vllm_status = "error"
                    except Exception as e:
                        st.error(f"❌ Ошибка запуска: {str(e)}")
                        st.session_state.vllm_status = "error"
                        import traceback
                        st.code(traceback.format_exc())

        st.markdown("---")

        # Информация о GPU
        st.markdown("🖥️ Информация о GPU")
        if gpu_info["detected"]:
            col_1, col_2 = st.columns(2)
            with col_1:
                st.success(f"✅ Обнаружено GPU: {gpu_info['gpu_count']} шт.")
            with col_2:
                st.info(f"💾 Общая память: {gpu_info['total_memory_gb']:.1f} GB")

            # Показываем прогресс по каждому GPU
            for i, gpu in enumerate(gpu_info.get("gpus", [])):
                used = gpu.get("memory_total_gb", 0) - gpu.get("memory_free_gb", 0)
                total = gpu.get("memory_total_gb", 0)
                perc = (used / total * 100) if total > 0 else 0

                # Цвет индикатора
                if perc > 90:
                    status_icon = "🔴"
                elif perc > 70:
                    status_icon = "🟡"
                else:
                    status_icon = "🟢"

                col_gpu, col_bar, col_perc = st.columns([2, 4, 1])
                with col_gpu:
                    st.text(f"{status_icon} GPU {i}: {gpu.get('name', 'Unknown')[:20]}")
                with col_bar:
                    st.progress(min(perc / 100.0, 1.0))
                with col_perc:
                    st.text(f"{perc:.1f}%")
        else:
            st.warning("⚠️ GPU не обнаружены. Будет использоваться CPU.")

        st.markdown("---")

        # Управление сервером
        col_status, col_stop = st.columns(2)

        with col_status:
            if st.button(
                "🔄 **Обновить статус**",
                use_container_width=True,
                key="refresh_status_btn",
                help="Проверить статус сервера vLLM"
            ):
                with st.spinner("Проверка статуса сервера..."):
                    update_vllm_status_from_server()
                    new_status = st.session_state.get("vllm_status")
                    if new_status == "ready":
                        st.success("✅ Сервер работает")
                        if st.session_state.get("vllm_model_name"):
                            st.info(f"📦 Модель: {st.session_state.vllm_model_name}")
                    elif new_status == "loading":
                        st.info("⏳ Процесс vLLM жив, модель ещё загружается")
                    elif new_status == "error":
                        st.error("❌ Процесс vLLM завершился с ошибкой")
                    else:
                        st.error("❌ Сервер не отвечает")
                    st.rerun()

        with col_stop:
            if st.button(
                "⏹️ **Остановить**",
                type="secondary",
                use_container_width=True,
                key="stop_model_btn",
                disabled=current_status not in ["ready", "server_ready", "loading", "starting"],
                help="Остановить сервер vLLM и освободить память"
            ):
                with st.spinner("Остановка сервера..."):
                    from .models import stop_vllm
                    result = stop_vllm()

                    # Если процесс запускали из этой сессии и он ещё жив, завершаем его
                    proc = st.session_state.get("vllm_process")
                    if proc is not None and proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()

                    if result['success']:
                        st.success(result['message'])
                        if result.get('memory_freed_gb', 0) > 0.1:
                            st.info(f"🧹 Освобождено памяти: {result['memory_freed_gb']:.2f} GB")
                        st.session_state.vllm_status = "idle"
                        st.session_state.vllm_model_name = None
                        st.session_state.vllm_process = None
                        st.session_state.vllm_start_time = 0
                    else:
                        st.error(result['message'])

                    time.sleep(2)
                    st.rerun()

    # Логи запуска
    with st.expander("📋 Логи запуска", expanded=False):
        if 'log_lines' in st.session_state and st.session_state.log_lines:
            log_text = "\n".join(st.session_state.log_lines[-30:])
            st.text_area("Логи:", log_text, height=200, key="log_display")
        else:
            st.info("Логи пока не доступны")

    # Тестирование и отладка
    with st.expander("🧪 Тестирование и отладка", expanded=False):
        col_test1, col_test2, col_test3 = st.columns(3)

        with col_test1:
            if st.button("🔧 Тест vLLM", type="secondary", use_container_width=True):
                try:
                    from .models import test_direct_launch
                    success = test_direct_launch()
                    if success:
                        st.success("✅ vLLM работает корректно")
                    else:
                        st.error("❌ Ошибка теста vLLM")
                except Exception as e:
                    st.error(f"❌ Ошибка: {e}")

        with col_test2:
            if st.button("📊 Проверить GPU", type="secondary", use_container_width=True):
                try:
                    gpu_memory = get_gpu_memory()
                    if gpu_memory:
                        st.success(f"✅ GPU обнаружены: {len(gpu_memory)} шт.")
                        for gpu in gpu_memory:
                            st.info(f"GPU {gpu['gpu_id']}: {gpu['used_gb']:.1f}/{gpu['total_gb']:.0f} GB")
                    else:
                        st.warning("⚠️ GPU не обнаружены")
                except Exception as e:
                    st.error(f"❌ Ошибка: {e}")

        with col_test3:
            if st.button("🧹 Очистить память", type="secondary", use_container_width=True):
                try:
                    from .models import soft_gpu_cleanup
                    result = soft_gpu_cleanup()
                    if result['success']:
                        st.success(result['message'])
                    else:
                        st.error(result['message'])
                except Exception as e:
                    st.error(f"❌ Ошибка: {e}")

        # Команда для ручного запуска
        if 'selected_model_idx' in st.session_state:
            selected_idx = min(st.session_state.selected_model_idx, len(qwen_models) - 1)
            selected_model_path = qwen_models[selected_idx]
            selected_model_name = model_names[selected_idx]
            full_path = MODELS_DIR / selected_model_path

            tensor_size = "2" if gpu_info.get("recommended_config") == "a100_40gb_dual" else "1"

            if "nanonets" in selected_model_name.lower():
                base_args = (
                    f"vllm serve \"{full_path}\" \\\n"
                    f"    --host 0.0.0.0 \\\n"
                    f"    --port {VLLM_PORT} \\\n"
                    f"    --tensor-parallel-size 1 \\\n"
                    f"    --gpu-memory-utilization 0.85 \\\n"
                    f"    --max-model-len 16384 \\\n"
                    f"    --max-num-seqs 8 \\\n"
                    f"    --limit-mm-per-prompt '{{\"image\": 1}}' \\\n"
                    f"    --trust-remote-code \\\n"
                    f"    --enforce-eager"
                )
            else:
                # Флаги Qwen сверьте со своими: исходный блок в сообщении был обрезан
                base_args = (
                    f"vllm serve \"{full_path}\" \\\n"
                    f"    --host 0.0.0.0 \\\n"
                    f"    --port {VLLM_PORT} \\\n"
                    f"    --tensor-parallel-size {tensor_size} \\\n"
                    f"    --gpu-memory-utilization 0.9 \\\n"
                    f"    --max-model-len 8192 \\\n"
                    f"    --trust-remote-code"
                )

            env_vars = "PYTHONUNBUFFERED=1 "
            st.markdown("**Команда для ручного запуска:**")
            st.code(env_vars + base_args, language="bash")


def tab2_processing():
    try:
        # Сначала обновляем статус
        update_vllm_status_from_server()

        # Проверяем статус
        if st.session_state.vllm_status != "ready":
            st.warning(f"?? Модель не готова. Текущий статус: {st.session_state.vllm_status}")
            if st.button("?? Проверить статус модели"):
                status_info = check_vllm_status()
                if status_info.get("success"):
                    st.success(f"? Сервер работает: {status_info.get('message')}")
                    if status_info.get("model_id"):
                        st.info(f"Модель: {status_info.get('model_id')}")
                else:
                    st.error(f"? {status_info.get('message')}")
                st.rerun()
            return

        # Проверка доступности сервера API
        try:
            response = requests.get(f"http://{VLLM_HOST}:{VLLM_PORT}/v1/models", timeout=10)
            if response.status_code != 200:
                st.error(f"? Сервер vLLM возвращает ошибку (статус: {response.status_code})")
                return
            data = response.json()
            if not data.get("data") or len(data["data"]) == 0:
                st.error("? Сервер работает, но модель не загружена")
                return
        except Exception as e:
            st.error(f"? Ошибка подключения: {e}")
            return

        # ТЕСТОВЫЙ ЗАПРОС К МОДЕЛИ
        model_id = st.session_state.vllm_model_name
        if model_id and not st.session_state.get('model_tested_in_tab2', False):
            try:
                with st.spinner("Выполняется быстрый тест модели..."):
                    test_payload = {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "OK"}],
                        "max_tokens": 5,
                        "temperature": 0
                    }
                    test_response = requests.post(
                        f"http://{VLLM_HOST}:{VLLM_PORT}/v1/chat/completions",
                        json=test_payload,
                        timeout=10
                    )
                    if test_response.status_code == 200:
                        st.session_state.model_tested_in_tab2 = True
                        st.success("? Тестовый запрос успешен, модель готова к работе.")
                    else:
                        st.error(f"?? Тестовый запрос не удался (код {test_response.status_code}).")
            except Exception as e:
                st.warning(f"?? Не удалось выполнить тестовый запрос: {e}")

        # === УПРАВЛЕНИЯ ФАЙЛАМИ В NFS/DATA ===
        feather_files = get_feather_files()
        if not feather_files:
            st.info("?? Поместите `.feather` в папку `data/` (рядом с app.py)")
        else:
            col_df, col_run_start = st.columns([3, 1])
            with col_df:
                selected_feather = st.selectbox("Выберите DataFrame", feather_files,
                    help=f"Для извлечения сущностей с помощью {st.session_state.vllm_model_name.split('/')[-1] if st.session_state.vllm_model_name else 'LM-модели'}, выбирите и загрузите DataFrame из выпадающего списка")

            with col_run_start:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button(
                    "?? Загрузить данные",
                    use_container_width=True,
                    type="secondary",
                    key="load_data_btn",
                ):
                    try:
                        df = load_feather(selected_feather)
                        if not {"file_name", "content"}.issubset(df.columns):
                            st.error("? Нет колонок: file_name, content")
                        else:
                            st.session_state.input_df = df
                            st.session_state.current_feather_file = selected_feather
                            log(f"?? Загружен файл: {selected_feather} ({len(df)} документов)", "ok")
                            st.success(f"? Загружено {len(df)} документов")
                            st.rerun()
                    except Exception as e:
                        st.error(f"? Ошибка загрузки: {e}")

        if st.session_state.input_df is not None:
            df = st.session_state.input_df
            st.info(f"?? Загружено: {len(df)} документов, {len(df.columns)} колонок")

            # Исключаем «тяжёлые» колонки из предпросмотра
            HEAVY_COLS = {"content", "raw", "text", "full_text", "fulltext"}
            preview_cols = [c for c in df.columns if c not in HEAVY_COLS]

            try:
                df_preview = df[preview_cols].head(100).copy()
                for col in df_preview.select_dtypes(include=["object"]).columns:
                    df_preview[col] = df_preview[col].apply(
                        lambda x: ("" if x is None else str(x)[:200])
                    )
                st.dataframe(df_preview, use_container_width=True, height=400)
            except Exception as e:
                st.error(f"?? Не удалось отобразить предпросмотр: {e}")

            # График — только по явному клику (checkbox, а не expander!)
            if st.checkbox("Показать график зависимости длины от числа страниц",
                           value=False, key="show_chart_tab2"):
                try:
                    chart_df = df[["page_count", "content_length"]].dropna()
                    if not chart_df.empty:
                        st.scatter_chart(chart_df, x="page_count", y="content_length")
                    else:
                        st.info("Нет данных для графика")
                except Exception as e:
                    st.error(f"?? Ошибка графика: {e}")

        st.markdown("---")

        col_shabl, cpl_ok_shabl = st.columns([3,1])

        with col_shabl:
            templates = st.session_state.templates
            if not templates:
                st.error("? Нет шаблонов. Проверьте папку `templates/`.")
                return

            template_options = list(templates.keys())
            template_names = [templates[t]["name"] for t in template_options]

            selected_idx = st.selectbox(
                "ВЫБЕРИТЕ ШАБЛОН",
                range(len(template_options)),
                format_func=lambda i: template_names[i],
                key="template_select",
                help="Для запуска извлечения сущностей нужно выбрать шаблон промпта"
            )
            selected_template_id = template_options[selected_idx]
            selected_template = templates[selected_template_id]

            if selected_template.get("info_prompt"):
                st.info(selected_template["info_prompt"])

        with cpl_ok_shabl:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("?? Применить шаблон", use_container_width=True, key="apply_template"):
                initialize_template_fields(selected_template_id)

                desc_val = st.session_state.get(f"desc_{selected_template_id}", selected_template.get("description", ""))
                system_prompt_val = st.session_state.get(f"system_{selected_template_id}", selected_template.get("system_prompt", ""))
                rules_val = st.session_state.get(f"rules_{selected_template_id}", selected_template.get("rules", ""))

                field_list = st.session_state.template_fields.get(selected_template_id, [])
                updated_fields = {}
                for field in field_list:
                    if field.get("name", "").strip():
                        updated_fields[field["name"].strip()] = field.get("description", "").strip()

                st.session_state[f"desc_{selected_template_id}_applied"] = desc_val
                st.session_state[f"system_{selected_template_id}_applied"] = system_prompt_val
                st.session_state[f"rules_{selected_template_id}_applied"] = rules_val

                updated_template = {
                    "name": selected_template["name"],
                    "info_prompt": selected_template.get("info_prompt", ""),
                    "description": desc_val,
                    "system_prompt": system_prompt_val,
                    "rules": rules_val,
                    "fields": updated_fields
                }

                st.session_state.temp_applied_template = updated_template
                st.session_state.applied_template_id = selected_template_id
                st.success("?? Шаблон применён. Промпт обновлён.")
                st.rerun()

        # Настройки обработки
        with st.expander("?? Настройки шаблона промпта", expanded=False):
            initialize_template_fields(selected_template_id)

            if hasattr(st.session_state, 'applied_template_id') and st.session_state.applied_template_id == selected_template_id:
                desc_val = st.text_area(
                    "Описание промпта (будет показано модели)",
                    value=st.session_state.get(f"desc_{selected_template_id}_applied",
                                              selected_template.get("description", "")),
                    height=200,
                    key=f"desc_edit_{selected_template_id}"
                )
                system_prompt_val = st.text_area(
                    "Системный промпт (опционально)",
                    value=st.session_state.get(f"system_{selected_template_id}_applied",
                                              selected_template.get("system_prompt", "")),
                    height=50,
                    key=f"system_edit_{selected_template_id}",
                    placeholder="Системные инструкции для модели..."
                )
                rules_val = st.text_area(
                    "Правила извлечения (по одному на строку)",
                    value=st.session_state.get(f"rules_{selected_template_id}_applied",
                                              selected_template.get("rules", "")),
                    height=200,
                    key=f"rules_edit_{selected_template_id}",
                    placeholder="Дополнительные правила извлечения..."
                )
            else:
                desc_val = st.text_area(
                    "Описание промпта (будет показано модели)",
                    value=st.session_state.get(f"desc_{selected_template_id}",
                                              selected_template.get("description", "")),
                    height=200,
                    key=f"desc_{selected_template_id}"
                )
                system_prompt_val = st.text_area(
                    "Системный промпт (опционально)",
                    value=st.session_state.get(f"system_{selected_template_id}",
                                              selected_template.get("system_prompt", "")),
                    height=50,
                    key=f"system_{selected_template_id}",
                    placeholder="Системные инструкции для модели..."
                )
                rules_val = st.text_area(
                    "Правила извлечения (по одному на строку)",
                    value=st.session_state.get(f"rules_{selected_template_id}",
                                              selected_template.get("rules", "")),
                    height=200,
                    key=f"rules_{selected_template_id}",
                    placeholder="Дополнительные правила извлечения..."
                )

            field_list = st.session_state.template_fields[selected_template_id]
            for field in field_list:
                fid = field["id"]
                col1, col2, col3 = st.columns([2, 3, 1])
                with col1:
                    field["name"] = st.text_input("Название поля",
                        value=field["name"],
                        key=f"fname_{fid}",
                        placeholder="field_name")
                with col2:
                    field["description"] = st.text_input("Описание поля",
                        value=field["description"],
                        key=f"fdesc_{fid}",
                        placeholder="что извлечь")
                with col3:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("??? Удалить", use_container_width=True, key=f"del_{fid}"):
                        remove_template_field(selected_template_id, fid)
                        st.rerun()

            if st.button("? Добавить поле", use_container_width=True, key=f"add_{selected_template_id}"):
                add_template_field(selected_template_id)
                st.rerun()

            st.info("Для сохранения изменений в Шаблоне или создания нового шаблона промпта используйте меню 'Шаблоны'")

        # Определяем какой шаблон использовать для генерации промпта
        if st.session_state.temp_applied_template:
            applied = st.session_state.temp_applied_template
        else:
            initialize_template_fields(selected_template_id)
            field_list = st.session_state.template_fields.get(selected_template_id, [])
            current_fields = {}
            for field in field_list:
                if field.get("name", "").strip():
                    current_fields[field["name"].strip()] = field.get("description", "").strip()

            if hasattr(st.session_state, 'applied_template_id') and st.session_state.applied_template_id == selected_template_id:
                desc_val = st.session_state.get(f"desc_{selected_template_id}_applied",
                                               selected_template.get("description", ""))
                system_prompt_val = st.session_state.get(f"system_{selected_template_id}_applied",
                                                        selected_template.get("system_prompt", ""))
                rules_val = st.session_state.get(f"rules_{selected_template_id}_applied",
                                                selected_template.get("rules", ""))
            else:
                desc_val = st.session_state.get(f"desc_{selected_template_id}",
                                               selected_template.get("description", ""))
                system_prompt_val = st.session_state.get(f"system_{selected_template_id}",
                                                        selected_template.get("system_prompt", ""))
                rules_val = st.session_state.get(f"rules_{selected_template_id}",
                                                selected_template.get("rules", ""))

            applied = {
                "name": selected_template.get("name", ""),
                "info_prompt": selected_template.get("info_prompt", ""),
                "description": desc_val,
                "system_prompt": system_prompt_val,
                "rules": rules_val,
                "fields": current_fields
            }

        generated_prompt = generate_prompt_from_template(applied)

        with st.expander("?? Сгенерированный промпт", expanded=False):
            st.code(generated_prompt, language="text")

        st.markdown("---")

        # === НОВЫЕ НАСТРОЙКИ ЧЕКПОЙНТОВ ===
        with st.expander("?? Настройки сохранения прогресса", expanded=False):
            col_cp1, col_cp2 = st.columns(2)
            with col_cp1:
                enable_checkpoint = st.checkbox(
                    "Включить чекпоинты", 
                    value=True,
                    key="enable_entity_checkpoint",
                    help="Сохранять прогресс обработки для возможности возобновления"
                )
            with col_cp2:
                save_partial = st.checkbox(
                    "Сохранять промежуточные результаты", 
                    value=True,
                    key="save_entity_partial",
                    help="Периодически сохранять результаты в файл"
                )
            
            if enable_checkpoint:
                st.info("?? Чекпоинты позволяют возобновить обработку с места остановки")

        # Кнопка начала обработки
        disabled = st.session_state.temp_applied_template is None
        col_start, col_reset = st.columns([3, 1])
        
        with col_start:
            start_button = st.button(
                "?? Начать обработку", 
                type="primary", 
                use_container_width=True, 
                disabled=disabled or st.session_state.get('entity_processing_active', False), 
                key="start_proc"
            )
        
        with col_reset:
            if st.button("??? Сбросить прогресс", use_container_width=True, disabled=not st.session_state.get('entity_checkpoint_exists', False)):
                # Очищаем чекпоинт
                if st.session_state.get('current_checkpoint_path') and st.session_state.current_checkpoint_path.exists():
                    st.session_state.current_checkpoint_path.unlink()
                if st.session_state.get('current_results_path') and st.session_state.current_results_path.exists():
                    st.session_state.current_results_path.unlink()
                st.session_state.entity_processing_active = False
                st.session_state.entity_stop_processing = False
                st.success("? Прогресс обработки сброшен")
                st.rerun()

        if start_button:
            if not applied:
                st.error("Сначала примените шаблон")
                return

            generated_prompt = generate_prompt_from_template(applied)
            
            # Формируем уникальный идентификатор для чекпоинта
            import hashlib
            import json
            from pathlib import Path
            
            # Создаем сигнатуру на основе данных
            feather_name = Path(st.session_state.current_feather_file).stem if st.session_state.get('current_feather_file') else "unknown"
            template_sig = hashlib.md5(
                f"{selected_template_id}_{json.dumps(applied.get('fields', {}))}".encode()
            ).hexdigest()[:8]
            
            checkpoint_dir = RESULTS_BASE_PATH / "entity_checkpoints"
            checkpoint_dir.mkdir(exist_ok=True, parents=True)
            
            checkpoint_path = checkpoint_dir / f"checkpoint_{feather_name}_{template_sig}.json"
            results_path = checkpoint_dir / f"results_{feather_name}_{template_sig}.feather"
            
            st.session_state.current_checkpoint_path = checkpoint_path
            st.session_state.current_results_path = results_path
            
            # Загружаем существующие результаты если есть
            existing_results = []
            processed_indices = set()
            
            if enable_checkpoint and results_path.exists():
                try:
                    df_existing = pd.read_feather(results_path)
                    existing_results = df_existing.to_dict('records')
                    processed_indices.update(str(r.get('entity_index')) for r in existing_results if 'entity_index' in r)
                    st.info(f"?? Загружено {len(existing_results)} ранее обработанных сущностей")
                except Exception as e:
                    st.warning(f"Не удалось загрузить промежуточные результаты: {e}")
            
            if enable_checkpoint and checkpoint_path.exists():
                try:
                    with open(checkpoint_path, 'r', encoding='utf-8') as f:
                        cp_data = json.load(f)
                        processed_indices.update(cp_data.get('processed', []))
                    st.info(f"?? Чекпоинт: {len(cp_data.get('processed', []))} документов отмечено как обработанные")
                except Exception:
                    pass
            
            with st.expander("?? Важная информация", expanded=True):
                st.warning("""
                **Внимание!** Обработка большого количества документов может:
                1. Занимать длительное время
                2. Нагружать GPU память
                3. Требовать перезапуска модели при ошибках
                
                **Чекпоинты** позволяют возобновить обработку с места остановки.
                """)

            # Прогресс
            progress_bar = st.progress(0)
            status_text = st.empty()
            time_remaining_text = st.empty()
            doc_progress = st.empty()

            def update_progress(progress: float, desc: str):
                progress_bar.progress(min(progress, 1.0))
                time_remaining_text.text(desc)

            def update_status(text: str):
                status_text.text(text)

            # Модифицированная функция process_documents с поддержкой чекпоинтов
            st.session_state.entity_processing_active = True
            st.session_state.entity_stop_processing = False
            
            # Создаем кнопку остановки
            stop_col = st.empty()
            with stop_col:
                if st.button("?? ОСТАНОВИТЬ", type="secondary", use_container_width=True):
                    st.session_state.entity_stop_processing = True
                    st.warning("?? Останавливаю обработку...")
            
            try:
                # Передаем параметры чекпоинтов в process_documents
                results, stats = process_documents_with_checkpoint(
                    st.session_state.input_df,
                    applied,
                    generated_prompt,
                    st.session_state.vllm_model_name,
                    progress_callback=update_progress,
                    status_callback=update_status,
                    checkpoint_config={
                        'enabled': enable_checkpoint,
                        'save_partial': save_partial,
                        'checkpoint_path': checkpoint_path,
                        'results_path': results_path,
                        'processed_indices': processed_indices,
                        'existing_results': existing_results,
                        'stop_flag': lambda: st.session_state.get('entity_stop_processing', False)
                    }
                )
                
                stop_col.empty()
                progress_bar.empty()
                status_text.empty()
                time_remaining_text.empty()
                doc_progress.empty()
                
                if st.session_state.entity_stop_processing:
                    st.warning("?? Обработка прервана пользователем. Прогресс сохранён.")
                    if checkpoint_path.exists():
                        st.info(f"?? Чекпоинт сохранён. Для продолжения нажмите 'Начать обработку' ещё раз.")
                else:
                    if results:
                        system_cols = ["file_name", "content_length", "processing_time_sec", "status", "success", "entity_index", "total_entities_in_file"]
                        error_cols = ["error", "raw", "code"]
                        prompt_cols = sorted(applied.get("fields", {}).keys())
                        other_cols = sorted(set().union(*[set(r.keys()) for r in results]) - set(system_cols + error_cols + prompt_cols))

                        final_cols = system_cols + prompt_cols + other_cols + error_cols
                        result_df = pd.DataFrame(results)

                        for col in final_cols:
                            if col not in result_df.columns:
                                result_df[col] = None

                        result_df = result_df[final_cols]
                        st.session_state.last_result_df = result_df
                        st.session_state.selected_template_key = selected_template_id

                        log("="*60, "info")
                        log("?? ИТОГОВАЯ СТАТИСТИКА:", "info")
                        log(f" Документов всего: {stats.get('total_documents', 0)}", "info")
                        log(f" Всего сущностей: {stats.get('total_entities', 0)}", "info")
                        log(f" Успешных сущностей: {stats.get('success', 0)}", "info")
                        log(f" Ошибок JSON: {stats.get('json_error', 0)}", "info")
                        log(f" Без JSON: {stats.get('no_json', 0)}", "info")
                        log(f" Ошибок API: {stats.get('api_error', 0)}", "info")

                        success_rate = (stats.get("success", 0) / stats.get("total_documents", 1) * 100) if stats.get("total_documents", 0) else 0
                        log(f" Успешность (сущностей/документов): {success_rate:.1f}%", "info")
                        log("="*60, "info")

                        # Сохраняем финальные результаты в output
                        ts = time.strftime("%Y%m%d_%H%M%S")
                        final_excel = OUTPUT_DIR / f"results_{selected_template_id}_{ts}.xlsx"
                        create_styled_excel(result_df, final_excel)
                        st.success(f"? Финальные результаты сохранены в {final_excel}")
                        
                        # Очищаем чекпоинты после успешного завершения
                        if checkpoint_path.exists():
                            checkpoint_path.unlink()
                        if results_path.exists():
                            results_path.unlink()
                        
                        st.session_state.selected = "Результаты"
                        st.rerun()
                    else:
                        st.error("Нет результатов")
                        
            except Exception as e:
                st.exception(e)
                st.error(f"? Ошибка при обработке: {e}")
            finally:
                st.session_state.entity_processing_active = False
                st.session_state.entity_stop_processing = False

        # Таблица результатов (если есть)
        if st.session_state.last_result_df is not None:
            display_df = st.session_state.last_result_df.head(100).copy()

            # Безопасное преобразование всех колонок в строки
            for col in display_df.columns:
                try:
                    # Проверяем тип колонки
                    if display_df[col].dtype == 'object':
                        # Для object колонок применяем безопасное преобразование
                        def safe_convert(val):
                            if val is None:
                                return ""
                            elif isinstance(val, (list, dict)):
                                return json.dumps(val, ensure_ascii=False, default=str)
                            elif pd.isna(val):  # Обработка NaN
                                return ""
                            else:
                                try:
                                    return str(val)
                                except:
                                    return f"<не удалось преобразовать: {type(val).__name__}>"

                        display_df[col] = display_df[col].apply(safe_convert)
                    else:
                        # Для не-object колонок (числа, даты и т.д.) просто преобразуем в строку
                        display_df[col] = display_df[col].astype(str)
                except Exception as e:
                    # Если что-то пошло не так с конкретной колонкой
                    log(f"?? Ошибка преобразования колонки {col}: {e}", "warning")
                    # Заполняем колонку пустыми строками
                    display_df[col] = ""

            st.dataframe(display_df, use_container_width=True, height=400)
            selected_template_key = getattr(st.session_state, 'selected_template_key', 'unknown')
            col1, col2 = st.columns(2)

            with col1:
                if st.button("?? Скачать Excel", type="primary", use_container_width=True):
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    out = OUTPUT_DIR / f"results_{selected_template_key}_{ts}.xlsx"
                    create_styled_excel(st.session_state.last_result_df, out)
                    with open(out, "rb") as f:
                        st.download_button(
                            "?? Excel",
                            f,
                            file_name=out.name,
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True
                        )

            with col2:
                if st.button("?? Скачать CSV", use_container_width=True):
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    out = OUTPUT_DIR / f"results_{selected_template_key}_{ts}.csv"
                    st.session_state.last_result_df.to_csv(out, index=False, encoding='utf-8-sig')
                    with open(out, "rb") as f:
                        st.download_button(
                            "?? CSV",
                            f,
                            file_name=out.name,
                            mime="text/csv",
                            use_container_width=True
                        )
        else:
            st.info("?? Нет новых результатов обработки. Загружен последний DataFrame.")

        st.markdown("---")
        st.warning(f"В процессе обработки документов не покидайте и не обновляйте данную страницу, дождитесь уведомления о завершения.")

    except Exception as e:
        st.exception(e)


def tab3_results():
    # === 1. Результат последней обработки (если был) ===
    if st.session_state.last_result_df is not None:
        result_df = st.session_state.last_result_df
        total = len(result_df)
        success = len(result_df[result_df['status'] == 'success'])
        success_rate = (success / total * 100) if total else 0
        
        with st.expander("📊 Последняя обработка", expanded=False):
            st.markdown("📊 Последняя обработка")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Всего", total)
            col2.metric("Успешно", success, delta=f"{success_rate:.1f}%")
            col3.metric("Ошибки", total - success)
            col4.metric("Ср. время", f"{result_df['processing_time_sec'].mean():.1f} с")

        with st.expander("📋 Детали", expanded=False):
            st.write(f"- **Шаблон:** `{st.session_state.selected_template_key or '—'}`")
            st.write(f"- **Модель:** `{st.session_state.vllm_model_name.split('/')[-1] if st.session_state.vllm_model_name else '—'}`")
            st.write("- **Статусы:**")
            for stat, cnt in result_df['status'].value_counts().items():
                st.write(f"  - `{stat}`: {cnt}")

        st.markdown("---")

    # === 2. Файлы в output/ — с кэшированием для ускорения ===
    SYSTEM_FILES = {'.ipynb_checkpoints', '__pycache__', '.git', '.DS_Store', 'Thumbs.db', 'desktop.ini', '.gitignore', '.gitkeep'}
    
    # Кэшируем результат сканирования на 10 секунд, чтобы не нагружать диск при каждом ререндере
    current_time = time.time()
    if 'cached_output_files' not in st.session_state or (current_time - st.session_state.get('last_output_scan_time', 0) > 10):
        temp_files = []
        try:
            for file_path in OUTPUT_DIR.glob("*"):
                name = file_path.name
                if name.startswith(('.', '_')) or name in SYSTEM_FILES or name.endswith(('.tmp', '.temp')):
                    continue
                temp_files.append(file_path)
            temp_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            
            st.session_state.cached_output_files = temp_files
            st.session_state.last_output_scan_time = current_time
        except Exception as e:
            log(f"Ошибка при сканировании output: {e}", "error")
            st.session_state.cached_output_files = []
            
    output_files = st.session_state.cached_output_files
    folder_data("📁 Сгенерированные файлы", OUTPUT_DIR, unique_prefix="output_2")

    # === 3. Таблица результатов (если есть) ===
    if st.session_state.last_result_df is not None:
        st.markdown("#📋 Таблица результатов")
        
        result_df = st.session_state.last_result_df.copy()
        for col in result_df.select_dtypes(include=['object']).columns:
            result_df[col] = result_df[col].astype(str)

        st.dataframe(
            st.session_state.last_result_df.head(100), 
            use_container_width=True, 
            height=400)

        # Кнопки экспорта
        selected_template_key = getattr(st.session_state, 'selected_template_key', 'unknown')
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📥 Скачать Excel", type="primary", use_container_width=True):
                ts = time.strftime("%Y%m%d_%H%M%S")
                out = OUTPUT_DIR / f"results_{selected_template_key}_{ts}.xlsx"
                create_styled_excel(st.session_state.last_result_df, out)
                with open(out, "rb") as f:
                    st.download_button(
                        "⬇️ Excel",
                        f,
                        file_name=out.name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
        with col2:
            if st.button("📄 Скачать CSV", use_container_width=True):
                ts = time.strftime("%Y%m%d_%H%M%S")
                out = OUTPUT_DIR / f"results_{selected_template_key}_{ts}.csv"
                st.session_state.last_result_df.to_csv(out, index=False, encoding='utf-8-sig')
                with open(out, "rb") as f:
                    st.download_button(
                        "⬇️ CSV",
                        f,
                        file_name=out.name,
                        mime="text/csv",
                        use_container_width=True
                    )
    else:
        st.info("📭 Нет новых результатов обработки. Перейдите на вкладку **«Обработка»**.")


def tab4_templates():
    try:
        render_template_management()
        render_template_editor()
    except Exception as e:
        st.exception(e)
        log(f"❌ Ошибка загрузки шаблонов: {e}", "error")


def tab5_scans():
    """
    Вкладка обработки сканированных документов.

    Отличия от предыдущей версии:
      • ОДИН persistent event loop на всю обработку вместо asyncio.run() на каждом файле.
      • Переиспользуем ocr_processor._get_session() вместо новой aiohttp.ClientSession на файл.
      • Каждый внешний async-вызов обёрнут в asyncio.wait_for — блокировка UI невозможна.
      • Гарантированное закрытие процессора в том же loop (с таймаутом).
    """
    import hashlib
    import re
    import json
    import time
    import asyncio
    import pandas as pd
    from datetime import datetime as dt
    from pathlib import Path
    from plugins.scan_processor_v2 import EnhancedOCRProcessor

    title_name("📷 Обработка сканированных документов")

    if not SCANS_BASE_PATH.exists():
        st.error(f"❌ Папка сканов не существует: {SCANS_BASE_PATH}")
        return
    if not BASE_PATH.exists():
        st.error(f"❌ Базовая папка не существует: {BASE_PATH}")
        return

    # ============================================================
    # 🔥 Пути к файлам создаем ВСЕГДА (до любых условий)
    # ============================================================
    cfg_folder = st.session_state.get('processing_config', {}).get('folder', '.')
    cfg_use_all = st.session_state.get('processing_config', {}).get('use_all_files', False)
    cfg_keywords = st.session_state.get('processing_config', {}).get('keywords', [])
    cfg_filter_mode = st.session_state.get('processing_config', {}).get('filter_mode', "Исключить файлы")
    cfg_fast_ext = st.session_state.get('processing_config', {}).get('use_fast_extraction', False)

    safe_folder = re.sub(r'[^a-zA-Z0-9а-яА-ЯёЁ_-]', '_', cfg_folder)
    filter_sig = ",".join(cfg_keywords) + str(cfg_filter_mode) + str(cfg_fast_ext)
    filter_hash = hashlib.md5(filter_sig.encode('utf-8')).hexdigest()[:8]
    source_prefix = "all" if cfg_use_all else "scans"

    results_feather = RESULTS_BASE_PATH / f"{source_prefix}_results_{safe_folder}_{filter_hash}.feather"
    results_excel = RESULTS_BASE_PATH / f"{source_prefix}_results_{safe_folder}_{filter_hash}.xlsx"
    checkpoint_path = RESULTS_BASE_PATH / f"checkpoint_{source_prefix}_{safe_folder}_{filter_hash}.json"
    # ============================================================

    # 1. Инициализация процессора и проверка модели
    try:
        ocr_processor = EnhancedOCRProcessor()
        if not ocr_processor.is_available():
            st.warning("⚠️ Локальная модель не отвечает.")
            st.info("1. Перейдите на вкладку **'Запуск LM'**.\n"
                    "2. Выберите модель (Nanonets/Qwen-VL) и нажмите **'Запустить'**.\n"
                    "3. Дождитесь статуса **'Модель активна'**.")
            if st.button("🔄 Проверить статус модели снова", key="check_local_status_btn"):
                st.rerun()
            return
        current_model = ocr_processor.get_current_model()
        if not current_model:
            st.error("❌ Сервер отвечает, но имя модели не определено. Попробуйте перезапустить модель.")
            return
        st.success(f"✅ Модель готова: `{current_model}`")
    except Exception as e:
        st.error(f"Критическая ошибка инициализации процессора: {str(e)}")
        return

    # 2. Выбор папки и файлов
    use_all_files = st.checkbox(
        "📁 Все файлы", value=False,
        help="Показывать папки из всей базовой директории, а не только из папки сканов",
        disabled=st.session_state.get('processing_active', False)
    )
    base_dir = BASE_PATH if use_all_files else SCANS_BASE_PATH
    folders = ["."]
    try:
        for item in base_dir.iterdir():
            if item.is_dir() and not item.name.startswith(('.', '_')) and item.name != '__pycache__':
                folders.append(item.name)
    except Exception as e:
        st.error(f"❌ Ошибка чтения директории: {e}")
        return
    if not folders:
        st.warning("Нет доступных папок")
        return

    col_folder, col_button = st.columns([3, 1])
    with col_folder:
        selected_folder = st.selectbox(
            "📁 Выберите папку:", folders,
            help=f"Папки из {'базовой директории' if use_all_files else 'папки сканов'}",
            disabled=st.session_state.get('processing_active', False)
        )
    with col_button:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.session_state.get('processing_active', False):
            if st.button("⏹️ СТОП", type="primary", use_container_width=True, key="btn_stop_scan"):
                st.session_state.stop_processing = True
                st.rerun()
        else:
            if st.button("🚀 Начать обработку", type="primary", use_container_width=True, key="btn_start_scan"):
                halluc_mode = st.session_state.get('hallucination_mode_input', "Проверять и отбрасывать")
                if halluc_mode == "Проверять и отбрасывать":
                    check_halluc, ignore_halluc = True, False
                elif halluc_mode == "Проверять, но сохранять":
                    check_halluc, ignore_halluc = True, True
                else:
                    check_halluc, ignore_halluc = False, True

                st.session_state.processing_config = {
                    'max_files': int(st.session_state.get('max_files_input', 1000)),
                    'max_pages': int(st.session_state.get('max_pages_input', 3)),
                    'skip_errors': bool(st.session_state.get('skip_errors_input', True)),
                    'save_content': bool(st.session_state.get('save_content_input', True)),
                    'enable_checkpoint': bool(st.session_state.get('enable_checkpoint_input', True)),
                    'filter_mode': str(st.session_state.get('filter_mode_input', "Исключить файлы, содержащие слова")),
                    'keywords': [kw.strip().lower() for kw in st.session_state.get('keywords_input', "").split(",") if kw.strip()],
                    'folder': selected_folder,
                    'use_all_files': use_all_files,
                    'dpi_matrix': float(st.session_state.get('dpi_matrix_input', 2.0)),
                    'max_image_size': int(st.session_state.get('max_image_size_input', 1024)),
                    'max_concurrent': int(st.session_state.get('max_concurrent_input', 3)),
                    'check_rotation': bool(st.session_state.get('check_rotation_input', True)),
                    'check_hallucination': check_halluc,
                    'ignore_hallucinations': ignore_halluc,
                    'force_reprocess': bool(st.session_state.get('force_reprocess_input', False)),
                    'save_partial': bool(st.session_state.get('save_partial_input', True)),
                    'file_timeout': int(st.session_state.get('file_timeout_input', 0)) or None,
                    'use_fast_extraction': bool(st.session_state.get('use_fast_extraction_input', False)),
                }
                st.session_state.processing_active = True
                st.session_state.stop_processing = False
                st.rerun()

    # 3. Настройки
    with st.expander("⚙️ Настройки", expanded=not st.session_state.get('processing_active', False)):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.number_input("Максимум файлов", 1, 10000, 1000, key="max_files_input",
                            disabled=st.session_state.get('processing_active', False))
            st.number_input("Максимум страниц", 1, 500, 3, key="max_pages_input",
                            disabled=st.session_state.get('processing_active', False))
            st.number_input("⏱️ Таймаут файла (сек, 0 = без ограничений)", 0, 3600, 0,
                            key="file_timeout_input",
                            disabled=st.session_state.get('processing_active', False))
            st.checkbox("Пропускать ошибки", True, key="skip_errors_input",
                        disabled=st.session_state.get('processing_active', False))
            st.checkbox("Сохранять текст", True, key="save_content_input",
                        disabled=st.session_state.get('processing_active', False))
        with col2:
            st.selectbox("Качество: DPI", [1.0, 1.5, 2.0, 3.0], index=3,
                         key="dpi_matrix_input",
                         disabled=st.session_state.get('processing_active', False))
            st.selectbox("Макс. размер изображения", [512, 768, 1024, 1536], index=3,
                         key="max_image_size_input",
                         disabled=st.session_state.get('processing_active', False))
            st.selectbox("Параллельные запросы", [1, 2, 3, 4, 5, 6], index=2,
                         key="max_concurrent_input",
                         disabled=st.session_state.get('processing_active', False))
            st.checkbox("Включить чекпоинты", True, key="enable_checkpoint_input",
                        disabled=st.session_state.get('processing_active', False))
            st.checkbox("Сохранять промежуточные результаты", True,
                        key="save_partial_input",
                        disabled=st.session_state.get('processing_active', False))
        with col3:
            st.checkbox("🔄 Автоопределение поворота (через Tesseract)", value=True,
                        key="check_rotation_input",
                        disabled=st.session_state.get('processing_active', False))
            st.radio("🔍 Режим проверки галлюцинаций:",
                     ["Проверять и отбрасывать", "Проверять, но сохранять", "Отключить проверку"],
                     index=2, key="hallucination_mode_input",
                     disabled=st.session_state.get('processing_active', False))
            st.checkbox("🔄 Принудительная обработка (игнорировать чекпоинт)", value=False,
                        key="force_reprocess_input",
                        disabled=st.session_state.get('processing_active', False))
            st.checkbox("⚡ Быстрое извлечение для текстовых PDF", value=False,
                        key="use_fast_extraction_input",
                        disabled=st.session_state.get('processing_active', False))

        st.text_input("Ключевые слова (через запятую):", "", key="keywords_input",
                      disabled=st.session_state.get('processing_active', False))
        st.radio("Режим фильтрации",
                 ["Исключить файлы, содержащие слова", "Включить только файлы, содержащие слова"],
                 horizontal=True, key="filter_mode_input",
                 disabled=st.session_state.get('processing_active', False))

    st.markdown("---")

    # 4. Основная обработка
    if st.session_state.get('processing_active', False) and not st.session_state.get('stop_processing', False):
        cfg = st.session_state.get('processing_config')
        if not cfg:
            st.error("❌ Конфигурация не найдена")
            st.session_state.processing_active = False
            st.stop()
        force = cfg.get('force_reprocess', False)

        if cfg['check_hallucination'] and not cfg.get('ignore_hallucinations', False):
            st.info("🔍 Проверка на галлюцинации активна - подозрительные страницы будут отброшены")
        elif cfg['check_hallucination'] and cfg.get('ignore_hallucinations', False):
            st.warning("⚠️ Проверка активна, но галлюцинации сохраняются (сырой текст)")
        else:
            st.warning("⚠️ Проверка на галлюцинации отключена - возврат сырого текста")

        accumulated = []
        processed_set = set()

        if not force:
            if cfg['save_partial'] and results_feather.exists():
                try:
                    df_existing = pd.read_feather(results_feather)
                    accumulated = df_existing.to_dict('records')
                    processed_set.update(str(r.get('file_path')) for r in accumulated if 'file_path' in r)
                    st.info(f"📁 Загружено {len(accumulated)} ранее обработанных файлов")
                except Exception as e:
                    st.warning(f"Не удалось загрузить промежуточные результаты: {e}")
            if cfg['enable_checkpoint'] and checkpoint_path.exists():
                try:
                    with open(checkpoint_path, 'r', encoding='utf-8') as f:
                        cp_data = json.load(f)
                        processed_set.update(cp_data.get('processed', []))
                    st.info(f"🔄 Чекпоинт: ещё {len(cp_data.get('processed', []))} файлов отмечено как обработанные")
                except Exception:
                    pass
        else:
            st.warning("🔄 Включена принудительная обработка – чекпоинт и ранее сохранённые результаты будут проигнорированы")
            if checkpoint_path.exists():
                checkpoint_path.unlink(missing_ok=True)
            if results_feather.exists():
                results_feather.unlink(missing_ok=True)
            if results_excel.exists():
                results_excel.unlink(missing_ok=True)

        if not force and checkpoint_path.exists() and processed_set:
            if st.button("🗑️ Сбросить чекпоинт и все накопленные результаты", type="secondary"):
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                if results_feather.exists():
                    results_feather.unlink()
                if results_excel.exists():
                    results_excel.unlink()
                st.session_state.pop('processing_config', None)
                st.success("✅ Удалено")
                st.rerun()

        base_dir_path = BASE_PATH if cfg['use_all_files'] else SCANS_BASE_PATH
        folderpath = base_dir_path / cfg['folder'] if cfg['folder'] != "." else base_dir_path

        def collect_files(root: Path, extensions: set, stop_flag=None):
            files = []
            stack = [root]
            while stack:
                if stop_flag and stop_flag():
                    break
                cur = stack.pop()
                if not cur.is_dir() or cur.name.startswith(('.', '|')) or cur.name == '__pycache__':
                    continue
                try:
                    for entry in cur.iterdir():
                        if stop_flag and stop_flag():
                            break
                        if entry.is_file() and entry.suffix.lower() in extensions:
                            files.append(entry)
                        elif entry.is_dir():
                            stack.append(entry)
                except Exception:
                    continue
            return files

        allowed_ext = {".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
        with st.status("🔍 Сканирование файлов...", expanded=False) as scan_status:
            all_files = collect_files(
                folderpath, allowed_ext,
                stop_flag=lambda: st.session_state.get('stop_processing', False)
            )
            scan_status.update(label=f"✅ Найдено: {len(all_files)}", state="complete")
            if all_files:
                with st.expander(f"📋 Список найденных файлов ({len(all_files)})"):
                    file_list_text = "\n".join([f"• {f.name}" for f in all_files[:100]])
                    if len(all_files) > 100:
                        file_list_text += f"\n... и ещё {len(all_files)-100} файлов"
                    st.code(file_list_text, language="text")
            else:
                st.info("Файлы не найдены")

        all_files.sort(key=lambda x: x.as_posix().lower())

        if cfg['keywords']:
            filtered = []
            for f in all_files:
                name_lower = f.name.lower()
                has_kw = any(kw in name_lower for kw in cfg['keywords'])
                if cfg['filter_mode'] == "Исключить файлы, содержащие слова":
                    if not has_kw:
                        filtered.append(f)
                else:
                    if has_kw:
                        filtered.append(f)
            all_files = filtered

        if not force:
            orig_len = len(all_files)
            all_files = [f for f in all_files if str(f) not in processed_set]
            st.info(f"⏭️ Пропущено по чекпоинту: {orig_len - len(all_files)}")
        else:
            st.info("🔄 Принудительная обработка: все файлы будут обработаны заново")

        if len(all_files) > cfg['max_files']:
            all_files = all_files[:cfg['max_files']]
        st.info(f"**К обработке: {len(all_files)}**")

        if not all_files and not accumulated:
            st.warning("Нет файлов для обработки")
            st.session_state.processing_active = False
            st.stop()

        SPINNERS = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        start_time = dt.now()
        spinner_idx, last_upd = 0, 0

        status_container = st.status("🚀 Запуск обработки...", expanded=True)
        log_area = status_container.empty()
        log_lines = []

        def add_log(msg: str):
            timestamp = dt.now().strftime("%H:%M:%S")
            log_lines.append(f"[{timestamp}] {msg}")
            log_area.code("\n".join(log_lines[-50:]), language="text")

        add_log("Старт обработки")
        add_log(f"Модель: {current_model}")
        add_log(f"Папка: {folderpath}")
        add_log(f"Всего файлов к обработке: {len(all_files)}")

        info_slot = status_container.empty()
        overall_progress = st.progress(0)
        status_text = st.empty()

        results = accumulated.copy()
        interrupted = False
        new_results = []
        checkpoint_buffer = []
        total_hallucinations = 0

        def save_results_to_feather():
            if not cfg['save_partial']:
                return
            try:
                pd.DataFrame(results).to_feather(results_feather)
                add_log(f"💾 Промежуточное сохранение: {len(results)} записей")
            except Exception as e:
                st.warning(f"⚠️ Ошибка сохранения промежуточных результатов: {e}")

        def flush_checkpoint():
            if not cfg['enable_checkpoint'] or not checkpoint_buffer:
                return
            try:
                existing = set()
                if checkpoint_path.exists():
                    with open(checkpoint_path, 'r', encoding='utf-8') as f:
                        existing = set(json.load(f).get('processed', []))
                existing.update(checkpoint_buffer)
                with open(checkpoint_path, 'w', encoding='utf-8') as f:
                    json.dump(
                        {"processed": list(existing), "last_update": dt.now().isoformat()},
                        f, indent=2, ensure_ascii=False
                    )
                add_log(f"🔄 Чекпоинт обновлён: +{len(checkpoint_buffer)} файлов")
                checkpoint_buffer.clear()
            except Exception as e:
                st.warning(f"⚠️ Ошибка записи чекпоинта: {e}")

        # ============================================================
        # 🔥 КЛЮЧЕВОЕ ИСПРАВЛЕНИЕ:
        # Один persistent event loop на всю обработку.
        # Вместо asyncio.run(...) на каждый файл (что создавало/уничтожало
        # loop, рвало пул соединений aiohttp и приводило к зависанию
        # при попытке закрыть старую сессию из чужого loop).
        # ============================================================
        processing_loop = asyncio.new_event_loop()

        # Вспомогательная корутина для OCR изображения через пул
        # соединений процессора (а не новую ClientSession на каждый файл).
        async def _process_image_async(img_bytes_, model_, check_halluc_):
            async with ocr_processor._get_session() as sess:
                return await ocr_processor._ocr_async(
                    sess, img_bytes_, model_,
                    timeout=ocr_processor.timeout_per_page,
                    check_hallucination=check_halluc_,
                )

        try:
            for idx, file_path in enumerate(all_files):
                if st.session_state.get('stop_processing', False):
                    add_log("⏹️ Получен сигнал остановки")
                    interrupted = True
                    break

                overall_progress.progress(
                    (len(accumulated) + idx) / max(1, len(accumulated) + len(all_files))
                )

                if time.time() - last_upd > 0.3:
                    spinner_idx = (spinner_idx + 1) % len(SPINNERS)
                    last_upd = time.time()

                status_container.update(
                    label=f"{SPINNERS[spinner_idx]} {file_path.name}", state="running"
                )
                status_text.text(f"📄 [{idx+1}/{len(all_files)}] {file_path.name}")
                page_progress = st.empty()

                try:
                    is_pdf = file_path.suffix.lower() == '.pdf'

                    if is_pdf:
                        add_log(f"▶️ Начат PDF {idx+1}/{len(all_files)}: {file_path.name}")
                        file_info = ocr_processor.analyze_pdf(str(file_path))
                        add_log(f"   Анализ: {file_info.get('page_count', 0)} страниц")

                        def page_cb(pg_idx: int, total_pgs: int):
                            current_time = time.time()
                            if not hasattr(page_cb, 'last_upd') or (current_time - page_cb.last_upd > 0.2):
                                page_cb.last_upd = current_time
                                prog = (pg_idx + 1) / total_pgs
                                page_progress.progress(
                                    prog, text=f"Страница {pg_idx+1}/{total_pgs}"
                                )
                                elapsed = (dt.now() - start_time).total_seconds()
                                info_slot.info(f"⏱️ Прошло: {elapsed:.0f}с")
                        page_cb.last_upd = 0

                        use_halluc_check = cfg['check_hallucination'] and not cfg.get('ignore_hallucinations', False)

                        # 🔥 Внешний предохранитель: даже если процессор
                        # внутри себя залипнет (баг в Tesseract/vLLM),
                        # корутина разблокируется по timeout.
                        pdf_outer_timeout = (cfg['file_timeout'] + 120) if cfg['file_timeout'] else 3600
                        try:
                            full_text, page_stats = processing_loop.run_until_complete(
                                asyncio.wait_for(
                                    ocr_processor.process_pdf_async(
                                        pdf_path=str(file_path),
                                        max_pages=cfg['max_pages'],
                                        max_concurrent=cfg['max_concurrent'],
                                        model_name=current_model,
                                        dpi=cfg['dpi_matrix'],
                                        max_size=cfg['max_image_size'],
                                        check_rotation=cfg['check_rotation'],
                                        check_hallucination=use_halluc_check,
                                        use_fast_extraction=cfg['use_fast_extraction'],
                                        progress_callback=page_cb,
                                        file_timeout=cfg['file_timeout'],
                                    ),
                                    timeout=pdf_outer_timeout,
                                )
                            )
                        except asyncio.TimeoutError:
                            add_log(f"⏱️ Таймаут обработки PDF {file_path.name} ({pdf_outer_timeout}с)")
                            full_text = f"[ОШИБКА: таймаут PDF ({pdf_outer_timeout}с)]"
                            page_stats = {'processed_pages': 0, 'successful_pages': 0, 'failed_pages': 1}

                        page_stats = page_stats if page_stats else {
                            'processed_pages': 0, 'successful_pages': 0, 'failed_pages': 0
                        }

                        file_hallucinations = page_stats.get('hallucinations_detected', 0)
                        total_hallucinations += file_hallucinations

                        if file_hallucinations > 0:
                            if cfg.get('ignore_hallucinations', False):
                                add_log(f"⚠️ Обнаружено {file_hallucinations} галлюцинаций, но сохранен сырой текст")
                            else:
                                add_log(f"⚠️ Отброшено {file_hallucinations} страниц как галлюцинации")

                    else:
                        add_log(f"▶️ Начат IMAGE {idx+1}/{len(all_files)}: {file_path.name}")
                        with open(file_path, 'rb') as f:
                            img_bytes = f.read()

                        # Определение угла (внутри уже есть wait_for на Tesseract)
                        try:
                            angle = processing_loop.run_until_complete(
                                asyncio.wait_for(
                                    ocr_processor._get_rotation_angle_for_image(img_bytes),
                                    timeout=120,
                                )
                            )
                        except asyncio.TimeoutError:
                            add_log(f"⏱️ Таймаут определения поворота для {file_path.name}")
                            angle = 0

                        if angle != 0:
                            add_log(f"   🔄 Поворот изображения на {angle}°")
                            img_bytes = ocr_processor._rotate_image_bytes(img_bytes, angle)

                        img_bytes = ocr_processor._resize_image(
                            img_bytes, max_size=cfg['max_image_size'], enhance_for_ocr=True
                        )

                        use_halluc_check = cfg['check_hallucination'] and not cfg.get('ignore_hallucinations', False)

                        try:
                            full_text = processing_loop.run_until_complete(
                                asyncio.wait_for(
                                    _process_image_async(img_bytes, current_model, use_halluc_check),
                                    timeout=ocr_processor.timeout_per_page + 30,
                                )
                            )
                        except asyncio.TimeoutError:
                            add_log(f"⏱️ Таймаут OCR для {file_path.name}")
                            full_text = "__TIMEOUT__"

                        page_progress.progress(1.0, text="✅ Готово")

                        file_hallucinations = 0
                        if full_text == "[HALLUCINATION]":
                            file_hallucinations = 1
                            total_hallucinations += 1
                            if cfg.get('ignore_hallucinations', False):
                                add_log("⚠️ Галлюцинация обнаружена, но сохранен сырой текст")
                                full_text = ""
                            else:
                                add_log("⚠️ Изображение отброшено как галлюцинация")
                                full_text = ""

                        page_stats = {
                            'processed_pages': 1,
                            'successful_pages': 1 if (full_text and not full_text.startswith("[ОШИБКА")
                                                       and full_text not in ("__TIMEOUT__", "__SHORT_TEXT__")) else 0,
                            'failed_pages': 0,
                            'hallucinations_detected': file_hallucinations,
                        }
                        if full_text in ("__TIMEOUT__", "__SHORT_TEXT__") or str(full_text).startswith("[ОШИБКА"):
                            page_stats['successful_pages'] = 0
                            page_stats['failed_pages'] = 1
                        file_info = {'page_count': 1}

                    page_progress.empty()

                    result = {
                        'file_name': file_path.name,
                        'file_path': str(file_path),
                        'relative_path': str(file_path.relative_to(base_dir_path)),
                        'file_size_mb': round(file_path.stat().st_size / (1024**2), 2),
                        'page_count': file_info.get('page_count', 1),
                        'pages_processed': page_stats.get('processed_pages', 1),
                        'pages_successful': page_stats.get('successful_pages', 0),
                        'pages_failed': page_stats.get('failed_pages', 0),
                        'hallucinations_detected': page_stats.get('hallucinations_detected', 0),
                        'processing_status': 'SUCCESS' if page_stats.get('successful_pages', 0) == page_stats.get('processed_pages', 1) else 'PARTIAL',
                        'content': full_text if cfg['save_content'] else "",
                        'content_length': len(full_text) if cfg['save_content'] else 0,
                    }
                    results.append(result)
                    new_results.append(result)
                    add_log(
                        f"✅ Завершён {file_path.name}: "
                        f"страниц={page_stats.get('processed_pages', 1)}, "
                        f"успешно={page_stats.get('successful_pages', 0)}, "
                        f"длина текста={len(full_text)}"
                    )

                    if cfg['enable_checkpoint']:
                        checkpoint_buffer.append(str(file_path))
                        if len(checkpoint_buffer) >= 5:
                            flush_checkpoint()

                    if cfg['save_partial'] and len(new_results) >= 5:
                        save_results_to_feather()
                        new_results.clear()

                except Exception as e:
                    page_progress.empty()
                    add_log(f"❌ Ошибка при обработке {file_path.name}: {str(e)[:100]}")
                    if cfg['skip_errors']:
                        err_result = {
                            'file_name': file_path.name,
                            'file_path': str(file_path),
                            'error': str(e)[:200],
                            'processing_status': 'ERROR',
                        }
                        results.append(err_result)
                        new_results.append(err_result)
                        if cfg['enable_checkpoint']:
                            checkpoint_buffer.append(str(file_path))
                            if len(checkpoint_buffer) >= 5:
                                flush_checkpoint()
                    else:
                        raise

        finally:
            # Остатки сохраняем
            if cfg['save_partial'] and new_results:
                save_results_to_feather()
            if cfg['enable_checkpoint'] and checkpoint_buffer:
                flush_checkpoint()

            overall_progress.progress(1.0)
            status_text.text("✅ Обработка завершена. Формирование отчета...")
            status_container.update(label="✅ Завершено", state="complete")

            st.session_state.processing_active = False
            st.session_state.stop_processing = False

            # ============================================================
            # 🔥 Корректное закрытие процессора В ТОМ ЖЕ loop
            # с жёстким таймаутом. Если close() завис — отвалимся через 15с.
            # ============================================================
            try:
                processing_loop.run_until_complete(
                    asyncio.wait_for(ocr_processor.close(), timeout=15)
                )
            except asyncio.TimeoutError:
                add_log("⚠️ Таймаут закрытия процессора — принудительный сброс")
            except Exception as e:
                add_log(f"⚠️ Ошибка закрытия процессора: {e}")
            finally:
                try:
                    if not processing_loop.is_closed():
                        processing_loop.close()
                except Exception:
                    pass
                # Не трогаем глобальный event loop этого потока — Streamlit
                # сам управляет своими loop-ами.

            total_time = (dt.now() - start_time).total_seconds()
            add_log(f"🏁 Обработка завершена за {total_time:.1f} секунд")

            if total_hallucinations > 0:
                if cfg.get('ignore_hallucinations', False):
                    st.warning(f"⚠️ Обнаружено галлюцинаций: {total_hallucinations} (сохранен сырой текст)")
                else:
                    st.warning(f"⚠️ Отброшено галлюцинаций: {total_hallucinations}")

            if interrupted:
                status_container.update(label=f"⏹️ Прервано через {total_time:.1f}с", state="error")
                st.warning("⚠️ Обработка прервана. Промежуточные результаты сохранены.")
            else:
                status_container.update(label=f"✅ Завершено за {total_time:.1f}с", state="complete")
                if cfg['enable_checkpoint'] and checkpoint_path.exists() and not force:
                    checkpoint_path.unlink()
                    add_log("🧹 Чекпоинт удалён (обработка успешно завершена)")
                if results:
                    pd.DataFrame(results).to_excel(results_excel, index=False)
                    add_log(f"📊 Результаты сохранены в Excel: {results_excel.name}")

            time.sleep(1)
            st.rerun()

    # 5. Итоговая статистика
    if results_excel.exists() and not st.session_state.get('processing_active', False):
        try:
            df = pd.read_excel(results_excel)
            with st.expander("📊 Статистика и результаты", expanded=True):
                success_count = sum(1 for r in df.to_dict('records') if r.get('processing_status') == 'SUCCESS')
                partial_count = sum(1 for r in df.to_dict('records') if r.get('processing_status') == 'PARTIAL')
                error_count = sum(1 for r in df.to_dict('records') if r.get('processing_status') == 'ERROR')

                st.success(f"✅ Успешно: {success_count}, частично: {partial_count}, ошибок: {error_count}")

                c1, c2, c3 = st.columns(3)
                c1.metric("Всего файлов", len(df))
                c2.metric("Успешно", success_count)
                c3.metric("Ошибок", error_count)

                desired_cols = ['file_name', 'processing_status', 'pages_successful',
                                'pages_processed', 'content_length', 'error']
                available_cols = [c for c in desired_cols if c in df.columns]

                if available_cols:
                    st.dataframe(df[available_cols].head(100), use_container_width=True)
                else:
                    st.dataframe(df.head(100), use_container_width=True)

                col1, col2 = st.columns(2)
                if results_feather.exists():
                    with col1:
                        with open(results_feather, 'rb') as f:
                            st.download_button(
                                "📥 Feather (промежуточный)", f.read(),
                                results_feather.name, use_container_width=True
                            )
                if results_excel.exists():
                    with col2:
                        with open(results_excel, 'rb') as f:
                            st.download_button(
                                "📊 Excel (финальный)", f.read(),
                                results_excel.name, use_container_width=True
                            )
        except Exception as e:
            st.error(f"Ошибка чтения результатов: {e}")

    st.warning("⚠️ Не закрывайте страницу во время обработки!")


def tab6_config_editor():
    """Новый редактор конфигураций с автоматическим определением GPU"""
    
    # Инициализируем менеджеры
    from .gpu_manager import GPUDetector, ConfigManager
    gpu_detector = GPUDetector()
    config_manager = ConfigManager()

    # === ИНФОРМАЦИЯ О GPU===
    st.markdown("🖥️ Информация о системе")
    
    if 'gpu_scan_result' not in st.session_state:
        st.session_state.gpu_scan_result = gpu_detector.get_system_gpu_summary()

    gpu_info = st.session_state.gpu_scan_result

    if gpu_info["detected"]:
        gpu_count = gpu_info["gpu_count"]
        gpu_types = gpu_info.get("gpu_types", {})
        type_names = list(gpu_types.keys())
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if gpu_count == 2 and len(type_names) == 1:
                st.success(f"✅ **{gpu_count} одинаковые GPU:** {type_names[0]}")
            else:
                st.success(f"✅ **{gpu_count} GPU обнаружено:** {', '.join(type_names)}")
        with col2:
            total_memory = gpu_info["total_memory_gb"]
            st.info(f"💾 **Общая память:** {total_memory:.1f} GB")
        with col3:
            recommended = gpu_info.get('recommended_config', 'default')
            st.info(f"🎯 **Рекомендованная конфигурация:** `{recommended}`")

        if recommended == "a100_40gb_dual":
            st.warning("⚠️ **Используется двойная конфигурация:** 2 карты A100 40GB работают как одна система с 80GB памяти")
        elif recommended == "v100_32gb_dual":
            st.warning("⚠️ **Используется двойная конфигурация:** 2 карты V100 32GB работают как одна система с 64GB памяти")
        
        with st.expander("🔍 Детали GPU", expanded=False):
            for gpu_type, gpus in gpu_info.get("gpu_types", {}).items():
                st.markdown(f"**{gpu_type}** ({len(gpus)} шт.)")

                gpu_data = []
                for i, gpu in enumerate(gpus, 1):
                    used = gpu.get("memory_total_gb", 0) - gpu.get("memory_free_gb", 0)
                    total = gpu.get("memory_total_gb", 0)
                    perc = (used / total * 100) if total > 0 else 0

                    if perc > 90:
                        status = "🔴"
                    elif perc > 70:
                        status = "🟡"
                    else:
                        status = "🟢"

                    gpu_data.append({
                        "GPU": f"{status} GPU {i}",
                        "Название": gpu['name'][:30] + "..." if len(gpu['name']) > 30 else gpu['name'],
                        "Память": f"{used:.1f}/{total:.0f} GB",
                        "Загрузка": f"{perc:.1f}%",
                        "Конфиг": gpu.get('detected_config', 'default')
                    })

                for row in gpu_data:
                    cols = st.columns([1, 3, 2, 1, 2])
                    with cols[0]:
                        st.markdown(f"**{row['GPU']}**")
                    with cols[1]:
                        st.markdown(f"`{row['Название']}`")
                    with cols[2]:
                        st.markdown(f"**{row['Память']}**")
                    with cols[3]:
                        st.progress(min(float(row['Загрузка'].replace('%', '')) / 100, 1.0))
                    with cols[4]:
                        st.code(row['Конфиг'], language="text")

                if gpu_type != list(gpu_info.get("gpu_types", {}).keys())[-1]:
                    st.markdown("---")

            if gpu_info.get("gpu_configurations"):
                st.markdown("⚙️ Возможные конфигурации:")
                for config in gpu_info["gpu_configurations"]:
                    if config["type"] == "dual_a100_40gb":
                        st.info(f"• **{config['name']}** - {config['total_memory_gb']:.0f}GB памяти (2x{config['memory_per_gpu_gb']:.0f}GB)")
                    elif config["type"] == "dual_v100_32gb":
                        st.info(f"• **{config['name']}** - {config['total_memory_gb']:.0f}GB памяти (2x{config['memory_per_gpu_gb']:.0f}GB)")
                    else:
                        st.info(f"• **{config['name']}** - {config['total_memory_gb']:.1f}GB памяти")
    else:
        with st.container():
            st.markdown(
                """
                <div style='
                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    padding: 15px;
                    border-radius: 10px;
                    margin: 10px 0;
                    color: white;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                '>
                """, 
                unsafe_allow_html=True
            )

            col_warn, col_info = st.columns([1, 4])
            with col_warn:
                st.markdown("<h2 style='margin:0;'>⚠️</h2>", unsafe_allow_html=True)
            with col_info:
                st.markdown(
                    "<h4 style='margin:0; color:white;'>GPU не обнаружены</h4>"
                    "<p style='margin:0; font-size:14px; opacity:0.9;'>Будет использоваться конфигурация по умолчанию</p>",
                    unsafe_allow_html=True
                )

            st.markdown("</div>", unsafe_allow_html=True)

            if st.button("🔄 Повторить сканирование", use_container_width=True):
                st.session_state.gpu_scan_result = gpu_detector.get_system_gpu_summary()
                st.rerun()

    st.markdown("---")
    
    # === ВЫБОР И РЕДАКТИРОВАНИЕ КОНФИГУРАЦИЙ ===
    with st.expander("📝 Управление конфигурациями GPU", expanded=True):
        all_configs = config_manager.get_all_gpu_configs()
        config_keys = list(all_configs.keys())
        
        selected_config_key = st.selectbox(
            "Выберите конфигурацию для редактирования:",
            options=config_keys,
            format_func=lambda k: all_configs[k].get("name", k),
            index=config_keys.index(gpu_info.get("recommended_config", "default")) 
                if gpu_info.get("recommended_config") in config_keys else 0
        )
        
        selected_config = all_configs[selected_config_key]
        
        st.markdown(f"Редактирование: {selected_config.get('name')}")
        
        col_name, col_desc = st.columns([2, 3])
        with col_name:
            selected_config["name"] = st.text_input(
                "Название конфигурации",
                value=selected_config.get("name", ""),
                key=f"name_{selected_config_key}"
            )
        
        with col_desc:
            selected_config["description"] = st.text_area(
                "Описание",
                value=selected_config.get("description", ""),
                height=60,
                key=f"desc_{selected_config_key}"
            )
        
        col_gpu_count, col_memory = st.columns(2)
        with col_gpu_count:
            selected_config["gpu_count"] = st.number_input(
                "Количество GPU",
                min_value=1,
                max_value=8,
                value=selected_config.get("gpu_count", 1),
                key=f"count_{selected_config_key}"
            )
        
        with col_memory:
            selected_config["total_memory_gb"] = st.number_input(
                "Общая память (GB)",
                min_value=1,
                max_value=512,
                value=selected_config.get("total_memory_gb", 8),
                key=f"memory_{selected_config_key}"
            )
        
        st.markdown("#⚙️ Параметры vLLM")
        
        if "vllm_params" not in selected_config:
            selected_config["vllm_params"] = {}
        
        vllm_params = selected_config["vllm_params"]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            vllm_params["gpu_memory_utilization"] = st.slider(
                "Использование памяти GPU",
                min_value=0.1,
                max_value=1.0,
                value=vllm_params.get("gpu_memory_utilization", 0.9),
                step=0.05,
                help="Процент памяти GPU, выделяемый для модели"
            )
        
        with col2:
            vllm_params["tensor_parallel_size"] = st.selectbox(
                "Тензорный параллелизм",
                options=[1, 2, 4, 8],
                index=[1, 2, 4, 8].index(vllm_params.get("tensor_parallel_size", 1)),
                help="Количество GPU для распределения тензоров"
            )
        
        with col3:
            vllm_params["dtype"] = st.selectbox(
                "Тип данных",
                options=["auto", "bfloat16", "float16", "float32"],
                index=["auto", "bfloat16", "float16", "float32"].index(
                    vllm_params.get("dtype", "auto")
                ),
                help="Тип данных для вычислений"
            )
        
        with st.expander("Дополнительные параметры", expanded=False):
            col_extra1, col_extra2, col_extra3 = st.columns(3)
            
            with col_extra1:
                vllm_params["max_model_len"] = st.number_input(
                    "Макс. длина модели",
                    min_value=512,
                    max_value=262144,
                    value=vllm_params.get("max_model_len", 8192),
                    help="Максимальная длина контекста"
                )
            
            with col_extra2:
                vllm_params["swap_space"] = st.number_input(
                    "Swap (GB)",
                    min_value=0,
                    max_value=64,
                    value=vllm_params.get("swap_space", 4),
                    help="Дополнительная память на диске"
                )
            
            with col_extra3:
                vllm_params["max_num_seqs"] = st.number_input(
                    "Макс. параллельных запросов",
                    min_value=1,
                    max_value=256,
                    value=vllm_params.get("max_num_seqs", 16),
                    help="Максимальное количество параллельных запросов"
                )
            
            col_extra4, col_extra5 = st.columns(2)
            
            with col_extra4:
                vllm_params["max_num_batched_tokens"] = st.number_input(
                    "Макс. токенов в батче",
                    min_value=128,
                    max_value=16384,
                    value=vllm_params.get("max_num_batched_tokens", 2048),
                    help="Максимальное количество токенов в одном батче"
                )
            
            with col_extra5:
                vllm_params["block_size"] = st.selectbox(
                    "Размер блока",
                    options=[8, 16, 32],
                    index=[8, 16, 32].index(vllm_params.get("block_size", 16)),
                    help="Размер блока для кэширования ключей-значений"
                )
        
        st.markdown("#🤖 Рекомендуемые модели")
        
        if "recommended_models" not in selected_config:
            selected_config["recommended_models"] = []
        
        recommended_models = selected_config["recommended_models"]
        
        models_text = st.text_area(
            "Рекомендуемые модели (через запятую)",
            value=", ".join(recommended_models),
            height=80,
            help="Список моделей, которые хорошо работают с этой конфигурацией"
        )
        
        if models_text:
            selected_config["recommended_models"] = [
                model.strip() for model in models_text.split(",") if model.strip()
            ]
        
        st.markdown("---")
        col_save, col_delete, col_new = st.columns(3)
        
        with col_save:
            if st.button("💾 Сохранить изменения", type="primary", use_container_width=True):
                config_manager.save_gpu_config(selected_config_key, selected_config)
                st.success(f"✅ Конфигурация '{selected_config_key}' сохранена!")
                st.rerun()
        
        with col_delete:
            if st.button("🗑️ Удалить конфигурацию", type="secondary", use_container_width=True):
                if selected_config_key not in ["default"]:
                    if config_manager.delete_gpu_config(selected_config_key):
                        st.success(f"✅ Конфигурация '{selected_config_key}' удалена!")
                        st.rerun()
                    else:
                        st.error(f"❌ Не удалось удалить конфигурацию")
                else:
                    st.warning("⚠️ Нельзя удалить системную конфигурацию 'default'")
        
        with col_new:
            if st.button("➕ Новая конфигурация", use_container_width=True):
                new_config_name = st.text_input("Имя новой конфигурации:", key="new_config_name")
                if new_config_name and st.button("Создать", key="create_new_config"):
                    new_config = config_manager.create_default_gpu_config(new_config_name.lower())
                    st.success(f"✅ Новая конфигурация создана: {new_config_name}")
                    st.rerun()
    
    st.markdown("---")
    
    # === КОНФИГУРАЦИИ МОДЕЛЕЙ ===
    with st.expander("🤖 Конфигурации моделей", expanded=False):
        from .models import get_qwen_models
        qwen_models = get_qwen_models()
        
        if not qwen_models:
            st.warning("Модели не найдены")
        else:
            model_names = [Path(p).name for p in qwen_models]
            selected_model = st.selectbox("Выберите модель", model_names)
            
            if selected_model:
                model_config = config_manager.get_model_config(selected_model)
                
                st.markdown(f"Конфигурация модели: {model_config.get('name', selected_model)}")
                
                col_type, col_family = st.columns(2)
                with col_type:
                    model_config["type"] = st.selectbox(
                        "Тип модели",
                        options=["base", "chat", "vision", "multimodal"],
                        index=["base", "chat", "vision", "multimodal"].index(
                            model_config.get("type", "base")
                        )
                    )
                
                with col_family:
                    model_config["family"] = st.selectbox(
                        "Семейство",
                        options=["qwen", "llama", "nanonets", "other"],
                        index=["qwen", "llama", "nanonets", "other"].index(
                            model_config.get("family", "other")
                        )
                    )
                
                model_config["base_memory_requirement_gb"] = st.number_input(
                    "Базовое требование памяти (GB)",
                    min_value=1,
                    max_value=512,
                    value=model_config.get("base_memory_requirement_gb", 8)
                )
                
                if st.button("💾 Сохранить конфигурацию модели", type="primary"):
                    config_manager.save_model_config(selected_model, model_config)
                    st.success(f"✅ Конфигурация модели {selected_model} сохранена!")
    
    st.markdown("---")
    
    # === ГЕНЕРАЦИЯ КОМАНД ЗАПУСКА ===
    with st.expander("🚀 Генерация команд запуска", expanded=False):
        st.markdown("Генератор команд запуска")
        
        from .models import get_qwen_models
        qwen_models = get_qwen_models()
        
        if not qwen_models:
            st.warning("Модели не найдены")
        else:
            model_names = [Path(p).name for p in qwen_models]
            selected_model = st.selectbox("Модель для запуска", model_names)
            
            gpu_configs = config_manager.get_all_gpu_configs()
            gpu_config_keys = list(gpu_configs.keys())
            
            recommended_config = gpu_detector.get_recommended_config_for_model(selected_model, gpu_info)
            
            selected_gpu_config = st.selectbox(
                "Конфигурация GPU",
                options=gpu_config_keys,
                format_func=lambda k: gpu_configs[k].get("name", k),
                index=gpu_config_keys.index(recommended_config) 
                    if recommended_config in gpu_config_keys else 0
            )
            
            if st.button("🔧 Сгенерировать команду", type="primary"):
                optimized_config = config_manager.get_optimized_command(
                    selected_model, 
                    selected_gpu_config
                )
                
                st.markdown("Сгенерированная команда:")
                st.code(optimized_config["command"], language="bash")
                
                st.markdown("#📊 Информация о конфигурации")
                
                col_info1, col_info2 = st.columns(2)
                with col_info1:
                    st.metric("Модель", selected_model)
                    st.metric("Конфигурация GPU", optimized_config["gpu_config_name"])
                
                with col_info2:
                    st.metric("Оценка памяти", f"{optimized_config['estimated_memory_gb']} GB")
                    
                    compatibility = optimized_config.get("compatibility", {})
                    if compatibility.get("compatible"):
                        st.success("✅ Совместимо")
                    else:
                        st.error("❌ Несовместимо")
                
                if optimized_config.get("warnings"):
                    st.markdown("#⚠️ Предупреждения:")
                    for warning in optimized_config["warnings"]:
                        st.warning(warning)
                
                if compatibility.get("recommendations"):
                    st.markdown("#💡 Рекомендации:")
                    for rec in compatibility["recommendations"]:
                        st.info(rec)
                
                st.markdown("---")
                if st.button("📋 Скопировать команду", use_container_width=True):
                    st.code(optimized_config["command"], language="bash")
                    st.success("✅ Команда скопирована в буфер обмена!")
                
                if st.button("🚀 Быстрый запуск", type="primary", use_container_width=True):
                    st.session_state.vllm_model_name = selected_model
                    st.session_state.vllm_gpu_config = selected_gpu_config
                    st.info(f"Модель {selected_model} готова к запуску с конфигурацией {selected_gpu_config}")
                    st.rerun()
    st.markdown("---")

def tab6_scans():
    gigachat_page()


def render():
    init_state()
    inject_custom_css()

    if "force_llm_settings" in st.session_state and st.session_state.force_llm_settings:
        st.session_state.selected_menu_item = "Запуск LM"
        st.session_state.expanded_menu = {
            "НАСТРОЙКИ LLM": True,
            "РАБОТА с LLM": False
        }
        st.session_state.force_llm_settings = False
        st.rerun()
    
    if 'vllm_initialized' not in st.session_state:
        if is_vllm_running():
            st.session_state.vllm_status = "ready"
            st.session_state.vllm_model_name = get_running_model_name() or "unknown"
            log("ℹ️ Обнаружен уже запущенный vLLM-сервер", "info")
        else:
            log("❌ vLLM-сервер не запущен", "warning")
        st.session_state.vllm_initialized = True

    with st.sidebar:
        info_blok(BASE_PATH)
        sidebar_title_name('🚀 Работа с LM-моделями')

        menu_name_1 = "НАСТРОЙКИ LLM"
        menu_name_1_item_1 = "Запуск LM"
        menu_name_1_item_2 = "Шаблоны промптов"
        menu_name_1_item_3 = "Конфигурации видеокарт"
        menu_name_2 = "РАБОТА с LLM"
        menu_name_2_item_1 = "Обработка сканов"
        menu_name_2_item_2 = "Извлечение сущностей локальной моделью"
        menu_name_2_item_3 = "Извлечение сущностей"
        menu_name_2_item_4 = "Результаты обработки данных"

        # В api-режиме показываем только то, что реально работает
        if not LOCAL_MODE_AVAILABLE:
            st.caption(f"⚙️ Режим: **{MODE_LABEL}**")

        if 'expanded_menu' not in st.session_state:
            st.session_state.expanded_menu = {
                menu_name_1: False,
                menu_name_2: False
            }

        if 'selected_menu_item' not in st.session_state:
            st.session_state.selected_menu_item = (
                menu_name_2_item_3 if not LOCAL_MODE_AVAILABLE
                else menu_name_1_item_1
            )

        # === ИСПРАВЛЕНИЕ 2: Корректное раскрытие меню НАСТРОЙКИ LLM ===
        if st.button(f"**{menu_name_1}**", key="parent_processing",
                    use_container_width=True,
                    help="Меню обработки документов"):
            st.session_state.selected_menu_item = (
                menu_name_1_item_1 if LOCAL_MODE_AVAILABLE else menu_name_1_item_2
            )
            st.session_state.expanded_menu[menu_name_1] = True
            st.session_state.expanded_menu[menu_name_2] = False
            st.rerun()

        if st.session_state.expanded_menu[menu_name_1]:
            menu_items = []
            if LOCAL_MODE_AVAILABLE:
                menu_items.append(("", menu_name_1_item_1))  # Запуск LM
            menu_items.append(("", menu_name_1_item_2))      # Шаблоны промптов
            if LOCAL_MODE_AVAILABLE:
                menu_items.append(("", menu_name_1_item_3))  # Конфигурации видеокарт

            for icon, item_name in menu_items:
                is_selected = st.session_state.selected_menu_item == item_name
                if st.button(
                    f"{icon} {item_name}",
                    key=f"child_{item_name}",
                    use_container_width=True,
                    type="primary" if is_selected else "secondary"
                ):
                    st.session_state.selected_menu_item = item_name
                    st.rerun()

        # === ИСПРАВЛЕНИЕ 3: Корректное раскрытие меню РАБОТА с LLM ===
        if st.button(f"**{menu_name_2}**", key="parent_additional", 
                    use_container_width=True,
                    help="Дополнительные функции"):
            st.session_state.selected_menu_item = menu_name_2_item_1
            st.session_state.expanded_menu[menu_name_2] = True
            st.session_state.expanded_menu[menu_name_1] = False
            st.rerun()

        if st.session_state.expanded_menu[menu_name_2]:
            menu_items = []
            if LOCAL_MODE_AVAILABLE:
                menu_items.append(("", menu_name_2_item_1))  # Обработка сканов
                menu_items.append(("", menu_name_2_item_2))  # Локальная модель
            menu_items.append(("", menu_name_2_item_3))      # GigaChat
            menu_items.append(("", menu_name_2_item_4))      # Результаты

            for icon, item_name in menu_items:
                is_selected = st.session_state.selected_menu_item == item_name
                if st.button(
                    f"{icon} {item_name}",
                    key=f"child_{item_name}",
                    use_container_width=True,
                    type="primary" if is_selected else "secondary"
                ):
                    st.session_state.selected_menu_item = item_name
                    st.rerun()

        st.markdown("---")   
        system_path()

        if st.session_state.get('autoswitchto_processing', False):
            st.session_state.selected_menu_item = menu_name_1
            st.session_state.expanded_menu[menu_name_1] = True
            st.session_state.autoswitchto_processing = False
    
    selected = st.session_state.selected_menu_item       
            
    if selected == menu_name_1_item_1:  
        title_name("🚀 Запуск LM-модели")
        tab1_model() 
        
    elif selected == menu_name_1_item_2:  
        title_name("🔧 Шаблоны промптов")
        tab4_templates() 
        
    elif selected == menu_name_1_item_3:  
        title_name("⚙️ Конфигурации видеокарт")
        tab6_config_editor()    
        
    elif selected == menu_name_2_item_1:  
        tab5_scans()
        
    elif selected == menu_name_2_item_2:  
        title_name("👤 Извлечение сущностей")
        tab2_processing()

    elif selected == menu_name_2_item_3:  
        tab6_scans()
        
    elif selected == menu_name_2_item_4:  
        title_name("📊 Результаты обработки данных")
        tab3_results()

