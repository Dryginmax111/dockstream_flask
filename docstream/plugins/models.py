# plugins/models.py

import subprocess
import requests
import threading
import time
from pathlib import Path
import streamlit as st
from typing import Dict, List, Optional, Any, Tuple, Union
from .ui_utils import log
from .config import MODELS_DIR, VLLM_PORT, VLLM_HOST, MODEL_CONFIG
import os
import traceback
from .container_gpu_cleaner import container_gpu_cleanup
from .gpu_manager import GPUDetector, ConfigManager
import glob
import signal
import json
import sys
import re
from packaging import version as pkg_version
try:
    import torch
except ImportError:
    torch = None  # type: ignore
from functools import lru_cache
from importlib.metadata import version as _pkg_version, PackageNotFoundError

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False
    log("⚠️ pynvml не установлен. Установите: pip install nvidia-ml-py", "warn")
# В начало файла models.py добавить:

@lru_cache(maxsize=1)
def get_vllm_version() -> Optional[str]:
    """Версия vLLM из метаданных пакета (без import vllm)."""
    try:
        return _pkg_version("vllm")
    except PackageNotFoundError:
        return None

def is_vllm_v019_or_newer() -> bool:
    v = get_vllm_version()
    try:
        return bool(v) and pkg_version.parse(v) >= pkg_version.parse("0.19")
    except Exception:
        return False

   
def get_optimized_model_config(model_path: str, gpu_config_key: str = None) -> Dict:
    """Получает оптимизированную конфигурацию для модели"""
    config_manager = ConfigManager()
    model_name = Path(model_path).name
    return config_manager.get_optimized_command(model_name, gpu_config_key)

def get_model_run_config_v2(model_path: str) -> Tuple[List[str], Dict]:
    """Новая версия функции get_model_run_config с автоматическим определением GPU"""
    config_manager = ConfigManager()
    gpu_detector = GPUDetector()
    model_name = Path(model_path).name

    # Автоматически определяем лучшую конфигурацию GPU
    gpu_summary = gpu_detector.get_system_gpu_summary()
    recommended_gpu_config = gpu_detector.get_recommended_config_for_model(model_name, gpu_summary)

    # Получаем оптимизированную конфигурацию
    optimized_config = config_manager.get_optimized_command(model_name, recommended_gpu_config)

    # Формируем результат в старом формате для совместимости
    base_args = [
        "--host", "localhost",
        "--port", "5000",
        "--gpu-memory-utilization", "0.9"
    ]

    # Добавляем специфичные параметры из оптимизированной конфигурации
    variants = {}
    gpu_configs = config_manager.get_all_gpu_configs()
    
    for gpu_key, gpu_config in gpu_configs.items():
        # Проверяем совместимость
        model_config = config_manager.get_model_config(model_name)
        compatibility = config_manager.check_compatibility(model_config, gpu_config)
        
        if compatibility["compatible"]:
            # Формируем аргументы для этого GPU
            vllm_params = gpu_config.get("vllm_params", {})
            args = []
            
            for param, value in vllm_params.items():
                if param == "gpu_memory_utilization":
                    args.extend(["--gpu-memory-utilization", str(value)])
                elif param == "tensor_parallel_size":
                    args.extend(["--tensor-parallel-size", str(value)])
                elif param == "dtype":
                    args.extend(["--dtype", str(value)])
                elif param == "max_model_len":
                    args.extend(["--max-model-len", str(value)])
                elif param == "swap_space":
                    args.extend(["--swap-space", str(value)])
                elif param == "max_num_seqs":
                    args.extend(["--max-num-seqs", str(value)])
                elif param == "max_num_batched_tokens":
                    args.extend(["--max-num-batched-tokens", str(value)])
            
            variants[gpu_key] = {
                "name": gpu_config.get("name", gpu_key),
                "description": gpu_config.get("description", ""),
                "args": args,
                "compatibility_score": compatibility["score"],
                "recommended": gpu_key == recommended_gpu_config
            }
    
    return base_args, variants

def check_vllm_status() -> dict:
    """
    Проверяет статус vLLM сервера и возвращает результат.
    Возвращает словарь с ключами:
        success, status, message, models (список полных ID),
        model_id (полный идентификатор первой модели), display_name (упрощённое имя для отображения)
    """
    try:
        r = requests.get(f"http://{VLLM_HOST}:{VLLM_PORT}/health", timeout=5)
        if r.status_code == 200:
            try:
                r2 = requests.get(f"http://{VLLM_HOST}:{VLLM_PORT}/v1/models", timeout=5)
                if r2.status_code == 200:
                    data = r2.json()
                    model_ready = bool(data.get("data"))
                    models_list = [m.get("id") for m in data.get("data", [])] if model_ready else []
                    model_id = models_list[0] if models_list else None
                    display_name = None
                    if model_id:
                        if "/" in model_id:
                            display_name = model_id.split("/")[-1]
                        elif ":" in model_id:
                            display_name = model_id.split(":")[-1]
                        else:
                            display_name = model_id
                    return {
                        "success": True,
                        "status": "ready" if model_ready else "server_ready",
                        "models": models_list,
                        "model_id": model_id,
                        "display_name": display_name,
                        "message": "🟢 Сервер работает" + (", модель загружена" if model_ready else ", модель не загружена")
                    }
                else:
                    return {
                        "success": False,
                        "status": "error",
                        "message": f"🔴 Ошибка запроса моделей: {r2.status_code}"
                    }
            except Exception as e:
                return {
                    "success": False,
                    "status": "error",
                    "message": f"❌ Ошибка получения информации о модели: {str(e)[:100]}"
                }
        else:
            return {
                "success": False,
                "status": "idle",
                "message": "⚫ Сервер не отвечает"
            }
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "status": "idle",
            "message": "🔴 Нет подключения к серверу"
        }
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "status": "error",
            "message": "⏱️ Таймаут подключения"
        }
    except Exception as e:
        return {
            "success": False,
            "status": "error",
            "message": f"❌ Ошибка: {str(e)[:100]}"
        }

def update_vllm_status_from_server() -> bool:
    """
    Обновляет vllm_status / vllm_model_name в session_state.
    Пока процесс жив, а сервер ещё не отвечает, статус = loading (не idle).
    Возвращает True, если статус или имя модели изменились.
    """
    try:
        status_info = check_vllm_status()
        old_status = st.session_state.get("vllm_status", "idle")
        old_model = st.session_state.get("vllm_model_name")

        new_status = status_info.get("status") or ("ready" if status_info.get("success") else "idle")
        new_model = status_info.get("model_name") or status_info.get("model_id")

        proc = st.session_state.get("vllm_process")
        if proc is not None and new_status != "ready":
            if proc.poll() is None:
                new_status = "loading"      # процесс жив, сервер ещё грузится
            else:
                new_status = "error"
                st.session_state.vllm_error_logs = (
                    VLLM_RUNTIME.get("log_tail")
                    or [f"vLLM завершился с кодом {proc.returncode}"]
                )

        if new_status == "ready" and not new_model:
            new_model = VLLM_RUNTIME.get("model_id")

        st.session_state.vllm_ready = new_status == "ready"
        st.session_state.vllm_status = new_status
        st.session_state.vllm_model_name = new_model if new_status == "ready" else None
        st.session_state.last_status_check_time = time.time()

        return new_status != old_status or new_model != old_model
    except Exception as e:
        log(f"Ошибка обновления статуса vLLM: {e}", "debug")
        return False

def check_model_files(model_path: Path) -> Tuple[bool, List[str], List[str]]:
    """Проверяет наличие необходимых файлов модели"""
    found_files = []
    missing_files = []
    
    # Обязательные файлы
    config_file = model_path / "config.json"
    if config_file.exists():
        found_files.append("config.json")
    else:
        missing_files.append("config.json")
    
    # Файлы модели (хоть один должен быть)
    model_patterns = [
        "*.safetensors",
        "*.safetensors.index.json",
        "pytorch_model*.bin",
        "model*.bin"
    ]
    
    model_found = False
    for pattern in model_patterns:
        files = list(model_path.glob(pattern))
        if files:
            model_found = True
            for f in files[:3]:  # Берем только первые 3
                found_files.append(f.name)
            break
    
    if not model_found:
        missing_files.append("model files (*.safetensors или *.bin)")
    
    # Файлы токенизатора (не обязательны, но желательны)
    tokenizer_patterns = [
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
        "vocab.txt",
        "special_tokens_map.json"
    ]
    
    tokenizer_found = False
    for pattern in tokenizer_patterns:
        if (model_path / pattern).exists():
            tokenizer_found = True
            found_files.append(pattern)
            break
    
    if not tokenizer_found:
        # Ищем любые файлы токенизатора
        tokenizer_files = list(model_path.glob("*tokenizer*")) + list(model_path.glob("*vocab*"))
        if tokenizer_files:
            for f in tokenizer_files[:2]:
                found_files.append(f.name)
        else:
            missing_files.append("tokenizer files")
    
    return len(missing_files) == 0, found_files, missing_files

def _pick_dtype() -> str:
    """bfloat16 на Ampere+ (compute capability >= 8.0), иначе float16."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3,
        )
        cap = float(r.stdout.strip().split("\n")[0])
        return "bfloat16" if cap >= 8.0 else "float16"
    except Exception:
        return "float16"
def _start_nanonets(full_model_path, model_name):
    """Запуск vLLM для Nanonets-OCR2-3B (Qwen2.5-VL-3B). Возвращает Popen или None."""
    log("Используем специальную команду для nanonets", "info")

    dtype = _pick_dtype()
    cmd = [
        "vllm", "serve", str(full_model_path),
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", "0.85",
        "--dtype", dtype,
        "--max-model-len", "16384",
        "--max-num-seqs", "8",
        # "--limit-mm-per-prompt", '{"image": 1}',
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 0}),
        "--trust-remote-code",
        "--enforce-eager",
        "--hf-overrides", json.dumps({"tie_word_embeddings": True,
                                      "text_config": {"tie_word_embeddings": True}}),
    ]
    if is_vllm_v019_or_newer():
        cmd.append("--enable-prefix-caching")
    log(f"Команда для nanonets: {' '.join(cmd)}", "info")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("CUDA_LAUNCH_BLOCKING", None)
    env.pop("VLLM_USE_V1", None)
    env.pop("VLLM_WORKER_MULTIPROC_METHOD", None)

    ts = time.strftime("%Y%m%d_%H%M%S")
    stdout_path = f"/tmp/vllm_stdout_{ts}.log"
    stderr_path = f"/tmp/vllm_stderr_{ts}.log"
    log(f"Логи vLLM: {stdout_path}, {stderr_path}", "info")

    stdout_f = open(stdout_path, "w", encoding="utf-8")
    stderr_f = open(stderr_path, "w", encoding="utf-8")
    try:
        process = subprocess.Popen(cmd, env=env, stdout=stdout_f, stderr=stderr_f)
    except FileNotFoundError:
        log("❌ Команда vllm не найдена в PATH", "error")
        return None
    except Exception as e:
        log(f"❌ Ошибка запуска nanonets: {e}", "error")
        return None
    finally:
        # У дочернего процесса свои копии дескрипторов, в родителе файлы можно закрыть
        stdout_f.close()
        stderr_f.close()

    log(f"vLLM (nanonets) запущен, PID {process.pid}", "info")
    threading.Thread(
        target=monitor_vllm_files,
        args=(process, model_name, stdout_path, stderr_path),
        daemon=True,
    ).start()
    return process

def start_vllm_correct(model_path: str, gpu_config_key: str = None) -> Optional[subprocess.Popen]:
    """Запуск модели с использованием конфигураций из JSON файлов"""
    from .gpu_manager import ConfigManager
    import sys
    from pathlib import Path
    import os
    import subprocess
    import threading
    import streamlit as st
    from .ui_utils import log
    import traceback

    model_name = Path(model_path).name
    log(f"🚀 ЗАПУСК МОДЕЛИ: {model_name}", "info")
    log(f"📁 Относительный путь: {model_path}", "info")

    full_model_path = MODELS_DIR / model_path
    log(f"📍 Абсолютный путь к модели: {full_model_path}", "info")
    log(f"📍 Существует ли папка: {full_model_path.exists()}", "info")

    if not full_model_path.exists():
        log(f"❌ КРИТИЧЕСКАЯ ОШИБКА: Папка модели не существует!", "error")
        return None

    # Проверяем наличие файлов модели
    files_ok, found_files, missing_files = check_model_files(full_model_path)
    log(f"📋 Найдено файлов: {len(found_files)}", "info")
    if missing_files:
        log(f"⚠️ Отсутствуют файлы: {missing_files}", "warning")

    config_file = full_model_path / "config.json"
    if not config_file.exists():
        log(f"❌ КРИТИЧЕСКАЯ ОШИБКА: config.json не найден!", "error")
        return None
# # СПЕЦИАЛЬНАЯ ОБРАБОТКА ДЛЯ HUNYUAN OCR
#     if "hunyuan" in model_name.lower() and "ocr" in model_name.lower():
#         log("?? Запуск HunyuanOCR", "info")

#         cmd = [
#             "vllm", "serve",
#             str(full_model_path),
#             "--host", "0.0.0.0",
#             "--port", "5000",
#             "--gpu-memory-utilization", "0.9",
#             "--dtype", "float16",
#             "--trust-remote-code",
#             "--max-model-len", "8192",
#         ]
    # СПЕЦИАЛЬНАЯ ОБРАБОТКА ДЛЯ NANONETS
    if "nanonets" in model_name.lower():
        return _start_nanonets(full_model_path, model_name)

    # ДЛЯ ВСЕХ ОСТАЛЬНЫХ МОДЕЛЕЙ (Qwen и др.) ИСПОЛЬЗУЕМ СТАНДАРТНУЮ ЛОГИКУ
    config_manager = ConfigManager()
    optimized_config = config_manager.get_optimized_command(model_name, gpu_config_key)
    if not optimized_config:
        log(f"❌ Не удалось получить конфигурацию для модели {model_name}", "error")
        return None

    cmd_parts = optimized_config.get("command_parts", [])
    if not cmd_parts:
        log(f"❌ Пустая команда в конфигурации", "error")
        return None

    # Удаляем пустые строки из списка аргументов
    cmd_parts = [part for part in cmd_parts if part.strip() != ""]

    # Заменяем путь к модели на полный путь
    for i, part in enumerate(cmd_parts):
        if part == "--model" and i+1 < len(cmd_parts):
            cmd_parts[i+1] = str(full_model_path)
            break

    # Убедимся, что порт 5000 указан (если нет – добавим)
    if "--port" not in cmd_parts:
        log("🔧 Добавляем --port 5000", "info")
        cmd_parts.extend(["--port", "5000"])

    # Также убедимся, что хост 0.0.0.0 (если нет – добавим)
    if "--host" not in cmd_parts:
        log("🔧 Добавляем --host 0.0.0.0", "info")
        cmd_parts.extend(["--host", "0.0.0.0"])

    # Ещё раз удалим возможные пустые после добавлений
    cmd_parts = [part for part in cmd_parts if part.strip() != ""]

    log(f"📝 ФИНАЛЬНАЯ КОМАНДА ЗАПУСКА:", "info")
    for i, part in enumerate(cmd_parts):
        log(f"  [{i}] {part}", "debug")
    log(f"📝 Команда одной строкой: {' '.join(cmd_parts)}", "info")

    try:
        log("▶️ Запускаем процесс vLLM...", "info")
        # Создаём временные файлы для логов
        import tempfile
        log_stdout = tempfile.NamedTemporaryFile(mode='w', suffix='.log', prefix='vllm_stdout_', delete=False)
        log_stderr = tempfile.NamedTemporaryFile(mode='w', suffix='.log', prefix='vllm_stderr_', delete=False)
        log_stdout_path = log_stdout.name
        log_stderr_path = log_stderr.name
        log(f"📄 Логи stdout будут в {log_stdout_path}", "debug")
        log(f"📄 Логи stderr будут в {log_stderr_path}", "debug")

        env_vars = optimized_config.get("env", {})
        env = os.environ.copy()
        env.update(env_vars)
        env['TRANSFORMERS_VERBOSITY'] = 'info'
        env['VLLM_LOGGING_LEVEL'] = 'INFO'
        env['CUDA_LAUNCH_BLOCKING'] = '1'
        env['TOKENIZERS_PARALLELISM'] = 'false'

        # Логируем переменные окружения
        log(f"🌍 Переменные окружения для vLLM:", "debug")
        for key in ['VLLM_USE_V1', 'VLLM_WORKER_MULTIPROC_METHOD', 'CUDA_VISIBLE_DEVICES']:
            log(f"   {key}={env.get(key, 'не задана')}", "debug")

        process = subprocess.Popen(
            cmd_parts,
            stdout=log_stdout,
            stderr=log_stderr,
            text=True,
            bufsize=1,
            universal_newlines=True,
            cwd=str(MODELS_DIR),
            env=env,
            shell=False,
            start_new_session=True
        )
        log(f"✅ ПРОЦЕСС ЗАПУЩЕН! PID: {process.pid}", "ok")

        # Закрываем файловые дескрипторы, чтобы буферы сбросились
        log_stdout.close()
        log_stderr.close()

        # Даём процессу немного времени
        time.sleep(3)

        # Проверяем, жив ли процесс
        if process.poll() is not None:
            return_code = process.returncode
            log(f"❌ ПРОЦЕСС ЗАВЕРШИЛСЯ СРАЗУ! Код: {return_code}", "error")

            # Читаем логи из временных файлов
            try:
                with open(log_stderr_path, 'r') as f:
                    stderr_content = f.read()
                if stderr_content:
                    log(f"📄 Содержимое stderr (первые 1000 символов):", "error")
                    for line in stderr_content.split('\n')[:20]:
                        if line.strip():
                            log(f"   STDERR: {line[:200]}", "error")
                else:
                    log("⚠️ Файл stderr пуст", "warning")

                with open(log_stdout_path, 'r') as f:
                    stdout_content = f.read()
                if stdout_content:
                    log(f"📄 Содержимое stdout (первые 1000 символов):", "debug")
                    for line in stdout_content.split('\n')[:20]:
                        if line.strip():
                            log(f"   STDOUT: {line[:200]}", "debug")
            except Exception as e:
                log(f"Не удалось прочитать логи: {e}", "error")

            st.session_state.vllm_status = "error"
            return None

        # Если процесс жив, сохраняем его и продолжаем
        st.session_state.vllm_model_name = model_name
        st.session_state.vllm_gpu_config = gpu_config_key
        st.session_state.vllm_command = ' '.join(cmd_parts)
        st.session_state.vllm_process = process
        st.session_state.vllm_status = "starting"

        # Запускаем мониторинг в фоне
        threading.Thread(
            target=monitor_vllm_files,
            args=(process, model_name, log_stdout_path, log_stderr_path),
            daemon=True,
        ).start()

        return process

    except Exception as e:
        log(f"❌ КРИТИЧЕСКАЯ ОШИБКА ЗАПУСКА: {e}", "error")
        log(f"📋 Стек вызова: {traceback.format_exc()}", "debug")
        st.session_state.vllm_status = "error"
        return None



def start_vllm_correct_111(model_path: str, gpu_config_key: str = None) -> Optional[subprocess.Popen]:
    """Запуск модели с использованием конфигураций из JSON файлов"""
    from .gpu_manager import ConfigManager

    model_name = Path(model_path).name
    log(f"🚀 ЗАПУСК МОДЕЛИ: {model_name}", "info")
    log(f"📁 Относительный путь: {model_path}", "info")

    full_model_path = MODELS_DIR / model_path
    log(f"📍 Абсолютный путь к модели: {full_model_path}", "info")
    log(f"📍 Существует ли папка: {full_model_path.exists()}", "info")

    if not full_model_path.exists():
        log(f"❌ КРИТИЧЕСКАЯ ОШИБКА: Папка модели не существует!", "error")
        return None

    files_ok, found_files, missing_files = check_model_files(full_model_path)
    log(f"📋 Найдено файлов: {len(found_files)}", "info")
    if missing_files:
        log(f"⚠️ Отсутствуют файлы: {missing_files}", "warning")

    config_file = full_model_path / "config.json"
    if not config_file.exists():
        log(f"❌ КРИТИЧЕСКАЯ ОШИБКА: config.json не найден!", "error")
        return None

    config_manager = ConfigManager()
    optimized_config = config_manager.get_optimized_command(model_name, gpu_config_key)
    if not optimized_config:
        log(f"❌ Не удалось получить конфигурацию для модели {model_name}", "error")
        return None

    cmd_parts = optimized_config.get("command_parts", [])
    if not cmd_parts:
        log(f"❌ Пустая команда в конфигурации", "error")
        return None

    # Удаляем пустые строки из списка аргументов (они могут появляться из-за сплитования)
    cmd_parts = [part for part in cmd_parts if part.strip() != ""]

    # Заменяем путь к модели на полный путь
    for i, part in enumerate(cmd_parts):
        if part == "--model" and i+1 < len(cmd_parts):
            cmd_parts[i+1] = str(full_model_path)
            break

    # Для моделей nanonets добавляем --trust-remote-code, если его нет
    if "nanonets" in model_name.lower():
        if "--trust-remote-code" not in cmd_parts:
            log("🔧 Добавляем --trust-remote-code для nanonets", "info")
            cmd_parts.append("--trust-remote-code")

    # Убедимся, что порт 5000 указан (если нет – добавим)
    if "--port" not in cmd_parts:
        log("🔧 Добавляем --port 5000", "info")
        cmd_parts.extend(["--port", "5000"])

    # Также убедимся, что хост 0.0.0.0 (если нет – добавим)
    if "--host" not in cmd_parts:
        log("🔧 Добавляем --host 0.0.0.0", "info")
        cmd_parts.extend(["--host", "0.0.0.0"])

    # Ещё раз удалим возможные пустые после добавлений
    cmd_parts = [part for part in cmd_parts if part.strip() != ""]

    log(f"📝 ФИНАЛЬНАЯ КОМАНДА ЗАПУСКА:", "info")
    for i, part in enumerate(cmd_parts):
        log(f"  [{i}] {part}", "debug")
    log(f"📝 Команда одной строкой: {' '.join(cmd_parts)}", "info")

    try:
        log("▶️ Запускаем процесс vLLM...", "info")
        env = os.environ.copy()
        env['TRANSFORMERS_VERBOSITY'] = 'info'
        env['VLLM_LOGGING_LEVEL'] = 'INFO'
        env['CUDA_LAUNCH_BLOCKING'] = '1'

        process = subprocess.Popen(
            cmd_parts,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True,
            cwd=str(MODELS_DIR),
            env=env,
            shell=False
        )

        log(f"✅ ПРОЦЕСС ЗАПУЩЕН! PID: {process.pid}", "ok")

        st.session_state.vllm_model_name = model_name  # временное имя, позже обновится из API
        st.session_state.vllm_gpu_config = gpu_config_key
        st.session_state.vllm_command = ' '.join(cmd_parts)
        st.session_state.vllm_process = process
        st.session_state.vllm_status = "starting"

        threading.Thread(
            target=monitor_vllm_detailed,
            args=(process, model_name, cmd_parts),
            daemon=True
        ).start()

        time.sleep(1)
        if process.poll() is not None:
            return_code = process.returncode
            stdout, stderr = process.communicate()
            log(f"❌ ПРОЦЕСС ЗАВЕРШИЛСЯ СРАЗУ! Код: {return_code}", "error")
            if stdout:
                for line in stdout.split('\n')[:5]:
                    if line.strip():
                        log(f"❌ STDOUT: {line[:200]}", "error")
            if stderr:
                for line in stderr.split('\n')[:5]:
                    if line.strip():
                        log(f"❌ STDERR: {line[:200]}", "error")
            st.session_state.vllm_status = "error"
            return None

        return process
    except Exception as e:
        log(f"❌ КРИТИЧЕСКАЯ ОШИБКА ЗАПУСКА: {e}", "error")
        log(f"📋 Стек вызова: {traceback.format_exc()}", "debug")
        st.session_state.vllm_status = "error"
        return None

def monitor_vllm_detailed(process, model_name, command):
    """Детальный мониторинг процесса vLLM с неблокирующим чтением логов и отслеживанием ошибок."""
    import select
    import time
    import requests
    import socket
    from .ui_utils import log
    import streamlit as st

    log(f"👁️ Начинаем мониторинг процесса {process.pid} для {model_name}", "info")
    start_time = time.time()
    timeout = 300  # 5 минут (увеличим, так как модель большая)
    st.session_state.vllm_status = "loading"
    st.session_state.vllm_error_logs = []  # очистим старые ошибки

    fd_stdout = process.stdout.fileno()
    fd_stderr = process.stderr.fileno()

    last_api_check = 0
    api_check_interval = 5  # Проверяем API каждые 5 секунд после появления сервера
    server_started = False  # флаг, что Uvicorn запущен
    error_detected = False

    while time.time() - start_time < timeout:
        # Проверяем, жив ли процесс
        if process.poll() is not None:
            break

        # Используем select для чтения с таймаутом 1 секунда
        rlist, _, _ = select.select([fd_stdout, fd_stderr], [], [], 1.0)

        for fd in rlist:
            if fd == fd_stdout:
                line = process.stdout.readline()
                if line:
                    line = line.strip()
                    log(f"[vLLM:{process.pid}] {line}", "debug")
                    if "Uvicorn running on" in line:
                        log("✅ Сервер запущен на порту 5000", "ok")
                        server_started = True
                        st.session_state.vllm_status = "server_ready"
                    elif "loaded in" in line.lower() or "model loaded" in line.lower():
                        log(f"✅ Модель {model_name} полностью загружена в GPU", "ok")
                        st.session_state.vllm_status = "ready"
                    elif "rope_scaling" in line.lower():
                        log(f"✅ rope-scaling применен: {line[:100]}", "info")
                    elif "error" in line.lower() or "exception" in line.lower():
                        log(f"⚠️ Ошибка в логах: {line[:200]}", "warning")
                        st.session_state.vllm_error_logs.append(line)
            elif fd == fd_stderr:
                line = process.stderr.readline()
                if line:
                    line = line.strip()
                    log(f"[vLLM ERROR:{process.pid}] {line}", "error")
                    st.session_state.vllm_error_logs.append(line)
                    # Если видим критическую ошибку – помечаем
                    if any(word in line.lower() for word in ["error", "exception", "traceback", "failed", "cuda out of memory"]):
                        error_detected = True
                        st.session_state.vllm_status = "error"
                        # Не выходим сразу, чтобы собрать ещё логи

        # Если обнаружена ошибка, но процесс ещё жив – дадим ему немного времени, затем выйдем
        if error_detected and time.time() - start_time > 10:
            log("❌ Обнаружена критическая ошибка, завершаем мониторинг", "error")
            break

        # Если сервер запущен, проверяем доступность порта и API
        now = time.time()
        if server_started and now - last_api_check >= api_check_interval:
            last_api_check = now
            # Проверим, открыт ли порт (простая проверка подключения)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(('localhost', 5000))
            sock.close()
            if result == 0:
                # Порт открыт, пробуем API
                try:
                    response = requests.get("http://localhost:5000/v1/models", timeout=2)
                    if response.status_code == 200:
                        data = response.json()
                        models = data.get("data", [])
                        if models:
                            model_id = models[0].get("id")
                            log(f"✅ Модель подтверждена через API: {model_id}", "ok")
                            st.session_state.vllm_status = "ready"
                            st.session_state.vllm_model_name = model_id
                            # Можно завершить мониторинг, но оставим для сбора логов
                        else:
                            log("⏳ API отвечает, но модель ещё не загружена", "debug")
                    else:
                        log(f"⚠️ API вернул код {response.status_code}", "warning")
                except Exception as e:
                    log(f"⚠️ Ошибка при проверке API: {e}", "debug")
            else:
                log(f"⚠️ Порт 5000 ещё не открыт (код {result})", "debug")

    # Пост-обработка после завершения процесса или таймаута
    if process.poll() is not None:
        return_code = process.returncode
        stdout, stderr = process.communicate()
        if stdout:
            for line in stdout.split('\n')[-20:]:
                if line.strip():
                    log(f"STDOUT: {line}", "debug")
        if stderr:
            for line in stderr.split('\n')[-20:]:
                if line.strip():
                    log(f"STDERR: {line}", "error")
                    st.session_state.vllm_error_logs.append(line)
        if return_code == 0:
            log(f"✅ Процесс завершился успешно", "ok")
            # Если процесс завершился, но мы не видели ready, возможно, он был готов и потом остановлен
            if st.session_state.vllm_status not in ["ready", "error"]:
                st.session_state.vllm_status = "ready"
        else:
            log(f"❌ Процесс завершился с кодом {return_code}", "error")
            st.session_state.vllm_status = "error"
    else:
        # Таймаут, но процесс ещё жив
        log(f"⚠️ Таймаут мониторинга ({timeout} сек), но процесс продолжает работу", "warning")
        # Последняя проверка API
        try:
            response = requests.get("http://localhost:5000/v1/models", timeout=2)
            if response.status_code == 200 and response.json().get("data"):
                log("✅ Сервер работает, модель загружена", "ok")
                st.session_state.vllm_status = "ready"
            else:
                st.session_state.vllm_status = "error"
        except:
            st.session_state.vllm_status = "error"

    # Сохраняем ошибки в session_state для отображения в UI
    if st.session_state.vllm_error_logs:
        # Ограничим количество
        st.session_state.vllm_error_logs = st.session_state.vllm_error_logs[-50:]
        
        
# Состояние запуска vLLM. Пишет только фоновый поток, st.* здесь не используется.
VLLM_RUNTIME: Dict[str, Any] = {
    "status": "idle",
    "model_id": None,
    "pid": None,
    "log_tail": [],
    "stdout_path": None,
    "stderr_path": None,
}

def _tail(path: Optional[str], n: int = 40) -> List[str]:
    """Последние n строк файла (пустой список, если файла нет)."""
    if not path:
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return [line.rstrip() for line in f.readlines()[-n:]]
    except Exception:
        return []

def monitor_vllm_files(process, model_name, stdout_path, stderr_path, timeout=900):
    """
    Фоновый поток: следит за процессом vLLM и опрашивает /v1/models.
    Не вызывает st.* и log(): в потоке нет контекста Streamlit.
    Результат пишет в VLLM_RUNTIME.
    """
    VLLM_RUNTIME.update(
        status="loading",
        model_id=None,
        pid=process.pid,
        log_tail=[],
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )
    start = time.time()

    while time.time() - start < timeout:
        # Процесс завершился: сохраняем код выхода и хвост логов
        if process.poll() is not None:
            VLLM_RUNTIME["status"] = "error"
            VLLM_RUNTIME["log_tail"] = (
                [f"vLLM завершился с кодом {process.returncode}"]
                + _tail(stderr_path, 60)
                + ["----- stdout -----"]
                + _tail(stdout_path, 20)
            )
            return

        # Сервер ответил списком моделей: загрузка завершена
        try:
            r = requests.get(f"http://localhost:{VLLM_PORT}/v1/models", timeout=2)
            if r.status_code == 200:
                data = r.json().get("data") or []
                if data:
                    VLLM_RUNTIME["status"] = "ready"
                    VLLM_RUNTIME["model_id"] = data[0].get("id")
                    return
        except (requests.RequestException, ValueError):
            pass

        time.sleep(3)

    VLLM_RUNTIME["status"] = "error"
    VLLM_RUNTIME["log_tail"] = [f"Таймаут загрузки {timeout} с"] + _tail(stderr_path, 60)
    
def start_vllm_simple(model_path: str, gpu_config_key: str = None) -> Optional[subprocess.Popen]:
    """Простой запуск модели БЕЗ rope-scaling"""
    import sys
    from pathlib import Path
    
    model_name = Path(model_path).name
    log(f"🚀 ПРОСТОЙ ЗАПУСК МОДЕЛИ: {model_name}", "info")
    
    # Полный путь к модели
    full_model_path = MODELS_DIR / model_path
    
    if not full_model_path.exists():
        log(f"❌ Папка модели не существует: {full_model_path}", "error")
        return None
    
    # Простая команда БЕЗ rope-scaling
    python_executable = sys.executable
    cmd = [
        python_executable,
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(full_model_path),
        "--host", "0.0.0.0",
        "--port", "5000",
        "--gpu-memory-utilization", "0.9",
        "--dtype", "bfloat16",
        "--tensor-parallel-size", "1",
        "--max-model-len", "32768",
    ]
    
    # Для двойной конфигурации
    if gpu_config_key == "a100_40gb_dual":
        cmd[cmd.index("--tensor-parallel-size") + 1] = "2"
    
    log(f"📝 Простая команда (без rope-scaling): {' '.join(cmd)}", "info")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True,
            cwd=str(MODELS_DIR),
            shell=False
        )
        
        log(f"✅ Простой процесс запущен. PID: {process.pid}", "ok")
        
        # Сохраняем состояние
        st.session_state.vllm_model_name = model_name
        st.session_state.vllm_gpu_config = gpu_config_key
        st.session_state.vllm_command = ' '.join(cmd)
        st.session_state.vllm_process = process
        st.session_state.vllm_status = "starting"
        
        # Запускаем мониторинг
        threading.Thread(
            target=monitor_vllm_detailed,
            args=(process, model_name, cmd),
            daemon=True
        ).start()
        
        return process
        
    except Exception as e:
        log(f"❌ Ошибка простого запуска: {e}", "error")
        return None

def test_direct_launch():
    """Прямой тестовый запуск для отладки"""
    import sys
    
    # Тестовая команда
    cmd = [
        sys.executable,
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", "/home/datalab/nfs/models/Qwen/Qwen_Qwen3-14B",
        "--host", "0.0.0.0",
        "--port", "5002",
        "--gpu-memory-utilization", "0.9",
        "--dtype", "bfloat16",
        "--tensor-parallel-size", "2",
        "--rope-scaling", '{"rope_type":"yarn","factor":3.0,"original_max_position_embeddings":40960}',
        "--max-model-len", "122880"
    ]
    
    cmd3 = [
        sys.executable,
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", "/home/datalab/nfs/models/nanonets/nanonets:Nanonets-OCR2-3B",
        "--host", "0.0.0.0",
        "--port", "5000",
        "--gpu-memory-utilization", "0.9",
        "--dtype", "float16",
        "--tensor-parallel-size", "1"
    ]
    
    cmd4 = [
        sys.executable,
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", "/home/datalab/nfs/models/HunyuanOCR/tencent:HunyuanOCR",
        "--host", "0.0.0.0",
        "--port", "5000",
        "--gpu-memory-utilization", "0.8",
        "--dtype", "float16",
        "--tensor-parallel-size", "1",
        "--max-model-len", "2048",
        "--trust-remote-code", 
        "--limit-mm-per-prompt", 'image=1',
        "--image-input-type", "pixel_values",
        "--image-token-id", "151667",
        "--image-feature-size", "512",
        "--max-num-seqs", "4",
        "--swap-space", "2",
        "--enforce-eager"
    ]
        
    
    
    log(f"🧪 Тестовая команда: {' '.join(cmd)}", "info")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=False
        )
        
        log(f"✅ Тестовый процесс запущен. PID: {process.pid}", "ok")
        
        # Ждем 10 секунд и проверяем
        time.sleep(10)
        
        if process.poll() is None:
            log("✅ Процесс работает", "ok")
            
            # Проверяем сервер
            try:
                response = requests.get("http://localhost:5002/health", timeout=2)
                if response.status_code == 200:
                    log("✅ Сервер отвечает", "ok")
                else:
                    log(f"❌ Сервер не отвечает: {response.status_code}", "error")
            except Exception as e:
                log(f"❌ Ошибка подключения: {e}", "error")
            
            # Завершаем процесс
            process.terminate()
            time.sleep(1)
            if process.poll() is None:
                process.kill()
            
            return True
        else:
            log(f"❌ Процесс завершился: {process.returncode}", "error")
            
            # Читаем вывод
            stdout, stderr = process.communicate()
            if stdout:
                log(f"📄 STDOUT: {stdout[-500:]}", "error")
            if stderr:
                log(f"❌ STDERR: {stderr[-500:]}", "error")
            
            return False
            
    except Exception as e:
        log(f"❌ Ошибка запуска теста: {e}", "error")
        return False

def ensure_model_loaded(model_name: str) -> bool:
    """
    Убеждается, что модель загружена и готова к работе.
    Возвращает True если модель доступна.
    """
    try:
        # Проверяем доступность сервера с таймаутом
        if not is_vllm_running():
            log("🔧 Сервер vLLM не работает", "warn")
            return False
        
        # Проверяем загружена ли модель
        try:
            response = requests.get(f"http://{VLLM_HOST}:{VLLM_PORT}/v1/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get("data") and len(data["data"]) > 0:
                    current_model = data["data"][0].get("id", "")
                    
                    # Нормализуем имя модели для сравнения
                    normalized_current = current_model.lower()
                    normalized_target = model_name.lower()
                    
                    # Проверяем совпадение (полное или частичное)
                    if (normalized_target in normalized_current or 
                        normalized_current in normalized_target):
                        log(f"✅ Модель {model_name} загружена и готова", "ok")
                        return True
                    else:
                        log(f"⚠️ В сервере загружена другая модель: {current_model}", "warn")
                        return False
            else:
                log(f"⚠️ Ошибка при проверке модели: {response.status_code}", "warn")
                return False
                
        except requests.exceptions.Timeout:
            log(f"⏱️ Таймаут при проверке модели {model_name}", "warn")
            return False
        except Exception as e:
            log(f"❌ Ошибка проверки модели {model_name}: {e}", "error")
            return False
        
    except Exception as e:
        log(f"❌ Общая ошибка проверки модели: {e}", "error")
        return False

def get_gpu_memory() -> List[dict]:
    """Получение информации об использовании GPU памяти"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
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

def reset_gpu_memory() -> bool:
    """
    Принудительно освобождает всю память GPU.
    Использует специальную логику для контейнерных сред.
    """
    try:
        # Используем новый очиститель для контейнеров
        result = container_gpu_cleanup()
        if result.get('success', False):
            log(f"✅ GPU память освобождена. Освобождено {result.get('memory_freed_gb', 0):.2f} GB", "ok")
            # Дополнительно: принудительный сброс через nvidia-smi если есть права
            try:
                subprocess.run(["nvidia-smi", "--gpu-reset", "-i", "0"],
                             capture_output=True, timeout=5)
            except:
                pass
            return True
        else:
            log(f"⚠️ Очистка GPU выполнена с ошибками: {result.get('errors', ['неизвестно'])}", "warning")
            return False
    except Exception as e:
        log(f"❌ Критическая ошибка очистки GPU: {e}", "error")
        return False

def soft_gpu_cleanup() -> dict:
    """
    Мягкая очистка GPU памяти без остановки сервера.
    """
    result = {
        'success': False,
        'message': '',
        'memory_freed_gb': 0.0
    }
    
    try:
        log("🌿 Мягкая очистка GPU памяти (сервер продолжает работать)...", "info")
        
        # Используем новый модуль
        try:
            from .model_memory_releaser import release_model_from_gpu
            memory_result = release_model_from_gpu()
            result['memory_freed_gb'] = memory_result['memory_freed_gb']
            result['message'] = memory_result['message']
            result['success'] = memory_result['success']
        except ImportError:
            # Резервный метод
            log("⚠️ Модуль не найден, используем резервный метод", "warning")

            

            import gc
            gc.collect()
            result['message'] = "✅ Кэш CUDA очищен"
            result['success'] = True
        
        return result
        
    except ImportError:
        result['message'] = "PyTorch не установлен"
        return result
    except Exception as e:
        result['message'] = f"❌ Ошибка мягкой очистки: {e}"
        return result

def get_model_run_config(model_path: str) -> Tuple[list, dict]:
    """
    Возвращает (базовые аргументы, словарь вариантов) для модели по пути.
    Поддерживает новую структуру с memory_configs.
    """
    model_name_lower = model_path.lower()
    
    if "qwen" in model_name_lower:
        config = MODEL_CONFIG["models"].get("qwen")
    elif "nanonets" in model_name_lower:
        config = MODEL_CONFIG["models"].get("nanonets")
    else:
        config = MODEL_CONFIG["models"].get("default", {
            "base_args": ["--gpu-memory-utilization", "0.85", "--dtype", "auto"],
            "variants": {
                "default": {"name": "Стандартная", "args": []}
            }
        })
    
    # Поддержка старой и новой структуры
    if "memory_configs" in config:
        # Новая структура с конфигурациями по памяти
        base_args = config.get("base_args", [])
        variants = config.get("memory_configs", {})
        # Если memory_configs пустые, используем дефолтную структуру
        if not variants and "variants" in config:
            variants = config.get("variants", {})
    else:
        # Старая структура с variants
        base_args = config.get("base_args", [])
        variants = config.get("variants", {})
    
    if not variants:
        variants = {"default": {"name": "Резервная", "args": []}}
    
    return base_args, variants

def get_qwen_models() -> List[str]:
    candidates = []
    try:
        for model_root in MODELS_DIR.iterdir():
            if not model_root.is_dir():
                continue
            
            for candidate_dir in model_root.rglob("*"):
                if candidate_dir.is_dir():
                    config = candidate_dir / "config.json"
                    model_files = list(candidate_dir.glob("model*.safetensors")) + \
                                  list(candidate_dir.glob("pytorch_model*.bin"))
                    
                    if config.exists() and model_files:
                        candidates.append(str(candidate_dir.relative_to(MODELS_DIR)))
    
    except Exception as e:
        log(f"Ошибка сканирования моделей: {e}", "error")
    
    return sorted(candidates)

def is_vllm_running() -> bool:
    try:
        response = requests.get(f"http://localhost:{VLLM_PORT}/v1/models", timeout=2)
        return response.status_code == 200
    except:
        return False

def get_running_model_name() -> Optional[str]:
    try:
        response = requests.get(f"http://localhost:{VLLM_PORT}/v1/models", timeout=2)
        if response.status_code == 200:
            data = response.json()
            if data.get("data") and len(data["data"]) > 0:
                return data["data"][0].get("id", "unknown")
    except:
        pass
    return None

def start_vllm(model_path: str, variant_key: str = "default"):
    full_path = MODELS_DIR / model_path
    base_args, variants = get_model_run_config(model_path)
    variant = variants.get(variant_key, list(variants.values())[0])
    
    cmd = ["python", "-m", "vllm.entrypoints.openai.api_server"]
    cmd += ["--model", str(full_path)]
    cmd += ["--host", VLLM_HOST, "--port", str(VLLM_PORT)]
    cmd += base_args
    cmd += variant.get("args", [])
    
    log(f"▶️ Запуск '{model_path}' по конфигу: {variant.get('name', variant_key)}", "ok")
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    
    return process

def stop_vllm() -> dict:
    """
    Полная остановка модели БЕЗ убийства Streamlit.
    Использует метод из вашего рабочего скрипта.
    """
    result = {
        'success': False,
        'message': '',
        'memory_freed_gb': 0.0,
        'model_name': st.session_state.get('vllm_model_name', 'unknown')
    }
    
    try:
        log("⏹️ Начинаем полную остановку модели (без убийства Streamlit)...", "info")
        
        # Шаг 1: Получаем состояние GPU до очистки
        gpu_info_before = get_gpu_memory()
        total_used_before = sum(gpu['used_gb'] for gpu in gpu_info_before) if gpu_info_before else 0
        
        # Шаг 2: Находим все процессы vLLM внутри контейнера
        processes = find_vllm_processes_inside_container()
        
        if not processes:
            log("ℹ️ Процессы vLLM не найдены", "info")
            result['message'] = "✅ Модель уже остановлена"
            result['success'] = True
            return result
        
        log(f"🔍 Найдено {len(processes)} процессов vLLM", "info")
        
        # Шаг 3: Убиваем ТОЛЬКО процессы vLLM (не трогаем Streamlit!)
        killed_count = kill_vllm_processes_smart(processes)
        
        if killed_count == 0:
            result['message'] = "❌ Не удалось остановить процессы vLLM"
            log(result['message'], "error")
            return result
        
        # Ждем завершения
        time.sleep(3)
        # Шаг 5: Освобождаем порт 5000
        free_port(5000)
        
        # Шаг 6: Получаем состояние GPU после очистки
        gpu_info_after = get_gpu_memory()
        total_used_after = sum(gpu['used_gb'] for gpu in gpu_info_after) if gpu_info_after else 0
        memory_freed = max(0, total_used_before - total_used_after)
        result['memory_freed_gb'] = memory_freed
        
        # Обновляем состояние Streamlit (НЕ убиваем его!)
        st.session_state.vllm_status = "idle"
        st.session_state.vllm_model_name = None
        st.session_state.vllm_process = None
        st.session_state.vllm_gpu_config = None
        
        # Формируем сообщение
        if memory_freed > 0.1:
            result['message'] = f"✅ Модель остановлена. Освобождено {memory_freed:.2f} GB памяти"
        else:
            result['message'] = "✅ Модель остановлена (мало памяти освобождено)"
        
        result['success'] = True
        log(result['message'], "ok")
        
    except Exception as e:
        result['message'] = f"❌ Ошибка остановки: {e}"
        log(result['message'], "error")
        log(f"Стек вызовов: {traceback.format_exc()}", "debug")
    
    return result

def find_vllm_processes_inside_container():
    """Находит процессы vLLM внутри контейнера (как в вашем скрипте)"""
    processes = []
    
    # Метод: Через /proc/*/cmdline (более надежный)
    try:
        for pid_path in glob.glob("/proc/[0-9]*"):
            pid = os.path.basename(pid_path)
            log(f"pid: {pid}", "debug")
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmdline_bytes = f.read()
                    cmdline = cmdline_bytes.replace(b'\x00', b' ').decode('utf-8', errors='ignore')
                
                # Ищем vLLM процессы
                vllm_keywords = [
                    'vllm',
                    'api_server',
                    'openai.api_server',
                    'entrypoints.openai'
                ]
                
                if any(keyword in cmdline.lower() for keyword in vllm_keywords):
                    # Проверяем, что это не grep или другой служебный процесс
                    if 'grep' not in cmdline and 'ps' not in cmdline and 'streamlit' not in cmdline:
                        processes.append({
                            'pid': int(pid),
                            'cmdline': cmdline[:150]
                        })
            except (FileNotFoundError, PermissionError, IOError):
                continue
    
    except Exception as e:
        log(f"Ошибка поиска процессов: {e}", "warning")
    
    return processes

def kill_vllm_processes_smart(processes):
    """Умное убийство процессов vLLM (как в вашем скрипте)"""
    if not processes:
        return 0
    
    killed_count = 0
    
    for proc in processes:
        pid = proc['pid']
        cmdline = proc.get('cmdline', '')
        log(f" Обработка PID {pid}: {cmdline[:50]}...", "debug")
        
        # Шаг 1: Пытаемся остановить через vLLM API
        if 'api_server' in cmdline:
            try:
                response = requests.post("http://localhost:5000/v1/terminate", timeout=3)
                if response.status_code == 200:
                    log(f" ✅ API останов успешен для PID {pid}", "ok")
                    killed_count += 1
                    time.sleep(2)
                    continue
            except:
                pass
        
        # Шаг 2: Мягкий SIGTERM
        try:
            os.kill(pid, signal.SIGTERM)
            time.sleep(2)
            # Проверяем, жив ли процесс
            try:
                os.kill(pid, 0)
                log(f" ⚠️ PID {pid} не ответил на SIGTERM", "warning")
            except OSError:
                log(f" ✅ PID {pid} остановлен SIGTERM", "ok")
                killed_count += 1
                continue
        except OSError:
            pass
        
        # Шаг 3: Жесткий SIGKILL
        try:
            os.kill(pid, signal.SIGKILL)
            time.sleep(1)
            log(f" ✅ SIGKILL отправлен PID {pid}", "ok")
            killed_count += 1
        except OSError:
            pass
    
    return killed_count

def free_port(port=5000):
    """Освобождает порт (как в вашем скрипте)"""
    try:
        # Находим процесс, занимающий порт 
        result = subprocess.run(
            f"lsof -t -i :{port}",
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.stdout:
            pids = result.stdout.strip().split()
            for pid in pids:
                try:
                    # Убиваем ТОЛЬКО процессы, связанные с vLLM (не Streamlit!)
                    # Проверяем cmdline процесса
                    try:
                        with open(f"/proc/{pid}/cmdline", "rb") as f:
                            cmdline = f.read().replace(b'\x00', b' ').decode('utf-8', errors='ignore')
                        
                        if 'vllm' in cmdline or 'api_server' in cmdline:
                            os.kill(int(pid), signal.SIGKILL)
                            time.sleep(0.5)
                    except:
                        pass
                except:
                    pass
        
        log(f"✅ Порт {port} освобожден", "ok")
        return True
        
    except Exception as e:
        log(f"Не удалось освободить порт {port}: {e}", "warning")
        return False
