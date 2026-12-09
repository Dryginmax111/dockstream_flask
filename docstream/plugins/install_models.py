# plugins/install_models.py

import os
import json
import subprocess
import shutil
from pathlib import Path
from urllib.parse import quote
from typing import List, Optional
import streamlit as st
import datetime
import time
from .config import VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR, MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH, RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE, CONFIG_PATH, BASE_MODELS_DIR, TMP_DIR, SYSTEM_DIRS, title_name, sidebar_title_name
from .utils import load_token, get_free_gb, log_to_container
from .file_manager import folder_data, set_sidebar_width, folder_manager, system_path, info_blok


def get_custom_model_info(model_path: Path) -> dict:
    """Получает информацию о кастомной модели из папки"""
    try:
        info_file = model_path / "model_info.json"
        if info_file.exists():
            with open(info_file, 'r') as f:
                return json.load(f)
        
        total_size = 0
        for item in model_path.rglob('*'):
            if item.is_file():
                total_size += item.stat().st_size
        
        size_gb = total_size / (1024**3)
        
        return {
            "name": model_path.name,
            "desc": "Пользовательская модель",
            "size_gb": round(size_gb, 1),
            "path": str(model_path)
        }
    except Exception as e:
        return {
            "name": model_path.name,
            "desc": "Пользовательская модель",
            "size_gb": 0,
            "path": str(model_path)
        }


def verify_model_integrity(model_dir: Path, model_name: str = None) -> bool:
    """Проверяет целостность установленной модели (рекурсивно)"""
    if not model_dir.exists():
        return False
    
    # Ищем все поддиректории
    all_files = list(model_dir.rglob("*"))
    if len(all_files) < 5:
        return False
    
    # Получаем список всех файлов рекурсивно
    total_size = 0
    file_count = 0
    for item in model_dir.rglob('*'):
        if item.is_file():
            total_size += item.stat().st_size
            file_count += 1
    
    # Если размер больше 500 МБ и есть файлы - считаем валидной
    size_gb = total_size / (1024**3)
    if size_gb >= 0.5 and file_count >= 5:
        return True
    
    # Специальная проверка для nanonets
    if model_name and "nanonets" in model_name.lower():
        # Проверяем наличие файлов модели в любой подпапке
        for pattern in ["*.bin", "*.pt", "*.pth", "*.onnx", "*.json"]:
            if len(list(model_dir.rglob(pattern))) > 0:
                return True
    
    return False


def get_remote_file_size(url: str, token: str = None) -> Optional[int]:
    """Получает размер удалённого файла через HEAD запрос"""
    try:
        if token:
            # Для URL с токеном
            if "://" in url:
                proto_host, path = url.split("://", 1)
                path_parts = path.split('/')
                encoded_parts = [quote(part, safe='') for part in path_parts]
                encoded_path = '/'.join(encoded_parts)
                full_url = f"{proto_host}://token:{token}@{encoded_path}"
            else:
                path_parts = url.split('/')
                encoded_parts = [quote(part, safe='') for part in path_parts]
                encoded_path = '/'.join(encoded_parts)
                full_url = f"https://token:{token}@{encoded_path}"
            
            cmd = ['curl', '-I', '-L', '--head', '-k', full_url]
        else:
            cmd = ['curl', '-I', '-L', '--head', url]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        for line in result.stdout.split('\n'):
            if 'content-length' in line.lower():
                return int(line.split(':')[1].strip())
    except Exception as e:
        pass
    return None


def download_with_adaptive_retry(url: str, target_dir: Path, token: str,
                                  log_callback=None,
                                  max_attempts: int = None,
                                  timeout_hours: int = 24) -> bool:
    filename = url.split('/')[-1]
    file_path = target_dir / filename
    attempt = 1
    wait_time = 10
    start_time = time.time()
    timeout_seconds = timeout_hours * 3600
    last_error = ""

    def log(msg, level="info"):
        if log_callback:
            log_callback(msg, level)

    while True:
        if time.time() - start_time > timeout_seconds:
            log(f"Таймаут {timeout_hours} ч. Последняя ошибка: {last_error}", "error")
            return False
        if max_attempts and attempt > max_attempts:
            log(f"Превышено число попыток ({max_attempts}). Последняя ошибка: {last_error}", "error")
            return False

        # Без докачки: неполный файл от прошлой попытки удаляем
        if attempt > 1 and file_path.exists():
            try:
                file_path.unlink()
            except OSError:
                pass

        suffix = f" | прошлая ошибка: {last_error[:200]}" if last_error else ""
        log(f"Попытка {attempt}: скачивание {filename}{suffix}",
            "info" if attempt == 1 else "warn")

        # -sS: без таблицы прогресса, в stderr попадает только текст ошибки
        cmd = ['curl', '-L', '--fail', '-sS',
               '--connect-timeout', '30', '--max-time', '7200', '-k',
               '-o', str(file_path)]
        if token:
            cmd += ['-u', f'token:{token}']
        cmd.append(url)

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=7300)
        except subprocess.TimeoutExpired:
            last_error = "таймаут процесса curl"
        except Exception as e:
            last_error = str(e)
        else:
            if res.returncode == 0 and file_path.exists() and file_path.stat().st_size > 0:
                log(f"{filename} скачан ({file_path.stat().st_size / 1024**3:.2f} ГБ)", "ok")
                return True
            last_error = (res.stderr.strip() or res.stdout.strip()
                          or f"curl завершился с кодом {res.returncode}")[:300]
            if "401" in last_error or "403" in last_error:
                log(f"Ошибка авторизации, проверьте токен: {last_error}", "error")
                return False

        time.sleep(wait_time)
        wait_time = min(wait_time + 5, 60)
        attempt += 1


def install_model(name: str, urls: List[str], folder: str, token: str, log_container, progress_bar, 
                  timeout_hours: int = 24) -> bool:
    """Установка модели с адаптивным скачиванием и проверками"""
    target_dir = BASE_MODELS_DIR / folder
    
    # Проверка, установлена ли уже модель
    if target_dir.exists() and verify_model_integrity(target_dir):
        log_container.markdown(f"✅ `{name}` уже установлена и проверена.", unsafe_allow_html=True)
        progress_bar.progress(100, "✅ Уже есть")
        return True
    
    # Если папка существует но некорректная - удаляем для переустановки
    if target_dir.exists():
        log_container.markdown(f"⚠️ Модель `{name}` повреждена, переустановка...", unsafe_allow_html=True)
        try:
            shutil.rmtree(target_dir)
        except:
            pass
    
    tmp = TMP_DIR / name.replace(" ", "_")
    tmp.mkdir(parents=True, exist_ok=True)
    
    log_container.markdown(f"🔧 **Установка: {name}**", unsafe_allow_html=True)
    log_container.markdown(f"📁 Целевая папка: `{target_dir}`", unsafe_allow_html=True)
    log_container.markdown(f"⏱️ Таймаут: {timeout_hours} часов", unsafe_allow_html=True)

    
    # Скачивание всех частей
    downloaded_files = []
    total_parts = len(urls)
    
    # Скачивание всех частей
    downloaded_files = []
    total_parts = len(urls)
    
    for i, url in enumerate(urls, 1):
        filename = url.split('/')[-1]
        
        log_container.markdown(f"---", unsafe_allow_html=True)
        log_container.markdown(f"📥 **Часть {i}/{total_parts}:** {filename}", unsafe_allow_html=True)
        
        # Создаём placeholder для динамических сообщений
        part_log = log_container.empty()
        
        def part_log_callback(msg: str, level: str = "info"):
            icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅"}.get(level, "🔹")
            part_log.markdown(f"{icon} {msg}", unsafe_allow_html=True)
        
        success = download_with_adaptive_retry(
            url, tmp, token,  # <-- передаем token как параметр
            log_callback=part_log_callback,
            max_attempts=None,
            timeout_hours=timeout_hours
        )
        
        # Создаём placeholder для динамических сообщений
        part_log = log_container.empty()
        
        if not success:
            log_container.markdown(f"❌ Не удалось скачать {filename}", unsafe_allow_html=True)
            return False
        
        downloaded_files.append(tmp / filename)
        progress_bar.progress(int(60 * i / total_parts), f"Скачано {i}/{total_parts}")
    
    # Объединение частей (если многотомный архив)
    archive_path = None
    if len(urls) > 1:
        log_container.markdown(f"---", unsafe_allow_html=True)
        log_container.markdown(f"🔗 Объединение {len(urls)} частей архива...", unsafe_allow_html=True)
        joined = tmp / f"{name}_full.zip"
        
        try:
            with open(joined, "wb") as out:
                for part in sorted(tmp.glob("*.zip.*")):
                    with open(part, "rb") as f:
                        out.write(f.read())
            
            archive_path = joined
            archive_size_gb = archive_path.stat().st_size / (1024**3)
            log_container.markdown(f"✅ Архив объединён: {joined.name} ({archive_size_gb:.2f} ГБ)", unsafe_allow_html=True)
            
            if archive_path.stat().st_size == 0:
                log_container.markdown(f"❌ Ошибка: объединённый архив пуст", unsafe_allow_html=True)
                return False
                
        except Exception as e:
            log_container.markdown(f"❌ Ошибка объединения: {str(e)}", unsafe_allow_html=True)
            return False
    else:
        zip_files = list(tmp.glob("*.zip"))
        if not zip_files:
            all_files = list(tmp.glob("*"))
            if all_files:
                archive_path = all_files[0]
            else:
                log_container.markdown("❌ Не найден скачанный файл", unsafe_allow_html=True)
                return False
        else:
            archive_path = zip_files[0]
    
    # Распаковка
    if archive_path:
        log_container.markdown(f"---", unsafe_allow_html=True)
        log_container.markdown(f"📦 Распаковка в `{target_dir}`...", unsafe_allow_html=True)
        progress_bar.progress(70, "Распаковка...")
        
        target_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["UNZIP_DISABLE_ZIPBOMB_DETECTION"] = "True"
        
        try:
            res = subprocess.run(
                ["unzip", "-o", str(archive_path), "-d", str(target_dir)],
                env=env, capture_output=True, text=True, timeout=3600
            )
            
            if res.returncode != 0:
                err = (res.stderr or res.stdout)[:500]
                log_container.markdown(f"❌ Ошибка распаковки: <pre>{err}</pre>", unsafe_allow_html=True)
                return False
            
            log_container.markdown(f"✅ Распаковка завершена", unsafe_allow_html=True)
            
            # Подсчёт распакованных файлов
            extracted_files = list(target_dir.rglob("*"))
            log_container.markdown(f"📁 Распаковано файлов: {len(extracted_files)}", unsafe_allow_html=True)
            
        except subprocess.TimeoutExpired:
            log_container.markdown(f"❌ Таймаут при распаковке", unsafe_allow_html=True)
            return False
        except Exception as e:
            log_container.markdown(f"❌ Ошибка: {str(e)}", unsafe_allow_html=True)
            return False
    
    # Проверка целостности установленной модели
    progress_bar.progress(90, "Проверка целостности...")
    log_container.markdown(f"---", unsafe_allow_html=True)
    log_container.markdown(f"🔍 Проверка целостности модели...", unsafe_allow_html=True)
    
    if verify_model_integrity(target_dir):
        log_container.markdown(f"✅ Модель успешно установлена и проверена!", unsafe_allow_html=True)
    else:
        log_container.markdown(f"⚠️ Внимание: модель установлена, но некоторые файлы могут отсутствовать.", unsafe_allow_html=True)
        log_container.markdown(f"💡 Проверьте папку: `{target_dir}`", unsafe_allow_html=True)
        
        # Показываем структуру папки для диагностики
        files_list = list(target_dir.iterdir())[:15]
        if files_list:
            log_container.markdown(f"📁 Содержимое папки (первые 15 элементов):", unsafe_allow_html=True)
            for f in files_list:
                if f.is_file():
                    size_mb = f.stat().st_size / (1024**2)
                    log_container.markdown(f"  • 📄 {f.name} ({size_mb:.1f} MB)", unsafe_allow_html=True)
                else:
                    subfiles = len(list(f.rglob("*"))) if f.is_dir() else 0
                    log_container.markdown(f"  • 📁 {f.name}/ ({subfiles} файлов)", unsafe_allow_html=True)
    
    # Очистка временных файлов
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        log_container.markdown(f"🧹 Временные файлы удалены", unsafe_allow_html=True)
    except Exception as e:
        log_container.markdown(f"⚠️ Ошибка очистки: {str(e)[:100]}", unsafe_allow_html=True)
    
    progress_bar.progress(100, "✅ Готово!")
    return True


def render():
    # === Настройки ===
    
    # === Настройки ===
    
    # Создаём директории
    for d in [BASE_MODELS_DIR, TMP_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    
    # === Загрузка токена ===
    TOKEN = load_token()  # используем существующую функцию из utils
    
    if not TOKEN:
        # Пробуем явный путь
        alt_token_path = Path("/home/datalab/nfs/Backlog/12_05TRY/docstream/config/installer_config.json") 
        if alt_token_path.exists():
            try:
                with open(alt_token_path, 'r') as f:
                    config = json.load(f)
                    TOKEN = config.get("token", "").strip()
            except:
                pass
    
    if not TOKEN:
        st.error("❌ Токен не указан! Установка моделей невозможна.")
        st.info(f"Пожалуйста, укажите токен в файле: /home/datalab/nfs/Dos_stream_project/config/installer_config.json")
        st.stop()
    
    # Далее остальной код render()...

    
    # === Стандартные модели ===
    STANDARD_MODELS = {
        "Qwen": {
            "desc": "multilingual LLM от Alibaba Cloud для извлечения сущностей из документов. Поддержка контекста до 128K.",
            "archive_gb": 21.8,
            "extracted_gb": 28.1,
            "urls": [
                'https://sberosc.ca.sbrf.ru/repo/hosted_v1/hosted/ModelsDS/88cf8b43-f059-4c84-9a89-41fc25700717/Qwen_Qwen-14B.zip.001',
                'https://sberosc.ca.sbrf.ru/repo/hosted_v1/hosted/ModelsDS/fdcb2af2-40d0-41b6-8dec-759ffa2cb991/Qwen_Qwen-14B.zip.002',
                'https://sberosc.ca.sbrf.ru/repo/hosted_v1/hosted/ModelsDS/5ab52bcb-abb2-4906-914c-260c3ce42331/Qwen_Qwen-14B.zip.003',
                'https://sberosc.ca.sbrf.ru/repo/hosted_v1/hosted/ModelsDS/0405ed97-6178-41d8-8cf7-1dd3ab31664e/Qwen_Qwen-14B.zip.004',
                'https://sberosc.ca.sbrf.ru/repo/hosted_v1/hosted/ModelsDS/ae043bd8-02af-47c8-b58a-c1d3a0c10417/Qwen_Qwen-14B.zip.005',
            ],
            "folder": "Qwen",
        },
        "nanonets": {
            "desc": "Специализированная OCR-модель для распознавания текста в документах.",
            "archive_gb": 5.6,
            "extracted_gb": 7.2,
            "urls": [
                'https://sberosc.ca.sbrf.ru/repo/hosted_v1/hosted/ModelsDS/eab28bb6-2cb9-4de6-9067-3e47468053a7/nanonets:Nanonets-OCR2-3B.zip'
            ],
            "folder": "nanonets",
        }
    }
    
    log_container = st.empty()
    log_lines = []
    
    log_container = st.empty()
    log_lines = []
    
    def log(msg: str, level="info"):
        icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅"}.get(level, "🔹")
        line = f"{icon} [{datetime.datetime.now():%H:%M:%S}] {msg}"
        log_lines.append(line)
        display = log_lines[-200:]
        log_container.markdown(f'<div class="log-container">{"<br>".join(display)}</div>', unsafe_allow_html=True)
    
    def is_installed(folder: str) -> bool:
        model_dir = BASE_MODELS_DIR / folder
        return model_dir.exists() and verify_model_integrity(model_dir)
    
    def get_free_gb(path: Path) -> float:
        try:
            s = os.statvfs(path)
            return (s.f_frsize * s.f_bavail) / (1024**3)
        except:
            return 0.0
    
    # Стили
    st.markdown("""
    <style>
    .main { background: #000; color: #e0e0e0; }
    .model-card {
        background: rgba(30, 30, 30, 0.8);
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
        border: 1px solid #333;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .log-container {
        background: #0a0a0a;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 12px;
        max-height: 400px;
        overflow-y: auto;
        font-family: monospace;
        font-size: 14px;
        white-space: pre-wrap;
    }
    .model-card.installed { border-left: 4px solid #22c55e; background: rgba(20, 40, 20, 0.6); }
    .model-card.not-installed { border-left: 4px solid #444; }
    .model-title { font-size: 18px; font-weight: bold; margin-bottom: 8px; }
    .model-desc { font-size: 14px; color: #aaa; margin: 6px 0; line-height: 1.4; }
    .model-meta { font-size: 13px; color: #777; }
    .toggle-label { font-size: 14px; margin-top: 6px; }
    .custom-model-card {
        background: rgba(40, 40, 40, 0.9);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border: 1px solid #4a4a4a;
        transition: transform 0.2s;
    }
    .custom-model-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.3);
        border-color: #6a6a6a;
    }
    .model-path {
        font-size: 12px;
        color: #888;
        font-family: monospace;
        margin-top: 8px;
        padding: 4px;
        background: #222;
        border-radius: 4px;
    }
    .status-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
    }
    .status-ok { background: #22c55e20; color: #22c55e; border: 1px solid #22c55e; }
    .status-bad { background: #ef444420; color: #ef4444; border: 1px solid #ef4444; }
    </style>
    """, unsafe_allow_html=True)
    
    # === Streamlit UI ===
    title_name("🧠 Установка языковых моделей")
    
    # Создаем директории
    for d in [BASE_MODELS_DIR, TMP_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    
    # === Сайдбар ===
    with st.sidebar:
        info_blok(MODELS_DIR)
        sidebar_title_name('📦 Установленные LM-модели')
        
        try:
            installed_models = sorted([
                d.name for d in BASE_MODELS_DIR.iterdir()
                if d.is_dir() and d.name not in SYSTEM_DIRS
            ])
            
            for name in installed_models:
                model_dir = BASE_MODELS_DIR / name
                is_valid = verify_model_integrity(model_dir)
                status = "✅" if is_valid else "⚠️"
                st.sidebar.markdown(f"{status} `{name}`")
            
            if not installed_models:
                st.warning("⚠️ Для работы необходимо установить языковую модель")
            else:
                invalid_models = [d.name for d in BASE_MODELS_DIR.iterdir() 
                                 if d.is_dir() and d.name not in SYSTEM_DIRS 
                                 and not verify_model_integrity(d)]
                if invalid_models:
                    st.warning(f"⚠️ Поврежденные модели: {', '.join(invalid_models)}")
            
            st.markdown("---")
        except:
            st.sidebar.info("Пусто")
        
        system_path()
    
    # === УПРАВЛЕНИЕ УДАЛЕНИЕМ ===
    with st.expander("🧹 Управление моделями", expanded=False):
        if "confirm_delete_model" in st.session_state:
            name = st.session_state.confirm_delete_model
            st.warning(f"❓ Удалить `{name}`?")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("✅ Да", key="confirm_yes", use_container_width=True):
                    try:
                        target_dir = BASE_MODELS_DIR / name
                        if target_dir.exists():
                            shutil.rmtree(target_dir)
                            st.success(f"🗑️ `{name}` удалена")
                        else:
                            st.warning("Папка не найдена")
                    except Exception as e:
                        st.error(f"❌ {e}")
                    finally:
                        del st.session_state["confirm_delete_model"]
                    st.rerun()
            
            with col2:
                if st.button("❌ Нет", key="confirm_no", use_container_width=True):
                    del st.session_state["confirm_delete_model"]
                    st.rerun()
        
        # Список установленных моделей
        all_models = [d for d in BASE_MODELS_DIR.iterdir() 
                     if d.is_dir() and d.name not in SYSTEM_DIRS]
        
        if all_models:
            for model_dir in all_models:
                name = model_dir.name
                is_valid = verify_model_integrity(model_dir)
                
                col_text, col_btn = st.columns([4, 1])
                with col_text:
                    status_icon = "✅" if is_valid else "⚠️"
                    status_text = "(OK)" if is_valid else "(Повреждена)"
                    st.markdown(f"""
                    <div style="
                        background: rgba(59, 130, 246, 0.15);
                        border-left: 4px solid {'#22c55e' if is_valid else '#ef4444'};
                        color: #FFD700;
                        padding: 15px;
                        border-radius: 8px;
                        margin: 15px 0;
                    ">{status_icon} {name} {status_text}</div>
                    """, unsafe_allow_html=True)
                
                with col_btn:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("🗑️ Удалить", key=f"del_{name}", use_container_width=True):
                        st.session_state["confirm_delete_model"] = name
                        st.rerun()
        else:
            st.info("📥 Модели не установлены")
    
    # === Стандартные модели ===
    st.markdown("### 📦 Стандартные модели")
    
    col1, col2 = st.columns(2)
    qwen_selected = False
    nanonets_selected = False
    
    with col1:
        cfg = STANDARD_MODELS["Qwen"]
        installed_qwen = is_installed("Qwen")
        
        st.markdown(f'''
        <div class="model-card {'installed' if installed_qwen else 'not-installed'}">
            <div class="model-title">Qwen3-14B</div>
            <div class="model-desc">{cfg["desc"]}</div>
            <div class="model-meta">
                📦 {cfg["archive_gb"]} ГБ → 📁 {cfg["extracted_gb"]} ГБ<br>
                {'✅ Установлена' if installed_qwen else '⏳ Не установлена'}
            </div>
        </div>
        ''', unsafe_allow_html=True)
        
        if not installed_qwen:
            qwen_selected = st.toggle("Установить", key="qwen")
        else:
            st.info("Модель уже установлена и проверена")
    
    with col2:
        cfg = STANDARD_MODELS["nanonets"]
        installed_nanonets = is_installed("nanonets")
        
        st.markdown(f'''
        <div class="model-card {'installed' if installed_nanonets else 'not-installed'}">
            <div class="model-title">Nanonets-OCR2-3B</div>
            <div class="model-desc">{cfg["desc"]}</div>
            <div class="model-meta">
                📦 {cfg["archive_gb"]} ГБ → 📁 {cfg["extracted_gb"]} ГБ<br>
                {'✅ Установлена' if installed_nanonets else '⏳ Не установлена'}
            </div>
        </div>
        ''', unsafe_allow_html=True)
        
        if not installed_nanonets:
            nanonets_selected = st.toggle("Установить", key="nanonets")
        else:
            st.info("Модель уже установлена и проверена")
    
    # === Кастомные модели ===
    st.markdown("---")
    st.markdown("### 📦 Установленные кастомные модели")
    
    try:
        all_installed = [
            d for d in BASE_MODELS_DIR.iterdir() 
            if d.is_dir() and d.name not in SYSTEM_DIRS
        ]
        
        standard_names = {"Qwen", "nanonets"}
        custom_installed = [d for d in all_installed if d.name not in standard_names]
        
        if custom_installed:
            for i in range(0, len(custom_installed), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    idx = i + j
                    if idx < len(custom_installed):
                        model_path = custom_installed[idx]
                        model_info = get_custom_model_info(model_path)
                        is_valid = verify_model_integrity(model_path)
                        
                        with col:
                            icon = "📦"
                            name_lower = model_path.name.lower()
                            if "ocr" in name_lower:
                                icon = "🔍"
                            elif "bert" in name_lower:
                                icon = "🤖"
                            elif "gpt" in name_lower:
                                icon = "🧠"
                            elif "llama" in name_lower:
                                icon = "🦙"
                            elif "qwen" in name_lower:
                                icon = "🐉"
                            
                            status_badge = '<span class="status-badge status-ok">✓ OK</span>' if is_valid else '<span class="status-badge status-bad">⚠ Повреждена</span>'
                            
                            st.markdown(f'''
                            <div class="model-card installed">
                                <div class="model-title">{icon} {model_path.name} {status_badge}</div>
                                <div class="model-desc">{model_info["desc"]}</div>
                                <div class="model-meta">
                                    💾 {model_info["size_gb"]} ГБ<br>
                                    <span class="model-path">{model_path}</span>
                                </div>
                            </div>
                            ''', unsafe_allow_html=True)
        else:
            st.info("📭 Нет установленных кастомных моделей")
            
    except Exception as e:
        st.error(f"Ошибка при загрузке кастомных моделей: {e}")
    
    # === Пользовательские модели ===
    st.markdown("---")
    with st.expander("🔧 Установка пользовательских моделей", expanded=False):
        if "custom" not in st.session_state:
            st.session_state.custom = [{"name": "", "urls": ""}]
        
        valid_custom = []
        
        for i, m in enumerate(st.session_state.custom[:]):
            c1, c2, c3 = st.columns([2, 7, 1])
            
            with c1:
                name = st.text_input(
                    "Название папки", 
                    m["name"], 
                    help="Укажите имя папки для модели",
                    key=f"n_{i}",
                    placeholder="my_model"
                )
            
            with c2:
                urls = st.text_area(
                    "Ссылки (по одной на строку)",
                    m["urls"],
                    height=150, 
                    key=f"u_{i}",
                    placeholder="https://.../file.zip\nhttps://.../file.zip.001"
                )
            
            with c3:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🗑️", use_container_width=True, key=f"del_{i}"):
                    st.session_state.custom.pop(i)
                    st.rerun()
            
            st.session_state.custom[i] = {"name": name.strip(), "urls": urls.strip()}
            
            if name.strip() and urls.strip():
                url_list = [u.strip() for u in urls.strip().splitlines() if u.strip()]
                valid_custom.append({"name": name.strip(), "urls": url_list})
        
        if st.button("➕ Добавить модель", use_container_width=True):
            st.session_state.custom.append({"name": "", "urls": ""})
        
        st.markdown("---")
    
    # === Настройки установки ===
    with st.expander("⚙️ Настройки установки", expanded=False):
        timeout_hours = st.slider(
            "Максимальное время ожидания для одного файла (часы)",
            min_value=1,
            max_value=72,
            value=24,
            step=1,
            help="При достижении этого времени скачивание файла будет прервано"
        )
        
        st.info("💡 Модели будут скачиваться с бесконечными попытками до успешного завершения. При проблемах с wget автоматически переключится на curl.")
    
    # === Подготовка задач ===
    selected_jobs = []
    
    if qwen_selected:
        cfg = STANDARD_MODELS["Qwen"]
        selected_jobs.append({
            "name": "Qwen",
            "urls": cfg["urls"],
            "target_subdir": "Qwen",
            "needed_gb": cfg["archive_gb"] + cfg["extracted_gb"],
        })
    
    if nanonets_selected:
        cfg = STANDARD_MODELS["nanonets"]
        selected_jobs.append({
            "name": "NanoNets",
            "urls": cfg["urls"],
            "target_subdir": "nanonets",
            "needed_gb": cfg["archive_gb"] + cfg["extracted_gb"],
        })
    
    for m in valid_custom:
        selected_jobs.append({
            "name": m["name"],
            "urls": m["urls"],
            "target_subdir": m["name"],
            "needed_gb": 10.0,  # Примерное значение, можно уточнить
        })
    
    # Проверка места
    total_needed_gb = sum(j["needed_gb"] for j in selected_jobs)
    free_space = get_free_gb(BASE_MODELS_DIR)
    has_enough_space = free_space >= total_needed_gb
    
    if selected_jobs:
        st.info(f"📦 Требуется места: {total_needed_gb:.1f} ГБ | Свободно: {free_space:.1f} ГБ | {'✅ Достаточно' if has_enough_space else '❌ Недостаточно'}")
        if not has_enough_space:
            st.warning(f"⚠️ Не хватает {total_needed_gb - free_space:.1f} ГБ свободного места! Освободите место или установите модели по отдельности.")
        st.markdown("---")
    
    # === Кнопка установки ===
    install_button = st.button(
        "🚀 Начать установку", 
        type="primary",
        use_container_width=True, 
        disabled=not (selected_jobs and TOKEN and has_enough_space)
    )
    
    if install_button:
        if not TOKEN:
            st.error("❌ Не указан токен доступа! Укажите токен в файле конфигурации.")
        elif not has_enough_space:
            st.error(f"❌ Недостаточно места на диске! Требуется {total_needed_gb:.1f} ГБ, свободно {free_space:.1f} ГБ.")
        else:
            pbars, logs = {}, {}
            
            st.info(f"🔄 Будет установлено {len(selected_jobs)} моделей")
            st.info(f"⏱️ Таймаут на файл: {timeout_hours} часов")
            st.warning("⚠️ Внимание: процесс может занять продолжительное время. Не закрывайте страницу и не обновляйте её!")
            
            for job in selected_jobs:
                st.markdown(f"### 📦 {job['name']}")
                st.markdown(f"📁 Целевая папка: `{job['target_subdir']}`")
                st.markdown(f"📦 Количество частей: {len(job['urls'])}")
                pbars[job["name"]] = st.progress(0, text="Подготовка...")
                logs[job["name"]] = st.empty()
                st.markdown("---")
            
            success_count = 0
            failed_models = []
            
            for idx, job in enumerate(selected_jobs, 1):
                st.markdown(f"## 🔄 Установка {idx}/{len(selected_jobs)}: {job['name']}")
                
                ok = install_model(
                    job["name"],
                    job["urls"],
                    job["target_subdir"],
                    TOKEN,  # <-- добавить эту строку (передача токена)
                    logs[job["name"]],
                   pbars[job["name"]],
                    timeout_hours=timeout_hours
                )
                
                if ok:
                    success_count += 1
                    st.success(f"✅ {job['name']} успешно установлена и проверена!")
                else:
                    failed_models.append(job["name"])
                    st.error(f"❌ {job['name']} не установлена. Проверьте логи выше для деталей.")
                
                st.markdown("---")
            
            # Итоговый отчет
            st.markdown("## 📊 Результат установки")
            st.markdown(f"**Установлено:** {success_count} из {len(selected_jobs)} моделей")
            
            if success_count == len(selected_jobs):
                st.balloons()
                st.success(f"✅ ВСЕ МОДЕЛИ УСПЕШНО УСТАНОВЛЕНЫ!")
                st.markdown(f"**Установленные модели:** {', '.join(j['name'] for j in selected_jobs)}")
                st.info("💡 Теперь вы можете использовать эти модели в своих задачах.")
            else:
                st.warning(f"⚠️ Частичная установка: {success_count} из {len(selected_jobs)}")
                if failed_models:
                    st.error(f"❌ Не установлены: {', '.join(failed_models)}")
                    st.info("💡 Рекомендации:")
                    st.markdown("""
                    1. Проверьте соединение с интернетом
                    2. Убедитесь, что токен доступа корректен
                    3. Проверьте свободное место на диске
                    4. Попробуйте установить проблемные модели по отдельности
                    5. Увеличьте таймаут в настройках, если файлы очень большие
                    """)
            
            # Кнопка обновления страницы после установки
            if st.button("🔄 Обновить страницу", use_container_width=True):
                st.rerun()
    
    # === Лог ===
    st.markdown("---")
    st.markdown("### 📝 Журнал операций")
    final_log_container = st.empty()
    
    if "log_lines" not in st.session_state:
        st.session_state.log_lines = []
    
    def final_log(msg: str, level="info"):
        icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅"}.get(level, "🔹")
        line = f"{icon} [{datetime.datetime.now():%H:%M:%S}] {msg}"
        st.session_state.log_lines.append(line)
        display_lines = st.session_state.log_lines[-200:]
        final_log_container.markdown(f'<div class="log-container">{"<br>".join(display_lines)}</div>', unsafe_allow_html=True)
    
    # Инициализация лога, если пусто
    if not st.session_state.log_lines:
        final_log("Ожидание действий...", "info")
    else:
        display_lines = st.session_state.log_lines[-200:]
        final_log_container.markdown(f'<div class="log-container">{"<br>".join(display_lines)}</div>', unsafe_allow_html=True)
    
    # Кнопка очистки лога
    if st.button("🗑️ Очистить лог", use_container_width=True):
        st.session_state.log_lines = []
        final_log("Лог очищен", "info")
        st.rerun()
