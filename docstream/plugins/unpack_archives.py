# plugins/unpack_archives.py
import streamlit as st
import zipfile
import shutil
import re
import os
import time
import tempfile
import tarfile
import gzip
import bz2
from datetime import datetime
from pathlib import Path
from .utils import load_token, get_free_gb, log_to_container
from .config import VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR, MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH, RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE, title_name, TMP_DIR
from .manage_files import *
from .file_manager import folder_data, set_sidebar_width, folder_manager, system_path, info_blok, msq_view

def render():
    # === Установка лимита загрузки ===
    if "STREAMLIT_SERVER_MAX_UPLOAD_SIZE" not in os.environ:
        os.environ["STREAMLIT_SERVER_MAX_UPLOAD_SIZE"] = "20000"
    
    # === Глобальные состояния ===
    if "last_uploaded_zip_name" not in st.session_state:
        st.session_state.last_uploaded_zip_name = None
    
    if "auto_switch_to_processing" not in st.session_state:
        st.session_state.auto_switch_to_processing = False
    
    if "upload_in_progress" not in st.session_state:
        st.session_state.upload_in_progress = False
    
    if "uploaded_files_data" not in st.session_state:
        st.session_state.uploaded_files_data = None
    
    # === НОВЫЕ СОСТОЯНИЯ ДЛЯ СБРОСА ===
    if "last_upload_time" not in st.session_state:
        st.session_state.last_upload_time = 0
    
    if "upload_completed" not in st.session_state:
        st.session_state.upload_completed = False
    
    if "reset_uploader" not in st.session_state:
        st.session_state.reset_uploader = False
    
    # === Создание целевой и временной директорий ===
    TARGET_BASE.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    
    title_name("📦 Загрузка ZIP-архивов")
    
    # === Sidebar ===
    free_gb = get_free_gb(TARGET_BASE)
    with st.sidebar:
        st.markdown("---")
        st.info(f"📊 Свободно места: **{free_gb:.1f} GB**")
        
        # === КНОПКА СБРОСА СОСТОЯНИЯ ===
        if st.button("🔄 Сбросить состояние загрузчика", use_container_width=True, key="reset_uploader_btn"):
            # Сбрасываем все состояния, связанные с загрузкой
            st.session_state.upload_in_progress = False
            st.session_state.uploaded_files_data = None
            st.session_state.auto_switch_to_processing = False
            st.session_state.upload_completed = False
            st.session_state.reset_uploader = True
            st.session_state.last_upload_time = 0
            st.success("✅ Состояние загрузчика сброшено")
            st.rerun()
        
        with st.expander("Логи", expanded=True):
            log_container = st.empty()
            log_lines = []
            
            def log(msg: str, level="info"):
                icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅"}.get(level, "🔹")
                line = f"{icon} [{datetime.now():%H:%M:%S}] {msg}"
                log_lines.append(line)
                display = log_lines[-200:]
                log_container.markdown(f'<div class="log-container">{"<br>".join(display)}</div>', unsafe_allow_html=True)
    
    # === Автоматический переход на шаг 2 ===
    if st.session_state.auto_switch_to_processing:
        time.sleep(1)
        st.markdown("""
        <meta http-equiv="refresh" content="0; url=/">
        <div style="text-align: center; padding: 50px;">
            <h2>✅ Распаковка завершена!</h2>
            <p>Перенаправление в DataLab...</p>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # === Если идет загрузка, показываем статус ===
    if st.session_state.upload_in_progress:
        st.info("⏳ Загрузка завершена. Начинаю распаковку...")
        
        # Сохраняем файлы и распаковываем
        try:
            result = save_and_extract_files(st.session_state.uploaded_files_data, log)
            
            # Сохраняем результат в сессию для отображения
            st.session_state.last_extraction_result = result
            st.session_state.upload_completed = True
            
            # Запускаем автоматический переход
            st.session_state.auto_switch_to_processing = True
            st.session_state.upload_in_progress = False
            st.session_state.uploaded_files_data = None
            
            st.rerun()
        except Exception as e:
            st.error(f"❌ Ошибка: {str(e)}")
            # Сбрасываем состояние при ошибке
            st.session_state.upload_in_progress = False
            st.session_state.uploaded_files_data = None
            st.session_state.upload_completed = False
    
    # === ПРОВЕРКА НА ЗАВИСШЕЕ СОСТОЯНИЕ ===
    # Если прошло больше 5 минут с последней загрузки, а состояние все еще "в процессе"
    current_time = time.time()
    if (st.session_state.upload_in_progress and 
        st.session_state.last_upload_time > 0 and 
        current_time - st.session_state.last_upload_time > 300):  # 5 минут таймаут
        st.error("⚠️ Обнаружено зависшее состояние загрузки. Сброс...")
        st.session_state.upload_in_progress = False
        st.session_state.uploaded_files_data = None
        st.session_state.upload_completed = False
        st.session_state.auto_switch_to_processing = False
        st.rerun()
    
    # === СБРОС СОСТОЯНИЯ ПОСЛЕ УСПЕШНОЙ ЗАГРУЗКИ ===
    if st.session_state.upload_completed:
        # Показываем сообщение об успешной загрузке
        # st.success("✅ Архив успешно загружен и распакован!")
        # st.info("🔄 Готов к новой загрузке. Выберите новый архив для загрузки.")
        
        # Сбрасываем флаг после отображения
        st.session_state.upload_completed = False
    
    st.warning("Для загрузки данных в DataLab, необходимо папки, размером более 100 Мб разбить на многотомные ZIP-архивы (по 100 Мб) и выбрать для загрузки или перенести в зону Drag & Drop все части одновременно.")
    
    # === СБРОС ФАЙЛОВОГО ЗАГРУЗЧИКА ===
    # Используем уникальный key для file_uploader, который меняется при сбросе
    uploader_key = "volume_uploader"
    if st.session_state.reset_uploader:
        # Добавляем timestamp к ключу, чтобы принудительно сбросить загрузчик
        uploader_key = f"volume_uploader_{int(time.time())}"
        st.session_state.reset_uploader = False
    
    # === Основной интерфейс - только загрузчик ===
    volume_files = st.file_uploader(
        "Выберите ВСЕ части архива (автоматическая распаковка после загрузки)",
        type=[],
        accept_multiple_files=True,
        key=uploader_key,
        help="Загрузите все части (.zip, .z01, .z02, ...)"
    )
    
    st.warning("В процессе загрузки архива не покидайте и не обновляйте данную страницу, дождитесь уведомления о завершении.")
    
    # Если файлы загружены, начинаем обработку АВТОМАТИЧЕСКИ
    if volume_files and len(volume_files) > 0:
        # Проверяем, что это не повторная загрузка тех же файлов
        current_files_names = sorted([f.name for f in volume_files])
        last_files_names = st.session_state.get('last_uploaded_files_names', [])
        
        if current_files_names != last_files_names:
            # Сохраняем данные файлов
            st.session_state.uploaded_files_data = volume_files
            st.session_state.upload_in_progress = True
            st.session_state.last_upload_time = time.time()
            st.session_state.last_uploaded_files_names = current_files_names
            st.rerun()
        else:
            st.info("⏳ Файлы уже загружаются...")
    
    # === КНОПКА ДЛЯ ПРИНУДИТЕЛЬНОГО СБРОСА (если что-то пошло не так) ===
#     with st.expander("🛠️ Дополнительные настройки", expanded=False):
#         if st.button("🧹 Очистить временные файлы", use_container_width=True):
#             try:
#                 # Очищаем временную папку
#                 count = 0
#                 for item in TMP_DIR.glob("*"):
#                     if item.is_dir():
#                         shutil.rmtree(item, ignore_errors=True)
#                         count += 1
#                     else:
#                         item.unlink()
#                         count += 1
#                 st.success(f"✅ Очищено {count} временных файлов/папок")
                
#                 # Сбрасываем состояние
#                 st.session_state.upload_in_progress = False
#                 st.session_state.uploaded_files_data = None
#                 st.session_state.auto_switch_to_processing = False
#                 st.session_state.upload_completed = False
#                 st.session_state.reset_uploader = True
#                 st.rerun()
#             except Exception as e:
#                 st.error(f"❌ Ошибка очистки: {e}")

def save_and_extract_files(uploaded_files, log_func):
    """Сохраняет файлы и распаковывает их"""
    start_time = time.time()

    # === ОЧИСТКА СТАРЫХ ВРЕМЕННЫХ ФАЙЛОВ ===
    try:
        # Очищаем все папки в TMP_DIR, которые старше 1 часа
        current_time = time.time()
        cleaned_count = 0
        for item in TMP_DIR.glob("*"):
            if item.is_dir():
                # Проверяем время создания/изменения папки
                try:
                    mtime = item.stat().st_mtime
                    # Если папка старше 1 часа (3600 секунд)
                    if current_time - mtime > 3600:
                        shutil.rmtree(item, ignore_errors=True)
                        cleaned_count += 1
                        log_func(f"🧹 Удалена старая временная папка: {item.name}")
                except:
                    # Если не можем получить время, удаляем на всякий случай
                    shutil.rmtree(item, ignore_errors=True)
                    cleaned_count += 1
            elif item.is_file():
                # Удаляем старые временные файлы
                try:
                    mtime = item.stat().st_mtime
                    if current_time - mtime > 3600:
                        item.unlink()
                        cleaned_count += 1
                        log_func(f"🧹 Удален старый временный файл: {item.name}")
                except:
                    item.unlink()
                    cleaned_count += 1
        
        if cleaned_count > 0:
            log_func(f"🧹 Очищено {cleaned_count} старых временных элементов")
    except Exception as e:
        log_func(f"⚠️ Ошибка при очистке временной папки: {e}")
    
    
    # Создаем временную папку в TMP_DIR
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_parts_dir = TMP_DIR / f"archive_parts_{timestamp}"
    temp_parts_dir.mkdir(parents=True, exist_ok=True)
    
    log_func(f"📁 Временная папка для частей: {temp_parts_dir}")
    
    # Сохраняем все части
    saved_paths = []
    for i, vf in enumerate(uploaded_files):
        temp_path = temp_parts_dir / vf.name
        with open(temp_path, 'wb') as f:
            f.write(vf.getbuffer())
        saved_paths.append(temp_path)
        log_func(f"💾 Сохранена часть {i+1}: {vf.name} ({vf.size/(1024*1024):.1f} MB)")
    
    # Определяем имя архива
    archive_name = determine_archive_name(uploaded_files[0].name)
    
    # Создаем папку для распаковки
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(archive_name).stem).strip(" ._")
    target_dir = TARGET_BASE / f"{safe_stem}_{timestamp}"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    log_func(f"📂 Папка для распаковки: {target_dir.name}")
    
    # === Прогресс-бар: Основная распаковка ===
    progress_text = "📦 Распаковка архива..."
    progress_bar = st.progress(0, text=progress_text)
    
    # Пробуем распаковать
    try:
        extracted_files = try_extract_archive(saved_paths, target_dir, log_func)
        progress_bar.progress(50, text=f"📦 Распаковано: {extracted_files} файлов")
        
        # Рекурсивная распаковка вложенных архивов
        log_func("🔍 Рекурсивная распаковка вложенных архивов...")
        nested_count = extract_nested_archives_recursive(target_dir, log_func)
        
        if nested_count > 0:
            log_func(f"✅ Распаковано вложенных архивов: {nested_count}")
        
        progress_bar.progress(80, text="🧹 Очистка временных файлов...")
        
        # Подсчет результатов
        total_files = count_files_recursive(target_dir)
        total_size = get_folder_size_recursive(target_dir) / (1024**3)
        proc_time = time.time() - start_time
        
        log_func(f"🎉 Архив успешно распакован!")
        log_func(f"📊 Итоги: {total_files} файлов, {total_size:.2f} ГБ")
        
        # === УДАЛЯЕМ ВРЕМЕННЫЕ ФАЙЛЫ ПОСЛЕ УСПЕШНОЙ РАСПАКОВКИ ===
        try:
            shutil.rmtree(temp_parts_dir)
            log_func(f"🗑️ Временные файлы удалены: {temp_parts_dir}")
        except Exception as e:
            log_func(f"⚠️ Не удалось удалить временные файлы: {e}")
        
        progress_bar.progress(100, text="✅ Готово!")
        time.sleep(0.5)
        progress_bar.empty()
        
        return {
            'archive_name': archive_name,
            'folder_name': target_dir.name,
            'folder_path': str(target_dir),
            'file_count': total_files,
            'size_gb': total_size,
            'processing_time': proc_time
        }
    
    except Exception as e:
        # В случае ошибки пытаемся удалить временные файлы
        try:
            shutil.rmtree(temp_parts_dir, ignore_errors=True)
        except:
            pass
        progress_bar.empty()
        raise e

def determine_archive_name(first_part_name):
    """Определяет имя итогового архива"""
    name = first_part_name
    name = re.sub(r'\.(z\d{2}|\d{3}|part\d+)$', '', name, flags=re.IGNORECASE)
    if not name.lower().endswith('.zip'):
        name += '.zip'
    return name

def try_extract_archive(volume_paths, target_dir, log_func):
    """Пробует распаковать архив с использованием нескольких методов"""
    # Сортируем части
    volume_paths.sort(key=lambda x: get_part_order(x.name))
    
    # Метод 1: Использовать patool для многотомных архивов
    try:
        import patoolib
        log_func("🔧 Пробую patoolib...")
        
        # Берем первый том (обычно .z01 или .zip)
        first_volume = volume_paths[0]
        patoolib.extract_archive(str(first_volume), outdir=str(target_dir))
        log_func("✅ Успешно распаковано через patoolib")
        return count_files_recursive(target_dir)
    except Exception as e1:
        log_func(f"⚠️ patoolib не сработал: {e1}")
    
    # Метод 2: Объединить и распаковать (исправленный)
    try:
        return method_merge_and_extract(volume_paths, target_dir, log_func)
    except Exception as e2:
        log_func(f"⚠️ Метод объединения не сработал: {e2}")
    
    # Метод 3: Распаковать каждую часть отдельно
    try:
        return method_extract_separately(volume_paths, target_dir, log_func)
    except Exception as e3:
        log_func(f"❌ Все методы не сработали: {e3}")
        raise Exception(f"Не удалось распаковать архив: {e3}")

def get_part_order(filename):
    """Правильная сортировка томов: .z01 < .z02 < ... < .zip"""
    name_lower = filename.lower()
    
    # .zip — ВСЕГДА последний том
    if name_lower.endswith('.zip'):
        return 9999
    
    # .z01, .z02, ... .z99
    match = re.search(r'\.z(\d{2})$', name_lower)
    if match:
        return int(match.group(1))
    
    # .001, .002, ... (альтернативный формат)
    match = re.search(r'\.(\d{3})$', name_lower)
    if match:
        return int(match.group(1))
    
    # .part001, .part002, ...
    match = re.search(r'part(\d+)', name_lower)
    if match:
        return int(match.group(1))
    
    # По умолчанию — первый том
    return 0


def method_merge_and_extract(volume_paths, target_dir, log_func):
    """Правильное объединение многотомного архива БЕЗ пропуска байтов"""
    # Сортируем: .z01 -> .z02 -> ... -> .zip (последний)
    sorted_volumes = sorted(volume_paths, key=lambda x: get_part_order(x.name))
    
    log_func(f"🔧 Порядок томов: {[p.name for p in sorted_volumes]}")
    
    # Создаем объединенный файл
    merged_path = sorted_volumes[0].parent / f"merged_{int(time.time())}.zip"
    
    log_func("🔄 Объединяю тома БЕЗ пропуска байтов (современный формат)...")
    
    total_bytes = 0
    with open(merged_path, 'wb') as out_f:
        for vol_path in sorted_volumes:
            vol_size = vol_path.stat().st_size
            with open(vol_path, 'rb') as in_f:
                data = in_f.read()
                out_f.write(data)
                total_bytes += len(data)
                log_func(f"➕ {vol_path.name}: {len(data):,} байт")
    
    log_func(f"✅ Общий размер объединенного файла: {total_bytes:,} байт")
    
    # Проверяем валидность ZIP
    if not zipfile.is_zipfile(merged_path):
        log_func("❌ Объединенный файл НЕ является валидным ZIP")
        # Анализируем сигнатуры
        with open(merged_path, 'rb') as f:
            header = f.read(32)
            log_func(f"🔍 Первые 32 байта: {header.hex()}")
            
            # Ищем сигнатуру локального файла
            f.seek(0)
            data = f.read()
            sig_pos = data.find(b'PK\x03\x04')
            
            if sig_pos > 0:
                log_func(f"⚠️ Сигнатура найдена на позиции {sig_pos}, пробую восстановить...")
                with open(merged_path, 'wb') as f2:
                    f2.write(data[sig_pos:])
                if zipfile.is_zipfile(merged_path):
                    log_func("✅ После восстановления архив валиден")
                else:
                    merged_path.unlink()
                    raise Exception("Архив поврежден даже после восстановления")
            else:
                merged_path.unlink()
                raise Exception(f"Сигнатура PK\\003\\004 не найдена. Первые байты: {header.hex()}")
    
    # Распаковка
    log_func("📦 Распаковка...")
    extracted = 0
    invalid_count = 0
    
    try:
        with zipfile.ZipFile(merged_path, 'r') as zf:
            namelist = zf.namelist()
            log_func(f"📋 Всего записей в архиве: {len(namelist)}")
            
            for filename in namelist:
                # Пропускаем директории и системные файлы
                if filename.endswith('/') or '__MACOSX' in filename or filename.startswith('.'):
                    continue
                
                # Защита от path traversal
                if '..' in filename or filename.startswith('/') or filename.startswith('\\'):
                    invalid_count += 1
                    continue
                
                # Очищаем путь
                clean_parts = []
                for part in filename.split('/'):
                    if part.strip():
                        clean = re.sub(r'[<>:"|?*\x00-\x1f]', "_", part).strip('. ')
                        if clean:
                            clean_parts.append(clean)
                
                if not clean_parts:
                    invalid_count += 1
                    continue
                
                target_file = target_dir / Path(*clean_parts)
                target_file.parent.mkdir(parents=True, exist_ok=True)
                
                try:
                    with zf.open(filename) as src, open(target_file, 'wb') as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += 1
                except Exception as e:
                    log_func(f"⚠️ Ошибка извлечения {filename[:50]}: {str(e)[:80]}")
                    invalid_count += 1
    
    except zipfile.BadZipFile as e:
        merged_path.unlink(missing_ok=True)
        raise Exception(f"Поврежденная структура ZIP: {e}. Тома объединены некорректно.")
    
    log_func(f"✅ Успешно извлечено: {extracted} файлов | Пропущено: {invalid_count}")
    
    # Удаляем временный файл
    try:
        merged_path.unlink(missing_ok=True)
    except Exception as e:
        log_func(f"⚠️ Не удалось удалить временный файл: {e}")
    
    if extracted == 0:
        raise Exception("Ни один файл не был извлечен — архив поврежден или пуст")
    
    return extracted


def method_extract_separately(volume_paths, target_dir, log_func):
    """Распаковывает каждую часть отдельно"""
    extracted = 0
    file_counter = {}
    
    for part_path in volume_paths:
        # Пробуем как ZIP
        if zipfile.is_zipfile(part_path):
            with zipfile.ZipFile(part_path, 'r') as zf:
                for filename in zf.namelist():
                    if filename.endswith('/'):
                        continue
                    
                    if '..' in filename or filename.startswith('/'):
                        continue
                    
                    # Создаем уникальное имя файла
                    if filename in file_counter:
                        file_counter[filename] += 1
                        file_stem = Path(filename).stem
                        file_ext = Path(filename).suffix
                        unique_name = f"{file_stem}_{file_counter[filename]}{file_ext}"
                    else:
                        file_counter[filename] = 1
                        unique_name = filename
                    
                    # Очищаем путь
                    dir_parts = filename.split('/')[:-1]
                    clean_dir_parts = []
                    for part in dir_parts:
                        if part:
                            clean = re.sub(r'[<>:"|?*\x00-\x1f]', "_", part).strip().strip(".")
                            if clean:
                                clean_dir_parts.append(clean)
                    
                    if clean_dir_parts:
                        target_file = target_dir / Path(*clean_dir_parts) / unique_name
                    else:
                        target_file = target_dir / unique_name
                    
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    
                    try:
                        with zf.open(filename) as src, open(target_file, 'wb') as dst:
                            shutil.copyfileobj(src, dst)
                        extracted += 1
                    except:
                        pass
    
    return extracted

def extract_nested_archives_recursive(root_path: Path, log_func=None, max_depth: int = 10):
    """Рекурсивная распаковка всех типов архивов"""
    archives_found = 0
    processed_dirs = set()
    
    def process_directory(current_path: Path, depth: int):
        nonlocal archives_found
        
        if depth > max_depth:
            return 0
        
        dir_str = str(current_path)
        if dir_str in processed_dirs:
            return 0
        
        processed_dirs.add(dir_str)
        local_found = 0
        
        items = list(current_path.iterdir())
        for item in items:
            if not item.is_file():
                continue
            
            name_lower = item.name.lower()
            try:
                # ZIP
                if name_lower.endswith('.zip'):
                    extract_dir = current_path / f"{item.stem}_extracted"
                    extract_dir.mkdir(exist_ok=True)
                    
                    with zipfile.ZipFile(item) as zf:
                        for info in zf.infolist():
                            if info.is_dir() or info.filename.startswith("/") or ".." in info.filename:
                                continue
                            
                            target = extract_dir / info.filename
                            target.parent.mkdir(parents=True, exist_ok=True)
                            
                            with zf.open(info) as src, open(target, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                    
                    item.unlink()
                    local_found += 1
                    process_directory(extract_dir, depth + 1)
                
                # TAR/GZ/BZ2
                elif name_lower.endswith(('.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar.xz', '.txz', '.tar')):
                    try:
                        with tarfile.open(item, 'r:*') as tf:
                            tf.extractall(path=current_path, filter='data')
                        item.unlink()
                        local_found += 1
                    except:
                        pass
                
                # GZ
                elif name_lower.endswith('.gz') and not name_lower.endswith('.tar.gz'):
                    try:
                        with gzip.open(item, 'rb') as f_in:
                            out_path = current_path / item.stem
                            with open(out_path, 'wb') as f_out:
                                shutil.copyfileobj(f_in, f_out)
                        item.unlink()
                        local_found += 1
                    except:
                        pass
                
                # BZ2
                elif name_lower.endswith('.bz2') and not name_lower.endswith('.tar.bz2'):
                    try:
                        with bz2.open(item, 'rb') as f_in:
                            out_path = current_path / item.stem
                            with open(out_path, 'wb') as f_out:
                                shutil.copyfileobj(f_in, f_out)
                        item.unlink()
                        local_found += 1
                    except:
                        pass
                
                # MSG
                elif name_lower.endswith('.msg'):
                    try:
                        from extract_msg import Message
                        msg = Message(str(item))
                        msg_dir = current_path / f"{item.stem}_msg"
                        msg_dir.mkdir(exist_ok=True)
                        
                        body = msg.body or msg.htmlBody or ""
                        if body:
                            (msg_dir / "body.txt").write_text(str(body)[:100000], encoding="utf-8", errors="replace")
                        
                        for i, att in enumerate(msg.attachments):
                            try:
                                filename = att.longFilename or att.fileName or f"att_{i}"
                                clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename)
                                att_path = msg_dir / clean_name
                                att_path.parent.mkdir(parents=True, exist_ok=True)
                                att_path.write_bytes(att.data)
                            except:
                                pass
                        
                        item.unlink()
                        local_found += 1
                        process_directory(msg_dir, depth + 1)
                    except:
                        pass
                
                if local_found > 0:
                    archives_found += local_found
                    
            except:
                pass
        
        for item in current_path.iterdir():
            if item.is_dir() and str(item) not in processed_dirs:
                process_directory(item, depth + 1)
        
        return local_found
    
    process_directory(root_path, 0)
    return archives_found

def count_files_recursive(folder_path: Path):
    """Рекурсивный подсчет файлов"""
    count = 0
    for item in folder_path.rglob("*"):
        if item.is_file():
            count += 1
    return count

def get_folder_size_recursive(folder_path: Path):
    """Рекурсивный подсчет размера папки"""
    total = 0
    for item in folder_path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total
