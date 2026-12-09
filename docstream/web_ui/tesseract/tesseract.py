import os
import subprocess
from pathlib import Path
from typing import Tuple, List, Optional
import pandas as pd
import streamlit as st
import fitz  # PyMuPDF
# import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import pyarrow.feather as feather
from datetime import datetime
import traceback
import uuid
import re

from plugins.file_manager import folder_data, set_sidebar_width, folder_manager, system_path, info_blok

from plugins.config import VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR, MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH, RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE, PROCESSING_CONFIG, title_name, sidebar_title_name

# Константы
TESSERACT_DATA_DIR = os.path.expanduser("./web_ui/tesseract/tessdata/")

BASE_INPUT_DIR = SCANS_BASE_PATH # Path("/home/datalab/nfs/vllmrc/web_ui/in")
OUTPUT_DIR = DATA_DIR # Path("/home/datalab/nfs/vllmrc/web_ui/out")
FEATHER_OUTPUT = OUTPUT_DIR / "ocr_results.feather"
SUPPORTED_EXTENSIONS = {'.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp'}

def ensure_data_dir():
    """Создание папки data если не существует."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

def generate_feather_filename() -> Path:
    """Генерация уникального имени для feather файла."""
    ensure_data_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    return DATA_DIR / f"ocr_results_{timestamp}_{unique_id}.feather"

def preprocess_text(text: str) -> str:
    """
    Предобработка текста перед сохранением:
    - Удаление полностью пустых строк
    - Обработка опасных/проблемных символов
    - Нормализация пробелов
    """
    if not text or not isinstance(text, str):
        return ""
    
    # 1. Замена проблемных символов на безопасные аналоги
    dangerous_chars = {
        '\u0000': '',  # null символ
        '\ufffd': '?',  # заменяющий символ Unicode
        '\u200b': '',  # нулевой ширины пробел
        '\u200c': '',  # нулевой ширины несоединитель
        '\u200d': '',  # нулевой ширины соединитель
        '\u200e': '',  # слева-направо маркер
        '\u200f': '',  # справа-налево маркер
        '\u202a': '',  # слева-направо внедрение
        '\u202b': '',  # справа-налево внедрение
        '\u202c': '',  # pop directional formatting
        '\u202d': '',  # слева-направо override
        '\u202e': '',  # справа-налево override
        '\u2066': '',  # слева-направо изоляция
        '\u2067': '',  # справа-налево изоляция
        '\u2068': '',  # first strong изоляция
        '\u2069': '',  # pop directional изоляция
        '\ufeff': '',  # zero width no-break space (BOM)
        '\r\n': '\n',  # нормализация CRLF -> LF
        '\r': '\n',    # нормализация CR -> LF
    }
    
    for bad_char, good_char in dangerous_chars.items():
        text = text.replace(bad_char, good_char)
    
    # 2. Удаление управляющих символов (кроме \n и \t)
    text = ''.join(char for char in text if char == '\n' or char == '\t' or ord(char) >= 32 or char in '\r')
    
    # 3. Удаление полностью пустых строк
    lines = text.split('\n')
    non_empty_lines = []
    
    for line in lines:
        # Проверяем, есть ли в строке какие-либо печатные символы
        if line and any(c.isprintable() and not c.isspace() for c in line):
            # Оставляем строку, если в ней есть непробельные символы
            non_empty_lines.append(line.rstrip())  # убираем trailing пробелы
        elif line and line.strip():
            # Строка содержит только пробелы - заменяем на пустую
            non_empty_lines.append('')
        # Полностью пустые строки пропускаем
    
    # 4. Нормализация множественных пустых строк (максимум 2 подряд)
    result_lines = []
    empty_count = 0
    
    for line in non_empty_lines:
        if not line:  # пустая строка после обработки
            empty_count += 1
            if empty_count <= 2:  # оставляем максимум 2 пустых строки подряд
                result_lines.append('')
        else:
            empty_count = 0
            result_lines.append(line)
    
    # 5. Очистка от множественных пробелов
    cleaned_lines = []
    for line in result_lines:
        if line:
            # Заменяем множественные пробелы на один
            cleaned_line = re.sub(r' +', ' ', line)
            # Заменяем множественные табуляции на один пробел
            cleaned_line = re.sub(r'\t+', ' ', cleaned_line)
            # Убираем пробелы в начале и конце строки
            cleaned_line = cleaned_line.strip()
            cleaned_lines.append(cleaned_line)
        else:
            cleaned_lines.append('')
    
    # 6. Финальная очистка от непечатных символов
    final_lines = []
    for line in cleaned_lines:
        if line:
            # Оставляем только печатные символы, цифры, буквы и базовую пунктуацию
            cleaned = ''.join(char for char in line if char.isprintable() or char in '\n\t')
            final_lines.append(cleaned)
        else:
            final_lines.append('')
    
    # 7. Склеиваем обратно, убирая пустые строки в начале и конце
    text = '\n'.join(final_lines).strip('\n')
    
    return text

# def tesseract_single_image(img_bytes: bytes, lang: str = "rus") -> str:
#     """OCR одного изображения из bytes."""
#     try:
#         # Sharpen + binary threshold
#         pil_image = Image.open(io.BytesIO(img_bytes))
#         sharp_enhancer = ImageEnhance.Sharpness(pil_image)
#         sharpened = sharp_enhancer.enhance(2.0)
        
#         opencv_image = cv2.cvtColor(np.array(sharpened), cv2.COLOR_RGB2BGR)
#         gray = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2GRAY)
#         _, binary_image = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY)
        
#         # Tesseract stdin → stdout
#         cmd = ['tesseract', 'stdin', 'stdout', '-l', lang, '--tessdata-dir', TESSERACT_DATA_DIR]
#         result = subprocess.run(cmd,
#                                input=cv2.imencode('.png', binary_image)[1].tobytes(),
#                                capture_output=True, text=False)
        
#         if result.returncode == 0:
#             raw_text = result.stdout.decode('utf-8').strip()
#             # Применяем предобработку к тексту
#             return preprocess_text(raw_text)
#         else:
#             st.error(f"Ошибка Tesseract: {result.stderr.decode()}")
#             return ""
#     except Exception as e:
#         st.error(f"Ошибка при OCR изображения: {str(e)}")
#         return ""
def tesseract_single_image(img_bytes: bytes, lang: str = "rus") -> str:
    """OCR одного изображения из bytes."""
    try:
        # Открываем изображение
        pil_image = Image.open(io.BytesIO(img_bytes))
        
        # Увеличиваем резкость
        sharp_enhancer = ImageEnhance.Sharpness(pil_image)
        sharpened = sharp_enhancer.enhance(2.0)
        
        # Конвертируем в оттенки серого (вместо cv2.cvtColor)
        gray = sharpened.convert('L')
        
        # Бинаризация: применяем порог 210 (вместо cv2.threshold)
        # Создаем новое изображение, где пиксели >210 становятся белыми (255), иначе черными (0)
        binary_image = gray.point(lambda p: 255 if p > 210 else 0, '1')
        
        # Сохраняем в PNG в памяти
        img_byte_arr = io.BytesIO()
        binary_image.save(img_byte_arr, format='PNG')
        
        # Tesseract stdin → stdout
        cmd = ['tesseract', 'stdin', 'stdout', '-l', lang, 
               '--tessdata-dir', TESSERACT_DATA_DIR]
        
        result = subprocess.run(cmd, 
                               input=img_byte_arr.getvalue(),
                               capture_output=True, 
                               text=False)
        
        if result.returncode == 0:
            raw_text = result.stdout.decode('utf-8').strip()
            return preprocess_text(raw_text)
        else:
            st.error(f"Ошибка Tesseract: {result.stderr.decode()}")
            return ""
            
    except Exception as e:
        st.error(f"Ошибка при OCR изображения: {str(e)}")
        return ""

def process_pdf(pdf_path: Path, lang: str = "rus") -> Tuple[str, Optional[str]]:
    """Обработка PDF файла. Возвращает только текст и ошибку."""
    try:
        doc = fitz.open(pdf_path)
        
        texts = []
        zoom = 300 / 72  # 300 dpi
        matrix = fitz.Matrix(zoom, zoom)
        
        for page_num, page in enumerate(doc):
            pix = page.get_pixmap(matrix=matrix)
            text = tesseract_single_image(pix.tobytes("png"), lang)
            if text:  # Добавляем только если есть текст после предобработки
                texts.append(f"--- СТРАНИЦА {page_num + 1} ---\n{text}")
            
        doc.close()
        
        full_text = "\n\n".join(texts)
        # Дополнительная предобработка всего текста PDF
        return preprocess_text(full_text), None
    except Exception as e:
        error_msg = f"Ошибка обработки PDF {pdf_path}: {str(e)}\n{traceback.format_exc()}"
        return "", error_msg

def process_image(image_path: Path, lang: str = "rus") -> Tuple[str, Optional[str]]:
    """Обработка изображения. Возвращает только текст и ошибку."""
    try:
        pil_image = Image.open(image_path)
        img_bytes = io.BytesIO()
        pil_image.save(img_bytes, format='PNG')
        
        full_text = tesseract_single_image(img_bytes.getvalue(), lang)
        return full_text, None
    except Exception as e:
        error_msg = f"Ошибка обработки изображения {image_path}: {str(e)}\n{traceback.format_exc()}"
        return "", error_msg

def get_top_level_folders(base_path: Path) -> List[str]:
    """Получение списка верхнеуровневых папок."""
    if not base_path.exists():
        return []
    
    folders = []
    for item in base_path.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            folders.append(item.name)
    return sorted(folders)

def scan_files_in_folder(folder_path: Path) -> List[Path]:
    """Рекурсивный поиск всех поддерживаемых файлов в папке."""
    files = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(folder_path.rglob(f"*{ext}"))
    return sorted(files)

def load_latest_results() -> Optional[pd.DataFrame]:
    """Загрузка последних результатов из папки data."""
    ensure_data_dir()
    feather_files = list(DATA_DIR.glob("*.feather"))
    
    if not feather_files:
        return None
    
    # Берем самый новый файл по дате в имени
    latest_file = max(feather_files, key=lambda x: x.stat().st_mtime)
    
    try:
        return pd.read_feather(latest_file)
    except Exception as e:
        st.warning(f"Не удалось загрузить последние результаты: {e}")
        return None

def save_results_to_feather(df: pd.DataFrame) -> Path:
    """Сохранение результатов в новый feather файл с уникальным именем."""
    ensure_data_dir()
    output_path = generate_feather_filename()
    feather.write_feather(df, output_path)
    return output_path

def process_files(file_paths: List[Path], lang: str, progress_bar, status_text) -> pd.DataFrame:
    """Обработка списка файлов и создание DataFrame."""
    results = []
    
    for i, file_path in enumerate(file_paths):
        status_text.text(f"Обработка {i+1}/{len(file_paths)}: {file_path.name}")
        
        # Определяем тип файла и обрабатываем
        if file_path.suffix.lower() == '.pdf':
            content, error = process_pdf(file_path, lang)
        else:
            content, error = process_image(file_path, lang)
        
        # Создаем запись для DataFrame
        result = {
            # Основное поле с извлеченным текстом (уже предобработанным)
            'content': content,
            
            # Информация о файле
            'file_name': file_path.name,
            'file_path': str(file_path),
            'relative_path': str(file_path.relative_to(BASE_INPUT_DIR)) if file_path.is_relative_to(BASE_INPUT_DIR) else str(file_path),
            'file_size': file_path.stat().st_size,
            'file_type': file_path.suffix.lower(),
            'document_type': 'СКАН',
            'file_extension': file_path.suffix.lower(),
            
            # Метаданные обработки
            'processing_id': str(uuid.uuid4())[:8],
            'processing_date': datetime.now().isoformat(),
            'processing_timestamp': datetime.now().timestamp(),
            'language': lang,
            
            # Статус и ошибки
            'error': error,
            'status': 'success' if not error else 'error',
            'error_message': error if error else None,
            
            # Статистика контента (после предобработки)
            'content_length': len(content) if content else 0,
            # 'word_count': len(content.split()) if content else 0,
            'line_count': len(content.split('\n')) if content else 0,
            'non_empty_lines': len([l for l in content.split('\n') if l.strip()]) if content else 0,
            
            # Дополнительная информация
            'source_folder': str(file_path.parent),
            'parent_folder': file_path.parent.name
        }
        
        results.append(result)
        progress_bar.progress((i + 1) / len(file_paths))
    
    return pd.DataFrame(results)

def display_dataframe_info(df: pd.DataFrame):
    """Отображение информации о DataFrame."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Всего файлов", len(df))
    with col2:
        print(1)
        # success_count = len(df[df['status'] == 'success'])
        # st.metric("Успешно", success_count)
    with col3:
        print(2)
        # error_count = len(df[df['status'] == 'error'])
        # st.metric("Ошибок", error_count)
    with col4:
        total_chars = df['content_length'].sum()
        st.metric("Всего символов", f"{total_chars:,}")

def main():
    
    st.set_page_config(page_title="OCR обработка файлов", layout="wide")
    
    title_name("📄 Обработка сканированных документов")
    # st.title("📄 Система OCR обработки файлов")
    st.markdown("---")
    
    # Боковая панель с настройками
    with st.sidebar:
        info_blok(BASE_PATH)
        
        sidebar_title_name('TESSERACT')
        
        # st.header("⚙️ Настройки")
        
        # Выбор языка OCR
        lang = st.selectbox(
            "Язык OCR",
            options=["rus", "eng", "rus+eng"],
            index=0,
            help="Выберите язык для распознавания текста"
        )
        
        st.markdown("---")
        
        # Выбор верхнеуровневой папки
        # st.header("📁 Выбор папки")
        top_folders = get_top_level_folders(BASE_INPUT_DIR)
        
        if not top_folders:
            st.warning(f"Папки не найдены в {BASE_INPUT_DIR}")
            selected_folder = None
        else:
            selected_folder = st.selectbox(
                "Выберите папку верхнего уровня",
                options=top_folders,
                help="Выберите папку для обработки файлов"
            )
        
        st.markdown("---")
        
        # Кнопки управления
        # st.header("🎮 Управление")
        scan_button = st.button("🔍 Сканировать файлы", use_container_width=True)
        process_button = st.button("🚀 Начать обработку", type="primary", use_container_width=True)
        refresh_results = st.button("🔄 Обновить результаты", use_container_width=True)
        
        st.markdown("---")
        
        # Информация о данных
        st.header("💾 Хранилище данных")
        st.info(f"Результаты сохраняются в:\n`{DATA_DIR}`")
        
        # Список сохраненных файлов
        feather_files = list(DATA_DIR.glob("*.feather"))
        if feather_files:
            st.caption(f"📊 {len(feather_files)} файлов feather в папке data")
    
    # Основная область
    # col1, col2 = st.columns([1, 1])
    
    # with col1:
    # st.header("📋 Список файлов")
    # with st.expander("📋 Список файлов", expanded=False):
    if selected_folder and scan_button:
        folder_path = BASE_INPUT_DIR / selected_folder
        files = scan_files_in_folder(folder_path)

        if files:
            with st.expander("📋 Список файлов", expanded=True):
                st.session_state['scanned_files'] = files
                st.success(f"Найдено {len(files)} файлов")
                # Отображаем список файлов
                file_data = []
                for f in files:
                    rel_path = f.relative_to(BASE_INPUT_DIR)
                    file_data.append({
                        "Файл": str(rel_path),
                        "Тип": f.suffix,
                        "Размер (КБ)": round(f.stat().st_size / 1024, 1)
                    })

                st.dataframe(pd.DataFrame(file_data), use_container_width=True, height=400)
        else:
            st.warning("Поддерживаемые файлы не найдены")

    elif 'scanned_files' in st.session_state:
        files = st.session_state['scanned_files']
        st.info(f"📂 Отсканировано {len(files)} файлов, готовых к обработке")
    
    # with col2:
    # st.header("📊 Результирующий DataFrame")
    with st.expander("📊 Результирующий DataFrame", expanded=False):
        if refresh_results or 'current_results' not in st.session_state:
            latest_df = load_latest_results()
            if latest_df is not None:
                st.session_state['current_results'] = latest_df

                # Отображаем информацию
                display_dataframe_info(latest_df)

                # Показываем DataFrame (без поля content для компактности)
                # display_cols = ['file_name', 'status', 'content_length', 'word_count', 'line_count', 'processing_date']
                # display_cols = ['file_name', 'status', 'content_length', 'line_count', 'processing_date']
                # st.dataframe(latest_df[display_cols], use_container_width=True, height=300)
                st.dataframe(latest_df.head(100), use_container_width=True, height=300)
                # Информация о сохраненном файле
                st.caption(f"✅ Загружено {len(latest_df)} записей из папки data")
            else:
                st.info("Результаты не найдены. Начните обработку для создания результатов.")

        elif 'current_results' in st.session_state:
            df = st.session_state['current_results']
            display_dataframe_info(df)

            # display_cols = ['file_name', 'status', 'content_length', 'word_count', 'line_count', 'processing_date']
            # display_cols = ['file_name', 'status', 'content_length', 'line_count', 'processing_date']
            # st.dataframe(df[display_cols], use_container_width=True, height=300)
            st.dataframe(df.head(100), use_container_width=True, height=300)
    # Обработка файлов
    if process_button and selected_folder and 'scanned_files' in st.session_state:
        files = st.session_state['scanned_files']

        if files:
            st.markdown("---")
            st.header("🔄 Обработка файлов")

            # Прогресс бар
            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                # Обрабатываем файлы
                new_results_df = process_files(files, lang, progress_bar, status_text)

                # Сохраняем в новый feather файл
                saved_path = save_results_to_feather(new_results_df)
                st.session_state['current_results'] = new_results_df

                status_text.text("✅ Обработка завершена!")

                # Показываем результаты
                st.success(f"✅ Успешно обработано {len(new_results_df)} файлов")
                st.info(f"💾 Результаты сохранены в: `{saved_path}`")

                # Отображаем статистику
                display_dataframe_info(new_results_df)

                # Предпросмотр содержимого для первого файла
                with st.expander("🔍 Предпросмотр первого файла (после предобработки)"):
                    if not new_results_df.empty and new_results_df.iloc[0]['content']:
                        st.text(new_results_df.iloc[0]['content'][:1000] + "...")

                        # Показываем статистику предобработки
                        st.caption(f"Строк всего: {new_results_df.iloc[0]['line_count']}, Непустых строк: {new_results_df.iloc[0]['non_empty_lines']}")

                # Показываем ошибки если есть
                errors_df = new_results_df[new_results_df['status'] == 'error']
                if not errors_df.empty:
                    with st.expander("⚠️ Просмотр ошибок"):
                        st.dataframe(errors_df[['file_name', 'error_message']])

                # Кнопка скачивания
                csv = new_results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Скачать текущие результаты в CSV",
                    csv,
                    f"ocr_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    "text/csv",
                    key='download-csv'
                )

            except Exception as e:
                st.error(f"Ошибка при обработке: {str(e)}")
                st.code(traceback.format_exc())
        else:
            st.warning("Пожалуйста, сначала отсканируйте файлы")

    elif process_button and not selected_folder:
        st.warning("Пожалуйста, выберите папку")

    elif process_button and 'scanned_files' not in st.session_state:
        st.warning("Пожалуйста, сначала отсканируйте файлы")

    # Просмотр всех сохраненных файлов
    with st.expander("📚 Просмотр всех сохраненных feather файлов"):
        feather_files = list(DATA_DIR.glob("*.feather"))
        if feather_files:
            file_info = []
            for f in sorted(feather_files, key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    df_size = len(pd.read_feather(f))
                except:
                    df_size = "N/A"
                file_info.append({
                    "Имя файла": f.name,
                    "Размер (КБ)": round(f.stat().st_size / 1024, 1),
                    "Изменен": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "Записей": df_size
                })
            st.dataframe(pd.DataFrame(file_info), use_container_width=True)
        else:
            st.info("Feather файлы не найдены в папке data")

if __name__ == "__main__":
    main()