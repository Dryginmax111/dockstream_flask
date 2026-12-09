import streamlit as st
import os
try:
    import pandas as pd
except ImportError:
    st.warning("⚠️ pandas не установлен в окружении Python")
    log("⚠️ pandas не установлен в окружении Python", "warning")
# import pyarrow.feather as feather
import time
from datetime import datetime
try: 
    import plotly.express as px
except ImportError:
    st.warning("⚠️ plotly.express не установлен в окружении Python")
    log("⚠️ plotly.express не установлен в окружении Python", "warning")

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import io
try:    
    import numpy as np
    # from numpy import *
except ImportError:
    st.warning("⚠️ numpy не установлен в окружении Python")
    log("⚠️ numpy не установлен в окружении Python", "warning")  
import pyarrow.feather as feather
import zipfile
import shutil
import warnings
warnings.filterwarnings('ignore')
import traceback
from typing import List, Dict, Optional
# Импорты для обработки разных форматов

try:
    import docx
    from docx import Document
    # st.warning('ok')
except ImportError:
    st.warning("⚠️ docx не установлен в окружении Python")
    log("⚠️ docx не установлен в окружении Python", "warning")

import xlrd # для старых .xls файлов
import openpyxl # для .xlsx файлов
import chardet
import fitz # PyMuPDF для PDF файлов
from streamlit_option_menu import option_menu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
from pptx import Presentation
import extract_msg
from openpyxl import Workbook 
import base64
import asyncio
import subprocess
from bs4 import BeautifulSoup, Tag

from .config import VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR, MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH, RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE, title_name, sidebar_title_name

from .file_manager import folder_data, set_sidebar_width, folder_manager, system_path, info_blok, msq_view

from .test import render as zhopa
# from .unpack_archives import render as render_unpack

   
def render():
    st.set_page_config(
        page_title="📁 Обработка документов",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items=None
    )
    
    # Кастомные стили
    st.markdown("""
    <style>
    
    /* Glassmorphism Utility Class */
    .glass-card {
        background: var(--glass-bg);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--glass-border);
        border-radius: 24px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        position: relative;
        overflow: hidden;
    }

    /* Header */
    .header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
    }

    .app-title {
        font-size: 32px;
        font-weight: 700;
        letter-spacing: -0.5px;
        display: flex;
        align-items: center;
        gap: 10px;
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
    .file-row {
        display: flex; align-items: center; gap: 12px;
        padding: 8px 0;
        border-bottom: 1px solid #222;
    }
    .file-name { font-weight: 500; }
    .file-size { color: #777; font-size: 13px; }
    .file-date { color: #555; font-size: 12px; }
    .delete-btn { background: #dc2626; color: white; border: none;
    padding: 4px 10px; border-radius: 4px; cursor: pointer; }
    .delete-btn:hover { background: #b91c1c; }
    .checkbox-label { display: flex; align-items: center; gap: 6px; }
    </style>
    """, unsafe_allow_html=True)
    
    main()

def log(msg: str, level="info"):
    log_container = st.empty()
    log_lines = []
    icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅"}.get(level, "🔹")
    line = f"{icon} [{datetime.now():%H:%M:%S}] {msg}"
    log_lines.append(line)
    display = log_lines[-200:]
    log_container.markdown(f'<div class="log-container">{"<br>".join(display)}</div>', 
                          unsafe_allow_html=True)

def init_session_state():
    defaults = {
        'processing': False,
        'logs': [],
        'results': None,
        'stats': {},
        'current_progress': 0,
        'current_file': '',
        'selected_folder': '',
        'processing_complete': False,
        'processing_start_time': None,
        'supported_extensions': ['.pdf', '.doc', '.docx', '.txt', 
                                '.xlsx', '.xls', '.csv', '.pptx', '.ppt', 
                                '.msg', '.jpg', '.jpeg', '.png', '.xlsb'],
        'base_folder': BASE_PATH,
        'available_folders': [],
        'last_saved_path': None,
        'scans_copied': False,
        'scans_count': 0,
        'search_results': None,
        'search_query': '',
        'search_type': 'any',
        'excluded_folders': ['.ipynb_checkpoints', '.git', '.svn', '.hg', '__pycache__',
                            '.idea', '.vscode', 'node_modules', '.DS_Store', 'Thumbs.db']
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def get_available_folders(force_refresh=False):
    """Получение списка доступных папок с кэшированием"""
    try:
        # Проверяем кэш
        cache_key = 'available_folders_cache'
        cache_time_key = 'available_folders_cache_time'
        
        if (not force_refresh and 
            cache_key in st.session_state and 
            cache_time_key in st.session_state):
            
            # Проверяем актуальность кэша (5 минут)
            if time.time() - st.session_state[cache_time_key] < 300:
                return st.session_state[cache_key]
        
        base_path = st.session_state.base_folder
        if not os.path.exists(base_path):
            print(f"❌ Базовая папка не существует: {base_path}")
            return []
        
        all_items = os.listdir(base_path)
        valid_folders = []
        
        # Собираем информацию о времени изменения папок
        folder_info = []
        for item in all_items:
            full_path = os.path.join(base_path, item)
            if not os.path.isdir(full_path):
                continue
            if item == '.ipynb_checkpoints' or item.startswith('.'):
                continue
            
            try:
                # Получаем время последнего изменения
                mtime = os.path.getmtime(full_path)
                folder_info.append({
                    'name': item,
                    'path': full_path,
                    'mtime': mtime,
                })
            except:
                folder_info.append({'name': item, 'path': full_path, 'mtime': 0})
        
        # Сортируем по времени изменения (новые первыми)
        folder_info.sort(key=lambda x: x['mtime'], reverse=True)
        valid_folders = [item['name'] for item in folder_info]
        
        # Сохраняем в кэш
        st.session_state[cache_key] = valid_folders
        st.session_state[cache_time_key] = time.time()
        
        print(f"✅ Найдено папок: {len(valid_folders)}")
        return valid_folders
        
    except Exception as e:
        print(f"❌ Ошибка при получении папок: {e}")
        return []


def add_log(message, level="info", details=None):
    timestamp = datetime.now().strftime("%H:%M:%S")
    log_entry = {
        "timestamp": timestamp,
        "message": message,
        "level": level,
        "details": details
    }
    st.session_state.logs.append(log_entry)
    if len(st.session_state.logs) > 1000:
        st.session_state.logs = st.session_state.logs[-1000:]
    
    colors = {
        "info": "#2196F3",
        "success": "#4CAF50",
        "warning": "#FF9800",
        "error": "#F44336"
    }
    color = colors.get(level, "#2196F3")
    print(f"[{timestamp}] [{level.upper()}] {message}")


def _darken_color(color, factor=0.7):
    """Затемнить цвет для градиента"""
    try:
        if color.startswith('#'):
            color = color.lstrip('#')
            if len(color) == 6:
                r, g, b = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
            else:
                return color
        else:
            color_dict = {
                '#FF6B6B': (255, 107, 107),
                '#4ECDC4': (78, 205, 196),
                '#45B7D1': (69, 183, 209),
                '#96CEB4': (150, 206, 180),
                '#7E57C2': (126, 87, 194),
                '#9575CD': (149, 117, 205),
                '#26C6DA': (38, 198, 218),
                '#BDBDBD': (189, 189, 189)
            }
            if color in color_dict:
                r, g, b = color_dict[color]
            else:
                return '#BDBDBD'
        
        r = int(r * factor)
        g = int(g * factor)
        b = int(b * factor)
        
        r = max(0, min(255, r))
        g = max(0, min(255, g))
        b = max(0, min(255, b))
        
        return f'#{r:02x}{g:02x}{b:02x}'
    except Exception:
        return '#BDBDBD'

def get_file_type_badge(file_extension):
    color_map = {
        '.pdf': '#FF6B6B',
        '.doc': '#4ECDC4',
        '.docx': '#45B7D1',
        '.txt': '#96CEB4',
        '.xlsx': '#7E57C2',
        '.xls': '#9575CD',
        '.csv': '#26C6DA',
        '.pptx': '#FF9800',
        '.ppt': '#FF5722',
        '.msg': '#9C27B0',
        '.jpg': '#4CAF50',
        '.jpeg': '#4CAF50',
        '.png': '#4CAF50',
        '.xlsb': '#607D8B'
    }
    color = color_map.get(file_extension.lower(), '#BDBDBD')
    dark_color = _darken_color(color)
    # Используем только расширение файла для бейджа, это безопасно
    badge_text = file_extension.upper()
    return f'<span class="file-badge" style="background: linear-gradient(135deg, {color} 0%, {dark_color} 100%); color: white;">{badge_text}</span>'

def sanitize_key(text):
    """Очистка текста для использования в качестве ключа Streamlit или HTML ID"""
    if not text:
        return "empty"
    
    # Заменяем все не-буквенно-цифровые символы на подчеркивания
    sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', text)
    # Убедимся, что ключ не слишком длинный
    if len(sanitized) > 50:
        sanitized = sanitized[:50]
    # Убедимся, что ключ начинается с буквы или подчеркивания
    if sanitized and not (sanitized[0].isalpha() or sanitized[0] == '_'):
        sanitized = '_' + sanitized
    
    return sanitized


def clean_text_for_excel(text):
    """
    Очищает текст от недопустимых символов для Excel.
    Excel не поддерживает символы с кодами 0x00-0x08, 0x0B-0x0C, 0x0E-0x1F
    """
    if not isinstance(text, str):
        return text
    
    # Удаляем управляющие символы, которые не поддерживаются в Excel
    # Оставляем табуляцию (0x09), перевод строки (0x0A), возврат каретки (0x0D)
    cleaned = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    
    # Заменяем множественные пробелы на один (опционально)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    
    return cleaned.strip()

def clean_dataframe_for_excel(df):
    """
    Очищает все строковые колонки DataFrame от недопустимых символов
    """
    df_clean = df.copy()
    
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':  # Только для строковых колонок
            try:
                df_clean[col] = df_clean[col].apply(
                    lambda x: clean_text_for_excel(x) if isinstance(x, str) else x
                )
            except Exception as e:
                print(f"Ошибка очистки колонки {col}: {e}")
    
    return df_clean

def read_pdf_file(file_path):
    """Чтение PDF файлов с использованием PyMuPDF (fitz)"""
    try:
        content = ""
        with fitz.open(file_path) as doc:
            page_count = len(doc)
            for page_num in range(page_count):
                page = doc[page_num]
                text = page.get_text()
                if text:
                    text = re.sub(r'\s+', ' ', text).strip()
                    content += text + "\n\n"
        if not content.strip():
            content = f"[СКАНИРОВАННЫЙ PDF. Путь: {file_path}]"
        return content, page_count
    except Exception as e:
        add_log(f"Ошибка чтения PDF файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0

def read_doc_file(file_path):
    """Чтение старых DOC файлов с использованием textract или fallback методов"""
    try:
        content = ""
        file_name = os.path.basename(file_path)
        
        # Метод 1: Пробуем использовать textract (если установлен)
        try:
            import textract
            content = textract.process(file_path).decode('utf-8', errors='ignore')
            content = re.sub(r'\s+', ' ', content).strip()
            
            if content and len(content) > 5000000:
                # Проверяем, что это осмысленный текст
                russian_words = re.findall(r'[а-яА-ЯёЁ]{3,}', content)
                if len(russian_words) > 3:
                    add_log(f"Успешно извлечен текст из DOC через textract", "success", 
                           {"file": file_name, "length": len(content)})
                    return content, 1
        except ImportError:
            add_log("textract не установлен, пробуем другие методы", "info", {"file": file_name})
        except Exception as e:
            add_log(f"Ошибка textract: {str(e)}", "warning", {"file": file_name})
        
        # Метод 2: Используем olefile для извлечения текста из OLE контейнера
        try:
            import olefile
            
            if olefile.isOleFile(file_path):
                ole = olefile.OleFileIO(file_path)
                
                # Пытаемся найти основной текстовый поток
                stream_names = []
                for stream_name in ole.listdir():
                    stream_names.append('/'.join(stream_name))
                
                # Сортируем по вероятности содержания текста
                priority_streams = ['WordDocument', 'CONTENTS', '0Table', '1Table', 'Data']
                
                for stream_pattern in priority_streams:
                    for stream_name in stream_names:
                        if stream_pattern in stream_name:
                            try:
                                stream_data = ole.openstream(stream_name.split('/')).read()
                                
                                # Пробуем разные кодировки
                                encodings = ['utf-8', 'windows-1251', 'cp1251', 'koi8-r', 'iso-8859-5']
                                
                                for encoding in encodings:
                                    try:
                                        decoded = stream_data.decode(encoding, errors='ignore')
                                        if len(decoded) > 100:
                                            # Удаляем управляющие символы
                                            clean_text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', ' ', decoded)
                                            clean_text = re.sub(r'\s+', ' ', clean_text).strip()
                                            
                                            if len(clean_text) > 50:
                                                # Проверяем наличие русских слов
                                                russian_words = re.findall(r'[а-яА-ЯёЁ]{3,}', clean_text)
                                                if len(russian_words) > 3:
                                                    content = clean_text
                                                    add_log(f"Извлечен текст из OLE потока {stream_name}", "success", 
                                                           {"file": file_name, "stream": stream_name})
                                                    ole.close()
                                                    return content, 1
                                    except:
                                        continue
                            except:
                                continue
                
                ole.close()
        except ImportError:
            add_log("olefile не установлен", "info", {"file": file_name})
        except Exception as e:
            add_log(f"Ошибка olefile: {str(e)}", "warning", {"file": file_name})
        
        # Метод 3: Используем subprocess для вызова antiword или catdoc
        try:
            # Пробуем antiword
            result = subprocess.run(['which', 'antiword'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                cmd = ['antiword', '-m', 'UTF-8', file_path]
                result = subprocess.run(cmd, capture_output=True, text=True, 
                                      encoding='utf-8', errors='ignore')
                if result.returncode == 0 and result.stdout.strip():
                    content = result.stdout.strip()
                    if len(content) > 50:
                        add_log(f"Успешно извлечен текст из DOC через antiword", "success", 
                               {"file": file_name, "length": len(content)})
                        return content, 1
        except (subprocess.SubprocessError, FileNotFoundError):
            pass
        
        # Метод 4: Простое бинарное чтение с эвристиками
        with open(file_path, 'rb') as f:
            data = f.read()
        
        # Эвристика: ищем последовательности печатных символов
        # Увеличиваем окно поиска для лучшего захвата текста
        text_pattern = rb'[\x20-\x7E\xA0-\xFF]{20,}'
        matches = re.findall(text_pattern, data)
        
        if matches:
            all_text = []
            encodings = ['windows-1251', 'cp1251', 'koi8-r', 'iso-8859-5', 'utf-8']
            
            for match in matches:
                for encoding in encodings:
                    try:
                        decoded = match.decode(encoding, errors='ignore')
                        # Фильтруем слишком шумные результаты
                        if (len(decoded.strip()) > 20 and 
                            not all(c.isdigit() for c in decoded.strip())):
                            all_text.append(decoded.strip())
                            break
                    except:
                        continue
            
            if all_text:
                content = ' '.join(all_text)
                content = re.sub(r'\s+', ' ', content).strip()
                
                if len(content) > 50:
                    add_log(f"Извлечен текст через бинарный анализ", "success", 
                           {"file": file_name, "length": len(content)})
                    return content, 1
        
        # Метод 5: Fallback - возвращаем информацию о файле
        if not content:
            content = f"[DOC ФАЙЛ - НЕ УДАЛОСЬ ИЗВЛЕЧЬ ТЕКСТ] Имя: {file_name}, Размер: {os.path.getsize(file_path)} байт"
            add_log(f"Не удалось извлечь текст из DOC файла", "warning", {"file": file_name})
            return content, 1
        
        return content, 1
        
    except Exception as e:
        add_log(f"Критическая ошибка чтения DOC файла", "error", 
               {"file": os.path.basename(file_path), "error": str(e)})
        return "[ОШИБКА ЧТЕНИЯ DOC]", 1
    
# Дополнительная функция для улучшения обработки текста
def clean_extracted_text(text):
    """Очистка извлеченного текста от артефактов"""
    if not text:
        return ""
    
    # Удаляем некорректные символы
    # Сохраняем кириллицу, латиницу, цифры, пробелы и основные знаки пунктуации
    cleaned = re.sub(r'[^\u0400-\u04FF\u0041-\u005A\u0061-\u007A\u0030-\u0039'
                     r'\s.,!?;:()\[\]{}\-+"\'@#$%^&*_+=<>/\\|~`]', ' ', text)
    
    # Заменяем множественные пробелы на один
    cleaned = re.sub(r'\s+', ' ', cleaned)
    
    # Удаляем одиночные символы, окруженные пробелами (кроме некоторых)
    cleaned = re.sub(r' \w ', ' ', cleaned)
    
    # Удаляем пробелы в начале и конце
    cleaned = cleaned.strip()
    
    return cleaned

def read_docx_file(file_path):
    """Чтение DOCX файлов"""
    import re
    try:
        # Используем более надежный метод для чтения DOCX
        content = ""
        # st.info("начало")
        try:
            # Первый способ: используем python-docx
            doc = Document(file_path)
            # Читаем параграфы
            for paragraph in doc.paragraphs:
                if paragraph.text and paragraph.text.strip():
                    content += paragraph.text.strip() + "\n"
            # Читаем таблицы
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text and cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        content += " | ".join(row_text) + "\n"
            # st.info("конец")
        except Exception as e:
            add_log(f"Первый способ DOCX не сработал", "warning", {"file": os.path.basename(file_path), "error": str(e)})
            # Второй способ: пытаемся извлечь текст как XML
            try:
                import zipfile
                import xml.etree.ElementTree as ET
                # DOCX это ZIP архив
                with zipfile.ZipFile(file_path) as docx:
                    # st.warning("я не могу")
                    # Читаем основной файл с текстом
                    xml_content = docx.read('word/document.xml').decode('utf-8')
                    # Упрощенный парсинг XML
                    # Удаляем XML теги, оставляя текст
                    text = re.sub(r'<[^>]+>', ' ', xml_content)
                    text = re.sub(r'\s+', ' ', text)
                    # st.info(text)
                    content = text.strip()
                    # st.info(content)
            except Exception as e2:
                add_log(f"Второй способ DOCX не сработал", "warning", {"file": os.path.basename(file_path), "error": str(e2)})
                return "[ОШИБКА ЧТЕНИЯ DOCX]", 1
        content = re.sub(r'\s+', ' ', content).strip()
        
        
        if not content:
            return "[ПУСТОЙ ИЛИ НЕЧИТАЕМЫЙ DOCX]", 1
        else:
            return content, 1
    except Exception as e:
        add_log(f"Ошибка чтения DOCX файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0

def read_excel_file(file_path):
    """Чтение Excel файлов (.xls, .xlsx и .xlsb)"""
    try:
        content = ""
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext in ['.xlsx', '.xlsb']:
            workbook = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
            for sheet_name in workbook.sheetnames[:3]:
                sheet = workbook[sheet_name]
                content += f"=== Лист: {sheet_name} ===\n"
                row_count = 0
                for row in sheet.iter_rows(values_only=True):
                    if row_count >= 1000000:
                        break
                    row_text = []
                    for cell in row:
                        if cell is not None:
                            cell_text = str(cell).strip()
                            if cell_text:
                                row_text.append(cell_text)
                    if row_text:
                        content += " | ".join(row_text) + "\n"
                    row_count += 1
                content += "\n"
            workbook.close()
            
        elif file_ext == '.xls':
            workbook = xlrd.open_workbook(file_path)
            for sheet_name in workbook.sheet_names()[:3]:
                sheet = workbook.sheet_by_name(sheet_name)
                content += f"=== Лист: {sheet_name} ===\n"
                for row_idx in range(min(sheet.nrows, 1000000)):
                    row = sheet.row_values(row_idx)
                    row_text = []
                    for cell in row:
                        if cell is not None:
                            cell_text = str(cell).strip()
                            if cell_text:
                                row_text.append(cell_text)
                    if row_text:
                        content += " | ".join(row_text) + "\n"
                content += "\n"
        
        content = re.sub(r'\s+', ' ', content).strip()
        return content, 1
    except Exception as e:
        add_log(f"Ошибка чтения Excel файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0

def read_csv_file(file_path):
    """Чтение CSV файлов"""
    try:
        with open(file_path, 'rb') as f:
            raw_data = f.read(10000)
            result = chardet.detect(raw_data)
            encoding = result['encoding'] if result['confidence'] > 0.7 else 'utf-8'
        
        try:
            df = pd.read_csv(file_path, encoding=encoding, on_bad_lines='skip', nrows=50)
            content = df.to_string(index=False, max_rows=9000000)
        except:
            with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                lines = []
                for i, line in enumerate(f):
                    if i >= 50:
                        break
                    lines.append(line.strip())
                content = '\n'.join(lines)
        
        content = re.sub(r'\s+', ' ', content).strip()
        return content, 1
    except Exception as e:
        add_log(f"Ошибка чтения CSV файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0

def read_txt_file(file_path):
    """Чтение TXT файлов"""
    try:
        encodings = ['utf-8', 'cp1251', 'windows-1251', 'iso-8859-5', 'koi8-r', 'cp866']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    content = f.read()
                content = re.sub(r'\s+', ' ', content).strip()
                return content, 1
            except UnicodeDecodeError:
                continue
        
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        content = re.sub(r'\s+', ' ', content).strip()
        return content, 1
    except Exception as e:
        add_log(f"Ошибка чтения TXT файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0

def read_pptx_file(file_path):
    """Чтение PPTX файлов"""
    try:
        prs = Presentation(file_path)
        text_runs = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text_runs.append(shape.text)
        full_text = "\n".join(text_runs)
        content = re.sub(r'\s+', ' ', full_text).strip()
        return content, len(prs.slides)
    except Exception as e:
        add_log(f"Ошибка чтения PPTX файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0

def read_ppt_file(file_path):
    """Чтение старых PPT файлов (базовая реализация)"""
    try:
        # Для старых .ppt файлов используем попытку конвертации или базовое чтение
        # В реальном приложении может потребоваться win32com или другие библиотеки
        return "[ФОРМАТ PPT ТРЕБУЕТ ДОПОЛНИТЕЛЬНОЙ ОБРАБОТКИ]", 1
    except Exception as e:
        add_log(f"Ошибка чтения PPT файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0
    
def read_msg_file(file_path):
    """Чтение MSG файлов (Outlook)"""
    try:
        with extract_msg.Message(file_path) as msg:
            body = msg.body or ''
            subject = msg.subject or ''
            sender = msg.sender or ''
            date = msg.date or ''

        full_text = (
            f"Тема: {subject}\n"
            f"Отправитель: {sender}\n"
            f"Дата: {date}\n"
            "\n--- Тело сообщения ---\n"
            f"{body}"
        )
        
        content = re.sub(r'\s+', ' ', full_text).strip()
        return content, 1
    except Exception as e:
        add_log(f"Ошибка чтения MSG файла", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0

    
def read_image_file(file_path):
    """Чтение изображений (JPG, PNG, JPEG) - базовая реализация"""
    try:
        # Для изображений в Streamlit приложении OCR может быть сложно реализовать
        # Возвращаем информацию о файле и используем базовую обработку
        file_info = f"[ИЗОБРАЖЕНИЕ Путь: {file_path}\nРазмер: {os.path.getsize(file_path)} байт]"
        # document_type = 
        return file_info, 1
    except Exception as e:
        add_log(f"Ошибка чтения изображения", "error", {"file": os.path.basename(file_path), "error": str(e)})
        return None, 0
    
def process_document_file(file_path, folder_name):
    """Обработка отдельного документа с поддержкой всех форматов"""
    file_name = os.path.basename(file_path)
    file_ext = os.path.splitext(file_name)[1].lower()
    
    try:
        content = None
        page_count = 0
        
        if file_ext == '.pdf':
            content, page_count = read_pdf_file(file_path)
        elif file_ext == '.doc':
            content, page_count = read_doc_file(file_path)
            if content and len(content) > 50:
                # Очищаем текст от DOC артефактов
                content = clean_extracted_text(content)
        elif file_ext == '.docx':
            content, page_count = read_docx_file(file_path)
        elif file_ext == '.txt':
            content, page_count = read_txt_file(file_path)
        elif file_ext in ['.xlsx', '.xls', '.xlsb']:
            content, page_count = read_excel_file(file_path)
        elif file_ext == '.csv':
            content, page_count = read_csv_file(file_path)
        elif file_ext == '.pptx':
            content, page_count = read_pptx_file(file_path)
        elif file_ext == '.ppt':
            content, page_count = read_ppt_file(file_path)
        elif file_ext == '.msg':
            content, page_count = read_msg_file(file_path)
        elif file_ext in ['.jpg', '.jpeg', '.png']:
            content, page_count = read_image_file(file_path)
        else:
            add_log(f"Неподдерживаемый формат файла", "warning", {"file": file_name, "extension": file_ext})
            return None
        
        if content is None:
            return None
        
        # Определяем тип документа
        if not content.strip() or content == "":
            doc_type = "ПУСТОЙ"
        elif content.startswith('[') and content.endswith(']'):
            doc_type = "СКАН"
            copy_scan_file(file_path, folder_name)
        elif "кракозябры" in content.lower() or "���" in content:
            # Если обнаружены кракозябры, помечаем особым типом
            doc_type = "ПРОБЛЕМА_КОДИРОВКИ"
            add_log(f"Обнаружены проблемы с кодировкой в файле", "warning", {"file": file_name})
        else:
            doc_type = "ТЕКСТ"
        
        result = {
            'file_name': file_name,
            'content': content,
            'file_path': file_path,
            'file_extension': file_ext,
            'file_type': file_ext.upper().replace('.', ''),
            'content_length': len(content),
            'page_count': page_count,
            'document_type': doc_type,
            'processing_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        return result
        
    except Exception as e:
        add_log(f"Ошибка обработки файла", "error", {"file": file_name, "error": str(e)})
        return None


def copy_scan_file(file_path, folder_name):
    """Копирование сканированных файлов в отдельную папку"""
    try:
        rel_path = os.path.relpath(file_path, 
                                  os.path.join(st.session_state.base_folder, folder_name))
        target_dir = os.path.join(SCANS_BASE_PATH, folder_name, os.path.dirname(rel_path))
        os.makedirs(target_dir, exist_ok=True)
        target_path = os.path.join(target_dir, os.path.basename(file_path))
        shutil.copy2(file_path, target_path)
        st.session_state.scans_count += 1
    except Exception as e:
        add_log(f"Ошибка копирования скана", "error", {"file": file_path, "error": str(e)})


def get_all_files_recursive(folder_path):
    """Рекурсивный поиск всех поддерживаемых файлов"""
    all_files = []
    try:
        for root, dirs, files in os.walk(folder_path):
            dirs[:] = [d for d in dirs if d not in st.session_state.excluded_folders and not d.startswith('.')]
            for file in files:
                file_ext = os.path.splitext(file)[1].lower()
                if file_ext in st.session_state.supported_extensions:
                    if file.startswith('.') or file in ['Thumbs.db', '.DS_Store']:
                        continue
                    full_path = os.path.join(root, file)
                    all_files.append(full_path)
        return all_files
    except Exception as e:
        return []

    
def process_documents_folder(folder_path, folder_name):
    """Основная функция обработки папки с документами"""
    add_log(f"Запуск обработки документов в папке", "info", {"folder": folder_path})
    
    results = []
    stats = {
        'total_files': 0,
        'processed_files': 0,
        'errors': 0,
        'by_type': {},
        'scans_found': 0,
        'duplicates_removed': 0,
        'unique_files': 0,
        'start_time': datetime.now()
    }
    st.session_state.scans_count = 0
    
    all_files = get_all_files_recursive(folder_path)
    stats['total_files'] = len(all_files)
    
    if stats['total_files'] == 0:
        add_log(f"В указанной папке не найдено поддерживаемых файлов", "warning")
        return pd.DataFrame(), stats
    
    add_log(f"Начинаем обработку файлов", "info", {"count": stats['total_files']})
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Словарь для отслеживания дубликатов по хэшу содержимого
    content_hashes = {}
    duplicate_files = []
    
    for idx, file_path in enumerate(all_files):
        progress = (idx + 1) / len(all_files)
        progress_bar.progress(progress)
        status_text.text(f"Обработка: {os.path.basename(file_path)} ({idx + 1}/{len(all_files)})")
        
        result = process_document_file(file_path, folder_name)
        if result:
            # Создаем хэш содержимого для обнаружения дубликатов
            content = result['content']
            content_hash = hash(content)
            
            # Проверяем, есть ли уже такой контент
            if content_hash in content_hashes:
                # Это дубликат
                duplicate_files.append({
                    'file_name': result['file_name'],
                    'original_file': content_hashes[content_hash],
                    'content_length': len(content)
                })
                stats['duplicates_removed'] += 1
                add_log(f"Обнаружен дубликат: {result['file_name']} (оригинал: {content_hashes[content_hash]})", 
                       "warning", {"duplicate": result['file_name'], "original": content_hashes[content_hash]})
                continue  # Пропускаем дубликат
            else:
                # Сохраняем хэш и имя оригинального файла
                content_hashes[content_hash] = result['file_name']
                results.append(result)
                file_type = result['file_type']
                stats['by_type'][file_type] = stats['by_type'].get(file_type, 0) + 1
                if result['document_type'] == 'СКАН':
                    stats['scans_found'] += 1
        else:
            stats['errors'] += 1
        
        stats['processed_files'] = idx + 1
        time.sleep(0.01)
    
    stats['end_time'] = datetime.now()
    stats['processing_time'] = (stats['end_time'] - stats['start_time']).total_seconds()
    stats['unique_files'] = len(results)
    stats['success_rate'] = (len(results) / len(all_files) * 100) if all_files else 0
    stats['scans_copied'] = st.session_state.scans_count
    
    if results:
        df = pd.DataFrame(results)
        df['content'] = df['content'].str.replace('\n', ' ', regex=False)
        df['content'] = df['content'].str.replace('\r', ' ', regex=False)
        df['content'] = df['content'].str.strip()
        
        # Дополнительная проверка на дубликаты после очистки текста
        df = remove_exact_duplicates(df)
        
        # Обновляем статистику после удаления дубликатов
        duplicates_found = len(results) - len(df)
        if duplicates_found > 0:
            stats['duplicates_removed'] += duplicates_found
            stats['unique_files'] = len(df)
        
    else:
        df = pd.DataFrame()
    
    progress_bar.empty()
    status_text.empty()
    
    # Логирование информации о дубликатах
    if duplicate_files:
        dup_log = f"Найдено и удалено дубликатов: {len(duplicate_files)}"
        for dup in duplicate_files[:5]:  # Показываем только первые 5
            dup_log += f"\n  • {dup['file_name']} → оригинал: {dup['original_file']}"
        if len(duplicate_files) > 5:
            dup_log += f"\n  ... и еще {len(duplicate_files) - 5} дубликатов"
        add_log(dup_log, "info")
    
    add_log(f"Завершена обработка документов", "success", {
        "total_files": stats['total_files'],
        "unique_files": stats['unique_files'],
        "duplicates_removed": stats['duplicates_removed'],
        "scans_found": stats['scans_found'],
        "errors": stats['errors'],
        "success_rate": f"{stats['success_rate']:.1f}%",
        "processing_time": f"{stats['processing_time']:.2f} сек"
    })
    
    return df, stats


def remove_exact_duplicates(df, columns_to_check=None):
    """
    Удаляет полные дубликаты строк из DataFrame
    
    Args:
        df: DataFrame для обработки
        columns_to_check: список колонок для проверки на дубликаты.
                         Если None, проверяет все колонки.
    
    Returns:
        DataFrame без дубликатов
    """
    if df.empty or len(df) < 2:
        return df
    
    try:
        # Определяем колонки для проверки
        if columns_to_check is None:
            # По умолчанию проверяем все колонки, кроме технических
            exclude_cols = ['processing_time', 'file_path', 'page_count']
            columns_to_check = [col for col in df.columns if col not in exclude_cols]
        
        # Сохраняем оригинальный размер
        original_size = len(df)
        
        # Удаляем дубликаты, сохраняя первую встреченную запись
        df_clean = df.drop_duplicates(subset=columns_to_check, keep='first')
        
        # Сбрасываем индекс
        df_clean = df_clean.reset_index(drop=True)
        
        # Логируем результат
        duplicates_removed = original_size - len(df_clean)
        if duplicates_removed > 0:
            add_log(f"Удалено {duplicates_removed} полных дубликатов", "info")
        
        return df_clean
        
    except Exception as e:
        add_log(f"Ошибка при удалении дубликатов: {str(e)}", "error")
        return df    
    


def save_results_to_feather(results, folder_name):
    """Сохраняет результаты в feather файл с проверками"""
    try:
        # Проверяем входные данные
        if results.empty:
            st.error("❌ Нечего сохранять: DataFrame пуст")
            return None
        
        # Сбрасываем индекс перед сохранением
        results_to_save = results.reset_index(drop=True)
        
        # Проверяем корректность индекса
        if not results_to_save.index.is_monotonic_increasing or results_to_save.index[0] != 0:
            results_to_save = results_to_save.reset_index(drop=True)
            results_to_save.index = range(len(results_to_save))
        
        # Создаем путь для сохранения с подпапкой по имени folder_name
        # save_dir = Path(RESULTS_BASE_PATH) / folder_name
        save_dir = Path(RESULTS_BASE_PATH)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Генерируем уникальное имя файла с проверкой на существование
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"{folder_name}_results_{timestamp}"
        filename = f"{base_filename}.feather"
        save_path = save_dir / filename
        
        # Если файл уже существует (маловероятно, но на всякий случай),
        # добавляем инкрементальный номер
        counter = 1
        while save_path.exists():
            filename = f"{base_filename}_{counter}.feather"
            save_path = save_dir / filename
            counter += 1
            if counter > 100: # Защита от бесконечного цикла
                st.error("❌ Не удалось создать уникальное имя файла")
                return None
        
        # Сохраняем в feather
        results_to_save.to_feather(save_path)
        
        # Проверяем, что файл создан и имеет размер
        if save_path.exists():
            file_size = save_path.stat().st_size
            if file_size > 0:
                # Дополнительная проверка: можем ли мы прочитать файл обратно
                try:
                    # Пробуем прочитать небольшой фрагмент для проверки целостности
                    test_read = pd.read_feather(save_path)
                    if len(test_read) == len(results_to_save):
                        return str(save_path)
                    else:
                        st.error(f"⚠️ Файл сохранен, но количество строк не совпадает: {len(test_read)} vs {len(results_to_save)}")
                        # Оставляем файл, но предупреждаем
                        return str(save_path)
                except Exception as read_error:
                    st.error(f"⚠️ Файл создан, но не читается: {read_error}")
                    return str(save_path) # Все равно возвращаем путь
            else:
                st.error(f"⚠️ Файл создан, но имеет нулевой размер: {save_path}")
                # Пытаемся удалить некорректный файл
                try:
                    save_path.unlink()
                except:
                    pass
                return None
        else:
            st.error(f"❌ Файл не был создан: {save_path}")
            return None
            
    except Exception as e:
        st.error(f"❌ Ошибка сохранения: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return None

# Имя файла tab5_scans: scans|all _results_<папка>_<8 hex>.feather
OCR_FEATHER_RE = re.compile(r"^(scans|all)_results_.+_[0-9a-f]{8}\.feather$")
OCR_BAD = ("[ОШИБКА", "[HALLUCINATION]", "[BLANK_PAGE]")

def _rel_key(path):
    """Путь относительно папки сканов или базовой папки — общий ключ для оригинала и копии."""
    p = Path(str(path)).resolve()
    for root in (Path(SCANS_BASE_PATH).resolve(), Path(BASE_PATH).resolve()):
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            continue
    return None

def merge_ocr_into_results(df):
    """Подставляет текст OCR из результатов вкладки сканов в строки document_type == 'СКАН'."""
    df = normalize_results_df(df)
    ocr_text = {}
    files = sorted(
        (f for f in Path(RESULTS_BASE_PATH).glob("*.feather") if OCR_FEATHER_RE.match(f.name)),
        key=lambda f: f.stat().st_mtime,  # более новые перезаписывают старые
    )
    for fp in files:
        try:
            ocr = pd.read_feather(fp, columns=["file_path", "content"])
        except Exception as e:
            add_log(f"Не прочитан OCR-файл {fp.name}: {e}", "warning")
            continue
        for path, text in zip(ocr["file_path"], ocr["content"]):
            if not isinstance(text, str) or not text.strip() or text.strip().startswith(OCR_BAD):
                continue
            key = _rel_key(path)
            if key:
                ocr_text[key] = text

    mask = df["document_type"].eq("СКАН")
    new_content = df.loc[mask, "file_path"].map(_rel_key).map(ocr_text).dropna()

    df = df.copy()
    df.loc[new_content.index, "content"] = new_content
    df.loc[new_content.index, "content_length"] = new_content.str.len()
    df.loc[new_content.index, "document_type"] = "СКАН_OCR"
    return df, len(new_content), int(mask.sum())

def get_available_feather_files(force_refresh=False):
    """Получение списка доступных feather файлов отсортированных по дате"""
    try:
        # Проверяем кэш
        cache_key = 'feather_files_cache'
        cache_time_key = 'feather_cache_time'
        
        if (not force_refresh and 
            cache_key in st.session_state and 
            cache_time_key in st.session_state):
            
            # Проверяем актуальность кэша (30 секунд)
            if time.time() - st.session_state[cache_time_key] < 30:
                return st.session_state[cache_key]
        
        if not os.path.exists(RESULTS_BASE_PATH):
            return []
        
        # Собираем информацию о файлах
        file_info = []
        for f in os.listdir(RESULTS_BASE_PATH):
            if f.endswith('.feather'):
                file_path = os.path.join(RESULTS_BASE_PATH, f)
                try:
                    mtime = os.path.getmtime(file_path)
                    size = os.path.getsize(file_path)
                    file_info.append({
                        'name': f,
                        'path': file_path,
                        'mtime': mtime,
                        'size': size,
                        'datetime': datetime.fromtimestamp(mtime)
                    })
                except:
                    file_info.append({'name': f, 'path': file_path, 'mtime': 0, 'size': 0})
        
        # Сортируем по времени изменения (новые первыми)
        file_info.sort(key=lambda x: x['mtime'], reverse=True)
        feather_files = [item['name'] for item in file_info]
        
        # Сохраняем в кэш
        st.session_state[cache_key] = feather_files
        st.session_state[cache_time_key] = time.time()
        
        return feather_files
        
    except Exception as e:
        st.error(f"Ошибка получения списка feather-файлов: {str(e)}")
        return []

def get_latest_feather_file():
    """Получение самого последнего feather файла"""
    feather_files = get_available_feather_files()
    if feather_files:
        return feather_files[0]  # Самый новый
    return None

# def refresh_feather_cache():
#     """Принудительное обновление кэша feather файлов"""
#     if 'feather_files_cache' in st.session_state:
#         del st.session_state.feather_files_cache
#     if 'feather_cache_time' in st.session_state:
#         del st.session_state.feather_cache_time
#     return get_available_feather_files(force_refresh=True)

def normalize_results_df(df):
    """Добавляет недостающие служебные колонки (для feather-файлов OCR и старых версий)."""
    df = df.copy()
    df['content'] = df['content'].fillna('').astype(str)

    if 'file_path' not in df.columns:
        df['file_path'] = ''
    df['file_path'] = df['file_path'].fillna('').astype(str)

    if 'file_name' not in df.columns:
        df['file_name'] = df['file_path'].map(os.path.basename)
    if 'file_type' not in df.columns:
        df['file_type'] = df['file_path'].map(lambda p: os.path.splitext(p)[1].upper().lstrip('.'))
    if 'document_type' not in df.columns:
        df['document_type'] = 'НЕ УКАЗАН'
    if 'content_length' not in df.columns:
        df['content_length'] = df['content'].str.len()

    for col in ('file_name', 'file_type', 'document_type'):
        df[col] = df[col].fillna('').astype(str)
    df['content_length'] = pd.to_numeric(df['content_length'], errors='coerce').fillna(0).astype(int)
    return df

def search_in_content(df, query, search_type='any'):
    """Поиск по содержимому с разными типами поиска"""
    if not query or not isinstance(query, str):
        return pd.DataFrame()
    
    query = query.strip()
    if not query:
        return pd.DataFrame()

    df = normalize_results_df(df)
    results = []
    
    for idx, row in df.iterrows():
        content = str(row['content'])
        file_name = str(row['file_name'])
        
        matches = False
        highlights = []
        
        if search_type == 'exact':
            # Точное совпадение фразы
            if query.lower() in content.lower():
                matches = True
                # Находим все вхождения
                start_idx = 0
                content_lower = content.lower()
                query_lower = query.lower()
                while True:
                    idx_pos = content_lower.find(query_lower, start_idx)
                    if idx_pos == -1:
                        break
                    # Берем контекст
                    start_context = max(0, idx_pos - 100)
                    end_context = min(len(content), idx_pos + len(query) + 100)
                    highlight = content[start_context:end_context]
                    highlights.append({
                        'position': idx_pos,
                        'text': highlight,
                        'query': query
                    })
                    start_idx = idx_pos + len(query)
        
        elif search_type == 'all':
            # Все слова в одном месте (в пределах 100 слов)
            words = [w.strip().lower() for w in query.split() if w.strip()]
            if len(words) == 0:
                continue
            
            content_lower = content.lower()
            content_words = content_lower.split()
            
            # Проверяем все слова
            all_words_found = all(any(word in content_word for content_word in content_words) for word in words)
            
            if all_words_found:
                matches = True
                # Находим область где есть все слова
                for i in range(len(content_words) - len(words) + 1):
                    window = content_words[i:i + 100]  # Окно в 100 слов
                    if all(any(word in w for w in window) for word in words):
                        # Находим позицию в оригинальном тексте
                        start_pos = content_lower.find(' '.join(window[:5]))
                        if start_pos != -1:
                            start_context = max(0, start_pos - 100)
                            end_context = min(len(content), start_pos + 500)
                            highlight = content[start_context:end_context]
                            highlights.append({
                                'position': start_pos,
                                'text': highlight,
                                'query': query
                            })
                        break
        
        elif search_type == 'any':
            # Любое из слов
            words = [w.strip().lower() for w in query.split() if w.strip()]
            if len(words) == 0:
                continue
            
            content_lower = content.lower()
            found_words = []
            
            for word in words:
                if word in content_lower:
                    found_words.append(word)
                    # Находим все вхождения этого слова
                    start_idx = 0
                    while True:
                        idx_pos = content_lower.find(word, start_idx)
                        if idx_pos == -1:
                            break
                        start_context = max(0, idx_pos - 100)
                        end_context = min(len(content), idx_pos + len(word) + 100)
                        highlight = content[start_context:end_context]
                        highlights.append({
                            'position': idx_pos,
                            'text': highlight,
                            'query': word
                        })
                        start_idx = idx_pos + len(word)
            
            if found_words:
                matches = True
        
        if matches:
            results.append({
                'file_name': row['file_name'],
                'file_path': row['file_path'],
                'file_type': row['file_type'],
                'document_type': row['document_type'],
                'content_length': row['content_length'],
                'highlights': highlights[:5],  # Ограничиваем количество подсветок
                'match_count': len(highlights),
                'row_data': row
            })
    
    return results


def create_zip_from_search_results(results, search_query, search_type):
    """Создание ZIP архива с результатами поиска"""
    try:
        if not results:
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_filename = f"search_{search_type}_{timestamp}.zip"
        # zip_path = os.path.join(RESULTS_BASE_PATH, zip_filename)
        zip_path = os.path.join(SEARCH_BASE_PATH, zip_filename)
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Создаем CSV с результатами
            result_data = []
            for result in results:
                result_data.append({
                    'file_name': result['file_name'],
                    'file_type': result['file_type'],
                    'document_type': result['document_type'],
                    'match_count': result['match_count'],
                    'content_length': result['content_length']
                })
            
            if result_data:
                df_results = pd.DataFrame(result_data)
                csv_data = df_results.to_csv(index=False, encoding='utf-8-sig')
                zipf.writestr(f"search_results_{timestamp}.csv", csv_data)
            
            # Создаем файл с подсвеченными результатами
            highlights_content = f"Результаты поиска\n"
            highlights_content += f"Запрос: '{search_query}'\n"
            highlights_content += f"Тип поиска: {search_type}\n"
            highlights_content += f"Найдено документов: {len(results)}\n"
            highlights_content += f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            
            for i, result in enumerate(results, 1):
                highlights_content += f"\n{'='*80}\n"
                highlights_content += f"Документ {i}: {result['file_name']}\n"
                highlights_content += f"Тип: {result['file_type']} | Совпадений: {result['match_count']}\n"
                highlights_content += f"Путь: {result['file_path']}\n\n"
                
                if result['highlights']:
                    highlights_content += "Найденные фрагменты:\n"
                    for j, highlight in enumerate(result['highlights'], 1):
                        # Убираем HTML теги для текстового файла
                        clean_highlight = re.sub(r'<[^>]+>', '', highlight.get('text', ''))
                        highlights_content += f"\nФрагмент {j}:\n"
                        highlights_content += f"{clean_highlight}\n"
                        highlights_content += "-" * 50 + "\n"
                
                highlights_content += "\n"
            
            zipf.writestr(f"highlights_{timestamp}.txt", highlights_content.encode('utf-8'))
            
            # Копируем файлы
            for result in results:
                if os.path.exists(result['file_path']):
                    try:
                        arcname = f"files/{result['file_name']}"
                        zipf.write(result['file_path'], arcname)
                    except Exception as e:
                        continue
        
        return zip_path
    
    except Exception as e:
        return None

def display_search_results_blocks(results, search_query, search_type):
    """Отображение результатов поиска в виде блоков"""
    if not results:
        st.info("🔍 По вашему запросу ничего не найдено")
        return
    
    # st.success(f"✅ Найдено документов: **{len(results)}**")
    
    # Создание ZIP архива
    zip_path = create_zip_from_search_results(results, search_query, search_type)
    if zip_path:
        with open(zip_path, 'rb') as f:
            zip_data = f.read()
        
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                label="📦 Скачать все результаты (ZIP)",
                data=zip_data,
                file_name=f"search_{search_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                mime="application/zip",
                use_container_width=True
            )
        with col2:
            # CSV экспорт
            result_data = []
            for result in results:
                result_data.append({
                    'file_name': result['file_name'],
                    'file_type': result['file_type'],
                    'document_type': result['document_type'],
                    'match_count': result['match_count'],
                    'content_length': result['content_length'],
                    'file_path': result['file_path']
                })
            
            if result_data:
                df_results = pd.DataFrame(result_data)
                csv_data = df_results.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📊 Скачать список (CSV)",
                    data=csv_data,
                    file_name=f"search_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
    
    st.markdown("---")
    # Отображение блоков с результатами
    for i, result in enumerate(results, 1):
        # Создаем безопасный ключ для кнопки
        safe_key = sanitize_key(f"{i}_{result['file_name']}")
        with st.expander(f"📖 Результат поиска '{search_query}'", expanded=True):
            with st.container():
                # Используем только безопасные данные в HTML
                safe_filename = re.sub(r'[<>"\']', '', result['file_name'])

                st.markdown(f"""
                <div class="search-result-block">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                        <div>
                            <h3 style="margin: 0; color: white; font-size: 1.2rem;">
                                <span style="color: #4CAF50; font-weight: 600;">#{i}</span>
                                {get_file_type_badge(result['file_type'].lower())}
                                <span style="margin-left: 0.5rem;">{safe_filename}</span>
                            </h3>
                            <small style="color: #718096;">Путь: {result['file_path']}</small>
                            <p style="margin: 0.3rem 0 0 0; color: #CBD5E0; font-size: 0.9rem;">
                                📁 Тип: {result['document_type']} | 🔍 Совпадений: {result['match_count']} | 📏 Размер: {result['content_length']:,} симв.
                            </p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Показываем подсвеченные фрагменты
                if result.get('highlights'):
                    with st.expander(f"🔍 Показать найденные фрагменты ({len(result['highlights'])})", expanded=True):
                        for j, highlight in enumerate(result['highlights'], 1):
                            if isinstance(highlight, dict):
                                highlight_text = highlight.get('text', '')
                                query_word = highlight.get('query', search_query)
                            else:
                                highlight_text = str(highlight)
                                query_word = search_query

                            # Получаем подсвеченные фрагменты
                            highlighted_fragments = highlight_text_with_html(highlight_text, query_word)

                            if isinstance(highlighted_fragments, list):
                                fragments = highlighted_fragments
                            else:
                                fragments = [highlighted_fragments]

                            for fragment in fragments:
                                st.markdown(f"""
                                <div style="background: #1a202c; padding: 0.8rem; border-radius: 8px; 
                                          border-left: 4px solid #667eea; margin: 0.5rem 0;
                                          font-family: 'Segoe UI', 'Roboto', sans-serif; font-size: 0.9rem;">
                                    <p style="margin: 0; color: #e2e8f0; line-height: 1.5;">
                                        {fragment}
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)


                    # Кнопки действий
                    if os.path.exists(result['file_path']):
                        with open(result['file_path'], 'rb') as f:
                            file_data = f.read()
                        st.download_button(
                            label="📥 Скачать файл",
                            data=file_data,
                            file_name=result['file_name'],
                            mime="application/octet-stream",
                            key=f"download_{safe_key}",  # Используем безопасный ключ
                            use_container_width=True
                        )

        st.markdown("---")

def highlight_text_with_html(text, query, context_chars=200):
    """
    Подсвечивает искомое слово в тексте с контекстом.
    Возвращает HTML с подсветкой.
    """
    if not text or not query:
        return text
    
    # Экранируем спецсимволы
    text = re.sub(r'[<>]', '', text)
    
    # Ищем все вхождения слова
    escaped_query = re.escape(query)
    pattern = re.compile(f'({escaped_query})', re.IGNORECASE)
    
    # Находим все вхождения
    matches = list(pattern.finditer(text))
    
    if not matches:
        return text
    
    # Собираем фрагменты с контекстом
    fragments = []
    for match in matches:
        start = max(0, match.start() - context_chars)
        end = min(len(text), match.end() + context_chars)
        
        fragment = text[start:end]
        
        # Подсвечиваем все вхождения в этом фрагменте
        highlighted = pattern.sub(
            r'<mark style="background-color: #FFEB3B; color: #000; padding: 0 2px; border-radius: 2px; font-weight: bold;">\1</mark>',
            fragment
        )
        
        # Добавляем многоточия если обрезали
        if start > 0:
            highlighted = f"...{highlighted}"
        if end < len(text):
            highlighted = f"{highlighted}..."
        
        fragments.append(highlighted)
    
    return fragments

def display_folder_selector():
    """Выбор папки через выпадающий список с последними первыми"""
    # Получаем список папок
    if not st.session_state.available_folders:
        st.session_state.available_folders = get_available_folders()
    
    if not st.session_state.available_folders:
        st.error(f"❌ Не удалось найти доступные папки в `{st.session_state.base_folder}`")
        return None, None
    
    # Определяем индекс по умолчанию (первая папка - самая новая)
    default_index = 0
    
    # Если уже была выбрана папка, пытаемся найти ее в списке
    if 'selected_folder_name' in st.session_state and st.session_state.selected_folder_name:
        try:
            default_index = st.session_state.available_folders.index(st.session_state.selected_folder_name)
        except ValueError:
            default_index = 0
    
    selected_folder_name = st.selectbox(
        "Выберите ранее загруженную папку:",
        st.session_state.available_folders,
        index=default_index,
        key="folder_selector",
        help=f"Обновите данные, если в списке нет ранее загруженной папки"
    )
    
    # Сохраняем выбор
    st.session_state.selected_folder_name = selected_folder_name
    
    if selected_folder_name:
        folder_path = os.path.join(st.session_state.base_folder, selected_folder_name)
        if os.path.exists(folder_path):
            with st.sidebar:
                with st.expander("ЛОГИ", expanded=True):
                    log(f"✅ Выбрана папка: {selected_folder_name}")
            return folder_path, selected_folder_name
    
    return None, None


            
def display_processing_page():
    """Страница обработки документов с удалением дубликатов"""
    col_folder, col_refr, col_run = st.columns([3, 1, 1])
    # col_folder, col_run = st.columns([3, 1])
    with col_folder:
        folder_path, folder_name = display_folder_selector()
        if not folder_path:
            return
        
        
        with col_refr:  
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄 Обновить", use_container_width=True, 
                        help="Обновить список доступных папок и DataFrame"):
                # Очищаем кэши
                cache_keys = [
                    'available_folders_cache', 
                    'available_folders_cache_time',
                    'feather_files_cache',
                    'feather_cache_time'
                ]
                for key in cache_keys:
                    if key in st.session_state:
                        del st.session_state[key]

                # Также обновляем список папок в session_state
                st.session_state.available_folders = get_available_folders(force_refresh=True)

                st.success("✅ Списки обновлены")
                st.rerun()

        
        with col_run:
            st.markdown("<br>", unsafe_allow_html=True)
            # Кнопки в столбик
            run_obr = st.button("🚀 Начать обработку", type="primary", use_container_width=True)

        st.session_state.current_folder_name = folder_name
        # st.info(f"Обновите данные, если в списке нет ранее загруженной папки")   
        remove_duplicates = st.checkbox("Удалять дубликаты", value=True, 
                                           help="Удалять полные дубликаты документов")

    if run_obr:
        if not folder_path:
            st.error("❌ Выберите папку для обработки!")
            return
        
        st.session_state.processing = True
        st.session_state.processing_start_time = datetime.now()
        
        # Сохраняем настройки удаления дубликатов
        st.session_state.remove_duplicates = remove_duplicates
        # st.session_state.use_similarity_check = use_similarity_check
        # st.session_state.similarity_threshold = similarity_threshold
        
        message_container = st.empty()
        
        with st.spinner("🔄 Обработка документов..."):
            results, stats = process_documents_folder(folder_path, folder_name)
            
            # Применяем дополнительные методы удаления дубликатов если нужно
            if not results.empty and remove_duplicates:
                original_count = len(results)
                
                # if use_similarity_check and similarity_threshold is not None:
                #     results = remove_duplicates_by_content(results, 'content', similarity_threshold)
                # else:
                #     results = remove_exact_duplicates(results)
                
                final_count = len(results)
                duplicates_removed = original_count - final_count
                
                if duplicates_removed > 0:
                    stats['additional_duplicates_removed'] = duplicates_removed
                    stats['unique_files'] = final_count
                    message_container.info(f"✅ Удалено дополнительных дубликатов: {duplicates_removed}")
            
            # ИСПРАВЛЕНИЕ: Проверяем и исправляем индекс
            if not results.empty:
                original_count = len(results)
                
                # Удаляем строки с ошибками (если есть колонка с ошибками)
                if 'error' in results.columns:
                    error_count = results['error'].notna().sum()
                    if error_count > 0:
                        results = results[results['error'].isna()].copy()
                        message_container.warning(f"⚠️ Пропущено {error_count} файлов с ошибками")
                
                # Сбрасываем индекс и создаем новый последовательный
                results = results.reset_index(drop=True)
                results.index = range(len(results))
                
                # Проверяем целостность индекса
                if not results.index.is_monotonic_increasing:
                    message_container.warning("⚠️ Обнаружен некорректный индекс, исправляем...")
                    results = results.reset_index(drop=True)
                    results.index = range(len(results))
                
                processed_count = len(results)
                if processed_count < original_count:
                    message_container.info(f"✅ Обработано: {processed_count} из {original_count} файлов")
                
                st.session_state.results = results
                st.session_state.stats = stats
                st.session_state.processing_complete = True
                
                # Сохраняем результаты
                saved_path = save_results_to_feather(results, folder_name)
                
                # ===== ИСПРАВЛЕНИЕ: Правильная проверка сохранения =====
                if saved_path and Path(saved_path).exists():
                    # Проверяем размер файла
                    file_size = Path(saved_path).stat().st_size / (1024 * 1024) # МБ
                    if file_size > 0:
                        print(f"✅ Результаты сохранены: `{saved_path}` ({file_size:.1f} МБ)")
                    else:
                        message_container.error(f"⚠️ Файл сохранен, но его размер 0 МБ: `{saved_path}`")
                        saved_path = None
                else:
                    message_container.error(f"❌ Ошибка сохранения. Файл не создан: `{saved_path}`")
                    saved_path = None
                
                # Сохраняем путь в session_state
                st.session_state.saved_results_path = saved_path
            else:
                results = []
                message_container.warning("⚠️ Нет данных для сохранения (DataFrame пуст)")
            
            if stats.get('scans_found', 0) > 0:
                # 📷 Найдено и скопировано сканов: **{stats['scans_found']}**
                st.info(f"""📷 сканы ({stats['scans_found']} шт.) сохранены в: `{SCANS_BASE_PATH}/{folder_name}/`
                """)
        
        # ===== ИСПРАВЛЕНИЕ: Показываем результаты после обработки =====
        if st.session_state.get('processing_complete', False) and st.session_state.get('results') is not None:
            results = st.session_state.results
            
            # Проверяем, что DataFrame не пустой
            if not results.empty:
                st.info(f"📁 Файлы: {stats.get('total_files', 0)}, ✅ Уникальные: {stats.get('unique_files', len(results))}, 🗑️ удалено дубликатов: {stats.get('duplicates_removed', 0)}, 📷 Сканы: {stats.get('scans_found', 0)}")
                
                
                if not stats.get('unique_files', len(results)) == 0:
                    st.success(f"""
                    ✅ Обработка **{len(results)}** документов завершена успешно!

                    🗄️ Можно переходить на вкладку 'VLLM'
                    """)
                
                # Информация о времени обработки
                if st.session_state.processing_start_time:
                    end_time = datetime.now()
                    processing_time = end_time - st.session_state.processing_start_time
                
                # Информация о сохраненном файле
                if st.session_state.get('saved_results_path'):
                    saved_path = st.session_state.saved_results_path
                    file_size = Path(saved_path).stat().st_size / (1024 * 1024)
                
                # Показываем таблицу результатов
                if not stats.get('unique_files', len(results)) == 0:
                    with st.expander(f"📋 Просмотр результатов (⏱️ **Время обработки:** {processing_time.total_seconds():.2f} секунд)", expanded=True):
                        st.info(f"💾 **Результаты сохранены:** `{saved_path}` ({file_size:.1f} МБ)")

                        # Проверяем корректность индекса перед отображением
                        if not results.index.is_monotonic_increasing or results.index[0] != 0:
                            st.warning("⚠️ Индекс DataFrame некорректен, исправляем...")
                            results = results.reset_index(drop=True)
                            results.index = range(len(results))
                            st.session_state.results = results

                        # Выбираем колонки для отображения
                        # display_columns = ['file_name', 'content', 'file_type', 'document_type', 'content_length']
                        display_columns = ['content', 'file_path', 'file_name','content_length', 'page_count']
                        available_columns = [col for col in display_columns if col in results.columns]

                        if available_columns:
                            # Показываем таблицу
                            if len(results) > 99:
                                st.info("Предпросмотр данных, загружены первые 100 строк")
                            else:
                                st.info(f"Загружено {len(results)} строк")

                            st.dataframe(
                                results[available_columns].head(100),
                                use_container_width=True,
                                height=400
                            )

                            # Дополнительная информация о данных
                            avg_length = results['content_length'].mean() if 'content_length' in results.columns else 0
                            if 'document_type' in results.columns:
                                doc_types = results['document_type'].nunique()

                                st.info(f"""
                                📄 Записей: {len(results)}, 📏 Ср. длина: {avg_length:.0f}, 📑 Типов: {doc_types}
                                """)
                        else:
                            st.warning("⚠️ Нет доступных колонок для отображения")
            else:
                st.error("""
                ❌ Обработка завершена, но результаты пусты!
                
                Возможные причины:
                1. Нет доступных документов в выбранной папке
                2. Все документы имеют неподдерживаемый формат
                3. Произошла ошибка при чтении документов
                """)
            
            # Кнопка для повторной попытки
            if st.button("🔄 Попробовать снова", type="secondary"):
                st.session_state.processing_complete = False
                st.session_state.results = None
                st.rerun()


def display_search_page():
    """Страница поиска"""

    # Загрузка данных для поиска
    feather_files = get_available_feather_files()

    if not feather_files:
        st.info("ℹ️ Нет feather файлов. Сначала обработайте документы.")
        return

    # Выбор файла - всегда показываем, даже если уже загружен другой
    col_select, col_reload, col_clear = st.columns([4, 1, 1])

    with col_select:
        # Определяем текущий выбранный файл
        current_file = st.session_state.get('current_search_file', feather_files[0])
        if current_file not in feather_files:
            current_file = feather_files[0]

        selected_file = st.selectbox(
            "Выберите DataFrame для поиска:",
            feather_files,
            index=feather_files.index(current_file) if current_file in feather_files else 0,
            key="search_file_selector"
        )

    with col_reload:
        st.markdown("<br>", unsafe_allow_html=True)
        load_new_file = st.button(
            "🔄 Загрузить",
            use_container_width=True,
            help="Загрузить выбранный файл для поиска",
            key="load_search_file_btn"
        )

    with col_clear:
        st.markdown("<br>", unsafe_allow_html=True)
        # Кнопка для очистки текущих данных
        if st.button(
            "🗑️ Очистить",
            use_container_width=True,
            type="secondary",
            help="Очистить текущие загруженные данные"
        ):
            st.session_state.results = None
            st.session_state.search_results = None
            st.session_state.current_search_file = None
            st.success("Данные очищены")
            st.rerun()

    # Загрузка файла
    if load_new_file or (st.session_state.results is None and selected_file):
        with st.spinner(f"Загрузка {selected_file}..."):
            try:
                filepath = os.path.join(RESULTS_BASE_PATH, selected_file)
                df = feather.read_feather(filepath)

                # Проверяем, есть ли колонка content для поиска
                if 'content' not in df.columns:
                    st.error("❌ В файле отсутствует колонка 'content' для поиска")
                    return

                st.session_state.results = df
                st.session_state.current_search_file = selected_file
                st.session_state.search_results = None  # Сбрасываем предыдущие результаты
                st.success(f"✅ Загружено {len(df)} документов из {selected_file}")
                
                
                 # Вернуть!!!
                st.dataframe(
                    df.head(100),
                    use_container_width=True,
                    height=400
                )

            except Exception as e:
                st.error(f"❌ Ошибка загрузки файла: {str(e)[:100]}")
                return
    
    st.markdown("---")
    # with st.expander("🔍 Поиск в DataFrame", expanded=True):
    # Определяем варианты поиска
    search_types = {
        "exact": "Точное совпадение",
        "any": "Любое из слов",
        "all": "Все слова в одном месте", 
    }

    search_type_keys = list(search_types.keys())
    search_type_names = list(search_types.values())

    # Инициализация выбора в session_state
    session_key = "search_type_selection"
    if session_key not in st.session_state:
        # По умолчанию выбираем первый вариант
        st.session_state[session_key] = search_type_keys[0]

    # Получаем текущий выбор
    selected_search_key = st.session_state[session_key]

    # Создаем заголовок
    st.markdown("Тип поиска",
        help="""
    *Типы поиска:*
    - *Точное совпадение* - найдет документы, содержащие точную 
    фразу как есть
    - *Все слова в одном месте* - найдет документы, где все указанные 
    слова встречаются близко друг к другу (в пределах 50 слов)
    - *Любое из слов* - найдет документы, содержащие хотя бы одно из 
    указанных слов

    *Пример:* Поиск "договор поставки"
    - Точное совпадение: найдет только документы с фразой 
    "договор поставки"
    - Все слова: найдет документы, где "договор" и "поставки" 
    встречаются рядом
    - Любое из слов: найдет документы с "договор" ИЛИ "поставки"
    """)

    # Создаем плашки в контейнере
    search_cols = st.columns(min(4, len(search_type_keys)))

    # Флаг для отслеживания изменения выбора
    selection_changed = False
    new_selection = selected_search_key

    # Отображаем плашки
    for idx, (search_key, search_name) in enumerate(zip(search_type_keys, search_type_names)):
        col_idx = idx % len(search_cols)
        with search_cols[col_idx]:
            is_selected = (selected_search_key == search_key)

            # Определяем стиль кнопки
            if is_selected:
                button_label = f"✓ {search_name}"
                button_type = "primary"
            else:
                button_label = search_name
                button_type = "secondary"

            # Кнопка-плашка
            if st.button(
                button_label,
                key=f"search_chip_{search_key}_{idx}",
                type=button_type,
                use_container_width=True,
                help=f"Выбрать тип поиска: {search_name}"
            ):
                # При клике на НЕ выбранную плашку
                if not is_selected:
                    new_selection = search_key
                    selection_changed = True

    # Обработка изменения выбора ПОСЛЕ цикла
    if selection_changed:
        st.session_state[session_key] = new_selection
        st.rerun()

    # Получаем выбранный тип поиска (обновленный)
    selected_search_key = st.session_state[session_key]

    # Находим индекс выбранного варианта
    try:
        selected_search_idx = search_type_keys.index(selected_search_key)
    except ValueError:
        # Если ключ не найден, используем первый
        selected_search_idx = 0
        selected_search_key = search_type_keys[0]
        st.session_state[session_key] = selected_search_key

    # Отображаем информацию о выбранном типе
    if len(search_type_keys) > 1:
        selected_type_name = search_types[selected_search_key]
        # st.info(f"Выбран тип поиска: **{selected_type_name}**")

    # st.markdown("---")
    # Если данные загружены, показываем поиск
    if st.session_state.results is not None and not st.session_state.results.empty:
        df = st.session_state.results

        # Информация о текущем файле
        if st.session_state.get('current_search_file'):
            print()

        # Поисковая строка
        col1, col2 = st.columns([3, 1])

        with col1:
            search_query = st.text_input(
                "Введите поисковый запрос:",
                placeholder="Введите слова для поиска...",
                key="search_input_main",
                value=st.session_state.get('last_search_query', '')
            )

        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            search_btn = st.button(
                "🔎 Найти", 
                use_container_width=True, 
                type="primary"
            )

        
        st.markdown("---")
        if search_btn and search_query:
            st.session_state.last_search_query = search_query
            st.session_state.search_type = selected_search_key

            with st.spinner(f"Поиск '{search_query}'..."):
                search_results = search_in_content(df, search_query, selected_search_key)
                st.session_state.search_results = search_results

            # Отображаем количество результатов
            if search_results:
                result_count = len(search_results)
                st.success(f"✅ Найдено {result_count} документов")
            else:
                st.warning("⚠️ Ничего не найдено")
            
            # Отображаем результаты
            display_search_results_blocks(search_results, search_query, selected_search_key)

        # Показываем предыдущие результаты если есть
        elif st.session_state.get('search_results') is not None:
            
            st.info(f"📊 Показаны предыдущие результаты поиска")
            display_search_results_blocks(
                st.session_state.search_results,
                st.session_state.get('last_search_query', ''),
                st.session_state.get('search_type', 'any')
            )
                


# def delete_feather_file(filename):
#     """Удаление feather файла"""
#     try:
#         filepath = os.path.join(RESULTS_BASE_PATH, filename)
#         if os.path.exists(filepath):
#             os.remove(filepath)
#             add_log(f"Удален feather файл: {filename}", "success")
#             return True
#         return False
#     except Exception as e:
#         add_log(f"Ошибка удаления feather файла: {str(e)}", "error")
#         return False


def display_results_page():
    """Страница результатов"""
    
    feather_files = get_available_feather_files()
    
    if feather_files:
        default_file = get_latest_feather_file()
        
        if default_file in feather_files:
            default_index = feather_files.index(default_file)
        else:
            default_index = 0
        
        col0, col1 = st.columns([3,1])
        
        with col0:
            selected_file = st.selectbox(
                "Выберите файл для загрузки:",
                feather_files,
                index=default_index,
                key="feather_file_selector"
            )
        
        with col1:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(
                "🔄 Загрузить",
                use_container_width=True,
                type="primary",
            ):
                filepath = os.path.join(RESULTS_BASE_PATH, selected_file)
        try:
            df = feather.read_feather(filepath)
            st.session_state.results = df
            st.success(f"✅ Загружено {len(df)} документов")
        except Exception as e:
            st.warning("Выберите DataFrame для загрузки")
    else:
        st.info("ℹ️ Нет сохраненных feather файлов.")
    
    if st.session_state.results is not None and not st.session_state.results.empty:
        df = st.session_state.results
        
        st.markdown("---")
        
        with st.expander(f"📋 Загружено документов: {len(df)}", expanded=True):
            
            # Экспорт данных
            col1, col2, col3 = st.columns(3)
            
            with col1:
                csv_data = df.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 Экспорт в CSV",
                    data=csv_data,
                    file_name=f"documents_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                excel_buffer = io.BytesIO()
                
                # === ИСПРАВЛЕНИЕ: Очищаем DataFrame от недопустимых символов ===
                df_clean = clean_dataframe_for_excel(df)
                
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    df_clean.to_excel(writer, index=False, sheet_name='Документы')
                
                st.download_button(
                    label="📊 Экспорт в Excel",
                    data=excel_buffer.getvalue(),
                    file_name=f"documents_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
            
            with col3:
                folder_name = st.session_state.get('current_folder_name', 'results')
                if st.button("💾 Сохранить новый Feather", use_container_width=True):
                    saved_path = save_results_to_feather(df, folder_name)
                    if saved_path:
                        st.success(f"✅ Сохранено")
            
            st.dataframe(
                df.head(100),
                use_container_width=True,
                height=400
            )
            
            if len(df) > 99:
                st.info("Предпросмотр данных, загружены первые 100 строк")
            else:
                st.info(f"Загружено {len(df)} строк")
                
        if st.button("📷 Подставить текст OCR в сканы", use_container_width=True):
                df_new, hit, total = merge_ocr_into_results(df)
                if hit:
                    saved = save_results_to_feather(
                        df_new, st.session_state.get('current_folder_name', 'results'))
                    st.session_state.results = df_new
                    for k in ('feather_files_cache', 'feather_cache_time'):
                        st.session_state.pop(k, None)
                    st.success(f"✅ Текст OCR подставлен: {hit} из {total} сканов. Новый файл: {saved}")
                else:
                    st.warning(f"Совпадений нет: сканов в таблице {total}. "
                               "Проверьте, что OCR этой папки выполнен на вкладке сканов.")
        

    
def main():
    """Основная функция приложения"""
    init_session_state()
    
    # Создаем папки если не существуют
    os.makedirs(RESULTS_BASE_PATH, exist_ok=True)
    os.makedirs(SCANS_BASE_PATH, exist_ok=True)
    os.makedirs(SEARCH_BASE_PATH, exist_ok=True)
    
    # ====================================
    # Инициализация состояния
    with st.sidebar:  
        # set_sidebar_width(450)  
        # zhopa()  
        info_blok(BASE_PATH)  
  
        sidebar_title_name('📁 Обработка документов')

        # Определяем константы меню
        MENU_1_NAME = "НАЧАЛО РАБОТЫ"
        MENU_2_NAME = "ДОПОЛНИТЕЛЬНО"

        menu1_items = ["Шаг 1: Загрузка документов", "Шаг 2: Обработка документов", "Шаг 3: Результаты"]
        # menu2_items = ["Поиск в загруженных документах", "Извлечение таблиц (тест)"]
        menu2_items = ["Поиск в загруженных документах"]
        
        
        # Инициализация состояния
        if 'menu_state' not in st.session_state:
            st.session_state.menu_state = {
                'expanded_work': False,
                'expanded_additional': False,
                'selected_item': None
            }

        # Функция для создания меню
        def create_menu_section(title, items_list, is_expanded_state, other_menu_state_key):
            # Кнопка основного меню
            if st.button(title, 
                        key=f"btn_{title.replace(' ', '_').replace(':', '')}",
                        use_container_width=True,
                        type="primary" if st.session_state.menu_state[is_expanded_state] else "secondary"):
                # Переключаем текущее меню
                st.session_state.menu_state[is_expanded_state] = not st.session_state.menu_state[is_expanded_state]
                # Закрываем другое меню
                st.session_state.menu_state[other_menu_state_key] = False
                # Если открываем меню, выбираем первый пункт
                if st.session_state.menu_state[is_expanded_state] and items_list:
                    st.session_state.menu_state['selected_item'] = items_list[0]
                st.rerun()

            # Показываем подпункты если меню раскрыто
            if st.session_state.menu_state[is_expanded_state]:
                for item in items_list:
                    is_selected = st.session_state.menu_state['selected_item'] == item
                    if st.button(f"{item}", 
                                key=f"sub_{item.replace(' ', '_').replace(':', '').replace('(', '').replace(')', '')}",
                                use_container_width=True,
                                type="primary" if is_selected else "secondary"):
                        st.session_state.menu_state['selected_item'] = item
                        st.rerun()

        # Создаем первое меню
        create_menu_section(MENU_1_NAME, menu1_items, 'expanded_work', 'expanded_additional')

        # Создаем второе меню
        create_menu_section(MENU_2_NAME, menu2_items, 'expanded_additional', 'expanded_work')

        st.markdown("---")     
        system_path()

        # Обработка флага автоматического переключения
        if st.session_state.get('auto_switch_to_processing'):
            st.session_state.menu_state['selected_item'] = "Шаг 2: Обработка документов"
            st.session_state.menu_state['expanded_work'] = True
            st.session_state.menu_state['expanded_additional'] = False
            st.session_state.auto_switch_to_processing = False
            st.rerun()
            
    # Определяем, какой пункт выбран для отображения контента  
    selected = st.session_state.menu_state.get('selected_item')
    
    # Отображаем соответствующий контент
    if selected == "Шаг 2: Обработка документов":    
        title_name("📁 Обработка загруженных документов")  
        display_processing_page()    
    elif selected == "Поиск в загруженных документах":    
        title_name("🔍 Поиск в загруженных документах")  
        display_search_page()    
    elif selected == "Шаг 3: Результаты":    
        title_name("💾 DataFrame")  
        display_results_page()    
    elif selected == "Шаг 1: Загрузка документов":    
        from .unpack_archives import render as render_unpack    
        render_unpack()    
    # elif selected == "Извлечение таблиц (тест)":    
    #     from .table_extract import render as render_ext    
    #     render_ext()

        
if __name__ == "__main__":
    render()
