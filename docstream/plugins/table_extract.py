# table_extract.py
import streamlit as st
import pandas as pd
import os
import re
import io
import traceback
import threading
import time
from collections import defaultdict
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

from .config import VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, BASE_PATH, OUTPUT_DIR, MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH, RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE, title_name, SYSTEM_DIRS

# Настройка страницы
st.set_page_config(
    page_title="Parser - Raw Data",
    layout="wide",
    page_icon="📊"
)

# Состояние сессии
if 'processing' not in st.session_state:
    st.session_state.processing = False

if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None

if 'found_files_count' not in st.session_state:
    st.session_state.found_files_count = 0

if 'merge_mode' not in st.session_state:
    st.session_state.merge_mode = 'no_merge'

if 'data_folders' not in st.session_state:
    st.session_state.data_folders = []

# === НОВОЕ: Состояние для остановки процесса ===
if 'stop_processing' not in st.session_state:
    st.session_state.stop_processing = False

if 'processing_cancelled' not in st.session_state:
    st.session_state.processing_cancelled = False

if 'selected_folder' not in st.session_state:
    st.session_state.selected_folder = None

if 'folder_changed' not in st.session_state:
    st.session_state.folder_changed = False

def render():
    
    def get_data_folders():
        """Получаем список папок в директории data, исключая системные"""
        folders = []
        
        # Проверяем существует ли базовая папка
        if os.path.exists(BASE_PATH) and os.path.isdir(BASE_PATH):
            # Получаем все папки внутри BASE_PATH
            for item in os.listdir(BASE_PATH):
                item_path = os.path.join(BASE_PATH, item)
                
                # Проверяем что это папка и не системная
                if os.path.isdir(item_path):
                    # Исключаем папки, начинающиеся с точки
                    if item.startswith('.'):
                        continue
                    
                    # Исключаем системные папки из списка
                    if item in SYSTEM_DIRS:
                        continue
                    
                    folders.append(item)
            
            # Добавляем саму базовую папку как опцию
            folders.insert(0, ".")
            
            # Сортируем папки по алфавиту (исключая "." в начале)
            if folders:
                root = folders[0]  # Сохраняем "."
                rest = sorted(folders[1:], key=str.lower)
                folders = [root] + rest
        
        else:
            # Если папки нет, используем текущую директорию
            folders = ["."]
        
        return folders

    def clean_html_content(content):
        """Минимальная очистка HTML только для возможности парсинга"""
        # ТОЛЬКО исправляем незакрытые теги для парсера, не трогаем данные
        content = re.sub(r'<tr>', '</td></tr><tr>', content)
        content = re.sub(r'</tr>', '</td></tr>', content)
        # Убираем пустые строки таблиц чтобы не мешали парсингу
        content = re.sub(r'<tr>\s*</tr>', '', content)
        return content

    def normalize_column_names(df, original_columns):
        """Создаем уникальные имена столбцов НЕ меняя исходные данные"""
        cols = []
        seen = {}
        
        for i, col in enumerate(original_columns):
            # Сохраняем оригинальное значение как есть
            original_col = str(col) if not pd.isna(col) else f"Column_{i+1}"
            
            # Создаем ключ для проверки дубликатов
            col_key = original_col
            
            if col_key not in seen:
                seen[col_key] = 1
                cols.append(original_col)
            else:
                seen[col_key] += 1
                # Добавляем суффикс только если нужно, сохраняя оригинал
                cols.append(f"{original_col}.{seen[col_key]}")
        
        return cols

    # === НОВОЕ: Функция для проверки остановки ===
    def check_stop():
        """Проверяет, не была ли нажата кнопка остановки"""
        if st.session_state.stop_processing:
            st.session_state.processing_cancelled = True
            st.warning("⏹️ Обработка остановлена пользователем")
            return True
        return False

    def parse_single_file(file_path):
        """Парсинг одного файла с сохранением исходных данных"""
        # Проверяем остановку перед началом обработки файла
        if check_stop():
            return None
        
        try:
            filename = os.path.basename(file_path)
            
            # Пробуем разные кодировки
            encodings = ['utf-8', 'windows-1251', 'cp1251', 'iso-8859-1', 'ascii']
            content = None
            
            for encoding in encodings:
                # Проверяем остановку во время перебора кодировок
                if check_stop():
                    return None
                
                try:
                    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                        content = f.read()
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
            
            if content is None:
                return None
            
            # Минимальная очистка только для парсера
            content_clean = clean_html_content(content)
            
            # Ищем таблицы
            dfs = []
            
            # Пробуем разные парсеры
            for flavor in ['lxml', 'bs4', 'html5lib']:
                # Проверяем остановку
                if check_stop():
                    return None
                
                try:
                    # Пробуем с разными параметрами
                    tables = pd.read_html(
                        io.StringIO(content_clean),
                        flavor=flavor,
                        displayed_only=False,
                        keep_default_na=False,  # НЕ конвертируем пустые строки в NaN
                        na_values=[],  # Не считаем ничего как NA
                        header=0  # Используем первую строку как заголовок
                    )
                    if tables:
                        dfs.extend(tables)
                        break
                except Exception as e:
                    continue
            
            # Альтернативный способ для текстовых таблиц
            if not dfs:
                # Ищем простые таблицы с разделителями
                lines = content.split('\n')
                table_data = []
                in_table = False
                
                for line in lines:
                    # Проверяем остановку
                    if check_stop():
                        return None
                    
                    # Проверяем на наличие разделителей таблицы
                    if '|' in line or '\t' in line or ';' in line:
                        # Разделяем строку, сохраняя все как есть
                        if '|' in line:
                            parts = [part.rstrip().lstrip() for part in line.split('|')]
                        elif '\t' in line:
                            parts = [part for part in line.split('\t')]
                        else:
                            parts = [part for part in line.split(';')]
                        
                        # Убираем пустые элементы в начале и конце
                        if parts and not parts[0]:
                            parts = parts[1:]
                        if parts and not parts[-1]:
                            parts = parts[:-1]
                        
                        if parts:
                            table_data.append(parts)
                    
                    if len(table_data) >= 2:  # Хотя бы заголовок и одна строка
                        try:
                            # Сохраняем все как строки
                            df = pd.DataFrame(table_data[1:], columns=table_data[0])
                            dfs.append(df)
                        except:
                            pass
            
            # Обработка найденных таблиц
            results = []
            
            for i, df in enumerate(dfs):
                # Проверяем остановку
                if check_stop():
                    return None
                
                if df.empty or len(df) < 1:
                    continue
                
                # Копируем DataFrame без изменений
                df_raw = df.copy()
                
                # Удаляем полностью пустые столбцы
                df_raw = remove_empty_columns(df_raw)
                
                if df_raw.empty:
                    continue  # Пропускаем полностью пустые таблицы
                
                # Сохраняем оригинальные имена столбцов
                original_columns = []
                for col in df_raw.columns:
                    original_columns.append(str(col) if not pd.isna(col) else f"Column_{len(original_columns)+1}")
                
                # Преобразуем все в строки, сохраняя точное значение
                for col in df_raw.columns:
                    # Преобразуем каждый элемент в строку, сохраняя все как есть
                    df_raw[col] = df_raw[col].apply(
                        lambda x: str(x) if not pd.isna(x) else ""
                    )
                
                # Создаем уникальные имена столбцов (только если есть дубликаты)
                new_columns = normalize_column_names(df_raw, original_columns)
                df_raw.columns = new_columns
                
                # Нормализованные заголовки для группировки (только для сравнения)
                normalized_for_grouping = tuple(
                    str(col).strip().lower()
                    for col in new_columns
                )
                
                results.append({
                    'filename': filename,
                    'filepath': file_path,
                    'df': df_raw,  # Уже очищено от пустых столбцов
                    'table_index': i + 1,
                    'shape': df_raw.shape,
                    'columns': list(df_raw.columns),
                    'original_columns': original_columns,
                    'normalized_headers': normalized_for_grouping,
                    'num_columns': len(df_raw.columns),
                    'raw_data': True
                })
            
            return results if results else None
            
        except Exception as e:
            return None

    def remove_empty_columns(df):
        """
        Удаляет столбцы, в которых все значения пустые или NaN.
        Сохраняет данные без изменений.
        """
        if df.empty:
            return df
        
        # Определяем какие столбцы пустые
        columns_to_keep = []
        
        for column in df.columns:
            # Проверяем, есть ли хоть одно непустое значение в столбце
            column_has_data = False
            
            for value in df[column]:
                # Проверяем что значение не пустое и не NaN
                if pd.notna(value) and str(value).strip() != "":
                    column_has_data = True
                    break
            
            if column_has_data:
                columns_to_keep.append(column)
        
        # Возвращаем DataFrame только с непустыми столбцами
        if len(columns_to_keep) == len(df.columns):
            return df  # Все столбцы содержат данные
        elif columns_to_keep:
            return df[columns_to_keep].copy()
        else:
            # Все столбцы пустые - возвращаем пустой DataFrame с одной колонкой
            return pd.DataFrame()

    def merge_tables_by_headers(tables_data, merge_by='headers'):
        """
        Объединяет таблицы с сохранением исходных данных
        """
        if merge_by == 'no_merge' or len(tables_data) == 0:
            # Для каждой таблицы удаляем пустые столбцы
            for table in tables_data:
                if not table.get('df', None).empty:
                    table['df'] = remove_empty_columns(table['df'])
                    table['shape'] = table['df'].shape
                    table['num_columns'] = len(table['df'].columns)
                    table['columns'] = list(table['df'].columns)
            return tables_data
        
        if merge_by == 'headers':
            # Группируем по нормализованным заголовкам
            groups = defaultdict(list)
            
            for table in tables_data:
                key = table['normalized_headers']
                groups[key].append(table)
            
            # Объединяем таблицы в каждой группе
            merged_results = []
            group_counter = 1
            
            for key, group_tables in groups.items():
                if len(group_tables) == 1:
                    # Удаляем пустые столбцы у одиночной таблицы
                    table = group_tables[0]
                    if not table['df'].empty:
                        table['df'] = remove_empty_columns(table['df'])
                        table['shape'] = table['df'].shape
                        table['num_columns'] = len(table['df'].columns)
                        table['columns'] = list(table['df'].columns)
                    merged_results.append(table)
                else:
                    # Объединяем все DataFrame как есть
                    dfs_to_merge = []
                    source_files = []
                    
                    for table in group_tables:
                        # Очищаем пустые столбцы перед объединением
                        cleaned_df = remove_empty_columns(table['df'])
                        if not cleaned_df.empty:
                            dfs_to_merge.append(cleaned_df)
                            source_files.append({
                                'filename': table['filename'],
                                'table_index': table['table_index'],
                                'original_columns': table['original_columns']
                            })
                    
                    # Объединяем без изменения данных
                    try:
                        if dfs_to_merge:
                            merged_df = pd.concat(dfs_to_merge, ignore_index=True)
                            # Дополнительно удаляем пустые столбцы после объединения
                            merged_df = remove_empty_columns(merged_df)
                            
                            if not merged_df.empty:
                                merged_results.append({
                                    'filename': f"Объединенная_{group_counter}",
                                    'filepath': '; '.join(set([t['filepath'] for t in group_tables])),
                                    'df': merged_df,
                                    'table_index': 1,
                                    'shape': merged_df.shape,
                                    'columns': list(merged_df.columns),
                                    'original_columns': group_tables[0]['original_columns'],
                                    'normalized_headers': key,
                                    'num_columns': len(merged_df.columns),
                                    'is_merged': True,
                                    'merged_from': len(group_tables),
                                    'source_files': source_files,
                                    'raw_data': True
                                })
                                group_counter += 1
                            else:
                                # Если после удаления пустых столбцов таблица пустая
                                for table in group_tables:
                                    merged_results.append(table)
                        else:
                            # Если все таблицы после очистки пустые
                            for table in group_tables:
                                merged_results.append(table)
                    except Exception as e:
                        # В случае ошибки оставляем таблицы отдельно
                        for table in group_tables:
                            merged_results.append(table)
            
        elif merge_by == 'columns_count':
            # Группируем по количеству столбцов
            groups = defaultdict(list)
            
            for table in tables_data:
                key = table['num_columns']
                groups[key].append(table)
            
            # Объединяем таблицы с одинаковым количеством столбцов
            merged_results = []
            group_counter = 1
            
            for num_cols, group_tables in groups.items():
                if len(group_tables) == 1:
                    # Удаляем пустые столбцы у одиночной таблицы
                    table = group_tables[0]
                    if not table['df'].empty:
                        table['df'] = remove_empty_columns(table['df'])
                        table['shape'] = table['df'].shape
                        table['num_columns'] = len(table['df'].columns)
                        table['columns'] = list(table['df'].columns)
                    merged_results.append(table)
                else:
                    # Объединяем, сохраняя оригинальные данные
                    dfs_to_merge = []
                    source_files = []
                    
                    for table in group_tables:
                        # Очищаем пустые столбцы перед объединением
                        cleaned_df = remove_empty_columns(table['df'])
                        if not cleaned_df.empty:
                            dfs_to_merge.append(cleaned_df)
                            source_files.append({
                                'filename': table['filename'],
                                'table_index': table['table_index']
                            })
                    
                    try:
                        if dfs_to_merge:
                            merged_df = pd.concat(dfs_to_merge, ignore_index=True)
                            # Дополнительно удаляем пустые столбцы после объединения
                            merged_df = remove_empty_columns(merged_df)
                            
                            if not merged_df.empty:
                                merged_results.append({
                                    'filename': f"Объединенная_по_столбцам_{group_counter}",
                                    'filepath': '; '.join(set([t['filepath'] for t in group_tables])),
                                    'df': merged_df,
                                    'table_index': 1,
                                    'shape': merged_df.shape,
                                    'columns': list(merged_df.columns),
                                    'original_columns': [f"Column_{i+1}" for i in range(len(merged_df.columns))],
                                    'normalized_headers': None,
                                    'num_columns': len(merged_df.columns),
                                    'is_merged': True,
                                    'merged_from': len(group_tables),
                                    'source_files': source_files,
                                    'merge_type': 'columns_count',
                                    'raw_data': True
                                })
                                group_counter += 1
                            else:
                                for table in group_tables:
                                    merged_results.append(table)
                        else:
                            for table in group_tables:
                                merged_results.append(table)
                    except Exception as e:
                        for table in group_tables:
                            merged_results.append(table)
        
        return merged_results

    # === НОВОЕ: Функция для параллельного парсинга с поддержкой остановки ===
    def parse_files_parallel(root_path, max_workers=4):
        """Параллельный парсинг файлов с поддержкой остановки"""
        results = []
        found_files = 0
        file_list = []
       
        # Сбрасываем флаг остановки в начале
        st.session_state.stop_processing = False
        st.session_state.processing_cancelled = False
        
        # Собираем все файлы, исключая системные папки
        for dirpath, dirs, filenames in os.walk(root_path):
            # Исключаем системные папки из обхода
            dirs[:] = [d for d in dirs if d not in SYSTEM_DIRS and not d.startswith('.')]
            
            for filename in filenames:
                # Исключаем системные файлы
                if filename.startswith('.') or filename in SYSTEM_DIRS:
                    continue
                
                if filename.lower().endswith(('.txt', '.html', '.htm', '.csv')):
                    full_path = os.path.join(dirpath, filename)
                    file_list.append(full_path)
                    found_files += 1
        
        # Прогресс бар
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Контейнер для кнопки остановки
        stop_button_container = st.empty()
        
        # Показываем кнопку остановки во время обработки
        with stop_button_container.container():
            col1, col2, col3 = st.columns([3, 2, 3])
            with col2:
                stop_btn = st.button(
                    "⏹️ ОСТАНОВИТЬ", 
                    type="secondary", 
                    use_container_width=True,
                    key="stop_processing_btn"
                )
                if stop_btn:
                    st.session_state.stop_processing = True
                    st.warning("⏹️ Остановка обработки...")
                    st.rerun()
        
        # Параллельный парсинг с проверкой остановки
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Создаем futures для всех файлов
            future_to_file = {}
            for file_path in file_list:
                if check_stop():
                    break
                future = executor.submit(parse_single_file, file_path)
                future_to_file[future] = file_path
            
            # Обрабатываем результаты
            for i, future in enumerate(as_completed(future_to_file)):
                # Проверяем остановку
                if check_stop():
                    # Отменяем оставшиеся задачи
                    for f in future_to_file:
                        f.cancel()
                    break
                
                file_path = future_to_file[future]
                try:
                    file_results = future.result()
                    if file_results:
                        results.extend(file_results)
                except:
                    pass
                
                # Обновление прогресса
                progress = (i + 1) / len(file_list) if file_list else 0
                progress_bar.progress(progress)
                status_text.text(f"Обработано {i+1}/{len(file_list)} файлов. Найдено таблиц: {len(results)}")
        
        # Убираем контейнер с кнопкой остановки
        stop_button_container.empty()
        
        progress_bar.empty()
        status_text.empty()
        
        return results, found_files

    def apply_excel_styles(writer):
        """Наносит стили на все листы книги."""
        workbook = writer.book
        
        thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        # Цвета
        header_fill = PatternFill(start_color="EADBAF", end_color="EADBAF", fill_type="solid")
        yellow_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
        merged_fill = PatternFill(start_color="E6F3FF", end_color="E6F3FF", fill_type="solid")
        
        font_header = Font(bold=True, size=11)
        font_normal = Font(size=10)
        font_merged = Font(size=10, italic=True, color="0066CC")
        
        align_center = Alignment(horizontal='center', vertical='center', wrap_text=True)
        align_left = Alignment(horizontal='left', vertical='center', wrap_text=True)
        
        for sheet in workbook.worksheets:
            if sheet.max_row == 0 or sheet.max_column == 0:
                continue
            
            is_merged_sheet = "Объединенная" in sheet.title
            
            # Автоподбор ширины колонок (только для отображения)
            for column in sheet.columns:
                max_length = 0
                column_letter = get_column_letter(column[0].column)
                for cell in column:
                    try:
                        cell_value = cell.value
                        if cell_value is not None:
                            cell_length = len(str(cell_value))
                            if cell_length > max_length:
                                max_length = cell_length
                    except:
                        pass
                adjusted_width = min(max_length + 2, 100)
                sheet.column_dimensions[column_letter].width = adjusted_width
            
            # Стили заголовков
            for cell in sheet[1]:
                if is_merged_sheet:
                    cell.fill = merged_fill
                    cell.font = font_merged
                else:
                    cell.fill = header_fill
                    cell.font = font_header
                cell.alignment = align_center
                cell.border = thin_border
            
            # Стили данных (НЕ меняем значения, только оформление)
            for row in sheet.iter_rows(min_row=2, max_row=sheet.max_row):
                for col_idx, cell in enumerate(row, start=1):
                    if is_merged_sheet:
                        cell.font = font_merged
                    else:
                        cell.font = font_normal
                    cell.border = thin_border
                    
                    # Желтые ячейки для 3 и 5 колонок (только оформление)
                    if col_idx == 3 or col_idx == 5:
                        cell.fill = yellow_fill
                        cell.alignment = align_center
                    # Выравнивание влево для 2 и 6 колонок
                    elif col_idx == 2 or col_idx == 6:
                        cell.alignment = align_left
                    # Остальные по центру
                    else:
                        cell.alignment = align_center
            
            # Замораживаем заголовок
            sheet.freeze_panes = 'A2'

    # === ОСНОВНОЙ ИНТЕРФЕЙС ===
    title_name("📰 Парсер Таблиц из HTML/TXT в Excel")
    
    # Получаем список доступных папок
    available_folders = get_data_folders()
    
    # Определяем индекс по умолчанию для selectbox
    default_index = 0
    
    # Если есть сохраненная папка и она в списке, используем её индекс
    if st.session_state.selected_folder and st.session_state.selected_folder in available_folders:
        try:
            default_index = available_folders.index(st.session_state.selected_folder)
        except ValueError:
            default_index = 0
            st.session_state.selected_folder = available_folders[0] if available_folders else None
    
    col1, col2, col3 = st.columns([3, 1, 1])
    
    with col1:
        # Создаем selectbox с безопасным индексом
        if available_folders:
            folder = st.selectbox(
                "Выберите папку для обработки:",
                options=available_folders,
                index=default_index,
                help=f"Выберите папку из списка доступных в директории '{BASE_PATH}'",
                key="folder_selectbox"
            )
            
            # Сохраняем выбранную папку
            st.session_state.selected_folder = folder
            
            # Проверяем, изменилась ли папка
            if "previous_folder" not in st.session_state:
                st.session_state.previous_folder = folder
            
            if st.session_state.previous_folder != folder:
                st.session_state.folder_changed = True
                st.session_state.previous_folder = folder
                # Очищаем предыдущие результаты при смене папки
                st.session_state.processed_data = None
                st.session_state.found_files_count = 0
        else:
            st.error("❌ Нет доступных папок для обработки")
            folder = None
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        btn_parse = st.button(
            "🔍 Найти таблицы",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.get('processing', False) or not available_folders
        )
    
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        btn_clear = st.button(
            "🧹 Очистить",
            use_container_width=True,
            disabled=st.session_state.get('processing', False)
        )
    
    # Информация о выбранной папке
    if folder:
        folder_path = folder if folder == "." else os.path.join(BASE_PATH, folder)
        
        if os.path.exists(folder_path):
            # Считаем файлы в выбранной папке, исключая системные
            file_count = 0
            
            for root, dirs, files in os.walk(folder_path):
                # Исключаем системные папки из обхода
                dirs[:] = [d for d in dirs if d not in SYSTEM_DIRS and not d.startswith('.')]
                
                for file in files:
                    if file.lower().endswith(('.txt', '.html', '.htm', '.csv')):
                        # Исключаем системные файлы
                        if file.startswith('.') or file in SYSTEM_DIRS:
                            continue
                        file_count += 1
            
            st.info(f"📁 Папка: `{folder_path}` (Файлов для обработки: {file_count})")
        else:
            st.info(f"📁 Папка: `{folder_path}` не найдена")
    
    st.divider()
    
    # Настройки
    with st.expander(f"⚙️ Настройки", expanded=False):
        col_1, col_2 = st.columns([2, 2])
        
        with col_1:
            merge_option = st.radio(
                "Режим объединения:",
                options=['no_merge', 'headers', 'columns_count'],
                format_func=lambda x: {
                    'no_merge': '❌ Не объединять',
                    'headers': '📋 По одинаковым заголовкам',
                    'columns_count': '🔢 По количеству столбцов'
                }[x],
                index=0,
                help="""
                Внимание: данные НЕ изменяются при объединении!
                Сохраняются все пробелы, переносы и специальные символы.
                """,
                key="merge_option"
            )
            st.session_state.merge_mode = merge_option
        
        with col_2:
            max_workers = st.slider(
                "Потоки для обработки",
                min_value=1,
                max_value=8,
                value=4,
                help="Больше потоков - быстрее обработка",
                key="max_workers"
            )
        
        st.divider()
        
        out_name = st.text_input(
            "Название файла",
            value="parsed_tables.xlsx",
            help="Имя выходного Excel файла"
        )
    
    if btn_clear:
        st.session_state.processed_data = None
        st.session_state.found_files_count = 0
        st.session_state.folder_changed = False
        st.session_state.stop_processing = False
        st.session_state.processing_cancelled = False
        st.rerun()
    
    st.divider()
    
    # Обработка
    if btn_parse and not st.session_state.get('processing', False) and folder:
        # Определяем полный путь к выбранной папке
        if folder == ".":
            target_folder = "."
        else:
            target_folder = os.path.join(BASE_PATH, folder)
        
        if not os.path.exists(target_folder):
            st.error(f"❌ Папка не найдена: `{target_folder}`")
            if available_folders:
                st.info(f"Доступные папки: {', '.join(available_folders)}")
        else:
            st.session_state.processing = True
            st.session_state.processing_cancelled = False
            
            with st.spinner(f"🔍 Поиск и обработка файлов в '{folder}'..."):
                try:
                    # Парсим файлы
                    data, count = parse_files_parallel(target_folder, max_workers)
                    
                    # Проверяем, не была ли остановлена обработка
                    if st.session_state.processing_cancelled:
                        st.warning("⏹️ Обработка была остановлена пользователем")
                        st.session_state.processed_data = None
                        st.session_state.found_files_count = 0
                    else:
                        # Объединяем таблицы
                        merged_data = merge_tables_by_headers(data, st.session_state.merge_mode)
                        
                        st.session_state.processed_data = merged_data
                        st.session_state.found_files_count = count
                        st.session_state.folder_changed = False
                        
                        if data:
                            st.success(f"✅ Обработка завершена! Найдено таблиц: {len(data)}")
                    
                except Exception as e:
                    if not st.session_state.processing_cancelled:
                        st.error(f"Ошибка при обработке: {str(e)}")
                        st.code(traceback.format_exc())
                
                st.session_state.processing = False
                st.rerun()
    
    # Показ результатов (только если не было остановки)
    if st.session_state.processed_data is not None and not st.session_state.processing_cancelled:
        data = st.session_state.processed_data
        
        if data:
            # Статистика
            original_tables = sum(1 for t in data if not t.get('is_merged', False))
            merged_tables = sum(1 for t in data if t.get('is_merged', False))
            total_rows = sum([item['df'].shape[0] for item in data])
            
            st.success("✅ Все данные сохранены в исходном виде (пробелы, переносы, символы)")
            
            # Создание Excel файла
            with st.spinner("🔄 Создание Excel файла..."):
                buffer = io.BytesIO()
                
                with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                    for i, item in enumerate(data):
                        # Создаем имя листа
                        if item.get('is_merged', False):
                            base_name = item['filename']
                            merged_count = item.get('merged_from', 1)
                            sheet_name = f"{base_name}_{merged_count}табл"
                        else:
                            base_name = re.sub(r'[\\/*?:\[\]]', '', item['filename'])
                            base_name = base_name.replace('.', '_')[:25]
                            sheet_name = f"{base_name}_{item['table_index']}"
                        
                        sheet_name = sheet_name[:31]
                        
                        # Делаем имя уникальным
                        original_name = sheet_name
                        counter = 1
                        while sheet_name in writer.book.sheetnames:
                            sheet_name = f"{original_name}_{counter}"
                            counter += 1
                            sheet_name = sheet_name[:31]
                        
                        # Сохраняем DataFrame как есть (уже очищенный от пустых столбцов)
                        df_to_save = item['df'].copy()
                        
                        # Финальная проверка и удаление пустых столбцов (на всякий случай)
                        df_to_save = remove_empty_columns(df_to_save)
                        
                        if df_to_save.empty:
                            continue  # Пропускаем полностью пустые таблицы
                        
                        # Добавляем информацию об источниках для объединенных таблиц
                        if item.get('is_merged', False):
                            # Вставляем строку с информацией в начало
                            info_text = f"Объединено из {item.get('merged_from', 1)} таблиц"
                            info_row = pd.DataFrame([[info_text] + [''] * (len(df_to_save.columns) - 1)], 
                                                   columns=df_to_save.columns)
                            df_to_save = pd.concat([info_row, df_to_save], ignore_index=True)
                        
                        # Сохраняем в Excel (без индекса)
                        df_to_save.to_excel(
                            writer,
                            sheet_name=sheet_name,
                            index=False
                        )
                    
                    # Применяем стили (только оформление)
                    apply_excel_styles(writer)
                
                buffer.seek(0)
                
                # Кнопка скачивания
                st.download_button(
                    label="📥 Скачать Excel файл",
                    data=buffer,
                    file_name=out_name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                    help="Все данные сохранены в исходном виде"
                )
            
            # Предпросмотр
            with st.expander(f"👁️ Найдено таблиц: `{len(data)}`, Из них объединено: `{merged_tables}`, Всего строк: `{total_rows}`", expanded=True):
                tab1, tab2 = st.tabs(["📊 Данные как есть", "🔍 Исходные значения"])
                
                with tab1:
                    for i, item in enumerate(data[:3]):
                        with st.container():
                            st.write(f"`#{i+1}` {item['filename']}")
                            if item.get('is_merged', False):
                                st.info(f"Объединена из {item.get('merged_from', 1)} таблиц")
                            
                            # Показываем DataFrame с сохраненными данными
                            st.dataframe(
                                item['df'].head(20),
                                use_container_width=True,
                                hide_index=True,
                                height=200
                            )
                            if len(item['df']) > 20:
                                st.caption(f"Показано 20 из {len(item['df'])} строк")
                            st.divider()
                
                with tab2:
                    st.info("Здесь показаны точные значения из ячеек (со всеми пробелами и символами)")
                    for i, item in enumerate(data[:2]):
                        with st.container():
                            st.write(f"**{item['filename']}** - первые 5 строк:")
                            # Показываем сырые значения
                            for row_idx in range(min(5, len(item['df']))):
                                row_data = item['df'].iloc[row_idx]
                                st.text(f"Строка {row_idx+1}: {dict(row_data)}")
                            st.divider()
            
            # Детальная информация
            with st.expander("📋 Подробная информация о таблицах"):
                for i, item in enumerate(data[:10]):
                    with st.container():
                        cols = st.columns([2, 1, 1, 2])
                        with cols[0]:
                            st.write(f"**{i+1}. {item['filename']}**")
                            if item.get('is_merged', False):
                                st.caption(f"Объединена из {item.get('merged_from', 1)} таблиц")
                        with cols[1]:
                            st.write(f"{item['shape'][0]}×{item['shape'][1]}")
                        with cols[2]:
                            st.write(f"{len(item['df'].columns)} кол.")
                        with cols[3]:
                            # Показываем первые 3 названия столбцов
                            cols_preview = ', '.join(item['df'].columns[:3])
                            if len(item['df'].columns) > 3:
                                cols_preview += f"... (+{len(item['df'].columns)-3})"
                            st.caption(cols_preview)
                        st.divider()
        
        else:
            st.warning("⚠️ Таблиц не найдено")
            st.info(f"Проверено файлов: {st.session_state.found_files_count}")
            
            with st.expander("🔧 Советы по поиску"):
                st.markdown("""
                1. Проверьте что файлы содержат табличные данные
                2. Попробуйте другую папку
                3. Данные сохраняются как есть, включая пробелы
                """)
    
    # Информация при первом запуске
    elif not st.session_state.processing:
        with st.expander("ℹ️ Важная информация о сохранении данных"):
            st.markdown("""
            #### **Что происходит с заголовками:**
            - Оригинальные имена столбцов сохраняются
            - Добавляются суффиксы только при дубликатах
            - Все изменения только для уникальности имен
            
            #### **Режимы объединения:**
            - **По заголовкам** - объединяет таблицы с одинаковыми заголовками
            - **По столбцам** - объединяет таблицы с одинаковым числом столбцов
            - **Без объединения** - каждая таблица отдельно
            
            #### **Технические детали:**
            - Все данные преобразуются в строковый тип для сохранения
            - Excel форматирование применяется поверх данных
            - Ширина колонок подбирается автоматически
            - Закрепляются заголовки для удобства просмотра
            """)
