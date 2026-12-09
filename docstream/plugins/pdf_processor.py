import os
os.environ['STREAMLIT_SERVER_ENABLE_ALTAIR'] = 'false'

import pandas as pd
import fitz  # PyMuPDF
import tempfile
import shutil
import zipfile
import time
from datetime import datetime
import streamlit as st



def extract_text_from_pdf(pdf_path):
    """
    Извлечение текста из PDF файла с определением типа документа
    
    Args:
        pdf_path (str): Путь к PDF файлу
        
    Returns:
        tuple: (текст, количество страниц, тип документа)
    """
    try:
        doc = fitz.open(pdf_path)
        text = ""
        page_count = len(doc)
        
        # Извлекаем текст со всех страниц
        for page_num in range(page_count):
            page = doc[page_num]
            text += page.get_text()
        
        doc.close()
        
        # Определяем тип документа
        if len(text.strip()) > 100:  # Если текста больше 100 символов
            doc_type = "ТЕКСТ"
        else:
            doc_type = "СКАН"
            
        return text, page_count, doc_type
        
    except Exception as e:
        print(f"Ошибка при обработке PDF {pdf_path}: {str(e)}")
        return "", 0, "ОШИБКА"

def count_pdf_files(folder_path):
    """Подсчет PDF файлов в папке и подпапках"""
    pdf_count = 0
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith('.pdf') or file.lower().endswith('.PDF'):
                pdf_count += 1
    return pdf_count

def get_all_file_extensions(folder_path):
    """Получение всех расширений файлов в папке"""
    extensions = set()
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            _, ext = os.path.splitext(file)
            if ext:
                extensions.add(ext.lower())
    return sorted(list(extensions))

def process_pdf_folder_enhanced(folder_path, create_archives=True, show_progress=True, exclude_dirs=None):
    """
    Улучшенная обработка PDF файлов в папке
    
    Args:
        folder_path (str): Путь к папке с PDF файлами
        create_archives (bool): Создавать ли архивы по категориям
        show_progress (bool): Показывать ли прогресс-бар
        exclude_dirs (list): Список папок для исключения
        
    Returns:
        tuple: (DataFrame с результатами, статистика)
    """
    results = []
    stats = {
        'total_pdf': 0,
        'text_docs': 0,
        'scans': 0,
        'errors': 0,
        'start_time': datetime.now()
    }
    
    # Считаем общее количество PDF файлов
    total_files = count_pdf_files(folder_path)
    stats['total_pdf'] = total_files
    
    if total_files == 0:
        return pd.DataFrame(), stats
    
    # Создаем прогресс-бар если нужно
    progress_bar = None
    status_text = None
    if show_progress:
        progress_bar = st.progress(0)
        status_text = st.empty()
    
    processed_count = 0
    
    # Обрабатываем файлы
    for root, dirs, files in os.walk(folder_path):
        # Пропускаем исключенные папки
        if exclude_dirs:
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
        
        for file in files:
            if file.lower().endswith('.pdf') or file.lower().endswith('.PDF'):
                file_path = os.path.join(root, file)
                
                # Обновляем прогресс
                if show_progress and progress_bar:
                    progress = (processed_count + 1) / total_files
                    progress_bar.progress(progress)
                    status_text.text(f"Обработка PDF: {file} ({processed_count + 1}/{total_files})")
                
                # Обрабатываем PDF файл
                try:
                    text, page_count, doc_type = extract_text_from_pdf(file_path)
                    
                    result = {
                        'file_name': file,
                        'file_path': file_path,
                        'full_path': file_path,
                        'content': text,
                        'content_length': len(text),
                        'page_count': page_count,
                        'document_type': doc_type,
                        'file_type': 'PDF',
                        'file_extension': '.pdf',
                        'processing_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    
                    results.append(result)
                    
                    # Обновляем статистику
                    if doc_type == "ТЕКСТ":
                        stats['text_docs'] += 1
                    elif doc_type == "СКАН":
                        stats['scans'] += 1
                    elif doc_type == "ОШИБКА":
                        stats['errors'] += 1
                        
                except Exception as e:
                    stats['errors'] += 1
                    print(f"Ошибка при обработке {file_path}: {str(e)}")
                
                processed_count += 1
                
                # Небольшая задержка для визуализации прогресса
                if show_progress:
                    time.sleep(0.01)
    
    # Завершаем статистику
    stats['end_time'] = datetime.now()
    stats['processing_time'] = (stats['end_time'] - stats['start_time']).total_seconds()
    
    # Создаем DataFrame
    df = pd.DataFrame(results)
    
    # Очищаем прогресс-бар
    if show_progress and progress_bar:
        progress_bar.empty()
        if status_text:
            status_text.empty()
    
    return df, stats

def create_pdf_archive(pdf_files, archive_name):
    """
    Создание ZIP архива с PDF файлами
    
    Args:
        pdf_files (list): Список путей к PDF файлам
        archive_name (str): Имя архива
        
    Returns:
        str: Путь к созданному архиву
    """
    try:
        temp_dir = tempfile.mkdtemp()
        archive_path = os.path.join(temp_dir, archive_name)
        
        with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for pdf_file in pdf_files:
                if os.path.exists(pdf_file):
                    zipf.write(pdf_file, os.path.basename(pdf_file))
        
        return archive_path
        
    except Exception as e:
        print(f"Ошибка при создании архива: {str(e)}")
        return None

def analyze_pdf_content(text):
    """
    Анализ содержания PDF текста
    
    Args:
        text (str): Текст из PDF
        
    Returns:
        dict: Статистика анализа
    """
    if not text:
        return {
            'word_count': 0,
            'char_count': 0,
            'line_count': 0,
            'avg_word_length': 0
        }
    
    words = text.split()
    lines = text.split('\n')
    
    return {
        'word_count': len(words),
        'char_count': len(text),
        'line_count': len(lines),
        'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0
    }

def is_scanned_pdf(pdf_path):
    """
    Простая проверка является ли PDF сканированным изображением
    
    Args:
        pdf_path (str): Путь к PDF файлу
        
    Returns:
        bool: True если вероятно сканированный документ
    """
    try:
        doc = fitz.open(pdf_path)
        text = ""
        
        # Проверяем первые 3 страницы
        for page_num in range(min(3, len(doc))):
            page = doc[page_num]
            text += page.get_text()
        
        doc.close()
        
        # Если текста очень мало - вероятно сканированный документ
        return len(text.strip()) < 50
        
    except Exception:
        return True  # В случае ошибки считаем сканированным

def get_pdf_metadata(pdf_path):
    """
    Получение метаданных PDF файла
    
    Args:
        pdf_path (str): Путь к PDF файлу
        
    Returns:
        dict: Метаданные документа
    """
    try:
        doc = fitz.open(pdf_path)
        metadata = doc.metadata
        doc.close()
        
        return {
            'title': metadata.get('title', ''),
            'author': metadata.get('author', ''),
            'subject': metadata.get('subject', ''),
            'keywords': metadata.get('keywords', ''),
            'creator': metadata.get('creator', ''),
            'producer': metadata.get('producer', ''),
            'creation_date': metadata.get('creationDate', ''),
            'modification_date': metadata.get('modDate', '')
        }
        
    except Exception as e:
        return {'error': str(e)}

# Дополнительные функции для работы с PDF

def extract_images_from_pdf(pdf_path, output_folder):
    """
    Извлечение изображений из PDF файла
    
    Args:
        pdf_path (str): Путь к PDF файлу
        output_folder (str): Папка для сохранения изображений
        
    Returns:
        list: Список путей к извлеченным изображениям
    """
    try:
        os.makedirs(output_folder, exist_ok=True)
        doc = fitz.open(pdf_path)
        image_paths = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images()
            
            for img_index, img in enumerate(image_list):
                xref = img[0]
                pix = fitz.Pixmap(doc, xref)
                
                if pix.n - pix.alpha < 4:  # RGB
                    img_path = os.path.join(output_folder, f"page_{page_num + 1}_img_{img_index + 1}.png")
                    pix.save(img_path)
                    image_paths.append(img_path)
                
                pix = None
        
        doc.close()
        return image_paths
        
    except Exception as e:
        print(f"Ошибка при извлечении изображений: {str(e)}")
        return []

def merge_pdfs(pdf_list, output_path):
    """
    Объединение нескольких PDF файлов в один
    
    Args:
        pdf_list (list): Список путей к PDF файлам
        output_path (str): Путь для результирующего PDF
        
    Returns:
        bool: True если успешно
    """
    try:
        result_pdf = fitz.open()
        
        for pdf_path in pdf_list:
            if os.path.exists(pdf_path):
                pdf_doc = fitz.open(pdf_path)
                result_pdf.insert_pdf(pdf_doc)
                pdf_doc.close()
        
        result_pdf.save(output_path)
        result_pdf.close()
        return True
        
    except Exception as e:
        print(f"Ошибка при объединении PDF: {str(e)}")
        return False

def split_pdf_by_pages(pdf_path, output_folder, pages_per_split=10):
    """
    Разделение PDF файла на части по количеству страниц
    
    Args:
        pdf_path (str): Путь к PDF файлу
        output_folder (str): Папка для сохранения частей
        pages_per_split (int): Количество страниц в каждой части
        
    Returns:
        list: Список путей к созданным PDF файлам
    """
    try:
        os.makedirs(output_folder, exist_ok=True)
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        output_files = []
        
        for start_page in range(0, total_pages, pages_per_split):
            end_page = min(start_page + pages_per_split, total_pages)
            output_pdf = fitz.open()
            
            output_pdf.insert_pdf(doc, from_page=start_page, to_page=end_page-1)
            
            output_filename = f"pages_{start_page + 1}_{end_page}.pdf"
            output_path = os.path.join(output_folder, output_filename)
            output_pdf.save(output_path)
            output_pdf.close()
            
            output_files.append(output_path)
        
        doc.close()
        return output_files
        
    except Exception as e:
        print(f"Ошибка при разделении PDF: {str(e)}")
        return []

# Функции для интеграции с основным приложением

def get_pdf_stats_from_dataframe(df):
    """
    Получение статистики по PDF файлам из DataFrame
    
    Args:
        df (pd.DataFrame): DataFrame с результатами обработки
        
    Returns:
        dict: Статистика PDF файлов
    """
    if df.empty:
        return {}
    
    pdf_df = df[df['file_extension'] == '.pdf']
    
    if pdf_df.empty:
        return {}
    
    return {
        'total_pdf_files': len(pdf_df),
        'text_pdfs': len(pdf_df[pdf_df['document_type'] == 'ТЕКСТ']),
        'scanned_pdfs': len(pdf_df[pdf_df['document_type'] == 'СКАН']),
        'error_pdfs': len(pdf_df[pdf_df['document_type'] == 'ОШИБКА']),
        'total_pages': pdf_df['page_count'].sum(),
        'avg_pages_per_pdf': pdf_df['page_count'].mean(),
        'total_text_length': pdf_df['content_length'].sum(),
        'avg_text_length': pdf_df['content_length'].mean()
    }

def export_pdf_analysis_report(df, output_path):
    """
    Экспорт отчета по анализу PDF файлов
    
    Args:
        df (pd.DataFrame): DataFrame с результатами обработки
        output_path (str): Путь для сохранения отчета
        
    Returns:
        bool: True если успешно
    """
    try:
        pdf_df = df[df['file_extension'] == '.pdf']
        
        if pdf_df.empty:
            return False
        
        report = {
            'Общая статистика PDF': {
                'Всего PDF файлов': len(pdf_df),
                'Текстовые PDF': len(pdf_df[pdf_df['document_type'] == 'ТЕКСТ']),
                'Сканированные PDF': len(pdf_df[pdf_df['document_type'] == 'СКАН']),
                'PDF с ошибками': len(pdf_df[pdf_df['document_type'] == 'ОШИБКА']),
                'Общее количество страниц': pdf_df['page_count'].sum(),
                'Среднее страниц на PDF': round(pdf_df['page_count'].mean(), 1),
                'Общий объем текста': f"{pdf_df['content_length'].sum():,} символов",
                'Средний объем текста': f"{pdf_df['content_length'].mean():.0f} символов"
            },
            'Топ-5 самых больших PDF по тексту': pdf_df.nlargest(5, 'content_length')[['file_name', 'content_length', 'page_count']].to_dict('records'),
            'Топ-5 самых больших PDF по страницам': pdf_df.nlargest(5, 'page_count')[['file_name', 'page_count', 'content_length']].to_dict('records')
        }
        
        # Сохраняем отчет в JSON
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        return True
        
    except Exception as e:
        print(f"Ошибка при экспорте отчета: {str(e)}")
        return False
