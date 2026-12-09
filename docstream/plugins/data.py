# plugins/data.py
import re
import pandas as pd
from pathlib import Path
import streamlit as st
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from .ui_utils import log
from .config import DATA_DIR, OUTPUT_DIR
from typing import List

def get_feather_files() -> list[str]:
    try:
        return sorted([f.name for f in DATA_DIR.glob("*.feather")])
    except Exception as e:
        log(f"Ошибка чтения feather файлов: {e}", "error")
        return []

def load_feather(filename: str) -> pd.DataFrame:
    try:
        return pd.read_feather(DATA_DIR / filename)
    except Exception as e:
        log(f"Ошибка загрузки feather файла {filename}: {e}", "error")
        raise

def normalize_amount(value: str) -> str:
    if not value or value == "0":
        return "0"
    cleaned = re.sub(r'[^\d.,]', '', value)
    if not cleaned:
        return "0"
    parts = re.split(r'[.,]', cleaned)
    if len(parts) == 1:
        return parts[0]
    else:
        return parts[0] + "," + parts[1][:2]

def normalize_date(value: str) -> str:
    if not value:
        return ""
    match = re.search(r'(\d{1,2})[./-](\d{1,2})[./-](\d{4})', value)
    if match:
        d, m, y = match.groups()
        return f"{d.zfill(2)}.{m.zfill(2)}.{y}"
    return value

def create_styled_excel(df: pd.DataFrame, output_path: Path, sheet_name: str = 'Результаты') -> Path:
    """
    Создает стилизованный Excel файл с возможностью указания имени листа
    
    Args:
        df: DataFrame с данными
        output_path: Путь для сохранения файла
        sheet_name: Название листа (по умолчанию 'Результаты')
    
    Returns:
        Path: Путь к сохраненному файлу
    """
    # Используем контекстный менеджер для автоматического закрытия writer
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
        workbook = writer.book
        worksheet = writer.sheets[sheet_name]

        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        success_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
        error_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        thin_border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )

        # Применяем стили к заголовкам
        for col_num, value in enumerate(df.columns.values, 1):
            cell = worksheet.cell(row=1, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
            cell.border = thin_border
            column_letter = get_column_letter(col_num)
            max_length = max(len(str(value)), df[value].astype(str).str.len().max())
            worksheet.column_dimensions[column_letter].width = min(max_length + 2, 30)

        # Применяем стили к данным
        for row in range(2, len(df) + 2):
            for col in range(1, len(df.columns) + 1):
                cell = worksheet.cell(row=row, column=col)
                cell.border = thin_border
                if 'status' in df.columns:
                    status_col_idx = df.columns.get_loc('status') + 1
                    if col == status_col_idx:
                        status_value = worksheet.cell(row=row, column=col).value
                        if status_value == 'success':
                            cell.fill = success_fill
                        elif status_value in ['error', 'json_error', 'no_json', 'api_error', 'exception']:
                            cell.fill = error_fill

        worksheet.auto_filter.ref = worksheet.dimensions
        worksheet.freeze_panes = 'A2'
        
    log(f"✅ Создан стилизованный Excel файл: {output_path.name}", "ok")
    return output_path

def create_excel_with_multiple_sheets(dataframes: dict, output_path: Path) -> Path:
    """
    Создает Excel файл с несколькими листами
    
    Args:
        dataframes: Словарь {название_листа: DataFrame}
        output_path: Путь для сохранения файла
    
    Returns:
        Path: Путь к сохраненному файлу
    """
    try:
        # Используем контекстный менеджер для автоматического закрытия writer
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            for sheet_name, df in dataframes.items():
                df.to_excel(writer, index=False, sheet_name=sheet_name)
                worksheet = writer.sheets[sheet_name]
                
                # Применяем стили к каждому листу
                header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                header_font = Font(bold=True, color="FFFFFF", size=11)
                header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                thin_border = Border(
                    left=Side(style='thin'), right=Side(style='thin'),
                    top=Side(style='thin'), bottom=Side(style='thin')
                )
                
                # Стили для заголовков
                for col_num, value in enumerate(df.columns.values, 1):
                    cell = worksheet.cell(row=1, column=col_num)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = header_alignment
                    cell.border = thin_border
                    column_letter = get_column_letter(col_num)
                    max_length = max(len(str(value)), df[value].astype(str).str.len().max())
                    worksheet.column_dimensions[column_letter].width = min(max_length + 2, 30)
                
                # Стили для данных
                for row in range(2, len(df) + 2):
                    for col in range(1, len(df.columns) + 1):
                        cell = worksheet.cell(row=row, column=col)
                        cell.border = thin_border
                
                worksheet.auto_filter.ref = worksheet.dimensions
                worksheet.freeze_panes = 'A2'
        
        log(f"✅ Создан Excel файл с {len(dataframes)} листами: {output_path.name}", "ok")
        return output_path
        
    except Exception as e:
        log(f"❌ Ошибка создания Excel с несколькими листами: {e}", "error")
        raise

# Альтернативный вариант с использованием метода .close() если нужен больший контроль
def create_styled_excel_alternative(df: pd.DataFrame, output_path: Path, sheet_name: str = 'Результаты') -> Path:
    """
    Альтернативная версия с явным вызовом .close()
    """
    writer = None
    try:
        writer = pd.ExcelWriter(output_path, engine='openpyxl')
        df.to_excel(writer, index=False, sheet_name=sheet_name)
        workbook = writer.book
        worksheet = writer.sheets[sheet_name]

        # Применяем стили к каждому листу
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        thin_border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )

        # Стили для заголовков
        for col_num, value in enumerate(df.columns.values, 1):
            cell = worksheet.cell(row=1, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
            cell.border = thin_border
            column_letter = get_column_letter(col_num)
            max_length = max(len(str(value)), df[value].astype(str).str.len().max())
            worksheet.column_dimensions[column_letter].width = min(max_length + 2, 30)

        # Стили для данных
        for row in range(2, len(df) + 2):
            for col in range(1, len(df.columns) + 1):
                cell = worksheet.cell(row=row, column=col)
                cell.border = thin_border

        worksheet.auto_filter.ref = worksheet.dimensions
        worksheet.freeze_panes = 'A2'

        # Вместо writer.save() используем writer.close()
        writer.close()
        log(f"✅ Создан стилизованный Excel файл: {output_path.name}", "ok")
        return output_path
        
    except Exception as e:
        if writer is not None:
            writer.close()
        log(f"❌ Ошибка создания Excel файла: {e}", "error")
        raise
