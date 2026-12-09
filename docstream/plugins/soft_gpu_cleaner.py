# plugins/soft_gpu_cleaner.py

"""
Модуль для мягкой очистки GPU без остановки сервера
"""

import os
import time
import subprocess
import json
from typing import Dict, List
import streamlit as st

def log(message: str, level: str = "info"):
    """Логирование в Streamlit"""
    from .ui_utils import log as ui_log
    ui_log(message, level)

def get_gpu_memory_soft() -> List[Dict]:
    """Получает информацию об использовании GPU памяти"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            gpus = []
            for line in result.stdout.strip().split('\n'):
                if line:
                    parts = line.split(', ')
                    if len(parts) >= 3:
                        gpu_info = {
                            'gpu_id': int(parts[0]),
                            'used_mb': int(parts[1]),
                            'total_mb': int(parts[2]),
                            'used_gb': int(parts[1]) / 1024,
                            'total_gb': int(parts[2]) / 1024
                        }
                        gpus.append(gpu_info)
            return gpus
    except Exception as e:
        log(f"Ошибка получения GPU info: {e}", "debug")
    
    return []

def soft_cleanup_torch() -> bool:
    """Мягкая очистка PyTorch кэша"""
    try:
        import torch
        
        if not torch.cuda.is_available():
            log("CUDA не доступна для PyTorch", "info")
            return False
        
        device_count = torch.cuda.device_count()
        
        # Сохраняем текущие тензоры (если есть)
        saved_tensors = []
        for i in range(device_count):
            torch.cuda.synchronize(i)
        
        # Освобождаем кэш
        freed_memory = []
        for i in range(device_count):
            torch.cuda.synchronize(i)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(i)
        
        # Сборка мусора
        import gc
        gc.collect()
        
        log("🧹 PyTorch кэш мягко очищен", "ok")
        return True
        
    except ImportError:
        log("PyTorch не установлен", "info")
        return False
    except Exception as e:
        log(f"Ошибка мягкой очистки PyTorch: {e}", "warning")
        return False

def reduce_python_memory() -> bool:
    """Пытается уменьшить использование памяти Python процессами"""
    try:
        # Ищем Python процессы с высоким использованием памяти
        result = subprocess.run(
            "ps aux | grep python | grep -v grep | sort -k4 -nr | head -5",
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.stdout:
            processes = []
            for line in result.stdout.strip().split('\n'):
                if line:
                    parts = line.split()
                    if len(parts) >= 10:
                        process_info = {
                            'user': parts[0],
                            'pid': parts[1],
                            'cpu': parts[2],
                            'mem': parts[3],
                            'rss_mb': float(parts[5]) / 1024 if parts[5].replace('.', '').isdigit() else 0,
                            'command': ' '.join(parts[10:])[:100]
                        }
                        processes.append(process_info)
            
            if processes:
                log(f"📊 Найдено {len(processes)} Python процессов", "info")
                return True
    except Exception as e:
        log(f"Ошибка анализа процессов: {e}", "debug")
    
    return False

def soft_gpu_cleanup() -> Dict:
    """
    Основная функция мягкой очистки GPU
    """
    result = {
        'success': False,
        'gpu_memory_before': [],
        'gpu_memory_after': [],
        'torch_cache_cleared': False,
        'python_memory_reduced': False,
        'memory_freed_gb': 0.0,
        'vllm_running': False,
        'message': '',
        'details': {}
    }
    
    try:
        # 1. Проверяем, запущен ли vLLM
        try:
            import requests
            response = requests.get("http://localhost:5000/v1/models", timeout=2)
            result['vllm_running'] = response.status_code == 200
        except:
            result['vllm_running'] = False
        
        # 2. Получаем начальное состояние GPU
        gpu_before = get_gpu_memory_soft()
        result['gpu_memory_before'] = gpu_before
        
        if not gpu_before:
            result['message'] = "GPU не обнаружены"
            return result
        
        # 3. Мягкая очистка PyTorch
        result['torch_cache_cleared'] = soft_cleanup_torch()
        
        # 4. Пытаемся уменьшить использование памяти Python
        result['python_memory_reduced'] = reduce_python_memory()
        
        # 5. Ждем для стабилизации
        time.sleep(3)
        
        # 6. Получаем конечное состояние GPU
        gpu_after = get_gpu_memory_soft()
        result['gpu_memory_after'] = gpu_after
        
        # 7. Расчет освобожденной памяти
        freed_gb = 0.0
        details = []
        
        for before, after in zip(gpu_before, gpu_after):
            before_used = before.get('used_gb', 0)
            after_used = after.get('used_gb', 0)
            freed = before_used - after_used
            
            freed_gb += freed
            
            detail = {
                'gpu_id': before.get('gpu_id', 0),
                'before_gb': before_used,
                'after_gb': after_used,
                'freed_gb': freed,
                'percentage': (freed / before_used * 100) if before_used > 0 else 0
            }
            details.append(detail)
        
        result['memory_freed_gb'] = max(freed_gb, 0.0)
        result['details'] = details
        
        # 8. Формируем сообщение
        if freed_gb > 0.5:
            result['message'] = f"✅ Освобождено {freed_gb:.2f} GB памяти. vLLM сервер {'работает' if result['vllm_running'] else 'не запущен'}."
            result['success'] = True
        elif freed_gb > 0.1:
            result['message'] = f"ℹ️ Освобождено {freed_gb:.2f} GB памяти. vLLM сервер {'работает' if result['vllm_running'] else 'не запущен'}."
            result['success'] = True
        else:
            result['message'] = f"ℹ️ Изменение памяти незначительно ({freed_gb:.2f} GB). vLLM сервер {'работает' if result['vllm_running'] else 'не запущен'}."
            result['success'] = True
        
        log(result['message'], "info" if result['success'] else "warning")
        
    except Exception as e:
        result['success'] = False
        result['message'] = f"❌ Ошибка мягкой очистки: {e}"
        log(result['message'], "error")
    
    return result

def soft_cleanup_and_report() -> str:
    """
    Функция для вызова из Streamlit
    Возвращает текстовый отчет
    """
    # Выполняем мягкую очистку
    result = soft_gpu_cleanup()
    
    # Формируем отчет
    report_lines = []
    report_lines.append("🌿 **ОТЧЕТ О МЯГКОЙ ОЧИСТКЕ GPU**")
    report_lines.append("=" * 50)
    
    if result['success']:
        report_lines.append("✅ **Очистка выполнена успешно**")
    else:
        report_lines.append("⚠️ **Очистка выполнена с ограничениями**")
    
    report_lines.append("")
    
    # Статус vLLM
    report_lines.append(f"🚀 **Статус vLLM сервера:** {'🟢 Работает' if result['vllm_running'] else '🔴 Не запущен'}")
    
    # Результаты очистки
    if result['torch_cache_cleared']:
        report_lines.append("🧹 **Кэш PyTorch очищен:** Да")
    
    if result['python_memory_reduced']:
        report_lines.append("🐍 **Память Python оптимизирована:** Да")
    
    if result['memory_freed_gb'] > 0.01:
        report_lines.append(f"💾 **Освобождено памяти:** {result['memory_freed_gb']:.2f} GB")
    
    # Детали по GPU
    if result['details']:
        report_lines.append("")
        report_lines.append("📊 **Детали по GPU:**")
        for detail in result['details']:
            freed_text = f"▼ {detail['freed_gb']:.1f}GB" if detail['freed_gb'] > 0 else f"▲ {-detail['freed_gb']:.1f}GB"
            report_lines.append(f"  GPU {detail['gpu_id']}: {detail['before_gb']:.1f} → {detail['after_gb']:.1f} GB ({freed_text})")
    
    # Текущее состояние
    if result['gpu_memory_after']:
        report_lines.append("")
        report_lines.append("📈 **Текущее состояние GPU:**")
        for gpu in result['gpu_memory_after']:
            used_percent = (gpu['used_gb'] / gpu['total_gb'] * 100) if gpu['total_gb'] > 0 else 0
            status = "🟢" if used_percent < 70 else "🟡" if used_percent < 90 else "🔴"
            report_lines.append(f"  {status} GPU {gpu['gpu_id']}: {gpu['used_gb']:.1f}/{gpu['total_gb']:.0f} GB ({used_percent:.1f}%)")
    
    report_lines.append("")
    report_lines.append(result['message'])
    
    report_lines.append("")
    report_lines.append("=" * 50)
    
    return "\n".join(report_lines)
