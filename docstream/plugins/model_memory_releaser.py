# plugins/model_memory_releaser.py

"""
Модуль для выгрузки моделей из GPU памяти без остановки сервера vLLM
"""

import torch
import gc
import time
from typing import Dict, List
import streamlit as st

def log(message: str, level: str = "info"):
    """Логирование в Streamlit"""
    from .ui_utils import log as ui_log
    ui_log(message, level)

def release_model_from_gpu() -> Dict:
    """
    Пытается выгрузить модель из GPU памяти без остановки сервера.
    Это сложная операция, так как vLLM держит модель в памяти.
    """
    result = {
        'success': False,
        'message': '',
        'memory_freed_gb': 0.0,
        'method_used': '',
        'details': {}
    }
    
    try:
        log("🧠 Пытаемся выгрузить модель из GPU без остановки сервера...", "info")
        
        if not torch.cuda.is_available():
            result['message'] = "CUDA не доступна"
            return result
        
        device_count = torch.cuda.device_count()
        log(f"Найдено GPU устройств: {device_count}", "info")
        
        # Метод 1: Попытка через torch.cuda.empty_cache()
        result['method_used'] = 'torch_cache_clear'
        
        # Получаем начальное состояние памяти
        initial_state = []
        for i in range(device_count):
            torch.cuda.synchronize(i)
            allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
            reserved = torch.cuda.memory_reserved(i) / (1024**3)    # GB
            initial_state.append({
                'device': i,
                'allocated_gb': allocated,
                'reserved_gb': reserved
            })
        
        log(f"Начальное состояние памяти: {initial_state}", "debug")
        
        # Пытаемся освободить память несколькими способами
        
        # Способ 1: Стандартная очистка кэша
        log("🧹 Способ 1: Очистка кэша torch.cuda...", "info")
        for i in range(device_count):
            torch.cuda.synchronize(i)
        
        torch.cuda.empty_cache()
        
        for i in range(device_count):
            torch.cuda.synchronize(i)
        
        time.sleep(2)
        
        # Способ 2: Сборка мусора
        log("🗑️ Способ 2: Сборка мусора Python...", "info")
        gc.collect()
        
        # Способ 3: Принудительная очистка с повторными попытками
        log("💪 Способ 3: Агрессивная очистка...", "info")
        for attempt in range(3):
            log(f"  Попытка {attempt + 1}/3...", "debug")
            
            # Освобождаем кэш
            torch.cuda.empty_cache()
            
            # Собираем мусор
            gc.collect()
            
            # Синхронизируем
            for i in range(device_count):
                torch.cuda.synchronize(i)
            
            time.sleep(1)
        
        # Способ 4: Попытка уменьшить использование памяти через CUDA функций
        log("🔧 Способ 4: CUDA функции управления памятью...", "info")
        try:
            # Пытаемся получить больше информации о памяти
            for i in range(device_count):
                props = torch.cuda.get_device_properties(i)
                log(f"GPU {i}: {props.name}, память: {props.total_memory / (1024**3):.1f} GB", "info")
        except:
            pass
        
        # Получаем конечное состояние памяти
        final_state = []
        for i in range(device_count):
            torch.cuda.synchronize(i)
            allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
            reserved = torch.cuda.memory_reserved(i) / (1024**3)    # GB
            final_state.append({
                'device': i,
                'allocated_gb': allocated,
                'reserved_gb': reserved
            })
        
        # Считаем освобожденную память
        total_freed = 0.0
        details = []
        
        for init, final in zip(initial_state, final_state):
            freed_allocated = init['allocated_gb'] - final['allocated_gb']
            freed_reserved = init['reserved_gb'] - final['reserved_gb']
            freed_total = freed_allocated + freed_reserved
            
            details.append({
                'device': init['device'],
                'initial_allocated': init['allocated_gb'],
                'final_allocated': final['allocated_gb'],
                'initial_reserved': init['reserved_gb'],
                'final_reserved': final['reserved_gb'],
                'freed_allocated': freed_allocated,
                'freed_reserved': freed_reserved,
                'freed_total': freed_total
            })
            
            total_freed += freed_total
            
            if freed_total > 0.01:
                log(f"✅ GPU {init['device']}: освобождено {freed_total:.2f} GB "
                    f"(выделено: {freed_allocated:.2f} GB, зарезервировано: {freed_reserved:.2f} GB)", "ok")
        
        result['memory_freed_gb'] = total_freed
        result['details'] = details
        
        # Формируем сообщение результата
        if total_freed > 0.5:
            result['message'] = f"✅ Успешно освобождено {total_freed:.2f} GB GPU памяти. Сервер vLLM продолжает работать."
            result['success'] = True
        elif total_freed > 0.1:
            result['message'] = f"✅ Освобождено {total_freed:.2f} GB GPU памяти. Сервер vLLM продолжает работать."
            result['success'] = True
        elif total_freed > 0.01:
            result['message'] = f"ℹ️ Освобождено {total_freed:.2f} GB памяти. Модель vLLM может оставаться в памяти."
            result['success'] = True
        else:
            # Если память не освободилась, пробуем альтернативный метод
            result['message'] = "⚠️ Не удалось освободить память. vLLM держит модель в памяти."
            
            # Альтернативный метод: попытка перезапустить сервер с меньшим использованием памяти
            log("🔄 Пробуем альтернативный метод: запрос на перераспределение памяти...", "info")
            
            # Пытаемся отправить запрос серверу vLLM на освобождение памяти
            try:
                import requests
                response = requests.get(f"http://localhost:5000/v1/models", timeout=2)
                if response.status_code == 200:
                    result['message'] += " Сервер vLLM работает, но модель остается в памяти."
                    log("ℹ️ vLLM сервер отвечает, модель остается в памяти", "info")
            except:
                pass
            
            result['success'] = False
        
        return result
        
    except ImportError:
        result['message'] = "PyTorch не установлен"
        return result
    except Exception as e:
        result['message'] = f"❌ Ошибка выгрузки модели: {e}"
        log(result['message'], "error")
        return result

def advanced_memory_release() -> Dict:
    """
    Продвинутая выгрузка памяти с дополнительными методами.
    """
    result = {
        'success': False,
        'message': '',
        'memory_freed_gb': 0.0,
        'methods_tried': [],
        'details': {}
    }
    
    try:
        log("🚀 Запуск продвинутой выгрузки памяти GPU...", "info")
        
        if not torch.cuda.is_available():
            result['message'] = "CUDA не доступна"
            return result
        
        # Метод 1: Базовая очистка
        result['methods_tried'].append('basic_cache_clear')
        log("🧹 Метод 1: Базовая очистка кэша...", "info")
        
        initial_memory = []
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
            allocated = torch.cuda.memory_allocated(i)
            cached = torch.cuda.memory_reserved(i)
            initial_memory.append((allocated, cached))
        
        # Освобождаем кэш
        torch.cuda.empty_cache()
        gc.collect()
        
        time.sleep(1)
        
        # Метод 2: Создание и удаление тензоров для принудительной сборки мусора
        result['methods_tried'].append('tensor_cleanup')
        log("🧪 Метод 2: Принудительная очистка тензоров...", "info")
        
        try:
            # Создаем временные тензоры, чтобы заставить PyTorch перераспределить память
            temp_tensors = []
            for i in range(torch.cuda.device_count()):
                # Пытаемся выделить немного памяти и освободить
                try:
                    temp = torch.zeros(1000, 1000, device=f'cuda:{i}')
                    temp_tensors.append(temp)
                except:
                    pass
            
            # Удаляем тензоры
            del temp_tensors
            gc.collect()
            
        except Exception as e:
            log(f"⚠️ Ошибка принудительной очистки: {e}", "warning")
        
        # Метод 3: Многократная очистка
        result['methods_tried'].append('repeated_cleanup')
        log("🔁 Метод 3: Многократная очистка...", "info")
        
        for i in range(5):
            torch.cuda.empty_cache()
            gc.collect()
            time.sleep(0.5)
        
        # Получаем конечное состояние
        final_memory = []
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
            allocated = torch.cuda.memory_allocated(i)
            cached = torch.cuda.memory_reserved(i)
            final_memory.append((allocated, cached))
        
        # Считаем результат
        total_freed = 0.0
        details = []
        
        for i, (init, final) in enumerate(zip(initial_memory, final_memory)):
            init_alloc, init_cached = init
            final_alloc, final_cached = final
            
            freed_alloc = (init_alloc - final_alloc) / (1024**3)  # GB
            freed_cached = (init_cached - final_cached) / (1024**3)  # GB
            freed_total = freed_alloc + freed_cached
            
            total_freed += freed_total
            
            details.append({
                'device': i,
                'initial_allocated_gb': init_alloc / (1024**3),
                'final_allocated_gb': final_alloc / (1024**3),
                'initial_cached_gb': init_cached / (1024**3),
                'final_cached_gb': final_cached / (1024**3),
                'freed_allocated_gb': freed_alloc,
                'freed_cached_gb': freed_cached,
                'freed_total_gb': freed_total
            })
            
            if freed_total > 0.01:
                log(f"✅ GPU {i}: освобождено {freed_total:.2f} GB", "ok")
        
        result['memory_freed_gb'] = total_freed
        result['details'] = details
        
        if total_freed > 0.1:
            result['message'] = f"✅ Продвинутая очистка выполнена. Освобождено {total_freed:.2f} GB памяти."
            result['success'] = True
        elif total_freed > 0.01:
            result['message'] = f"ℹ️ Освобождено {total_freed:.2f} GB памяти."
            result['success'] = True
        else:
            result['message'] = "⚠️ Не удалось значительно освободить память. vLLM модель остается в GPU."
            result['success'] = False
        
        return result
        
    except Exception as e:
        result['message'] = f"❌ Ошибка продвинутой очистки: {e}"
        return result

def memory_release_report() -> str:
    """
    Функция для вызова из Streamlit
    Возвращает текстовый отчет
    """
    # Пробуем оба метода
    log("🔄 Запуск выгрузки памяти GPU (без остановки сервера)...", "info")
    
    result1 = release_model_from_gpu()
    
    # Если первый метод не сработал, пробуем второй
    if not result1['success'] or result1['memory_freed_gb'] < 0.1:
        log("🔄 Первый метод не дал результатов, пробуем продвинутый...", "info")
        result2 = advanced_memory_release()
        
        # Используем лучший результат
        if result2['memory_freed_gb'] > result1['memory_freed_gb']:
            result = result2
            result['primary_method'] = 'advanced'
        else:
            result = result1
            result['primary_method'] = 'basic'
    else:
        result = result1
        result['primary_method'] = 'basic'
    
    # Формируем отчет
    report_lines = []
    report_lines.append("🧠 **ВЫГРУЗКА МОДЕЛИ ИЗ GPU ПАМЯТИ**")
    report_lines.append("=" * 60)
    report_lines.append("⚠️ **ВАЖНО:** Сервер vLLM НЕ останавливается!")
    report_lines.append("")
    
    if result['success']:
        report_lines.append("✅ **Операция выполнена**")
    else:
        report_lines.append("⚠️ **Результат ограничен**")
    
    report_lines.append("")
    report_lines.append(f"💾 **Освобождено памяти:** {result['memory_freed_gb']:.2f} GB")
    report_lines.append(f"🎯 **Основной метод:** {result.get('primary_method', 'unknown')}")
    
    if 'methods_tried' in result:
        report_lines.append(f"🔧 **Использованные методы:** {', '.join(result['methods_tried'])}")
    
    report_lines.append("")
    report_lines.append("📊 **Детали по устройствам:**")
    
    if 'details' in result and result['details']:
        for detail in result['details']:
            device = detail.get('device', 0)
            freed = detail.get('freed_total_gb', detail.get('freed_total', 0))
            
            if freed > 0:
                arrow = "▼"
                status = "🟢"
            elif freed < 0:
                arrow = "▲"
                status = "🟡"
                freed = -freed
            else:
                arrow = "→"
                status = "⚪"
            
            initial = detail.get('initial_allocated_gb', detail.get('initial_allocated', 0))
            final = detail.get('final_allocated_gb', detail.get('final_allocated', 0))
            
            report_lines.append(
                f"  {status} GPU {device}: {initial:.1f} → {final:.1f} GB "
                f"({arrow} {freed:.2f} GB)"
            )
    
    report_lines.append("")
    report_lines.append("💡 **Объяснение:**")
    report_lines.append("  • vLLM держит модели в GPU памяти для быстрого доступа")
    report_lines.append("  • Эта операция освобождает только кэш и временную память")
    report_lines.append("  • Основная память модели может оставаться занятой")
    report_lines.append("  • Для полной выгрузки используйте 'Остановить LM'")
    
    report_lines.append("")
    report_lines.append(result['message'])
    
    report_lines.append("")
    report_lines.append("=" * 60)
    
    return "\n".join(report_lines)
