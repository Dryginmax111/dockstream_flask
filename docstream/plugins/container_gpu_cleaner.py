# plugins/container_gpu_cleaner.py
"""
Специальный очиститель GPU для контейнерных сред (OpenShift/Datalab)
Основан на работающем скрипте
"""

import os
import sys
import signal
import time
import subprocess
import glob
import re
from typing import List, Dict, Tuple, Optional
import streamlit as st

def log(message: str, level: str = "info"):
    """Логирование в Streamlit"""
    from .ui_utils import log as ui_log
    ui_log(message, level)

def get_gpu_memory() -> List[Dict]:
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

def find_vllm_processes_correct() -> List[Dict]:
    """
    Правильный поиск процессов vLLM внутри контейнера
    Аналогично работающему скрипту
    """
    processes = []
    
    try:
        # Метод 1: Поиск через /proc/*/cmdline (самый надежный)
        for pid_path in glob.glob("/proc/[0-9]*"):
            pid = os.path.basename(pid_path)
            
            try:
                # Читаем cmdline процесса
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmdline_bytes = f.read()
                    if not cmdline_bytes:
                        continue
                    
                    cmdline = cmdline_bytes.replace(b'\x00', b' ').decode('utf-8', errors='ignore')
                    
                    
                    vllm_patterns = [
                        r'vllm\.entrypoints\.openai\.api_server',
                        r'python.-m.vllm',
                        r'vllm\s+serve',                     
                        r'api_server',
                        r'test_lm\.py',
                        r'--model.*models/',
                        r'--host.*--port.*5000',  
                        r'--port\s+5000',                    
                        r'--max-model-len\s+\d+'            
                    ]
                    
                    # Проверяем все паттерны
                    for pattern in vllm_patterns:
                        if re.search(pattern, cmdline, re.IGNORECASE):
                            # Проверяем, что это не grep или другой служебный процесс
                            if 'grep' not in cmdline and 'ps' not in cmdline:
                                
                                # Получаем дополнительную информацию о процессе
                                try:
                                    with open(f"/proc/{pid}/status", "r") as status_file:
                                        status_content = status_file.read()
                                        # Ищем имя процесса
                                        name_match = re.search(r'Name:\s+(.+)', status_content)
                                        process_name = name_match.group(1).strip() if name_match else "unknown"
                                        
                                        # Ищем использование памяти
                                        vms_match = re.search(r'VmSize:\s+(\d+)', status_content)
                                        rss_match = re.search(r'VmRSS:\s+(\d+)', status_content)
                                        
                                        vms_kb = int(vms_match.group(1)) if vms_match else 0
                                        rss_kb = int(rss_match.group(1)) if rss_match else 0
                                        
                                        processes.append({
                                            'pid': int(pid),
                                            'name': process_name,
                                            'cmdline': cmdline[:200],
                                            'vms_mb': vms_kb / 1024,
                                            'rss_mb': rss_kb / 1024,
                                            'method': '/proc/cmdline'
                                        })
                                except:
                                    processes.append({
                                        'pid': int(pid),
                                        'name': 'unknown',
                                        'cmdline': cmdline[:200],
                                        'method': '/proc/cmdline'
                                    })
                            
                            break  # Нашли совпадение, выходим из цикла по паттернам
                            
            except (FileNotFoundError, PermissionError, IOError):
                continue
    
    except Exception as e:
        log(f"Ошибка при сканировании /proc: {e}", "error")
    
    # Метод 2: Поиск через ps aux (резервный)
    if not processes:
        try:
            result = subprocess.run(
                "ps aux | grep -i 'vllm\|api_server\|test_lm' | grep -v grep",
                shell=True,
                capture_output=True,
                text=True
            )
            
            if result.stdout:
                for line in result.stdout.strip().split('\n'):
                    if line:
                        parts = line.split()
                        if len(parts) >= 11:
                            pid = parts[1]
                            cmdline = ' '.join(parts[10:])
                            
                            # Проверяем, что это действительно vLLM процесс
                            if any(keyword in cmdline.lower() for keyword in ['vllm', 'api_server', 'test_lm.py']):
                                processes.append({
                                    'pid': int(pid),
                                    'name': parts[0],
                                    'cmdline': cmdline[:200],
                                    'method': 'ps_aux'
                                })
        except Exception as e:
            log(f"Ошибка при использовании ps aux: {e}", "error")
    
    return processes

def kill_processes_smart(processes: List[Dict]) -> Tuple[int, List[int]]:
    """
    Умное убийство процессов
    Возвращает (количество убитых, список убитых PID)
    """
    killed_count = 0
    killed_pids = []
    
    if not processes:
        return 0, []
    
    log(f"Найдено {len(processes)} процессов для остановки", "info")
    
    for proc in processes:
        pid = proc['pid']
        cmdline = proc.get('cmdline', '')
        
        try:
            log(f"Пытаюсь остановить PID {pid}: {cmdline[:80]}...", "debug")
            
            # Шаг 1: Мягкий SIGTERM
            os.kill(pid, signal.SIGTERM)
            time.sleep(1)
            
            # Проверяем, жив ли процесс
            try:
                os.kill(pid, 0)  # Просто проверка существования
                
                # Шаг 2: Если жив, ждем еще и пробуем снова
                time.sleep(2)
                try:
                    os.kill(pid, 0)
                    
                    # Шаг 3: Жесткий SIGKILL
                    log(f"Процесс {pid} не отвечает на SIGTERM, отправляю SIGKILL", "warning")
                    os.kill(pid, signal.SIGKILL)
                    time.sleep(0.5)
                    
                except OSError:
                    # Процесс умер после ожидания
                    pass
                    
            except OSError:
                # Процесс умер сразу
                pass
            
            killed_count += 1
            killed_pids.append(pid)
            log(f"✅ Процесс {pid} остановлен", "ok")
            
        except ProcessLookupError:
            log(f"Процесс {pid} уже не существует", "debug")
        except PermissionError:
            log(f"Нет прав для остановки процесса {pid}", "error")
        except Exception as e:
            log(f"Ошибка при остановке процесса {pid}: {e}", "error")
    
    return killed_count, killed_pids

def clear_torch_cache_complete() -> bool:
    """Полная очистка кэша PyTorch"""
    try:
        import torch
        
        if torch.cuda.is_available():
            # Получаем информацию о памяти до очистки
            device_count = torch.cuda.device_count()
            
            for i in range(device_count):
                # Очищаем кэш
                torch.cuda.empty_cache()
                
                # Синхронизируем
                torch.cuda.synchronize(i)
            
            log("🧹 Кэш PyTorch очищен", "ok")
            return True
        else:
            log("CUDA не доступен для PyTorch", "warning")
            return False
            
    except ImportError:
        log("PyTorch не установлен", "warning")
        return False
    except Exception as e:
        log(f"Ошибка очистки кэша PyTorch: {e}", "error")
        return False

def free_port_5000() -> bool:
    """Освобождает порт 5000 если он занят"""
    try:
        # Находим процесс, занимающий порт 5000
        result = subprocess.run(
            "lsof -ti:5000",
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.stdout:
            pids = result.stdout.strip().split()
            for pid in pids:
                try:
                    os.kill(int(pid), signal.SIGKILL)
                    time.sleep(0.5)
                except:
                    pass
            
            log(f"Освобожден порт 5000 (убито процессов: {len(pids)})", "ok")
            return True
        else:
            return False
            
    except Exception as e:
        log(f"Ошибка освобождения порта 5000: {e}", "error")
        return False

def container_gpu_cleanup() -> Dict:
    """
    Основная функция очистки GPU памяти в контейнерной среде
    Возвращает подробный отчет
    """
    result = {
        'success': False,
        'gpu_memory_before': [],
        'gpu_memory_after': [],
        'processes_found': 0,
        'processes_killed': 0,
        'killed_pids': [],
        'memory_freed_gb': 0.0,
        'port_freed': False,
        'torch_cache_cleared': False,
        'errors': []
    }
    
    try:
        # 1. Получаем начальное состояние GPU
        result['gpu_memory_before'] = get_gpu_memory()
        
        # 2. Пытаемся остановить через API (если сервер запущен)
        try:
            import requests
            requests.post("http://localhost:5000/v1/terminate", timeout=2)
            time.sleep(2)
            log("Отправлен сигнал остановки через API", "info")
        except:
            pass
        
        # 3. Ищем процессы vLLM
        processes = find_vllm_processes_correct()
        result['processes_found'] = len(processes)
        
        if processes:
            log(f"🔍 Найдено процессов vLLM: {len(processes)}", "info")
            for proc in processes:
                log(f"   PID {proc['pid']}: {proc.get('name', 'unknown')} - {proc.get('cmdline', '')[:100]}", "debug")
        
        # 4. Убиваем процессы
        if processes:
            killed_count, killed_pids = kill_processes_smart(processes)
            result['processes_killed'] = killed_count
            result['killed_pids'] = killed_pids
            
            if killed_count > 0:
                log(f"✅ Остановлено процессов: {killed_count}", "ok")
            else:
                log("⚠️ Не удалось остановить процессы", "warning")
                result['errors'].append("Не удалось остановить процессы vLLM")
        
        # 5. Даем время на освобождение памяти
        time.sleep(3)
        
        # 6. Очищаем кэш PyTorch
        result['torch_cache_cleared'] = clear_torch_cache_complete()
        
        # 7. Освобождаем порт
        result['port_freed'] = free_port_5000()
        
        # 8. Получаем конечное состояние GPU
        time.sleep(2)
        result['gpu_memory_after'] = get_gpu_memory()
        
        # 9. Считаем освобожденную память
        if result['gpu_memory_before'] and result['gpu_memory_after']:
            freed_gb = 0.0
            for before, after in zip(result['gpu_memory_before'], result['gpu_memory_after']):
                freed_gb += (before['used_gb'] - after['used_gb'])
            
            result['memory_freed_gb'] = max(freed_gb, 0.0)  # Не отрицательное значение
            
            if freed_gb > 0.1:
                log(f"✅ Освобождено GPU памяти: {freed_gb:.2f} GB", "ok")
            elif freed_gb < -0.1:
                log(f"⚠️ Память увеличилась на {-freed_gb:.2f} GB", "warning")
            else:
                log(f"Изменение памяти незначительно: {freed_gb:.2f} GB", "info")
        
        # 10. Проверяем, остались ли процессы
        remaining = find_vllm_processes_correct()
        if remaining:
            log(f"⚠️ После очистки осталось процессов: {len(remaining)}", "warning")
            result['errors'].append(f"Осталось процессов: {len(remaining)}")
        else:
            log("✅ Все процессы vLLM остановлены", "ok")
        
        result['success'] = True
        
    except Exception as e:
        result['success'] = False
        result['errors'].append(str(e))
        log(f"❌ Критическая ошибка очистки: {e}", "error")
    
    return result

def cleanup_and_report() -> str:
    """
    Функция для вызова из Streamlit
    Возвращает текстовый отчет
    """
    report_lines = []
    
    # Выполняем очистку
    result = container_gpu_cleanup()
    
    # Формируем отчет
    report_lines.append("📊 **ОТЧЕТ ОБ ОЧИСТКЕ GPU**")
    report_lines.append("=" * 50)
    
    if result['success']:
        report_lines.append("✅ **Очистка выполнена успешно**")
    else:
        report_lines.append("⚠️ **Очистка выполнена с ошибками**")
    
    report_lines.append("")
    report_lines.append("🔍 **Найдено процессов:** " + str(result['processes_found']))
    report_lines.append("🛑 **Остановлено процессов:** " + str(result['processes_killed']))
    
    if result['killed_pids']:
        report_lines.append("📋 **PID остановленных процессов:** " + ", ".join(map(str, result['killed_pids'])))
    
    if result['memory_freed_gb'] > 0.1:
        report_lines.append(f"🧹 **Освобождено памяти:** {result['memory_freed_gb']:.2f} GB")
    
    if result['torch_cache_cleared']:
        report_lines.append("🧪 **Кэш PyTorch очищен:** Да")
    
    if result['port_freed']:
        report_lines.append("🔓 **Порт 5000 освобожден:** Да")
    
    if result['errors']:
        report_lines.append("")
        report_lines.append("❌ **Ошибки:**")
        for error in result['errors']:
            report_lines.append(f"   • {error}")
    
    # Текущее состояние GPU
    current_gpu = get_gpu_memory()
    if current_gpu:
        report_lines.append("")
        report_lines.append("📈 **Текущее состояние GPU:**")
        for gpu in current_gpu:
            used_percent = (gpu['used_gb'] / gpu['total_gb'] * 100) if gpu['total_gb'] > 0 else 0
            report_lines.append(f"   GPU {gpu['gpu_id']}: {gpu['used_gb']:.1f}/{gpu['total_gb']:.0f} GB ({used_percent:.1f}%)")
    
    report_lines.append("")
    report_lines.append("=" * 50)
    
    return "\n".join(report_lines)
