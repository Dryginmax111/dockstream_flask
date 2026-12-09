#!/usr/bin/env python3
"""
Правильный скрипт для выгрузки модели vLLM в контейнерной среде
"""

import os
import sys
import signal
import time
import subprocess
import glob
import re

def print_header(text):
    print(f"\n{'='*60}")
    print(f" {text}")
    print(f"{'='*60}")

def print_step(text):
    print(f"\n▶️ {text}...")

def print_success(text):
    print(f"✅ {text}")

def print_warning(text):
    print(f"⚠️ {text}")

def print_error(text):
    print(f"❌ {text}")

def get_gpu_info():
    """Получает информацию о GPU"""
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
                            'id': int(parts[0]),
                            'used_mb': int(parts[1]),
                            'total_mb': int(parts[2])
                        }
                        gpus.append(gpu_info)
            return gpus
    except Exception as e:
        print_error(f"Не удалось получить информацию о GPU: {e}")
    
    return None

def find_vllm_processes_inside_container():
    """
    Находит процессы vLLM внутри контейнера
    Правильный метод для изолированного PID namespace
    """
    print_step("Поиск процессов vLLM внутри контейнера")
    
    processes = []
    
    # Метод 1: Через ps aux | grep vllm
    try:
        cmd = "ps aux | grep -i vllm | grep -v grep"
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        
        if result.stdout:
            for line in result.stdout.strip().split('\n'):
                if line and line.strip():
                    parts = line.split()
                    if len(parts) >= 11:
                        pid = parts[1]
                        user = parts[0]
                        cmdline = ' '.join(parts[10:])
                        
                        processes.append({
                            'pid': pid,
                            'user': user,
                            'cmdline': cmdline[:100] + "..." if len(cmdline) > 100 else cmdline,
                            'method': 'ps_aux'
                        })
    except Exception as e:
        print_warning(f"Метод 1 (ps aux) не сработал: {e}")
    
    # Метод 2: Через /proc/*/cmdline (более надежный)
    try:
        for pid_path in glob.glob("/proc/[0-9]*"):
            pid = os.path.basename(pid_path)
            
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmdline_bytes = f.read()
                    cmdline = cmdline_bytes.replace(b'\x00', b' ').decode('utf-8', errors='ignore')
                    
                    # Ищем vLLM процессы
                    vllm_keywords = [
                        'vllm', 
                        'api_server',
                        'openai.api_server',
                        'entrypoints.openai',
                        'test_lm.py',
                        'transformers',
                        'torch'
                    ]
                    
                    if any(keyword in cmdline.lower() for keyword in vllm_keywords):
                        # Проверяем, что это не grep или другой служебный процесс
                        if 'grep' not in cmdline and 'ps' not in cmdline:
                            processes.append({
                                'pid': pid,
                                'user': 'unknown',
                                'cmdline': cmdline[:150],
                                'method': '/proc/cmdline'
                            })
                            
            except (FileNotFoundError, PermissionError, IOError):
                continue
    except Exception as e:
        print_warning(f"Метод 2 (/proc) не сработал: {e}")
    
    # Метод 3: Ищем процессы с высоким использованием памяти
    try:
        cmd = "ps aux --sort=-rss | head -n 20"
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        
        if result.stdout:
            lines = result.stdout.strip().split('\n')
            # Пропускаем заголовок
            for line in lines[1:]:
                if line:
                    parts = line.split()
                    if len(parts) >= 11:
                        pid = parts[1]
                        rss_mb = int(parts[5]) / 1024  # RSS в KB → MB
                        
                        # Если процесс использует больше 1GB памяти
                        if rss_mb > 1000:  # 1GB
                            cmdline = ' '.join(parts[10:])
                            if 'python' in cmdline:
                                processes.append({
                                    'pid': pid,
                                    'user': parts[0],
                                    'cmdline': cmdline[:100],
                                    'method': 'high_memory',
                                    'rss_mb': rss_mb
                                })
    except Exception as e:
        print_warning(f"Метод 3 (high memory) не сработал: {e}")
    
    # Удаляем дубликаты
    unique_processes = []
    seen_pids = set()
    
    for proc in processes:
        if proc['pid'] not in seen_pids:
            seen_pids.add(proc['pid'])
            unique_processes.append(proc)
    
    return unique_processes

def kill_vllm_processes_smart(processes):
    """
    Умное убийство процессов vLLM
    Сначала пытаемся остановить через API, затем через SIGTERM, затем SIGKILL
    """
    if not processes:
        return 0
    
    print_step(f"Попытка остановить {len(processes)} процессов")
    
    killed_count = 0
    
    for proc in processes:
        pid = int(proc['pid'])
        cmdline = proc.get('cmdline', '')
        
        print(f"\n   Обработка PID {pid}:")
        print(f"      Команда: {cmdline[:80]}...")
        
        # Шаг 1: Пытаемся остановить через vLLM API (если это vLLM сервер)
        if 'api_server' in cmdline:
            print("      Шаг 1: Пробуем остановить через API...")
            try:
                import requests
                response = requests.post("http://localhost:5000/v1/terminate", timeout=3)
                if response.status_code == 200:
                    print("      ✅ API останов успешен")
                    killed_count += 1
                    time.sleep(2)
                    continue
            except:
                print("      ⚠️ API останов не сработал")
        
        # Шаг 2: Мягкий SIGTERM
        print("      Шаг 2: Отправляем SIGTERM...")
        try:
            os.kill(pid, signal.SIGTERM)
            time.sleep(2)
            
            # Проверяем, жив ли процесс
            try:
                os.kill(pid, 0)  # Просто проверка существования
                print("      ⚠️ Процесс не ответил на SIGTERM")
            except OSError:
                print("      ✅ Процесс остановлен SIGTERM")
                killed_count += 1
                continue
                
        except OSError as e:
            print(f"      ⚠️ Не удалось отправить SIGTERM: {e}")
        
        # Шаг 3: Жесткий SIGKILL
        print("      Шаг 3: Отправляем SIGKILL...")
        try:
            os.kill(pid, signal.SIGKILL)
            time.sleep(1)
            print("      ✅ SIGKILL отправлен")
            killed_count += 1
            
        except OSError as e:
            print(f"      ❌ Не удалось отправить SIGKILL: {e}")
    
    return killed_count

def clear_torch_cache():
    """Очищает кэш PyTorch"""
    print_step("Очистка кэша PyTorch")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            # Получаем информацию о памяти до очистки
            before_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            before_allocated = torch.cuda.memory_allocated() / 1024**3
            before_cached = torch.cuda.memory_reserved() / 1024**3
            
            print(f"      До очистки:")
            print(f"        Всего: {before_total:.1f} GB")
            print(f"        Выделено: {before_allocated:.1f} GB")
            print(f"        Зарезервировано: {before_cached:.1f} GB")
            
            # Очищаем кэш
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Получаем информацию о памяти после очистки
            after_allocated = torch.cuda.memory_allocated() / 1024**3
            after_cached = torch.cuda.memory_reserved() / 1024**3
            
            freed_allocated = before_allocated - after_allocated
            freed_cached = before_cached - after_cached
            
            print(f"      После очистки:")
            print(f"        Выделено: {after_allocated:.1f} GB")
            print(f"        Зарезервировано: {after_cached:.1f} GB")
            print(f"      Освобождено: {freed_allocated:.2f} GB (выделено) + {freed_cached:.2f} GB (кэш)")
            
            return True
        else:
            print_warning("CUDA не доступен")
            return False
            
    except ImportError:
        print_warning("PyTorch не установлен")
        return False
    except Exception as e:
        print_error(f"Ошибка очистки кэша: {e}")
        return False

def check_port_usage(port=5000):
    """Проверяет, занят ли порт"""
    print_step(f"Проверка порта {port}")
    
    try:
        result = subprocess.run(
            f"lsof -i :{port} | grep LISTEN",
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.stdout:
            print(f"      ⚠️ Порт {port} занят:")
            for line in result.stdout.strip().split('\n'):
                if line:
                    print(f"        {line}")
            return True
        else:
            print(f"      ✅ Порт {port} свободен")
            return False
            
    except Exception as e:
        print_warning(f"Не удалось проверить порт: {e}")
        return False

def free_port(port=5000):
    """Освобождает порт"""
    print_step(f"Освобождение порта {port}")
    
    try:
        # Находим процесс, занимающий порт
        result = subprocess.run(
            f"lsof -t -i :{port}",
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.stdout:
            pids = result.stdout.strip().split()
            for pid in pids:
                print(f"      Останавливаем процесс {pid} (занимает порт {port})...")
                try:
                    os.kill(int(pid), signal.SIGKILL)
                    time.sleep(0.5)
                except:
                    pass
            
            print(f"      ✅ Порт {port} освобожден")
            return True
        else:
            print(f"      ✅ Порт {port} уже свободен")
            return False
            
    except Exception as e:
        print_warning(f"Не удалось освободить порт: {e}")
        return False

def main():
    """Основная функция"""
    print_header("🚀 ПРАВИЛЬНАЯ ВЫГРУЗКА МОДЕЛИ vLLM")
    
    print("🔍 Определение окружения:")
    print("   - Контейнерная среда: ДА (изолированный PID namespace)")
    print("   - nvidia-smi показывает host PID, недоступные внутри контейнера")
    print("   - Нужно искать процессы по содержимому cmdline")
    
    # Шаг 1: Проверяем начальное состояние
    print_header("1. НАЧАЛЬНОЕ СОСТОЯНИЕ")
    
    gpus_before = get_gpu_info()
    if gpus_before:
        for gpu in gpus_before:
            used_gb = gpu['used_mb'] / 1024
            total_gb = gpu['total_mb'] / 1024
            percent = (gpu['used_mb'] / gpu['total_mb'] * 100) if gpu['total_mb'] > 0 else 0
            print(f"GPU {gpu['id']}: {used_gb:.1f}/{total_gb:.0f} GB ({percent:.1f}%)")
    
    # Шаг 2: Ищем процессы vLLM
    print_header("2. ПОИСК ПРОЦЕССОВ VLLM ВНУТРИ КОНТЕЙНЕРА")
    
    processes = find_vllm_processes_inside_container()
    
    if processes:
        print_success(f"Найдено {len(processes)} подозрительных процессов:")
        for i, proc in enumerate(processes, 1):
            print(f"   {i}. PID {proc['pid']} ({proc.get('method', 'unknown')})")
            print(f"      Команда: {proc['cmdline'][:120]}...")
            if 'rss_mb' in proc:
                print(f"      Память: {proc['rss_mb']:.1f} MB")
    else:
        print_success("Процессы vLLM не найдены")
    
    # Шаг 3: Останавливаем процессы
    print_header("3. ОСТАНОВКА ПРОЦЕССОВ")
    
    if processes:
        print(f"\n⚠️  Найдено {len(processes)} процессов для остановки.")
        # response = input("Продолжить? (y/N): ")
        response = "y"
        if response.lower() == 'y':
            killed = kill_vllm_processes_smart(processes)
            print_success(f"Остановлено процессов: {killed}")
            
            # Ждем
            time.sleep(3)
        else:
            print_warning("Остановка отменена")
    else:
        print_success("Нет процессов для остановки")
    
    # Шаг 4: Очищаем кэш PyTorch
    print_header("4. ОЧИСТКА КЭША")
    
    clear_torch_cache()
    
    # Шаг 5: Освобождаем порт 5000
    print_header("5. ОСВОБОЖДЕНИЕ ПОРТОВ")
    
    if check_port_usage(5000):
        free_port(5000)
    
    # Шаг 6: Финальная проверка
    print_header("6. РЕЗУЛЬТАТ")
    
    print_step("Проверка конечного состояния")
    
    gpus_after = get_gpu_info()
    if gpus_after and gpus_before and len(gpus_after) == len(gpus_before):
        print("\n📊 Сравнение использования памяти:")
        
        for i in range(len(gpus_before)):
            before_mb = gpus_before[i]['used_mb']
            after_mb = gpus_after[i]['used_mb']
            freed_mb = before_mb - after_mb
            freed_gb = freed_mb / 1024
            
            if freed_gb > 0.1:
                print_success(f"GPU {i}: Освобождено {freed_gb:.2f} GB")
            elif freed_gb < -0.1:
                print_warning(f"GPU {i}: Память увеличилась на {-freed_gb:.2f} GB")
            else:
                print(f"GPU {i}: Изменение незначительно ({freed_gb:.2f} GB)")
    
    # Проверяем, остались ли процессы
    remaining = find_vllm_processes_inside_container()
    if remaining:
        print_warning(f"⚠️  После очистки осталось {len(remaining)} процессов!")
        for proc in remaining:
            print(f"   PID {proc['pid']}: {proc['cmdline'][:80]}...")
    else:
        print_success("✅ Все процессы vLLM остановлены")
    
    print_header("🏁 ЗАВЕРШЕНО")
    
    print("\n📋 РЕКОМЕНДАЦИИ ДЛЯ БУДУЩИХ ЗАПУСКОВ:")
    print("1. Всегда используйте context manager для vLLM сервера:")
    print("""
   with vllm.LLM(model="...") as llm:
       # ваш код
   """)
    
    print("\n2. Или сохраняйте PID при запуске:")
    print("""
   import subprocess
   import atexit
   
   proc = subprocess.Popen(["python", "-m", "vllm.entrypoints.openai.api_server", ...])
   
   def cleanup():
       if proc.poll() is None:
           proc.terminate()
   
   atexit.register(cleanup)
   """)
    
    print("\n3. В Flask-порте используйте server-side state (Job/Session) для хранения процесса:")
    print("""
   # app/state.py уже реализует это:
   job = state.create_job(kind="vllm_launch", ...)
   # При остановке:
   if job:
       job.cancel()  # устанавливает cancel_flag
   """)

if __name__ == "__main__":
    main()
