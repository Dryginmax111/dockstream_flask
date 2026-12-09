import socket
import os
import signal
import subprocess

def check_port(port):
    """Проверить доступен ли порт"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1)
    result = sock.connect_ex(('localhost', port))
    sock.close()
    return result != 0  # True если порт свободен

def check_port_status():
    """Проверяет статус всех портов, которые может занимать DocStream.

    В оригинальном проекте это были только Streamlit-порты 8501-8505 и vLLM-порты 5000-5002.
    В Flask-порте Flask слушает 5000, а vLLM — 5001+. Для обратной совместимости
    проверяем и те, и другие.
    """
    print("Проверка портов:")
    for port in [8501, 8502, 8503, 8504, 8505, 5000, 5001, 5002]:
        if check_port(port):
            print(f"✅ Порт {port} свободен")
        else:
            print(f"❌ Порт {port} занят")

def stop_streamlit():
    """Останавливает процессы DocStream (Flask в текущем порте, Streamlit — для совместимости).

    Оригинальный проект Datalab запускал Streamlit на порту 8501. Flask-порт
    запускается на том же порту 8501 (через `run.py`), сохраняя оригинальный
    proxy-URL `proxy/8501/`. Эта функция останавливает и `run.py` (Flask),
    и residual-процессы Streamlit (если они остались от старых запусков),
    чтобы полностью освободить порт 8501 для нового запуска.

    Имя `stop_streamlit` сохранено для совместимости с Jupyter-блокнотом
    `run_.ipynb`, который импортирует именно эту функцию.
    """
    print("🛑 Остановка DocStream (Streamlit/Flask)...")

    # Вариант 1: Через pkill — ищем streamlit (legacy), run.py (локальный запуск)
    # и web_ui/app.py (оригинальный путь запуска, который использует installer).
    patterns = ["streamlit", "run.py", "web_ui/app.py"]
    for pat in patterns:
        result = subprocess.run(['pkill', '-f', pat],
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Процессы по шаблону '{pat}' остановлены через pkill")

    # Если pkill не сработал — пробуем найти и убить вручную
    try:
        ps = subprocess.Popen(['ps', 'aux'], stdout=subprocess.PIPE)
        # Ищем все релевантные процессы одним grep-ом
        grep = subprocess.Popen(['grep', '-E', 'streamlit|run\\.py|web_ui/app\\.py'],
                              stdin=ps.stdout,
                              stdout=subprocess.PIPE,
                              text=True)
        ps.stdout.close()
        output = grep.communicate()[0]

        if output:
            for line in output.splitlines():
                if 'grep' not in line:
                    parts = line.split()
                    if len(parts) > 1:
                        pid = parts[1]
                        try:
                            os.kill(int(pid), signal.SIGTERM)
                            print(f"✅ Остановлен процесс PID: {pid}")
                        except:
                            try:
                                os.kill(int(pid), signal.SIGKILL)
                                print(f"✅ Принудительно остановлен PID: {pid}")
                            except:
                                print(f"❌ Не удалось остановить PID: {pid}")
    except Exception as e:
        print(f"❌ Ошибка: {e}")

    # Освобождаем порты — оригинальный диапазон Streamlit (8501-8505) + vLLM (5000-5002)
    try:
        for port in [8501, 8502, 8503, 8504, 8505, 5000, 5001, 5002]:
            subprocess.run(['fuser', '-k', f'{port}/tcp'], capture_output=True)
        check_port_status()
    except:
        pass

    print("🎉 DocStream полностью остановлен")
