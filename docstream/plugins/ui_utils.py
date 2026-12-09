# plugins/ui_utils.py
import time
import uuid
import streamlit as st
from pathlib import Path
from typing import Any
from typing import List
import sys
from datetime import datetime

# ВАЖНО: НЕ импортируем plugins.models на уровне модуля.
# Раньше здесь было `from .models import ...` — это создавало circular
# import:  models → ui_utils → models  → "cannot import name 'log' from
# partially initialized module". Из-за этого plugins.models не догружался
# и vLLM-статус никогда не обновлялся.
#
# Теперь функции ниже — ленивые обёртки, которые импортируют plugins.models
# только в момент вызова (когда ui_utils уже полностью загружен).


# В секции импортов:
def auto_rerun_if_loading():
    if st.session_state.get('vllm_status') in ['starting', 'loading']:
        status_changed = update_vllm_status_from_server()
        time.sleep(2)
        if not status_changed and st.session_state.vllm_status in ['starting', 'loading']:
            st.rerun()

def _models_module():
    """Ленивый импорт plugins.models. None при ошибке."""
    try:
        from . import models as _m
        return _m
    except Exception as e:
        print(f"[ui_utils] Не удалось импортировать plugins.models: {e}", file=sys.stderr)
        return None


def update_vllm_status_from_server():
    """Обёртка над plugins.models.update_vllm_status_from_server."""
    m = _models_module()
    if m is None:
        return False
    fn = getattr(m, "update_vllm_status_from_server", None)
    if fn is None:
        return False
    try:
        return fn()
    except Exception as e:
        print(f"[ui_utils] update_vllm_status_from_server error: {e}", file=sys.stderr)
        return False


def check_vllm_status():
    """Обёртка над plugins.models.check_vllm_status."""
    m = _models_module()
    if m is None:
        return {"success": False, "status": "error", "message": "plugins.models недоступен"}
    fn = getattr(m, "check_vllm_status", None)
    if fn is None:
        return {"success": False, "status": "error", "message": "plugins.models.check_vllm_status отсутствует"}
    try:
        return fn()
    except Exception as e:
        return {"success": False, "status": "error", "message": str(e)}
    
# === CSS ===
CSS_STYLES = """
<style>
.log-container { background: #0a0a0a; border: 1px solid #333; border-radius: 8px; padding: 12px; max-height: 400px; overflow-y: auto; font-family: monospace; font-size: 14px; white-space: pre-wrap; }
.gpu-bar { height: 10px; background: #334155; border-radius: 4px; margin: 3px 0; }
.gpu-used { background: #10b981; height: 100%; border-radius: 4px; }
.status-indicator { width: 12px; height: 12px; border-radius: 50%; display: inline-block; margin-right: 6px; }
.status-idle { background: #64748b; }
.status-starting { background: #f59e0b; }
.status-loading { background: #3b82f6; animation: pulse 2s infinite; }
.status-ready { background: #10b981; }
.status-error { background: #ef4444; }
.st-expander { background: #1e293b; border-radius: 8px; }
.st-expander .streamlit-expanderHeader { font-weight: 600; }
@keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.5; } 100% { opacity: 1; } }
.result-container { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
.field-row { background: #1e293b; border-radius: 6px; padding: 10px; margin-bottom: 8px; border: 1px solid #334155; }
</style>
"""

def inject_custom_css():
    st.markdown(CSS_STYLES, unsafe_allow_html=True)

# === Логгирование ===
def log22(msg: str, level="info"):
    icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅", "debug": "⏱️"}.get(level, "🔹")
    timestamp = time.strftime("%H:%M:%S")
    line = f"{icon} [{timestamp}] {msg}"
    st.session_state.log_lines.append(line)
    if len(st.session_state.log_lines) > 200:
        st.session_state.log_lines = st.session_state.log_lines[-200:]

def log(message: str, level: str = "info"):
    """Универсальная функция логирования, работающая и в Streamlit, и вне его"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    level_icons = {
        "info": "ℹ️",
        "ok": "✅",
        "warning": "⚠️",
        "error": "❌",
        "debug": "🔍"
    }
    icon = level_icons.get(level, "ℹ️")
    line = f"[{timestamp}] {icon} {message}"
    
    # Пытаемся использовать session_state если доступно
    try:
        # Проверяем, инициализированы ли log_lines
        if 'log_lines' not in st.session_state:
            st.session_state.log_lines = []
        st.session_state.log_lines.append(line)
        
        # Сохраняем только последние 1000 строк
        if len(st.session_state.log_lines) > 1000:
            st.session_state.log_lines = st.session_state.log_lines[-1000:]
    except (AttributeError, RuntimeError, KeyError):
        # Если session_state не доступен, просто печатаем в консоль
        print(line)
    
    # Всегда печатаем в консоль для отладки
    print(line, file=sys.stderr)      
        
        
# === Уникальные ключи ===
def get_unique_key(base_name: str, suffix: str = "") -> str:
    """Генерирует уникальный ключ для Streamlit-виджетов"""
    timestamp = int(time.time() * 1000)
    rand = uuid.uuid4().hex[:6]
    if suffix:
        return f"{base_name}_{suffix}_{timestamp}_{rand}"
    return f"{base_name}_{timestamp}_{rand}"


# def auto_rerun_if_loading():
#     """Вызывать в начале tab1_model()"""
#     if st.session_state.vllm_status == "loading":
#         time.sleep(2)
#         st.rerun()

def auto_rerun_if_loading():
    """Автоматически перезагружает вкладку, если модель загружается."""
    if st.session_state.get('vllm_status') in ['starting', 'loading']:
        status_changed = update_vllm_status_from_server()
        time.sleep(2)
        if not status_changed and st.session_state.vllm_status in ['starting', 'loading']:
            st.rerun()
            
# === Прогноз времени ===
class TimeEstimator:
    def __init__(self, total_items: int):
        self.total = total_items
        self.start_time = time.time()
        self.last_5 = []
        self.alpha = 0.3
        self.ema = None

    def update(self, elapsed: float):
        self.last_5.append(elapsed)
        if len(self.last_5) > 5:
            self.last_5.pop(0)
        if self.ema is None:
            self.ema = elapsed
        else:
            self.ema = self.alpha * elapsed + (1 - self.alpha) * self.ema

    def remaining(self, done: int) -> str:
        if done == 0:
            return "—"
        remaining = self.total - done
        est = remaining * (self.ema or (time.time() - self.start_time) / done)
        if est < 60:
            return f"{int(est)} сек"
        elif est < 3600:
            return f"{int(est // 60)} мин"
        else:
            return f"{int(est // 3600)} ч"
        
        
def auto_check_vllm_status(interval_seconds: int = 10):
    """
    Автоматически проверяет статус vLLM сервера через заданные интервалы.
    Использовать только если модель в состоянии 'starting', 'loading' или 'server_ready'.
    """
    current_status = st.session_state.get('vllm_status', 'idle')
    
    # Автоматически проверяем статус только в этих состояниях
    if current_status in ['starting', 'loading', 'server_ready']:
        # Проверяем, не прошло ли достаточно времени с последней проверки
        last_check = st.session_state.get('last_vllm_check', 0)
        current_time = time.time()
        
        if current_time - last_check > interval_seconds:
            status_changed = update_vllm_status_from_server()
            st.session_state.last_vllm_check = current_time
            
            # Если статус изменился, перезагружаем
            if status_changed:
                time.sleep(1)  # Небольшая задержка
                st.rerun()
            elif current_status in ['starting', 'loading']:
                # Если все еще загружается, проверяем снова через interval_seconds
                time.sleep(interval_seconds)
                st.rerun()
