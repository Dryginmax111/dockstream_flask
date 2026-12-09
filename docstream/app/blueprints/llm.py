"""LLM blueprint — start LM, prompt templates, GPU configs, scan OCR, entity extraction (local), GigaChat, results."""
import io
import os
import threading
import time
import hashlib
from datetime import datetime
import subprocess
import socket
from pathlib import Path
from pathlib import Path as _Path
import json
import json as _json
import urllib.request


from flask import (
    Blueprint, abort, jsonify, render_template, request, send_file, session, url_for,
)

from app import state
from plugins import config as cfg

bp = Blueprint("llm", __name__)


from app.state import get_sid


def _sid():
    return get_sid()


def _gpu_mem_via_nvidia_smi():
    """(used_gb, total_gb) первого GPU или None."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            timeout=5, text=True, stderr=subprocess.DEVNULL,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    return (float(parts[0]) / 1024.0, float(parts[1]) / 1024.0)
                except ValueError:
                    continue
    except Exception:
        pass
    return None


def _port_busy(host: str, port: int, timeout: float = 0.7) -> bool:
    """True, если на host:port кто-то слушает."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            return s.connect_ex((host or "127.0.0.1", int(port))) == 0
    except Exception:
        return False

def _vllm_http_ready(host: str, port: int, timeout: float = 1.5) -> bool:
    """True, если vLLM отвечает 200 на /v1/models.

    Это универсальная проверка (OpenAI-совместимый endpoint vLLM) —
    не зависит от того, что есть или нет в plugins.models.
    """
    try:
        req = urllib.request.Request(
            f"http://{host or '127.0.0.1'}:{int(port)}/v1/models",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                body = resp.read(8192)
                return b'"data"' in body or b'"object"' in body
    except Exception:
        pass
    return False
    
def _vllm_model_id_via_http(host: str, port: int, timeout: float = 1.5):
    """Возвращает model id из /v1/models или None."""
    try:
        req = urllib.request.Request(
            f"http://{host or '127.0.0.1'}:{int(port)}/v1/models",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = _json.loads(resp.read().decode("utf-8", errors="replace"))
            items = data.get("data") or []
            if items and isinstance(items[0], dict):
                return items[0].get("id")
    except Exception:
        pass
    return None    
    
    
def _read_vllm_stderr_tail(max_lines: int = 80) -> str:
    """Последние строки самого свежего /tmp/vllm_stderr_*.log."""
    try:
        files = sorted(_Path("/tmp").glob("vllm_stderr_*.log"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            return ""
        with open(files[0], "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-max_lines:])
    except Exception:
        return ""


def _vllm_pids_via_smi():
    """(pid, name, used_mb) процессов vllm на GPU."""
    out = []
    try:
        txt = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            timeout=5, text=True, stderr=subprocess.DEVNULL,
        )
        for line in txt.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and "vllm" in parts[1].lower():
                out.append({"pid": parts[0], "name": parts[1], "used_mb": parts[2]})
    except Exception:
        pass
    return out


def _check_cv2_import() -> dict:
    """Проверяет, что `import cv2` работает в этом же интерпретаторе.

    vLLM при старте импортирует cv2 в subprocess EngineCore.
    Если cv2 — GUI-вариант (opencv-python), он требует libQt5Core,
    которой нет в headless-контейнере → vLLM падает с ImportError
    ещё до инициализации CUDA. Проверяем заранее.
    """
    import sys as _sys
    try:
        r = subprocess.run(
            [_sys.executable, "-c",
             "import cv2; print(cv2.__version__, cv2.__file__)"],
            capture_output=True, text=True, timeout=15,
        )
        if r.returncode == 0:
            lines = (r.stdout or "").strip().splitlines()
            version, path = (lines[0].split(" ", 1) + ["", ""])[:2] if lines else ("", "")
            is_headless = "headless" in path.lower() if path else False
            return {"ok": True, "version": version, "path": path,
                    "headless_hint": is_headless}
        stderr = (r.stderr or "").strip()
        problem = "unknown"
        if "libQt5Core" in stderr or "libqt5" in stderr.lower():
            problem = "libQt5Core_missing"
        elif "opencv" in stderr.lower():
            problem = "opencv_import_error"
        elif "ImportError" in stderr:
            problem = "import_error"
        return {
            "ok": False,
            "problem": problem,
            "stderr": stderr[-1000:],
            "hint": (
                "Установлен GUI-вариант OpenCV (opencv-python), которому нужна "
                "libQt5Core — её нет в headless-контейнере. Решение: "
                "pip uninstall -y opencv-python opencv-contrib-python && "
                "pip install opencv-python-headless"
                if problem == "libQt5Core_missing" else
                "Переустановите opencv: pip install --force-reinstall opencv-python-headless"
            ),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "problem": "timeout", "hint": "import cv2 завис >15 сек"}
    except Exception as e:
        return {"ok": False, "problem": "exception", "error": str(e)}


# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------
LLM_PAGES = {
    # НАСТРОЙКИ LLM
    "start": ("🚀 Запуск LM-модели", "🚀", "Запуск LM"),
    "templates": ("🔧 Шаблоны промптов", "🔧", "Шаблоны промптов"),
    "gpu-configs": ("⚙️ Конфигурации видеокарт", "⚙️", "Конфигурации видеокарт"),
    # РАБОТА с LLM
    "scans": ("📷 Обработка сканов", "📷", "Обработка сканов"),
    "entity-local": ("👤 Извлечение сущностей (локальная модель)", "👤", "Извлечение сущностей локальной моделью"),
    "gigachat": ("🤖 Извлечение сущностей с GigaChat", "🤖", "Извлечение сущностей"),
    "results": ("📊 Результаты обработки данных", "📊", "Результаты обработки данных"),
}


@bp.route("/")
def root():
    return page(path="start")


@bp.route("/p/<path:path>")
def page(path):
    if path not in LLM_PAGES:
        abort(404)
    title, icon, menu_label = LLM_PAGES[path]

    # Sidebar menu structure (preserved from original Streamlit app)
    settings_items = []
    if cfg.LOCAL_MODE_AVAILABLE:
        settings_items.append(("Запуск LM", "start"))
    settings_items.append(("Шаблоны промптов", "templates"))
    if cfg.LOCAL_MODE_AVAILABLE:
        settings_items.append(("Конфигурации видеокарт", "gpu-configs"))

    work_items = []
    if cfg.LOCAL_MODE_AVAILABLE:
        work_items.append(("Обработка сканов", "scans"))
        work_items.append(("Извлечение сущностей локальной моделью", "entity-local"))
    work_items.append(("Извлечение сущностей", "gigachat"))
    work_items.append(("Результаты обработки данных", "results"))

    settings_expanded = path in [k for _, k in settings_items]
    work_expanded = path in [k for _, k in work_items]

    menu_groups = {
        "НАСТРОЙКИ LLM": {"expanded": settings_expanded, "menu_items": settings_items},
        "РАБОТА с LLM": {"expanded": work_expanded, "menu_items": work_items},
    }
    return render_template(
        "llm/page.html",
        active_page=path,
        page_title=title,
        page_icon=icon,
        menu_groups=menu_groups,
        menu_label=menu_label,
    )


# ---------------------------------------------------------------------------
# /start — vLLM start/stop
# ---------------------------------------------------------------------------
@bp.route("/start/api/debug")
def api_llm_debug():
    """Открыть /llm/start/api/debug — что видит система сейчас."""
    import sys
    out = {
        "vllm_host": cfg.VLLM_HOST,
        "vllm_port": cfg.VLLM_PORT,
        "port_busy": _port_busy(cfg.VLLM_HOST, cfg.VLLM_PORT),
        "http_ready": _vllm_http_ready(cfg.VLLM_HOST, cfg.VLLM_PORT),
        "http_model_id": _vllm_model_id_via_http(cfg.VLLM_HOST, cfg.VLLM_PORT),
        "models_dir": str(cfg.MODELS_DIR),
        "models_dir_exists": cfg.MODELS_DIR.exists(),
        "gpu": None,
        "vllm_pids": _vllm_pids_via_smi(),
        "stderr_tail": _read_vllm_stderr_tail(80),
        "cv2_check": _check_cv2_import(),
    }
    mem = _gpu_mem_via_nvidia_smi()
    if mem:
        out["gpu"] = {"used_gb": round(mem[0], 2), "total_gb": round(mem[1], 2)}
    return jsonify(out)


@bp.route("/start/api/launch", methods=["POST"])
def api_llm_launch():
    if not cfg.LOCAL_MODE_AVAILABLE:
        return jsonify({"error": "Локальный режим недоступен (vLLM не установлен)"}), 400
    data = request.get_json(force=True, silent=True) or {}
    model_path = data.get("model_path")
    gpu_config = data.get("gpu_config")
    kill_existing = bool(data.get("kill_existing", False))
    if not model_path:
        return jsonify({"error": "Не выбрана модель"}), 400

    if _port_busy(cfg.VLLM_HOST, cfg.VLLM_PORT) and not kill_existing:
        return jsonify({
            "error": (
                f"Порт {cfg.VLLM_PORT} уже занят. Остановите старый vLLM "
                f"или перезапустите с kill_existing=true."
            ),
            "port_busy": True,
        }), 409

    mp = _Path(model_path)
    if not mp.is_absolute():
        mp = cfg.MODELS_DIR / model_path
    if not mp.exists():
        return jsonify({"error": f"Модель не найдена: {mp}"}), 400

    try:
        files = [f for f in mp.rglob("*") if f.is_file()]
        total_gb = sum(f.stat().st_size for f in files) / (1024 ** 3)
    except Exception as e:
        return jsonify({"error": f"Не удалось прочитать папку модели: {e}"}), 400
    if not files:
        return jsonify({"error": f"Папка модели пуста: {mp}"}), 400

    # Проверяем cv2 — vLLM импортирует его в subprocess EngineCore.
    # Если cv2 — GUI-вариант (opencv-python), vLLM падает с ImportError libQt5Core.
    cv2_check = _check_cv2_import()
    if not cv2_check.get("ok"):
        return jsonify({
            "error": "cv2 (OpenCV) не импортируется — vLLM не сможет запуститься",
            "cv2": cv2_check,
            "hint": cv2_check.get("hint", "Переустановите opencv-python-headless"),
        }), 400
    
    
    names = {f.name for f in files}
    warnings = []
    if "config.json" not in names:
        warnings.append("нет config.json — модель, вероятно, битая")
    if not any(n.endswith((".safetensors", ".bin", ".pt")) for n in names):
        warnings.append("нет файлов весов (*.safetensors/*.bin) — модель неполная")
    if total_gb < 1.0:
        warnings.append(f"размер модели {total_gb:.2f} ГБ — вероятно, скачана не полностью")

    job = state.create_job(
        kind="vllm_launch",
        name=mp.name,
        meta={
            "model_path": str(mp),
            "gpu_config": gpu_config,
            "model_files": len(files),
            "model_size_gb": round(total_gb, 2),
            "warnings": warnings,
        },
    )

    def worker(job, model_path, gpu_config, kill_existing, files_count, total_gb, warnings):
        import time as _t
        try:
            job.set_status("running", "Подготовка...")
            job.log("=" * 70, "info")
            job.log(f"МОДЕЛЬ          : {model_path}", "info")
            job.log(f"Файлов          : {files_count}", "info")
            job.log(f"Размер на диске : {total_gb:.2f} ГБ", "info")
            job.log(f"gpu_config      : {gpu_config or '<default>'}", "info")
            job.log(f"vLLM endpoint   : {cfg.VLLM_HOST}:{cfg.VLLM_PORT}", "info")
            for w in warnings:
                job.log("⚠️  " + w, "warn")
            job.log("=" * 70, "info")

            if kill_existing and _port_busy(cfg.VLLM_HOST, cfg.VLLM_PORT):
                job.log(f"Порт {cfg.VLLM_PORT} занят — останавливаю старый vLLM...", "warn")
                try:
                    from plugins.models import stop_vllm
                    res = stop_vllm()
                    job.log(f"stop_vllm → {res}", "info")
                    _t.sleep(3)
                except Exception as e:
                    job.log(f"stop_vllm failed: {e}", "error")

            job.log("Вызов start_vllm_correct()...", "info")
            from plugins.models import start_vllm_correct
            proc = start_vllm_correct(model_path, gpu_config)
            if proc is None:
                tail = _read_vllm_stderr_tail(60)
                if tail:
                    job.log("Хвост stderr vLLM:\n" + tail, "error")
                job.set_status("error", "start_vllm_correct вернул None")
                job.error = "Не удалось запустить процесс vLLM"
                return

            job.log(f"Процесс запущен, PID={proc.pid}", "info")

            baseline_mem = _gpu_mem_via_nvidia_smi()
            if baseline_mem:
                job.log(f"GPU baseline: {baseline_mem[0]:.2f} / {baseline_mem[1]:.2f} GiB", "info")
            expected_gb = max(2.0, total_gb * 1.5)

            timeout_sec = 600
            tick = 3
            iterations = timeout_sec // tick
            last_log_t = 0.0
            consecutive_http_fail = 0

            for i in range(iterations):
                if job.is_cancelled:
                    job.log("Отмена пользователем — terminate()", "warn")
                    try: proc.terminate()
                    except Exception: pass
                    job.set_status("cancelled", "Отменено")
                    return

                # 1. Процесс жив?
                if proc.poll() is not None:
                    tail = _read_vllm_stderr_tail(120)
                    job.log(f"❌ Процесс vLLM завершился, код {proc.returncode}", "error")
                    if tail:
                        job.log("Хвост stderr vLLM:\n" + tail, "error")

                    # Детекция типовых причин
                    hint = None
                    tail_low = (tail or "").lower()
                    if "libqt5" in tail_low:
                        hint = (
                            "ПРИЧИНА: vLLM импортирует cv2 (OpenCV GUI-вариант), "
                            "а в контейнере нет libQt5Core. Решение:\n"
                            "    pip uninstall -y opencv-python opencv-contrib-python\n"
                            "    pip install opencv-python-headless"
                        )
                    elif "cuda out of memory" in tail_low:
                        hint = ("ПРИЧИНА: не хватает GPU-памяти. "
                                "Уменьшите --gpu-memory-utilization или "
                                "остановите другие процессы на GPU.")
                    elif "address already in use" in tail_low:
                        hint = (f"ПРИЧИНА: порт {cfg.VLLM_PORT} уже занят. "
                                "Остановите старый vLLM.")
                    elif "no such file or directory" in tail_low and "config.json" in tail_low:
                        hint = ("ПРИЧИНА: папка модели неполная (нет config.json). "
                                "Переустановите модель.")
                    elif "safetensors" in tail_low and "no such" in tail_low:
                        hint = ("ПРИЧИНА: файлы весов модели (*.safetensors) "
                                "отсутствуют или битые. Переустановите модель.")
                    elif "trust_remote_code" in tail_low:
                        hint = ("ПРИЧИНА: модель требует --trust-remote-code "
                                "(он должен быть в команде vLLM — проверьте "
                                "plugins/models.py).")

                    if hint:
                        job.log("=" * 70, "warn")
                        job.log(hint, "error")
                        job.log("=" * 70, "warn")

                    job.set_status("error", f"vLLM упал, код {proc.returncode}")
                    job.error = f"vLLM упал, код {proc.returncode}"
                    return

                # 2. HTTP-проверка: vLLM отвечает на /v1/models?
                http_ok = _vllm_http_ready(cfg.VLLM_HOST, cfg.VLLM_PORT)
                if http_ok:
                    model_id = _vllm_model_id_via_http(cfg.VLLM_HOST, cfg.VLLM_PORT)
                    job.log(f"✅ vLLM готов, model_id={model_id}", "success")
                    job.set_progress(1.0, "Готово")
                    job.set_status("done", "Модель активна")
                    return
                consecutive_http_fail = 0 if http_ok else consecutive_http_fail + 1

                # 3. GPU-память → реальный прогресс
                mem = _gpu_mem_via_nvidia_smi()
                if mem and baseline_mem:
                    used, total = mem
                    delta = max(0.0, used - baseline_mem[0])
                    prog = min(0.95, 0.05 + 0.90 * (delta / expected_gb))
                    now = _t.time()
                    if now - last_log_t > 10:
                        job.log(f"GPU: {used:.2f}/{total:.2f} GiB (Δ +{delta:.2f} GiB)", "debug")
                        last_log_t = now
                else:
                    prog = min(0.95, (i + 1) / iterations)

                job.set_progress(prog, f"Загрузка в GPU · {i * tick}/{timeout_sec}s")

                _t.sleep(tick)

            # 4. Таймаут — дамп stderr
            tail = _read_vllm_stderr_tail(120)
            job.log("=" * 70, "warn")
            job.log(f"ТАЙМАУТ: за {timeout_sec}с vLLM не ответил на /v1/models", "error")
            job.log(f"Порт занят: {_port_busy(cfg.VLLM_HOST, cfg.VLLM_PORT)}", "error")
            job.log(f"GPU: {_gpu_mem_via_nvidia_smi()}", "error")
            if tail:
                job.log("Хвост stderr vLLM:\n" + tail, "error")
            else:
                job.log("stderr пуст — процесс жив, но модель не догрузилась. "
                        "Проверьте /tmp/vllm_stderr_*.log вручную.", "warn")
            job.log("=" * 70, "warn")
            job.set_status("error", f"Таймаут {timeout_sec}с")
            job.error = f"Таймаут {timeout_sec}с"
        except Exception as e:
            import traceback
            job.log(traceback.format_exc(), "error")
            job.set_status("error", str(e))
            job.error = str(e)

    t = threading.Thread(
        target=worker,
        args=(job, str(mp), gpu_config, kill_existing, len(files), total_gb, warnings),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job.id, "status": job.status,
                    "warnings": warnings, "port_busy": False})


@bp.route("/start/api/stop", methods=["POST"])
def api_llm_stop():
    if not cfg.LOCAL_MODE_AVAILABLE:
        return jsonify({"error": "Локальный режим недоступен"}), 400
    try:
        from plugins.models import stop_vllm
        import streamlit as st
        result = stop_vllm()
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@bp.route("/start/api/status")
def api_llm_status():
    if not cfg.LOCAL_MODE_AVAILABLE:
        return jsonify({
            "status": "disabled", "model_name": None,
            "vllm_running": False,
            "message": "Локальный режим недоступен — только GigaChat",
        })

    # 1. Готов ли vLLM (по /v1/models)?
    ready = _vllm_http_ready(cfg.VLLM_HOST, cfg.VLLM_PORT)
    model_id = _vllm_model_id_via_http(cfg.VLLM_HOST, cfg.VLLM_PORT) if ready else None

    # 2. Порт занят? (даже если HTTP не готов — процесс жив)
    port_up = _port_busy(cfg.VLLM_HOST, cfg.VLLM_PORT)

    # 3. Пробуем plugins.models.check_vllm_status (может отсутствовать)
    extra_status = None
    extra_msg = ""
    try:
        from plugins.models import check_vllm_status
        info = check_vllm_status()
        if isinstance(info, dict):
            extra_status = info.get("status")
            extra_msg = info.get("message", "") or ""
    except Exception:
        pass

    if ready:
        return jsonify({
            "status": "ready",
            "model_name": model_id,
            "vllm_running": True,
            "message": "",
        })

    # Не готов, но порт занят / процесс жив → "loading"
    if port_up:
        return jsonify({
            "status": extra_status or "loading",
            "model_name": None,
            "vllm_running": True,
            "message": extra_msg or "Загрузка модели...",
        })

    # Совсем ничего не слушает
    return jsonify({
        "status": extra_status or "idle",
        "model_name": None,
        "vllm_running": False,
        "message": extra_msg or "",
    })


@bp.route("/start/api/models")
def api_llm_models():
    if not cfg.LOCAL_MODE_AVAILABLE:
        return jsonify({"models": [], "total": 0,
                        "diagnostics": {"local_mode": False}})

    diagnostics = {
        "models_dir": str(cfg.MODELS_DIR),
        "models_dir_exists": cfg.MODELS_DIR.exists(),
    }

    models = []
    try:
        from plugins.models import get_qwen_models
        models = list(get_qwen_models() or [])
        diagnostics["via"] = "plugins.models.get_qwen_models"
    except Exception as e:
        diagnostics["get_qwen_models_error"] = str(e)

    # Fallback: сами находим папки моделей (config.json или *.safetensors)
    if not models:
        try:
            found = []
            if cfg.MODELS_DIR.exists():
                for d in cfg.MODELS_DIR.rglob("*"):
                    if not d.is_dir():
                        continue
                    if d.name in cfg.SYSTEM_DIRS or d.name.startswith("."):
                        continue
                    if (d / "config.json").exists() or any(d.glob("*.safetensors")):
                        found.append(str(d))
            models = found
            diagnostics["via_fallback"] = "rglob config.json/safetensors"
        except Exception as e:
            diagnostics["fallback_error"] = str(e)

    # Что реально есть в MODELS_DIR (для диагностики)
    try:
        with_cfg = []
        if cfg.MODELS_DIR.exists():
            for d in cfg.MODELS_DIR.rglob("*"):
                if not d.is_dir():
                    continue
                if d.name in cfg.SYSTEM_DIRS or d.name.startswith("."):
                    continue
                if (d / "config.json").exists():
                    try:
                        with_cfg.append(str(d.relative_to(cfg.MODELS_DIR)))
                    except Exception:
                        with_cfg.append(str(d))
        diagnostics["dirs_with_config"] = with_cfg[:50]
    except Exception as e:
        diagnostics["scan_error"] = str(e)

    return jsonify({
        "models": [{"path": m, "name": _Path(m).name} for m in models],
        "total": len(models),
        "diagnostics": diagnostics,
    })


@bp.route("/start/api/gpu-summary")
def api_gpu_summary():
    try:
        from plugins.gpu_manager import GPUDetector
        info = GPUDetector.get_system_gpu_summary()
        return jsonify(info)
    except Exception as e:
        return jsonify({"detected": False, "error": str(e)})


# ---------------------------------------------------------------------------
# Templates — list/save/delete + field editor
# ---------------------------------------------------------------------------
@bp.route("/templates/api/list")
def api_templates_list():
    try:
        from plugins.templates import load_templates
        t = load_templates()
        # Convert dict to a list of {id, name, info_prompt, fields_count}
        out = []
        for tid, tdata in t.items():
            fields = tdata.get("fields", {}) or {}
            out.append({
                "id": tid,
                "name": tdata.get("name", tid),
                "info_prompt": tdata.get("info_prompt", ""),
                "description": tdata.get("description", ""),
                "system_prompt": tdata.get("system_prompt", ""),
                "rules": tdata.get("rules", ""),
                "fields_count": len(fields),
                "fields": [{"name": k, "description": v} for k, v in fields.items()],
                "mtime": 0,
            })
        out.sort(key=lambda x: x["name"].lower())
        return jsonify({"templates": out, "total": len(out)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/templates/api/get/<tid>")
def api_template_get(tid):
    try:
        from plugins.templates import load_templates
        t = load_templates()
        if tid not in t:
            return jsonify({"error": "Шаблон не найден"}), 404
        tpl = t[tid]
        fields_dict = tpl.get("fields", {}) or {}
        # ВАЖНО: load_templates хранит fields как dict, а фронт ожидает list.
        # Без этой конвертации renderFields() на клиенте падает на .map().
        fields_list = [{"name": k, "description": v} for k, v in fields_dict.items()]
        out = {**tpl, "id": tid, "fields": fields_list}
        return jsonify({"template": out})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/templates/api/save/<tid>", methods=["POST"])
def api_template_save(tid):
    data = request.get_json(force=True, silent=True) or {}
    template_data = {
        "name": data.get("name", tid),
        "info_prompt": data.get("info_prompt", ""),
        "description": data.get("description", ""),
        "system_prompt": data.get("system_prompt", ""),
        "rules": data.get("rules", ""),
        "fields": {f["name"]: f["description"] for f in data.get("fields", []) if f.get("name")},
    }
    try:
        from plugins.templates import save_template
        ok = save_template(tid, template_data)
        return jsonify({"ok": ok})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/templates/api/delete/<tid>", methods=["POST"])
def api_template_delete(tid):
    try:
        from plugins.templates import load_templates, delete_template
        # Check if it's a default template — refuse
        if tid in cfg.DEFAULT_TEMPLATES_BASENAMES:
            return jsonify({"error": "Нельзя удалить встроенный шаблон"}), 400
        # The original delete_template touches st.session_state; do it manually here
        p = cfg.TEMPLATES_DIR / f"{tid}.json"
        if p.exists():
            p.unlink()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# GPU configs
# ---------------------------------------------------------------------------
@bp.route("/gpu-configs/api/list")
def api_gpu_configs_list():
    try:
        from plugins.gpu_manager import ConfigManager, GPUDetector
        cm = ConfigManager()
        configs = cm.get_all_gpu_configs()
        summary = GPUDetector.get_system_gpu_summary()
        recommended = summary.get("recommended_config", "default") if summary.get("detected") else "default"
        out = []
        for k, v in configs.items():
            out.append({
                "key": k,
                "name": v.get("name", k),
                "description": v.get("description", ""),
                "gpu_count": v.get("gpu_count", 1),
                "memory_gb": v.get("memory_gb", 0),
                "vllm_params": v.get("vllm_params", {}),
                "recommended_models": v.get("recommended_models", []),
                "is_recommended": k == recommended,
            })
        return jsonify({"configs": out, "summary": summary, "recommended": recommended})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/gpu-configs/api/save/<key>", methods=["POST"])
def api_gpu_config_save(key):
    data = request.get_json(force=True, silent=True) or {}
    try:
        from plugins.gpu_manager import ConfigManager
        cm = ConfigManager()
        cm.save_gpu_config(key, data)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/gpu-configs/api/delete/<key>", methods=["POST"])
def api_gpu_config_delete(key):
    if key == "default":
        return jsonify({"error": "Нельзя удалить системную 'default'"}), 400
    try:
        from plugins.gpu_manager import ConfigManager
        cm = ConfigManager()
        ok = cm.delete_gpu_config(key)
        return jsonify({"ok": ok})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/gpu-configs/api/new", methods=["POST"])
def api_gpu_config_new():
    data = request.get_json(force=True, silent=True) or {}
    key = data.get("key", "new_config")
    try:
        from plugins.gpu_manager import ConfigManager
        cm = ConfigManager()
        cm.create_default_gpu_config(key)
        return jsonify({"ok": True, "key": key})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/gpu-configs/api/rescan", methods=["POST"])
def api_gpu_rescan():
    try:
        from plugins.gpu_manager import GPUDetector
        summary = GPUDetector.get_system_gpu_summary()
        return jsonify({"summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# /scans — OCR processing of scanned documents
# ---------------------------------------------------------------------------
@bp.route("/scans/api/folders")
def api_scans_folders():
    use_all = request.args.get("all", "false") == "true"
    base = cfg.BASE_PATH if use_all else cfg.SCANS_BASE_PATH
    if not base.exists():
        return jsonify({"folders": []})
    folders = ["."]
    try:
        for item in base.iterdir():
            if not item.is_dir():
                continue
            if item.name.startswith(".") or item.name in cfg.SYSTEM_DIRS:
                continue
            folders.append(item.name)
    except Exception:
        pass
    return jsonify({"folders": sorted(folders)})


@bp.route("/scans/api/start", methods=["POST"])
def api_scans_start():
    if not cfg.LOCAL_MODE_AVAILABLE:
        return jsonify({"error": "Локальный режим недоступен — OCR требует локальной vLLM модели"}), 400
    data = request.get_json(force=True, silent=True) or {}
    folder = data.get("folder")
    use_all = bool(data.get("use_all_files", False))
    if not folder:
        return jsonify({"error": "Не выбрана папка"}), 400
    base = cfg.BASE_PATH if use_all else cfg.SCANS_BASE_PATH
    folder_path = base if folder == "." else base / folder
    if not folder_path.exists():
        return jsonify({"error": "Папка не найдена"}), 400

    # Build the processing_config dict (matches the original Streamlit app)
    processing_config = {
        "max_files": int(data.get("max_files", 1000)),
        "max_pages": int(data.get("max_pages", 3)),
        "skip_errors": bool(data.get("skip_errors", True)),
        "save_content": bool(data.get("save_content", True)),
        "enable_checkpoint": bool(data.get("enable_checkpoint", True)),
        "save_partial": bool(data.get("save_partial", True)),
        "filter_mode": data.get("filter_mode", "Исключить файлы, содержащие слова"),
        "keywords": [k.strip().lower() for k in (data.get("keywords", "") or "").split(",") if k.strip()],
        "folder": folder,
        "use_all_files": use_all,
        "dpi_matrix": float(data.get("dpi_matrix", 2.0)),
        "max_image_size": int(data.get("max_image_size", 1024)),
        "max_concurrent": int(data.get("max_concurrent", 3)),
        "check_rotation": bool(data.get("check_rotation", True)),
        "hallucination_mode": data.get("hallucination_mode", "Проверять и отбрасывать"),
        "force_reprocess": bool(data.get("force_reprocess", False)),
        "file_timeout": int(data.get("file_timeout", 0)) or None,
        "use_fast_extraction": bool(data.get("use_fast_extraction", False)),
    }
    check_halluc = "Проверять" in processing_config["hallucination_mode"]
    ignore_halluc = "сохранять" in processing_config["hallucination_mode"]

    job = state.create_job(
        kind="scan_ocr",
        name=folder,
        meta={"folder": folder, "use_all": use_all, "config": processing_config},
    )

    def worker(job, folder_path, config, check_halluc, ignore_halluc):
        import asyncio
        import pandas as pd
        import time as _time
        ocr = None
        loop = None
        ckpt_dir = None
        ckpt_key = state.checkpoint_key(folder_path, config)
        try:
            job.set_status("running", "Инициализация OCR-процессора...")
            job.log(f"Запуск OCR обработки папки: {folder_path}", "info")
            from plugins.scan_processor_v2 import EnhancedOCRProcessor
            ocr = EnhancedOCRProcessor()
            if not ocr.is_available():
                job.log(
                    "Локальная модель не отвечает. Запустите vLLM с моделью "
                    "Nanonets/Qwen-VL на вкладке 'Запуск LM'",
                    "error",
                )
                job.set_status("error", "Модель недоступна")
                job.error = "Модель недоступна"
                return
            current_model = ocr.get_current_model()
            job.log(f"Модель готова: {current_model}", "success")
            job.log(f"Tesseract: {'доступен' if ocr.tesseract_available else 'НЕДОСТУПЕН'}", "info")

            import re
            safe_folder = re.sub(r"[^a-zA-Z0-9а-яА-ЯёЁ_-]", "_", config["folder"])
            filter_hash = __import__("hashlib").md5(
                (",".join(config["keywords"]) + config["filter_mode"]).encode()
            ).hexdigest()[:8]
            source_prefix = "all" if config["use_all_files"] else "scans"
            results_feather = cfg.RESULTS_BASE_PATH / f"{source_prefix}_results_{safe_folder}_{filter_hash}.feather"
            results_excel = cfg.RESULTS_BASE_PATH / f"{source_prefix}_results_{safe_folder}_{filter_hash}.xlsx"

            ckpt_dir = state.checkpoint_dir_for(cfg.RESULTS_BASE_PATH, ckpt_key)
            job.log(f"Чекпоинты: {ckpt_dir}", "info")
            ckpt = state.checkpoint_load_all(ckpt_dir)
            if ckpt["records"]:
                job.log(f"♻️ Восстановлено из чекпоинтов: {len(ckpt['records'])} файлов", "info")
            if ckpt["bad"]:
                for bad_idx, reason in ckpt["bad"][:10]:
                    job.log(f"⚠️ Битый чекпоинт #{bad_idx}: {reason}", "warn")

            allowed_ext = {".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
            job.set_progress(0.02, "Сканирование файлов...")
            all_files = []
            for root, dirs, files in os.walk(folder_path):
                if job.is_cancelled:
                    job.set_status("cancelled", "Прервано")
                    return
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
                for fn in files:
                    if fn.startswith(".") or fn.startswith("_"):
                        continue
                    if _Path(fn).suffix.lower() in allowed_ext:
                        all_files.append(_Path(root) / fn)
            all_files.sort(key=lambda x: x.as_posix().lower())
            job.log(f"Найдено файлов: {len(all_files)}", "info")

            if config["keywords"]:
                filtered = []
                for f in all_files:
                    name_lower = f.name.lower()
                    has = any(k in name_lower for k in config["keywords"])
                    if config["filter_mode"].startswith("Исключить"):
                        if not has:
                            filtered.append(f)
                    else:
                        if has:
                            filtered.append(f)
                all_files = filtered
                job.log(f"После фильтра по ключевым словам: {len(all_files)}", "info")

            if config["max_files"] > 0 and len(all_files) > config["max_files"]:
                all_files = all_files[: config["max_files"]]

            if ckpt["done_relpaths"]:
                remaining = []
                skipped = 0
                for f in all_files:
                    try:
                        rel = str(f.relative_to(folder_path))
                    except Exception:
                        rel = str(f)
                    if rel in ckpt["done_relpaths"]:
                        skipped += 1
                        continue
                    remaining.append(f)
                if skipped:
                    job.log(f"⏭️ Пропущено уже обработанных: {skipped}", "info")
                all_files = remaining

            if not all_files:
                job.log("Все файлы уже обработаны (resume) — собираем итог", "success")
            else:
                job.log(f"К обработке: {len(all_files)}", "info")

            results = list(ckpt["records"])
            next_idx = (max(ckpt["done_indices"]) + 1) if ckpt["done_indices"] else 0
            use_halluc = check_halluc and not ignore_halluc

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            for local_i, fp in enumerate(all_files):
                if job.is_cancelled:
                    job.log(f"Получен сигнал остановки. Прогресс сохранён в {ckpt_dir}", "warn")
                    break

                idx = next_idx + local_i
                try:
                    rel = str(fp.relative_to(folder_path))
                except Exception:
                    rel = str(fp)

                file_lo = 0.05 + 0.90 * local_i / max(len(all_files), 1)
                file_hi = 0.05 + 0.90 * (local_i + 1) / max(len(all_files), 1)
                job.set_progress(file_lo, f"[{local_i+1}/{len(all_files)}] {fp.name} — начало")
                job.log(f"[{local_i+1}/{len(all_files)}] {fp.name}", "info")

                # Heartbeat — лог каждые 20 сек, даже если файл висит
                hb_stop = threading.Event()

                def _heartbeat(_fn=fp.name, _idx=local_i, _stop=hb_stop):
                    start = _time.time()
                    while not _stop.wait(20):
                        elapsed = int(_time.time() - start)
                        job.log(
                            f"⏳ {_fn}: в работе уже {elapsed}с (файл {_idx+1}/{len(all_files)})",
                            "info",
                        )

                hb_thread = threading.Thread(target=_heartbeat, daemon=True)
                hb_thread.start()

                def _page_cb(page_idx, total_pages, _lo=file_lo, _hi=file_hi, _fn=fp.name, _idx=local_i):
                    if total_pages <= 0:
                        return
                    inner = (page_idx + 1) / total_pages
                    job.set_progress(
                        _lo + (_hi - _lo) * inner,
                        f"[{_idx+1}/{len(all_files)}] {_fn} — стр. {page_idx+1}/{total_pages}",
                    )

                record = None
                try:
                    is_pdf = fp.suffix.lower() == ".pdf"
                    file_timeout_sec = config.get("file_timeout") or 1800
                    if is_pdf:
                        full_text, page_stats = loop.run_until_complete(
                            asyncio.wait_for(
                                ocr.process_pdf_async(
                                    pdf_path=str(fp),
                                    max_pages=config["max_pages"],
                                    max_concurrent=config["max_concurrent"],
                                    model_name=current_model,
                                    dpi=config["dpi_matrix"],
                                    max_size=config["max_image_size"],
                                    check_rotation=config["check_rotation"],
                                    check_hallucination=use_halluc,
                                    use_fast_extraction=config["use_fast_extraction"],
                                    progress_callback=_page_cb,
                                    file_timeout=file_timeout_sec,
                                ),
                                timeout=file_timeout_sec + 60,
                            )
                        )
                        file_info = ocr.analyze_pdf(str(fp))
                    else:
                        img_bytes = open(fp, "rb").read()
                        try:
                            angle = loop.run_until_complete(asyncio.wait_for(
                                ocr._get_rotation_angle_for_image(img_bytes), timeout=120))
                        except asyncio.TimeoutError:
                            angle = 0
                        if angle != 0:
                            img_bytes = ocr._rotate_image_bytes(img_bytes, angle)
                        img_bytes = ocr._resize_image(
                            img_bytes, max_size=config["max_image_size"], enhance_for_ocr=True)

                        async def _do_image(img_bytes, model, check_halluc):
                            async with ocr._get_session() as sess:
                                return await ocr._ocr_async(
                                    sess, img_bytes, model,
                                    timeout=ocr.timeout_per_page,
                                    check_hallucination=check_halluc,
                                )
                        try:
                            full_text = loop.run_until_complete(asyncio.wait_for(
                                _do_image(img_bytes, current_model, use_halluc),
                                timeout=ocr.timeout_per_page + 30,
                            ))
                        except asyncio.TimeoutError:
                            full_text = "__TIMEOUT__"
                        page_stats = {
                            "processed_pages": 1,
                            "successful_pages": 0 if (full_text in ("__TIMEOUT__", "__SHORT_TEXT__") or full_text.startswith("[ОШИБКА")) else 1,
                            "failed_pages": 1 if (full_text in ("__TIMEOUT__", "__SHORT_TEXT__") or full_text.startswith("[ОШИБКА")) else 0,
                            "hallucinations_detected": 1 if full_text == "[HALLUCINATION]" else 0,
                        }
                        file_info = {"page_count": 1}

                    record = {
                        "file_name": fp.name,
                        "file_path": str(fp),
                        "relative_path": rel,
                        "file_size_mb": round(fp.stat().st_size / (1024 ** 2), 2),
                        "page_count": file_info.get("page_count", 1),
                        "pages_processed": page_stats.get("processed_pages", 0),
                        "pages_successful": page_stats.get("successful_pages", 0),
                        "pages_failed": page_stats.get("failed_pages", 0),
                        "hallucinations_detected": page_stats.get("hallucinations_detected", 0),
                        "processing_status": "SUCCESS" if page_stats.get("successful_pages", 0) == page_stats.get("processed_pages", 0) else "PARTIAL",
                        "content": full_text if config["save_content"] else "",
                        "content_length": len(full_text) if config["save_content"] else 0,
                    }
                    job.log(
                        f"✓ {fp.name}: {record['pages_successful']}/{record['pages_processed']} стр., "
                        f"{len(full_text)} симв.",
                        "success",
                    )
                except asyncio.TimeoutError:
                    job.log(f"⏱️ Таймаут файла {fp.name}", "error")
                    record = {
                        "file_name": fp.name, "file_path": str(fp), "relative_path": rel,
                        "error": f"timeout", "processing_status": "ERROR",
                    }
                except Exception as e:
                    job.log(f"Ошибка файла {fp.name}: {e}", "error")
                    record = {
                        "file_name": fp.name, "file_path": str(fp), "relative_path": rel,
                        "error": str(e)[:500], "processing_status": "ERROR",
                    }
                finally:
                    hb_stop.set()

                if record is not None:
                    try:
                        state.checkpoint_save(ckpt_dir, idx, rel, record)
                        job.log(f"💾 Чекпоинт #{idx} сохранён: {fp.name}", "debug")
                    except Exception as e:
                        job.log(f"⚠️ Чекпоинт #{idx} не сохранён: {e}", "error")
                        continue
                    results.append(record)
                elif not config["skip_errors"]:
                    raise RuntimeError(f"Ошибка на файле {fp.name} (skip_errors=False)")

            if not results:
                job.set_status("done", "Нет результатов")
                return

            df = pd.DataFrame(results)
            try:
                df.to_feather(results_feather)
                feather_str = str(results_feather)
            except Exception as e:
                job.log(f"⚠️ Итоговый feather не записан: {e}", "error")
                feather_str = None
            try:
                df.to_excel(results_excel, index=False)
                excel_str = str(results_excel)
            except Exception as e:
                job.log(f"⚠️ Excel не записан: {e}", "warn")
                excel_str = None

            job.log(f"Результаты сохранены: {results_feather.name}, {len(df)} строк", "success")
            job.result = {
                "processed": len(results),
                "results_path": feather_str,
                "excel_path": excel_str,
                "resumed_from_ckpt": len(ckpt["records"]),
            }
            job.set_progress(1.0, "Готово")
            job.set_status("done", f"Обработано {len(results)} файлов")

            state.checkpoint_cleanup(ckpt_dir)
            job.log("🧹 Чекпоинты очищены (успешное завершение)", "info")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")
            if ckpt_dir:
                job.log(
                    f"⚠️ Прогресс сохранён в {ckpt_dir} — перезапустите с теми же параметрами",
                    "warn",
                )
        finally:
            if ocr is not None:
                try:
                    if loop is not None and not loop.is_closed():
                        loop.run_until_complete(asyncio.wait_for(ocr.close(), timeout=15))
                except Exception as e:
                    job.log(f"⚠️ ocr.close(): {e}", "warn")
            if loop is not None and not loop.is_closed():
                try:
                    loop.close()
                except Exception:
                    pass



    t = threading.Thread(target=worker, args=(job, folder_path, processing_config, check_halluc, ignore_halluc), daemon=True)
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})


# ---------------------------------------------------------------------------
# /entity-local — Qwen local extraction
# ---------------------------------------------------------------------------
@bp.route("/entity-local/api/load-feather", methods=["POST"])
def api_entity_local_load():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name")
    if not name:
        return jsonify({"error": "Имя файла не указано"}), 400
    p = cfg.DATA_DIR / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        import pandas as pd
        df = pd.read_feather(p)
        sid = _sid()
        state.set_session_value(sid, "entity_local_df", name)
        preview = df.head(100).copy()
        for c in preview.columns:
            if preview[c].dtype == "object":
                preview[c] = preview[c].astype(str).str.slice(0, 200)
        return jsonify({
            "rows": len(df),
            "columns": list(df.columns),
            "preview": preview.to_dict(orient="records"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/entity-local/api/start", methods=["POST"])
def api_entity_local_start():
    if not cfg.LOCAL_MODE_AVAILABLE:
        return jsonify({"error": "Локальный режим недоступен"}), 400
    data = request.get_json(force=True, silent=True) or {}
    template_id = data.get("template_id")
    name = data.get("feather_name")
    enable_checkpoint = bool(data.get("enable_checkpoint", True))
    save_partial = bool(data.get("save_partial", True))
    if not template_id:
        return jsonify({"error": "Выберите шаблон"}), 400
    if not name:
        return jsonify({"error": "Сначала загрузите DataFrame"}), 400
    p = cfg.DATA_DIR / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        from plugins.templates import load_templates, generate_prompt_from_template
        templates = load_templates()
        if template_id not in templates:
            return jsonify({"error": "Шаблон не найден"}), 404
        template = templates[template_id]
        # Apply overrides if present
        for k in ("description", "system_prompt", "rules", "fields"):
            if data.get(k):
                if k == "fields":
                    template = {**template, "fields": {f["name"]: f["description"] for f in data["fields"] if f.get("name")}}
                else:
                    template = {**template, k: data[k]}
        generated_prompt = generate_prompt_from_template(template)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    job = state.create_job(
        kind="entity_local",
        name=f"{name} / {template_id}",
        meta={"feather_name": name, "template_id": template_id, "template": template},
    )

    def worker(job, feather_name, template, generated_prompt):
        try:
            import pandas as pd
            from plugins.processing import process_documents_with_checkpoint
            from plugins.models import get_running_model_name
            from plugins.data import create_styled_excel

            job.set_status("running", "Загрузка DataFrame...")
            df = pd.read_feather(cfg.DATA_DIR / feather_name)
            job.log(f"Загружено документов: {len(df)}", "info")

            model_name = get_running_model_name()
            if not model_name:
                job.log("Модель не запущена. Сначала запустите LM на вкладке 'Запуск LM'", "error")
                job.set_status("error", "Модель не активна")
                return
            job.log(f"Используется модель: {model_name}", "info")

            template_sig = hashlib.md5(f"{template.get('name', '')}_{json.dumps(template.get('fields', {}))}".encode()).hexdigest()[:8]
            feather_stem = Path(feather_name).stem
            checkpoint_dir = cfg.RESULTS_BASE_PATH / "entity_checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / f"checkpoint_{feather_stem}_{template_sig}.json"
            results_path = checkpoint_dir / f"results_{feather_stem}_{template_sig}.feather"

            processed_indices = set()
            existing_results = []
            if enable_checkpoint and results_path.exists():
                try:
                    df_existing = pd.read_feather(results_path)
                    existing_results = df_existing.to_dict("records")
                    processed_indices = set(str(r.get("file_path")) for r in existing_results)
                    job.log(f"Загружено ранее обработанных: {len(processed_indices)}", "info")
                except Exception:
                    pass

            def progress_cb(p, desc):
                job.set_progress(p, desc)
            def status_cb(t):
                job.log(t, "info")

            results, stats = process_documents_with_checkpoint(
                df, template, generated_prompt, model_name,
                progress_callback=progress_cb, status_callback=status_cb,
                checkpoint_config={
                    "enabled": enable_checkpoint,
                    "save_partial": save_partial,
                    "checkpoint_path": str(checkpoint_path),
                    "results_path": str(results_path),
                    "processed_indices": processed_indices,
                    "existing_results": existing_results,
                    "stop_flag": lambda: job.is_cancelled,
                },
            )

            if job.is_cancelled:
                job.set_status("cancelled", "Прервано пользователем. Прогресс сохранён.")
                return

            if results:
                result_df = pd.DataFrame(results)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                excel_path = cfg.OUTPUT_DIR / f"results_{template.get('name', 'unknown')}_{ts}.xlsx"
                create_styled_excel(result_df, excel_path)
                job.log(f"Сохранено: {excel_path.name}", "success")
                # Cleanup checkpoints
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                if results_path.exists():
                    results_path.unlink()
                job.result = {
                    "rows": len(result_df),
                    "excel_path": str(excel_path),
                    "stats": stats,
                }
                job.set_progress(1.0, "Готово")
                job.set_status("done", f"Обработано {len(result_df)} документов")
            else:
                job.set_status("done", "Нет результатов")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")

    t = threading.Thread(target=worker, args=(job, name, template, generated_prompt), daemon=True)
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})


# ---------------------------------------------------------------------------
# /gigachat — GigaChat entity extraction
@bp.route("/gigachat/api/models")
def api_gigachat_models():
    """Возвращает список доступных моделей GigaChat.

    Устойчиво к разным версиям plugins.gigachat:
      - если модуль не импортируется → 200 с диагностикой, не 500
      - если fetch_available_models упал → fallback
      - если нет токена → явный флаг has_token=false + список из fallback
    """
    out = {
        "models": [],
        "default": None,
        "fallback": [],
        "has_token": False,
        "warnings": [],
    }
    # 1. токен
    token = ""
    try:
        from plugins.utils import load_token
        token = load_token() or os.environ.get("JPY_API_TOKEN", "")
    except Exception as e:
        out["warnings"].append(f"load_token: {e}")
    out["has_token"] = bool(token)

    # 2. модуль
    try:
        import plugins.gigachat as gg
    except Exception as e:
        out["warnings"].append(f"import plugins.gigachat: {e}")
        return jsonify(out)

    # 3. константы
    fallback = getattr(gg, "FALLBACK_CHAT_MODELS", None)
    default = getattr(gg, "DEFAULT_CHAT_MODEL", None)
    if fallback is not None:
        out["fallback"] = fallback
    if default is not None:
        out["default"] = default

    # 4. fetch
    fetch_fn = getattr(gg, "fetch_available_models", None)
    if fetch_fn is None:
        out["warnings"].append("plugins.gigachat: нет fetch_available_models")
        out["models"] = out["fallback"] or []
    else:
        if not token:
            out["warnings"].append("Нет токена GigaChat — используем fallback-список")
            out["models"] = out["fallback"] or []
        else:
            try:
                fetched = fetch_fn(token)
                out["models"] = fetched if fetched else (out["fallback"] or [])
                if not fetched:
                    out["warnings"].append("fetch_available_models вернул пусто — fallback")
            except Exception as e:
                out["warnings"].append(f"fetch_available_models: {e}")
                out["models"] = out["fallback"] or []

    # 5. если моделей совсем нет — отдаём одну заглушку, чтобы UI не был пустым
    if not out["models"] and not out["default"]:
        out["models"] = [{"id": "GigaChat", "name": "GigaChat"}]
        out["default"] = "GigaChat"
        out["warnings"].append("Список моделей пуст — использована заглушка 'GigaChat'")

    return jsonify(out)


@bp.route("/gigachat/api/load-feather", methods=["POST"])
def api_gigachat_load():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name")
    if not name:
        return jsonify({"error": "Имя файла не указано"}), 400
    p = cfg.DATA_DIR / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        import pandas as pd
        df = pd.read_feather(p)
        sid = _sid()
        state.set_session_value(sid, "gigachat_df", name)
        preview = df.head(100).copy()
        for c in preview.columns:
            if preview[c].dtype == "object":
                preview[c] = preview[c].astype(str).str.slice(0, 200)
        return jsonify({
            "rows": len(df),
            "columns": list(df.columns),
            "preview": preview.to_dict(orient="records"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/gigachat/api/start", methods=["POST"])
def api_gigachat_start():
    data = request.get_json(force=True, silent=True) or {}
    template_id = data.get("template_id")
    name = data.get("feather_name")
    model_id = data.get("model_id")
    if not template_id or not name or not model_id:
        return jsonify({"error": "Заполните все поля"}), 400
    p = cfg.DATA_DIR / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        from plugins.templates import load_templates, generate_prompt_from_template
        from plugins.gigachat import get_model_config
        templates = load_templates()
        if template_id not in templates:
            return jsonify({"error": "Шаблон не найден"}), 404
        template = templates[template_id]
        for k in ("description", "system_prompt", "rules", "fields"):
            if data.get(k):
                if k == "fields":
                    template = {**template, "fields": {f["name"]: f["description"] for f in data["fields"] if f.get("name")}}
                else:
                    template = {**template, k: data[k]}
        generated_prompt = generate_prompt_from_template(template)
        runtime_config = get_model_config(model_id)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    job = state.create_job(
        kind="gigachat",
        name=f"{name} / {model_id}",
        meta={"feather_name": name, "model_id": model_id, "template_id": template_id},
    )

    def worker(job, feather_name, template, generated_prompt, model_id, runtime_config):
        try:
            import pandas as pd
            job.set_status("running", "Загрузка DataFrame...")
            df = pd.read_feather(cfg.DATA_DIR / feather_name)
            job.log(f"Загружено документов: {len(df)}", "info")
            job.log(f"Модель: {model_id}", "info")

            from plugins.gigachat import process_documents_gigachat_safe

            def progress_cb(p, d):
                job.set_progress(p, d)
            def status_cb(t):
                job.log(t, "info")

            results, stats = process_documents_gigachat_safe(
                df, template, model_id=model_id, model_config=runtime_config,
                progress_callback=progress_cb, status_callback=status_cb,
            )
            if job.is_cancelled:
                job.set_status("cancelled", "Прервано")
                return
            if results:
                result_df = pd.DataFrame(results)
                job.result = {
                    "rows": len(result_df),
                    "stats": stats,
                    "preview": result_df.head(100).astype(str).to_dict(orient="records"),
                    "columns": list(result_df.columns),
                }
                job.set_progress(1.0, "Готово")
                job.set_status("done", f"Обработано {len(result_df)} документов")
            else:
                job.set_status("done", "Нет результатов")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")

    t = threading.Thread(
        target=worker,
        args=(job, name, template, generated_prompt, model_id, runtime_config),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})


@bp.route("/gigachat/api/download", methods=["POST"])
def api_gigachat_download():
    """Download the last GigaChat results as CSV/XLSX/Feather (in-memory)."""
    data = request.get_json(force=True, silent=True) or {}
    fmt = data.get("format", "csv").lower()
    job_id = data.get("job_id")
    job = state.get_job(job_id) if job_id else None
    if not job or not job.result:
        return jsonify({"error": "Результаты не найдены"}), 404
    try:
        import pandas as pd
        df = pd.DataFrame(job.result.get("preview", []))
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if fmt == "csv":
        buf = io.BytesIO(df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"))
        return send_file(buf, as_attachment=True, download_name=f"gigachat_results_{ts}.csv", mimetype="text/csv")
    elif fmt == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            df.to_excel(w, index=False, sheet_name="Результаты")
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name=f"gigachat_results_{ts}.xlsx", mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    elif fmt == "feather":
        buf = io.BytesIO()
        df.to_feather(buf)
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name=f"gigachat_results_{ts}.feather", mimetype="application/octet-stream")
    return jsonify({"error": "Неизвестный формат"}), 400


# ---------------------------------------------------------------------------
# /results — list output files + download
# ---------------------------------------------------------------------------
@bp.route("/results/api/files")
def api_results_files():
    try:
        out = []
        # Read from OUTPUT_DIR
        for p in cfg.OUTPUT_DIR.glob("*"):
            if not p.is_file():
                continue
            if p.name.startswith(".") or p.name.startswith("_"):
                continue
            try:
                st = p.stat()
                out.append({
                    "name": p.name,
                    "size_mb": round(st.st_size / (1024**2), 2),
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": st.st_mtime,
                })
            except Exception:
                continue
        out.sort(key=lambda x: x["mtime"], reverse=True)
        return jsonify({"files": out})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/results/api/files/<path:fname>/download")
def api_results_download(fname):
    p = cfg.OUTPUT_DIR / fname
    if not p.exists() or not p.is_file():
        return jsonify({"error": "Файл не найден"}), 404
    return send_file(p, as_attachment=True, download_name=p.name)


@bp.route("/results/api/files/<path:fname>", methods=["DELETE", "POST"])
def api_results_delete(fname):
    p = cfg.OUTPUT_DIR / fname
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    if request.method == "DELETE" or request.form.get("action") == "delete":
        try:
            p.unlink()
            return jsonify({"ok": True})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({"ok": False}), 400


# ---------------------------------------------------------------------------
# Shared: list feather files in DATA_DIR
# ---------------------------------------------------------------------------
@bp.route("/api/feather-files")
def api_llm_feather_files():
    try:
        out = []
        for p in cfg.DATA_DIR.glob("*.feather"):
            try:
                st = p.stat()
                out.append({
                    "name": p.name,
                    "size_mb": round(st.st_size / (1024**2), 2),
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": st.st_mtime,
                })
            except Exception:
                continue
        out.sort(key=lambda x: x["mtime"], reverse=True)
        return jsonify({"files": out})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    
# ---------------------------------------------------------------------------
# Диагностика — открывать в браузере, чтобы понять, что не так с моделями
# ---------------------------------------------------------------------------
@bp.route("/debug/gigachat")
def api_debug_gigachat():
    """Открыть /llm/debug/gigachat — покажет, какие модели видит GigaChat-модуль.

    Проверяет:
      - импортируется ли plugins.gigachat;
      - какие функции/константы в нём есть;
      - есть ли токен в config/installer_config.json;
      - что возвращает fetch_available_models.
    """
    out = {"steps": []}
    try:
        import plugins.gigachat as gg
        out["steps"].append({"step": "import plugins.gigachat", "ok": True})
        out["module_attrs"] = sorted([a for a in dir(gg) if not a.startswith("_")])
    except Exception as e:
        out["steps"].append({"step": "import plugins.gigachat", "ok": False, "error": repr(e)})
        return jsonify(out), 500

    # токен
    try:
        from plugins.utils import load_token
        token = load_token()
        out["has_token"] = bool(token)
        out["token_len"] = len(token) if token else 0
    except Exception as e:
        out["has_token"] = False
        out["token_error"] = repr(e)

    # импорты
    try:
        from plugins.gigachat import FALLBACK_CHAT_MODELS, DEFAULT_CHAT_MODEL
        out["fallback"] = FALLBACK_CHAT_MODELS
        out["default"] = DEFAULT_CHAT_MODEL
    except Exception as e:
        out["fallback_import_error"] = repr(e)

    try:
        from plugins.gigachat import fetch_available_models
        try:
            models = fetch_available_models(token) if out.get("has_token") else []
            out["fetched_models"] = models
        except Exception as e:
            out["fetch_error"] = repr(e)
    except Exception as e:
        out["fetch_import_error"] = repr(e)

    return jsonify(out)


@bp.route("/debug/vllm")
def api_debug_vllm():
    """Открыть /llm/debug/vllm — покажет, что есть в plugins.models.

    Проверяет наличие функций, которые ожидает llm.py:
      - get_qwen_models
      - check_vllm_status
      - is_vllm_running
      - get_running_model_name
      - start_vllm_correct
      - stop_vllm
      - update_vllm_status_from_server
    """
    out = {"steps": [], "available": {}, "missing": []}
    try:
        import plugins.models as pm
        out["steps"].append({"step": "import plugins.models", "ok": True})
        out["module_attrs"] = sorted([a for a in dir(pm) if not a.startswith("_")])
    except Exception as e:
        out["steps"].append({"step": "import plugins.models", "ok": False, "error": repr(e)})
        return jsonify(out), 500

    expected = [
        "get_qwen_models",
        "check_vllm_status",
        "is_vllm_running",
        "get_running_model_name",
        "start_vllm_correct",
        "stop_vllm",
        "update_vllm_status_from_server",
    ]
    for name in expected:
        if hasattr(pm, name):
            out["available"][name] = True
        else:
            out["missing"].append(name)
    return jsonify(out)


@bp.route("/debug/paths")
def api_debug_paths_llm():
    """Открыть /llm/debug/paths — все пути + содержимое папок DATA_DIR/OUTPUT_DIR."""
    import os
    out = {}
    for name in ["DATA_DIR", "OUTPUT_DIR", "RESULTS_BASE_PATH", "SCANS_BASE_PATH",
                 "MODELS_DIR", "TEMPLATES_DIR", "CONFIG_DIR"]:
        p = getattr(cfg, name, None)
        if not p:
            continue
        try:
            exists = p.exists()
            entries = sorted(os.listdir(p))[:50] if exists and p.is_dir() else []
            out[name] = {"path": str(p), "exists": exists, "entries": entries}
        except Exception as e:
            out[name] = {"path": str(p), "error": str(e)}
    return jsonify(out)

# ---------------------------------------------------------------------------
# Tesseract-only OCR (без vLLM)
# ---------------------------------------------------------------------------
@bp.route("/scans/api/start_tesseract", methods=["POST"])
def api_scans_start_tesseract():
    """OCR только через Tesseract, без vLLM. Работает, даже если модель не запущена."""
    data = request.get_json(force=True, silent=True) or {}
    folder = data.get("folder")
    use_all = bool(data.get("use_all_files", False))
    if not folder:
        return jsonify({"error": "Не выбрана папка"}), 400

    base = cfg.BASE_PATH if use_all else cfg.SCANS_BASE_PATH
    folder_path = base if folder == "." else base / folder
    if not folder_path.exists():
        return jsonify({"error": "Папка не найдена"}), 400

    config = {
        "max_files": int(data.get("max_files", 1000)),
        "max_pages": int(data.get("max_pages", 3)),
        "skip_errors": bool(data.get("skip_errors", True)),
        "save_content": bool(data.get("save_content", True)),
        "save_partial": bool(data.get("save_partial", True)),
        "filter_mode": data.get("filter_mode", "Исключить файлы, содержащие слова"),
        "keywords": [k.strip().lower() for k in (data.get("keywords", "") or "").split(",") if k.strip()],
        "folder": folder,
        "use_all_files": use_all,
        "lang": data.get("lang", "rus"),
        "file_timeout": int(data.get("file_timeout", 0)) or 1800,
    }

    job = state.create_job(
        kind="scan_tesseract",
        name=folder,
        meta={"folder": folder, "use_all": use_all, "config": config},
    )

    def worker(job, folder_path, config):
        import pandas as pd
        try:
            # Проверяем Tesseract
            try:
                import subprocess as _sp
                r = _sp.run(["tesseract", "--version"], capture_output=True, timeout=5)
                if r.returncode != 0:
                    raise RuntimeError("tesseract не найден в PATH")
            except Exception as e:
                job.log(f"Tesseract недоступен: {e}", "error")
                job.set_status("error", "Tesseract не установлен")
                job.error = str(e)
                return

            # Проверяем tessdata
            from plugins.scan_processor_v2 import TESSERACT_DATA_DIR
            tessdata = Path(TESSERACT_DATA_DIR)
            if not tessdata.exists():
                job.log(f"Папка tessdata не найдена: {tessdata}", "error")
                job.set_status("error", "tessdata не найдена")
                return
            job.log(f"Tesseract OK, tessdata: {tessdata}", "info")
            job.log(f"Язык: {config['lang']}", "info")

            # Собираем файлы
            allowed_ext = {".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
            all_files = []
            for root, dirs, files in os.walk(folder_path):
                if job.is_cancelled:
                    job.set_status("cancelled", "Прервано")
                    return
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
                for fn in files:
                    if fn.startswith(".") or fn.startswith("_"):
                        continue
                    if _Path(fn).suffix.lower() in allowed_ext:
                        all_files.append(_Path(root) / fn)
            all_files.sort(key=lambda x: x.as_posix().lower())

            if config["keywords"]:
                filtered = []
                for f in all_files:
                    name_lower = f.name.lower()
                    has = any(k in name_lower for k in config["keywords"])
                    if config["filter_mode"].startswith("Исключить"):
                        if not has:
                            filtered.append(f)
                    else:
                        if has:
                            filtered.append(f)
                all_files = filtered

            if config["max_files"] > 0:
                all_files = all_files[: config["max_files"]]
            if not all_files:
                job.set_status("done", "Нет файлов")
                job.result = {"processed": 0, "results_path": None}
                return
            job.log(f"К обработке: {len(all_files)}", "info")

            # Импорт функций из оригинального tesseract.py
            import sys as _sys
            _PROJECT = _Path(__file__).resolve().parent.parent.parent
            _TESS_MOD = None
            try:
                _TESS_MOD = __import__("web_ui.tesseract.tesseract", fromlist=["_"])
            except ImportError:
                # Fallback: прямой путь
                _sys.path.insert(0, str(_PROJECT / "web_ui"))
                _TESS_MOD = __import__("tesseract.tesseract", fromlist=["_"])

            process_pdf = _TESS_MOD.process_pdf
            process_image = _TESS_MOD.process_image
            preprocess_text = _TESS_MOD.preprocess_text

            results = []
            for idx, fp in enumerate(all_files):
                if job.is_cancelled:
                    job.log("Отмена", "warn")
                    job.set_status("cancelled", "Прервано")
                    return
                job.set_progress(
                    (idx + 1) / max(len(all_files), 1),
                    f"[{idx+1}/{len(all_files)}] {fp.name}",
                )
                try:
                    if fp.suffix.lower() == ".pdf":
                        content, error = process_pdf(fp, lang=config["lang"])
                    else:
                        content, error = process_image(fp, lang=config["lang"])
                    results.append({
                        "file_name": fp.name,
                        "file_path": str(fp),
                        "relative_path": str(fp.relative_to(folder_path)),
                        "file_size_kb": round(fp.stat().st_size / 1024, 1),
                        "file_type": fp.suffix.lower(),
                        "document_type": "СКАН",
                        "content": preprocess_text(content or "") if config["save_content"] else "",
                        "content_length": len(content or ""),
                        "error": error,
                        "processing_status": "SUCCESS" if not error else "ERROR",
                        "processing_date": datetime.now().isoformat(),
                        "language": config["lang"],
                    })
                    if error:
                        job.log(f"⚠️ {fp.name}: {error[:200]}", "warn")
                    else:
                        job.log(f"✓ {fp.name}: {len(content or '')} симв.", "success")
                    if config["save_partial"] and len(results) % 5 == 0:
                        try:
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            part = cfg.RESULTS_BASE_PATH / f"tess_partial_{ts}.feather"
                            pd.DataFrame(results).to_feather(part)
                        except Exception:
                            pass
                except Exception as e:
                    job.log(f"Ошибка {fp.name}: {e}", "error")
                    if config["skip_errors"]:
                        results.append({
                            "file_name": fp.name,
                            "file_path": str(fp),
                            "error": str(e)[:200],
                            "processing_status": "ERROR",
                        })
                    else:
                        raise

            # Сохранение
            if results:
                df = pd.DataFrame(results)
                safe_folder = "".join(c if c.isalnum() or c in "-_" else "_" for c in config["folder"])[:40]
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                feather_path = cfg.RESULTS_BASE_PATH / f"tesseract_{safe_folder}_{ts}.feather"
                df.to_feather(feather_path)
                excel_path = cfg.RESULTS_BASE_PATH / f"tesseract_{safe_folder}_{ts}.xlsx"
                try:
                    df.to_excel(excel_path, index=False)
                except Exception as e:
                    job.log(f"Excel: {e}", "warn")
                    excel_path = None
                job.result = {
                    "processed": len(results),
                    "results_path": str(feather_path),
                    "excel_path": str(excel_path) if excel_path else None,
                }
                job.log(f"💾 Сохранено: {feather_path.name}", "success")
                job.set_progress(1.0, "Готово")
                job.set_status("done", f"Обработано {len(results)} файлов")
            else:
                job.set_status("done", "Нет результатов")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")

    t = threading.Thread(target=worker, args=(job, folder_path, config), daemon=True)
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})

@bp.route("/scans/api/check_checkpoint", methods=["POST"])
def api_scans_check_checkpoint():
    """Возвращает, есть ли сохранённый прогресс для папки + параметров."""
    data = request.get_json(force=True, silent=True) or {}
    folder = data.get("folder")
    if not folder:
        return jsonify({"found": False, "count": 0})
    base = cfg.BASE_PATH if data.get("use_all_files") else cfg.SCANS_BASE_PATH
    folder_path = base if folder == "." else base / folder
    config = {
        "max_files": int(data.get("max_files", 1000)),
        "max_pages": int(data.get("max_pages", 3)),
        "keywords": [k.strip().lower() for k in (data.get("keywords", "") or "").split(",") if k.strip()],
        "filter_mode": data.get("filter_mode", "Исключить файлы, содержащие слова"),
        "folder": folder,
        "use_all_files": bool(data.get("use_all_files")),
    }
    ckpt_key = state.checkpoint_key(folder_path, config)
    ckpt_dir = state.checkpoint_dir_for(cfg.RESULTS_BASE_PATH, ckpt_key)
    loaded = state.checkpoint_load_all(ckpt_dir)
    return jsonify({
        "found": bool(loaded["records"]),
        "count": len(loaded["records"]),
        "bad": len(loaded["bad"]),
        "ckpt_dir": str(ckpt_dir),
    })
