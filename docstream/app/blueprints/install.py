"""Install LLM models blueprint — install Qwen / Nanonets / custom models with progress streaming."""
import os
import threading
from pathlib import Path

from flask import Blueprint, jsonify, render_template, request, session

from app import state
from plugins import config as cfg

bp = Blueprint("install", __name__)


from app.state import get_sid


def _sid():
    return get_sid()


@bp.route("/")
def page():
    return render_template("install/page.html")


# ---------------------------------------------------------------------------
# List installed models
# ---------------------------------------------------------------------------
@bp.route("/api/installed")
def api_installed():
    try:
        out = []
        if cfg.BASE_MODELS_DIR.exists():
            for d in sorted(cfg.BASE_MODELS_DIR.iterdir()):
                if not d.is_dir() or d.name in cfg.SYSTEM_DIRS:
                    continue
                try:
                    from plugins.install_models import verify_model_integrity
                    try:
                        valid = verify_model_integrity(d)
                    except Exception:
                        valid = False
                except Exception:
                    valid = False
                # Get size
                try:
                    total = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                    size_gb = round(total / (1024**3), 2)
                except Exception:
                    size_gb = 0.0
                out.append({"name": d.name, "path": str(d), "valid": valid, "size_gb": size_gb})
        return jsonify({"models": out, "total": len(out)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Standard models info
# ---------------------------------------------------------------------------
STANDARD_MODELS = {
    "Qwen": {
        "name": "Qwen3-14B",
        "desc": "Для извлечения сущностей из документов (структурированные данные из текста).",
        "archive_gb": 21.8,
        "extracted_gb": 28.1,
        "urls": [
            "https://sberosc/file/Qwen_Qwen-14B.zip.001",
            "https://sberosc/file/Qwen_Qwen-14B.zip.002",
            "https://sberosc/file/Qwen_Qwen-14B.zip.003",
            "https://sberosc/file/Qwen_Qwen-14B.zip.004",
            "https://sberosc/file/Qwen_Qwen-14B.zip.005",
        ],
        "folder": "Qwen",
    },
    "nanonets": {
        "name": "Nanonets-OCR2-3B",
        "desc": "Для распознавания текста со сканов документов (мультимодальная OCR-модель).",
        "archive_gb": 5.6,
        "extracted_gb": 7.2,
        "urls": [
            "https://sberosc/file/nanonets_Nanonets-OCR2-3B.zip",
        ],
        "folder": "nanonets",
    },
}


@bp.route("/api/standard")
def api_standard():
    out = []
    for k, v in STANDARD_MODELS.items():
        try:
            from plugins.install_models import verify_model_integrity
            installed = (cfg.BASE_MODELS_DIR / v["folder"]).exists() and verify_model_integrity(cfg.BASE_MODELS_DIR / v["folder"])
        except Exception:
            installed = False
        out.append({
            "key": k,
            "name": v["name"],
            "desc": v["desc"],
            "archive_gb": v["archive_gb"],
            "extracted_gb": v["extracted_gb"],
            "folder": v["folder"],
            "installed": installed,
            "urls_count": len(v["urls"]),
            "urls": list(v["urls"]),          # ← ДОБАВЛЕНО
        })
    return jsonify({"models": out})


@bp.route("/api/token")
def api_install_token():
    try:
        from plugins.utils import load_token
        return jsonify({"has_token": bool(load_token())})
    except Exception:
        return jsonify({"has_token": False})


@bp.route("/api/disk-free")
def api_install_disk_free():
    try:
        from plugins.utils import get_free_gb
        return jsonify({"free_gb": round(get_free_gb(cfg.BASE_MODELS_DIR), 2)})
    except Exception as e:
        return jsonify({"free_gb": 0.0, "error": str(e)})


# ---------------------------------------------------------------------------
# Install — start a job
# ---------------------------------------------------------------------------
@bp.route("/api/install", methods=["POST"])
def api_install():
    data = request.get_json(force=True, silent=True) or {}
    selected = data.get("selected", [])  # list of {"name":..., "urls":[...], "folder":...}
    timeout_hours = int(data.get("timeout_hours", 24))
    if not selected:
        return jsonify({"error": "Выберите хотя бы одну модель"}), 400
    try:
        from plugins.utils import load_token
        token = load_token()
    except Exception:
        token = ""
    if not token:
        return jsonify({"error": "Не настроен токен SberOSC. Укажите его в config/installer_config.json"}), 400

    job = state.create_job(
        kind="install_models",
        name=", ".join(m.get("name", "") for m in selected),
        meta={"models": selected, "timeout_hours": timeout_hours},
    )

    def worker(job, models_to_install, token, timeout_hours):
        try:
            from plugins.install_models import install_model
            job.set_status("running", f"Установка {len(models_to_install)} моделей...")
            job.log(f"Начало установки {len(models_to_install)} моделей", "info")
            success = 0
            failed = []
            for i, m in enumerate(models_to_install):
                if job.is_cancelled:
                    job.set_status("cancelled", "Прервано")
                    return
                name = m.get("name")
                urls = m.get("urls", [])
                folder = m.get("folder", name)
                job.log(f"[{i+1}/{len(models_to_install)}] Установка: {name}", "info")
                job.log(f"Целевая папка: {folder}", "info")
                job.log(f"Количество частей: {len(urls)}", "info")

                # Custom progress wrapper that uses job.set_progress
                class _PBar:
                    def __init__(self):
                        self.value = 0
                    def progress(self, value, text=""):
                        self.value = value
                        # Per-model progress (0..1) → overall (i/total) + 1/total*value
                        overall = (i + value / 100) / len(models_to_install)
                        job.set_progress(overall, f"[{i+1}/{len(models_to_install)}] {name}: {text}")
                    def empty(self):
                        return self
                # Custom log container
                class _LogContainer:
                    def __init__(self, job):
                        self._job = job
                    def markdown(self, text, **kw):
                        self._job.log(text, "info")
                    def empty(self):
                        return self
                    def text_area(self, *a, **k):
                        pass

                pbar = _PBar()
                logc = _LogContainer(job)
                ok = install_model(name, urls, folder, token, logc, pbar, timeout_hours=timeout_hours)
                if ok:
                    success += 1
                    job.log(f"✅ {name} успешно установлена", "success")
                else:
                    failed.append(name)
                    job.log(f"❌ {name} не установлена", "error")
            job.log(f"Итог: {success}/{len(models_to_install)} установлено", "info")
            if failed:
                job.result = {"success_count": success, "failed": failed, "total": len(models_to_install)}
                job.set_status("error" if not success else "done", f"Частично: установлено {success}, не удалось {len(failed)}")
            else:
                job.result = {"success_count": success, "failed": [], "total": len(models_to_install)}
                job.set_progress(1.0, "Готово")
                job.set_status("done", f"Все {success} моделей установлены")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")

    t = threading.Thread(target=worker, args=(job, selected, token, timeout_hours), daemon=True)
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})


# ---------------------------------------------------------------------------
# Delete model
# ---------------------------------------------------------------------------
@bp.route("/api/delete", methods=["POST"])
def api_delete():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name")
    if not name:
        return jsonify({"error": "Имя не указано"}), 400
    target = cfg.BASE_MODELS_DIR / name
    if not target.exists():
        return jsonify({"error": "Модель не найдена"}), 404
    try:
        import shutil
        shutil.rmtree(target, ignore_errors=True)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@bp.route("/api/debug")
def api_install_debug():
    """Открыть /install/api/debug — что реально видит install blueprint."""
    out = {
        "models_dir": str(cfg.BASE_MODELS_DIR),
        "models_dir_exists": cfg.BASE_MODELS_DIR.exists(),
        "models_dir_readable": False,
        "entries": [],
        "verify_errors": [],
    }
    if cfg.BASE_MODELS_DIR.exists():
        try:
            list(cfg.BASE_MODELS_DIR.iterdir())
            out["models_dir_readable"] = True
        except Exception as e:
            out["models_dir_error"] = str(e)
    try:
        for d in sorted(cfg.BASE_MODELS_DIR.iterdir()):
            if not d.is_dir():
                continue
            entry = {"name": d.name, "in_system_dirs": d.name in cfg.SYSTEM_DIRS}
            try:
                from plugins.install_models import verify_model_integrity
                entry["valid"] = bool(verify_model_integrity(d))
            except Exception as e:
                entry["valid"] = False
                entry["verify_error"] = repr(e)
                out["verify_errors"].append(f"{d.name}: {e}")
            try:
                entry["size_gb"] = round(
                    sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / (1024**3), 2
                )
            except Exception as e:
                entry["size_error"] = str(e)
            out["entries"].append(entry)
    except Exception as e:
        out["list_error"] = str(e)
    return jsonify(out)
