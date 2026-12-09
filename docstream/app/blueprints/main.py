"""Main blueprint — landing page + shared APIs (job status, jobs list, disk free)."""
from flask import Blueprint, jsonify, render_template, session, request, url_for
from app import state
from plugins import config as cfg
from plugins.utils import get_free_gb, load_token
from app.state import get_sid
import time


bp = Blueprint("main", __name__)


def _sid():
    return get_sid()


@bp.route("/")
def index():
    """Landing page — redirects to the most relevant first page."""
    try:
        installed = [
            d.name for d in cfg.BASE_MODELS_DIR.iterdir()
            if d.is_dir() and d.name not in cfg.SYSTEM_DIRS
        ]
    except Exception:
        installed = []
    if not installed:
        return render_template(
            "redirect.html",
            target_url=url_for("install.page"),
            message="Установите языковые модели, чтобы начать работу.",
        )
    return render_template(
        "redirect.html",
        target_url=url_for("files.page", path="upload"),
        message="Загрузите архив с документами для начала обработки.",
    )


@bp.route("/api/job/<job_id>")
def api_job_status(job_id):
    """Статус задачи. Поддерживает инкрементальную доставку логов."""
    job = state.get_job(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404

    include_logs = request.args.get("logs", "500")
    try:
        n = int(include_logs)
    except ValueError:
        n = 500

    data = job.to_dict(include_logs=0)
    with job._lock:
        all_logs = list(job.logs)
    data["log_total"] = len(all_logs)

    since = request.args.get("since")
    if since is not None:
        try:
            s = max(0, int(since))
        except ValueError:
            s = 0
        data["logs"] = all_logs[s:]
    else:
        data["logs"] = all_logs[-n:] if n else all_logs
    return jsonify(data)


@bp.route("/api/jobs")
def api_jobs_list():
    """Список задач.

    Параметры:
      ?kind=scan_ocr            — фильтр по типу
      ?status=running           — фильтр по статусу (running|pending|done|error|cancelled)
      ?since_ts=1750000000      — только задачи, запущенные после этого ts
      ?limit=20                 — максимум (по умолчанию 50)
      ?include_finished=1       — включить завершённые (иначе только active)
    """
    kind = request.args.get("kind")
    status = request.args.get("status")
    since_ts = request.args.get("since_ts", type=float)
    limit = request.args.get("limit", type=int) or 50
    include_finished = request.args.get("include_finished") == "1"

    jobs = state.list_jobs(kind=kind)

    if status:
        jobs = [j for j in jobs if j.status == status]
    elif not include_finished:
        jobs = [j for j in jobs if j.status in ("running", "pending")]

    if since_ts is not None:
        jobs = [j for j in jobs if (j.finished_at or j.started_at or 0) >= since_ts]

    jobs.sort(key=lambda j: j.started_at, reverse=True)
    jobs = jobs[:limit]

    # По каждому job отдаём метаданные, чтобы фронт мог решить,
    # подключаться ли (running) или показать итог (done/error/cancelled).
    out = []
    now = time.time()
    for j in jobs:
        d = j.to_dict(include_logs=0)
        d["age_sec"] = round(now - (j.started_at or now), 1)
        d["is_recent"] = (now - (j.finished_at or j.started_at or 0)) < 1800  # 30 мин
        # URL страницы, где этот job отображается
        d["page_url"] = _job_page_url(j.kind)
        out.append(d)

    return jsonify({"jobs": out, "total": len(out), "ts": now})


def _job_page_url(kind: str) -> str:
    """Куда вести пользователя, чтобы увидеть прогресс/результат этого job."""
    try:
        if kind == "scan_ocr":
            return url_for("llm.page", path="scans")
        if kind == "scan_tesseract":
            return url_for("llm.page", path="scans")
        if kind == "entity_local":
            return url_for("llm.page", path="entity-local")
        if kind == "gigachat":
            return url_for("llm.page", path="gigachat")
        if kind == "vllm_launch":
            return url_for("llm.page", path="start")
        if kind == "install_models":
            return url_for("install.page")
        if kind == "process_folder":
            return url_for("files.page", path="process")
        if kind == "extract_archive":
            return url_for("files.page", path="upload")
    except Exception:
        pass
    return "/"


@bp.route("/api/job/<job_id>", methods=["DELETE", "POST"])
def api_job_cancel(job_id):
    job = state.get_job(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    if request.method == "DELETE" or request.form.get("action") == "cancel":
        job.cancel()
        return jsonify({"ok": True, "status": job.status})
    return jsonify({"ok": False}), 400


@bp.route("/api/disk-free")
def api_disk_free():
    try:
        free = get_free_gb(cfg.BASE_PATH)
    except Exception:
        free = 0.0
    return jsonify({"free_gb": round(float(free), 2), "path": str(cfg.BASE_PATH)})


@bp.route("/api/token")
def api_token():
    return jsonify({"has_token": bool(load_token())})


@bp.route("/api/system-paths")
def api_system_paths():
    return jsonify({
        "BASE_PATH": str(cfg.BASE_PATH),
        "SCANS_BASE_PATH": str(cfg.SCANS_BASE_PATH),
        "DATA_DIR": str(cfg.DATA_DIR),
        "SEARCH_BASE_PATH": str(cfg.SEARCH_BASE_PATH),
        "MODELS_DIR": str(cfg.MODELS_DIR),
        "TEMPLATES_DIR": str(cfg.TEMPLATES_DIR),
        "CONFIG_DIR": str(cfg.CONFIG_DIR),
        "OUTPUT_DIR": str(cfg.OUTPUT_DIR),
        "TMP_DIR": str(cfg.TMP_DIR),
        "VLLM_HOST": cfg.VLLM_HOST,
        "VLLM_PORT": cfg.VLLM_PORT,
    })
