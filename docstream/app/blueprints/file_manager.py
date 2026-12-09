"""File manager blueprint — 7 sections for browsing/downloading/deleting files."""
import os
import shutil
from datetime import datetime
from pathlib import Path

from flask import Blueprint, abort, jsonify, render_template, request, send_file, session

from app import state
from plugins import config as cfg

bp = Blueprint("file_manager", __name__)


from app.state import get_sid


def _sid():
    return get_sid()


# Mapping of section key → (title, base_path, mode)
# mode: "files" = use folder_data (file listing); "folders" = use folder_manager (top-level folders)
SECTIONS = {
    "dataframe": ("🎯 Управление DataFrame", cfg.RESULTS_BASE_PATH, "files"),
    "lm-output": ("🚀 Управление результатами обработки LM", cfg.OUTPUT_DIR, "files"),
    "files": ("📁 Управление загруженными файлами", cfg.BASE_PATH, "folders"),
    "scans": ("📕 Управление PDF-сканами", cfg.SCANS_BASE_PATH, "folders+files"),
    "search": ("🔍 Управление файлами", cfg.SEARCH_BASE_PATH, "files"),
    "tmp": ("📦 Управление временными файлами (zip-архивы)", cfg.TMP_DIR, "folders"),
    "models": ("🚀 Управление LM-моделями", cfg.MODELS_DIR, "folders"),
}

SECTION_KEYS = list(SECTIONS.keys())


@bp.route("/")
def page():
    section = request.args.get("section", "dataframe")
    if section not in SECTIONS:
        section = "dataframe"
    title, _, _ = SECTIONS[section]
    return render_template(
        "file_manager/page.html",
        sections=[(k, SECTIONS[k][0]) for k in SECTION_KEYS],
        active_section=section,
        active_title=title,
    )


@bp.route("/api/list")
def api_list():
    """Return file or folder listing for a section."""
    section = request.args.get("section", "dataframe")
    if section not in SECTIONS:
        return jsonify({"error": "Несуществующий раздел"}), 404
    title, base_path, mode = SECTIONS[section]
    if not base_path.exists():
        try:
            base_path.mkdir(parents=True, exist_ok=True)
        except Exception:
            return jsonify({"error": f"Папка не существует: {base_path}"}), 500

    # Common query params
    page = max(1, int(request.args.get("page", 1)))
    per_page = 50
    ext_filter = request.args.get("exts", "")
    ext_filter_set = {e.lower() for e in ext_filter.split(",") if e} if ext_filter else set()
    search = request.args.get("q", "").lower()

    out = {"section": section, "mode": mode, "items": [], "total": 0, "page": page, "per_page": per_page}

    if mode in ("files", "folders+files"):
        files = []
        for root, dirs, fns in os.walk(base_path):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            for fn in fns:
                if fn.startswith(".") or fn.startswith("_"):
                    continue
                p = Path(root) / fn
                try:
                    st = p.stat()
                except Exception:
                    continue
                ext = p.suffix.lower()
                if ext_filter_set and ext not in ext_filter_set:
                    continue
                files.append({
                    "name": p.name,
                    "relative_path": str(p.relative_to(base_path)),
                    "path": str(p),
                    "size_mb": round(st.st_size / (1024**2), 3),
                    "size_bytes": st.st_size,
                    "ext": ext,
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": st.st_mtime,
                })
        files.sort(key=lambda x: x["mtime"], reverse=True)
        if search:
            files = [f for f in files if search in f["name"].lower()]
        out["total"] = len(files)
        out["items"] = files[(page - 1) * per_page: page * per_page]
        out["all_exts"] = sorted(set(f["ext"] for f in files))
        out["mode"] = "files"
        return jsonify(out)

    if mode in ("folders", "folders+files"):
        folders = []
        try:
            for item in base_path.iterdir():
                if not item.is_dir():
                    continue
                if item.name.startswith(".") or item.name.startswith("_"):
                    continue
                if item.name in cfg.SYSTEM_DIRS:
                    continue
                if search and search not in item.name.lower():
                    continue
                # Compute size + file count
                size_bytes = 0
                file_count = 0
                for r2, d2, f2 in os.walk(item):
                    d2[:] = [d for d in d2 if not d.startswith(".") and d != "__pycache__"]
                    for fn in f2:
                        if fn.startswith(".") or fn.startswith("_"):
                            continue
                        try:
                            size_bytes += (Path(r2) / fn).stat().st_size
                            file_count += 1
                        except Exception:
                            pass
                try:
                    st = item.stat()
                except Exception:
                    continue
                folders.append({
                    "name": item.name,
                    "path": str(item),
                    "size_mb": round(size_bytes / (1024**2), 2),
                    "size_bytes": size_bytes,
                    "file_count": file_count,
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": st.st_mtime,
                })
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        folders.sort(key=lambda x: x["mtime"], reverse=True)
        out["total"] = len(folders)
        out["items"] = folders[(page - 1) * per_page: page * per_page]
        out["mode"] = "folders"
        return jsonify(out)

    return jsonify(out)


@bp.route("/api/download")
def api_download():
    """Download a file. Required: ?path=<absolute path>. Path must be inside one of allowed bases."""
    p_str = request.args.get("path")
    if not p_str:
        return jsonify({"error": "Параметр path обязателен"}), 400
    p = Path(p_str)
    allowed = [
        cfg.BASE_PATH, cfg.SCANS_BASE_PATH, cfg.RESULTS_BASE_PATH, cfg.SEARCH_BASE_PATH,
        cfg.OUTPUT_DIR, cfg.DATA_DIR, cfg.TMP_DIR, cfg.MODELS_DIR, cfg.TEMPLATES_DIR,
    ]
    ok = False
    for b in allowed:
        try:
            p.resolve().relative_to(b.resolve())
            ok = True
            break
        except Exception:
            continue
    if not ok:
        return jsonify({"error": "Запрещённый путь"}), 400
    if not p.exists() or not p.is_file():
        return jsonify({"error": "Файл не найден"}), 404
    return send_file(p, as_attachment=True, download_name=p.name, mimetype="application/octet-stream")


@bp.route("/api/delete-file", methods=["POST"])
def api_delete_file():
    data = request.get_json(force=True, silent=True) or {}
    p_str = data.get("path")
    if not p_str:
        return jsonify({"error": "Параметр path обязателен"}), 400
    p = Path(p_str)
    allowed = [
        cfg.BASE_PATH, cfg.SCANS_BASE_PATH, cfg.RESULTS_BASE_PATH, cfg.SEARCH_BASE_PATH,
        cfg.OUTPUT_DIR, cfg.DATA_DIR, cfg.TMP_DIR, cfg.MODELS_DIR,
    ]
    ok = False
    for b in allowed:
        try:
            p.resolve().relative_to(b.resolve())
            ok = True
            break
        except Exception:
            continue
    if not ok:
        return jsonify({"error": "Запрещённый путь"}), 400
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        p.unlink()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/api/delete-folder", methods=["POST"])
def api_delete_folder():
    data = request.get_json(force=True, silent=True) or {}
    p_str = data.get("path")
    if not p_str:
        return jsonify({"error": "Параметр path обязателен"}), 400
    p = Path(p_str)
    allowed = [
        cfg.BASE_PATH, cfg.SCANS_BASE_PATH, cfg.RESULTS_BASE_PATH, cfg.SEARCH_BASE_PATH,
        cfg.OUTPUT_DIR, cfg.DATA_DIR, cfg.TMP_DIR, cfg.MODELS_DIR,
    ]
    ok = False
    for b in allowed:
        try:
            p.resolve().relative_to(b.resolve())
            ok = True
            break
        except Exception:
            continue
    if not ok:
        return jsonify({"error": "Запрещённый путь"}), 400
    if not p.exists():
        return jsonify({"error": "Папка не найдена"}), 404
    try:
        shutil.rmtree(p, ignore_errors=False)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/api/disk-free")
def api_disk_free():
    try:
        from plugins.utils import get_free_gb
        return jsonify({"free_gb": round(get_free_gb(cfg.BASE_PATH), 2)})
    except Exception as e:
        return jsonify({"free_gb": 0.0, "error": str(e)})
