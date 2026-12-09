"""Files blueprint — Step 1 (upload), Step 2 (processing), Step 3 (results), Search.

Wraps the pure backend functions in plugins/manage_files.py and plugins/unpack_archives.py.
"""
import io
import os
import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

from flask import (
    Blueprint, abort, jsonify, render_template, request, send_file, session, url_for,
)

from app import state
from plugins import config as cfg

bp = Blueprint("files", __name__)


from app.state import get_sid


def _sid():
    """Совместимый алиас — оставлен, чтобы не менять все вызовы `_sid()`."""
    return get_sid()


# ---------------------------------------------------------------------------
# Page rendering
# ---------------------------------------------------------------------------
@bp.route("/")
def root():
    return page(path="upload")


@bp.route("/p/<path:path>")
def page(path):
    """Render one of the four file-workflow pages.

    path values: upload | process | results | search
    """
    if path not in ("upload", "process", "results", "search"):
        abort(404)
    # Sidebar menu state
    menu_groups = {
        "НАЧАЛО РАБОТЫ": {
            "expanded": path in ("upload", "process", "results"),
            "menu_items": [
                ("Шаг 1: Загрузка документов", "upload"),
                ("Шаг 2: Обработка документов", "process"),
                ("Шаг 3: Результаты", "results"),
            ],
        },
        "ДОПОЛНИТЕЛЬНО": {
            "expanded": path == "search",
            "menu_items": [
                ("Поиск в загруженных документах", "search"),
            ],
        },
    }
    page_titles = {
        "upload": "📦 Загрузка ZIP-архивов",
        "process": "📁 Обработка загруженных документов",
        "results": "💾 Результаты обработки",
        "search": "🔍 Поиск в загруженных документах",
    }
    return render_template(
        "files/page.html",
        active_page=path,
        menu_groups=menu_groups,
        page_title=page_titles[path],
        page_icon={"upload": "📦", "process": "📁", "results": "💾", "search": "🔍"}[path],
    )


@bp.route("/upload/partials/_panel")
def upload_panel():
    """Render the Step 1 upload panel — used by both page render + AJAX refresh."""
    try:
        from plugins.utils import get_free_gb
        free_gb = get_free_gb(cfg.TARGET_BASE)
    except Exception:
        free_gb = 0.0
    return render_template("files/_upload_panel.html", free_gb=free_gb)


# ---------------------------------------------------------------------------
# Folder listing / refresh
# ---------------------------------------------------------------------------
def _list_available_folders():
    try:
        if not cfg.BASE_PATH.exists():
            print(f"[files] _list_available_folders: BASE_PATH не существует: {cfg.BASE_PATH}", flush=True)
            return []
        items = []
        for entry in cfg.BASE_PATH.iterdir():
            if not entry.is_dir():
                continue
            if entry.name.startswith(".") or entry.name in cfg.SYSTEM_DIRS:
                continue
            try:
                mtime = entry.stat().st_mtime
            except Exception:
                mtime = 0
            items.append((entry.name, mtime))
        items.sort(key=lambda x: x[1], reverse=True)
        result = [name for name, _ in items]
        if not result:
            print(f"[files] _list_available_folders: BASE_PATH пуст или всё отфильтровано: {cfg.BASE_PATH}", flush=True)
        return result
    except Exception as e:
        print(f"[files] _list_available_folders: ошибка: {e}", flush=True)
        return []


@bp.route("/api/folders")
def api_folders():
    try:
        folders = _list_available_folders()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"folders": [], "error": str(e)})
    return jsonify({"folders": folders})


# ---------------------------------------------------------------------------
# Upload handler (Step 1)
# ---------------------------------------------------------------------------
@bp.route("/api/upload", methods=["POST"])
def api_upload():
    """Receive multipart files, save parts to TMP_DIR, kick off extraction job."""
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files received"}), 400

    # Ensure target dirs exist
    cfg.TARGET_BASE.mkdir(parents=True, exist_ok=True)
    cfg.TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Save uploaded parts to a unique temp dir
    parts_dir = cfg.TMP_DIR / f"archive_parts_{datetime.now():%Y%m%d_%H%M%S}_{os.urandom(4).hex()}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        if not f or not f.filename:
            continue
        # Sanitize filename
        safe_name = os.path.basename(f.filename)
        target = parts_dir / safe_name
        f.save(target)
        saved.append(str(target))

    if not saved:
        return jsonify({"error": "No valid files saved"}), 400

    job = state.create_job(
        kind="extract_archive",
        name=os.path.basename(saved[0]),
        meta={"parts_dir": str(parts_dir), "saved": saved},
    )

    def worker(job, parts_dir, saved_paths):
        try:
            from plugins.unpack_archives import (
                determine_archive_name, try_extract_archive,
                extract_nested_archives_recursive, count_files_recursive,
                get_folder_size_recursive,
            )
            job.set_status("running", "Сохранение загруженных файлов...")
            job.log("Старт распаковки загруженного архива", "info")
            job.log(f"Получено частей: {len(saved_paths)}", "info")

            archive_name = determine_archive_name(os.path.basename(saved_paths[0]))
            job.log(f"Имя архива: {archive_name}", "info")

            # Build target folder (unique)
            safe_stem = Path(archive_name).stem
            safe_stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in safe_stem)[:60]
            target_dir = cfg.TARGET_BASE / f"{safe_stem}_{datetime.now():%Y%m%d_%H%M%S}"
            target_dir.mkdir(parents=True, exist_ok=True)
            job.meta["target_dir"] = str(target_dir)

            job.set_progress(0.10, "Распаковка архива...")
            try:
                n = try_extract_archive([Path(p) for p in saved_paths], target_dir, lambda m, l="info": job.log(m, l))
                job.log(f"Распаковано файлов: {n}", "info")
            except Exception as e:
                job.log(f"Распаковка не удалась: {e}", "error")
                job.set_status("error", str(e))
                job.error = str(e)
                return

            job.set_progress(0.85, "Извлечение вложенных архивов...")
            try:
                extract_nested_archives_recursive(target_dir, lambda m, l="info": job.log(m, l))
            except Exception as e:
                job.log(f"Извлечение вложенных архивов: {e}", "warn")

            job.set_progress(0.95, "Подсчёт содержимого...")
            try:
                fc = count_files_recursive(target_dir)
                sz = get_folder_size_recursive(target_dir)
            except Exception:
                fc, sz = 0, 0
            job.log(f"Готово. Файлов: {fc}, размер: {sz / (1024**3):.2f} ГБ", "success")

            # Cleanup parts dir
            try:
                shutil.rmtree(parts_dir, ignore_errors=True)
            except Exception:
                pass

            job.result = {
                "folder_name": target_dir.name,
                "folder_path": str(target_dir),
                "file_count": fc,
                "size_gb": round(sz / (1024**3), 3),
                "processing_time": round(time.time() - job.started_at, 2),
            }
            job.set_progress(1.0, "Готово")
            job.set_status("done", "Архив распакован")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")

    t = threading.Thread(target=worker, args=(job, parts_dir, saved), daemon=True)
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})


@bp.route("/api/upload/reset", methods=["POST"])
def api_upload_reset():
    """Reset the uploader state — clears all in-progress upload state."""
    sid = _sid()
    state.clear_session_value(sid, "upload_in_progress")
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Processing (Step 2)
# ---------------------------------------------------------------------------
@bp.route("/api/process", methods=["POST"])
def api_process():
    """Start processing of a previously uploaded folder. Returns job_id."""
    data = request.get_json(force=True, silent=True) or {}
    folder_name = data.get("folder")
    remove_duplicates = bool(data.get("remove_duplicates", True))
    if not folder_name:
        return jsonify({"error": "Не выбрана папка"}), 400
    folder_path = cfg.BASE_PATH / folder_name
    if not folder_path.exists() or not folder_path.is_dir():
        return jsonify({"error": f"Папка не найдена: {folder_name}"}), 400

    job = state.create_job(
        kind="process_folder",
        name=folder_name,
        meta={"folder_path": str(folder_path), "remove_duplicates": remove_duplicates},
    )

    def worker(job, folder_path, folder_name, remove_duplicates):
        mf = None
        orig_add_log = None
        patched = False
        try:
            # Build a state shim so the original manage_files functions
            # (which read st.session_state) find values they expect.
            from plugins.manage_files import (
                process_documents_folder, save_results_to_feather,
            )
            import streamlit as st  # the stub from _vendor — same module manage_files uses

            # Initialize the per-thread session_state expected by manage_files
            tls_data = {}
            st.session_state._tls.data = tls_data
            tls_data.update({
                "logs": [],
                "scans_count": 0,
                "supported_extensions": [
                    ".pdf", ".doc", ".docx", ".txt", ".xlsx", ".xls", ".csv",
                    ".pptx", ".ppt", ".msg", ".jpg", ".jpeg", ".png", ".xlsb",
                ],
                "base_folder": cfg.BASE_PATH,
                "excluded_folders": [
                    ".ipynb_checkpoints", ".git", ".svn", ".hg", "__pycache__",
                    ".idea", ".vscode", "node_modules", ".DS_Store", "Thumbs.db",
                ],
            })

            # Patch `add_log` to also feed job.log
            from plugins import manage_files as mf_mod
            mf = mf_mod
            orig_add_log = mf.add_log

            def add_log_shim(message, level="info", details=None):
                try:
                    orig_add_log(message, level, details)
                except Exception:
                    pass
                job.log(message, level)

            mf.add_log = add_log_shim
            patched = True

            job.set_status("running", "Сканирование файлов...")
            job.log(f"Запущена обработка папки: {folder_name}", "info")
            job.log(f"Удалять дубликаты: {'да' if remove_duplicates else 'нет'}", "info")

            # Custom progress wrapper — replaces st.progress and st.empty
            progress_holder = {"value": 0.0, "text": "", "current_file": ""}

            def progress_cb(value, text=""):
                progress_holder["value"] = value
                if text:
                    progress_holder["text"] = text
                job.set_progress(value, text)

            import pandas as pd
            from plugins.manage_files import (
                get_all_files_recursive, process_document_file,
                remove_exact_duplicates,
            )

            all_files = get_all_files_recursive(folder_path)
            total = len(all_files)
            job.log(f"Найдено файлов для обработки: {total}", "info")
            job.set_progress(0.02, f"Найдено файлов: {total}")

            results = []
            seen_hashes = set()
            stats = {
                "total_files": total,
                "processed_files": 0,
                "errors": 0,
                "by_type": {},
                "scans_found": 0,
                "duplicates_removed": 0,
                "unique_files": 0,
                "start_time": datetime.now().isoformat(),
            }
            stats["start_time_ts"] = time.time()

            for i, fp in enumerate(all_files):
                if job.is_cancelled:
                    job.log("Обработка прервана пользователем", "warn")
                    job.set_status("cancelled", "Прервано пользователем")
                    return
                rel = os.path.relpath(fp, folder_path)
                job.set_progress((i + 1) / max(total, 1), f"[{i+1}/{total}] {rel}")
                try:
                    r = process_document_file(fp, folder_name)
                    if r is None:
                        stats["errors"] += 1
                        continue
                    content_hash = hash(r.get("content", ""))
                    if remove_duplicates and content_hash in seen_hashes:
                        stats["duplicates_removed"] += 1
                        continue
                    seen_hashes.add(content_hash)
                    results.append(r)
                    stats["processed_files"] += 1
                    t = r.get("file_type", "UNK").lstrip(".")
                    stats["by_type"][t] = stats["by_type"].get(t, 0) + 1
                    if r.get("document_type") == "СКАН":
                        stats["scans_found"] += 1
                except Exception as e:
                    stats["errors"] += 1
                    job.log(f"Ошибка файла {fp}: {e}", "error")

            stats["unique_files"] = len(results)
            stats["end_time"] = datetime.now().isoformat()
            stats["end_time_ts"] = time.time()
            stats["processing_time_sec"] = round(stats["end_time_ts"] - stats["start_time_ts"], 2)
            job.log(
                f"Обработано: {stats['processed_files']}/{total}, "
                f"уникальных: {stats['unique_files']}, "
                f"дубликатов удалено: {stats['duplicates_removed']}, "
                f"сканов: {stats['scans_found']}, "
                f"ошибок: {stats['errors']}",
                "success",
            )

            if not results:
                job.set_progress(1.0, "Нет данных")
                job.set_status("done", "Нет данных для сохранения")
                job.result = {"stats": stats, "saved_path": None, "empty": True}
                return

            df = pd.DataFrame(results)
            for c in ("content",):
                if c in df.columns:
                    df[c] = df[c].astype(str).str.replace(r"[\n\r]+", " ", regex=True)
            df = remove_exact_duplicates(df)
            job.log(f"После удаления дубликатов: {len(df)} строк", "info")
            job.set_progress(0.97, "Сохранение в feather...")
            saved = save_results_to_feather(df, folder_name)
            stats["unique_files"] = len(df)
            job.result = {
                "stats": stats,
                "saved_path": saved,
                "row_count": len(df),
                "feather_filename": os.path.basename(saved) if saved else None,
                "empty": False,
            }
            if saved:
                job.log(f"Результаты сохранены в: {saved}", "success")
            else:
                job.log("Не удалось сохранить результаты", "error")

            job.set_progress(1.0, "Готово")
            job.set_status("done", "Обработка завершена")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")
        finally:
            # ВАЖНО: восстанавливаем add_log ВСЕГДА, даже при падении,
            # иначе monkey-patch утечёт на весь процесс.
            if patched and mf is not None and orig_add_log is not None:
                try:
                    mf.add_log = orig_add_log
                except Exception:
                    pass

    t = threading.Thread(
        target=worker,
        args=(job, folder_path, folder_name, remove_duplicates),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})


# ---------------------------------------------------------------------------
# Feather file listing (Step 3 + Search)
# ---------------------------------------------------------------------------
def _list_feather_files():
    try:
        if not cfg.RESULTS_BASE_PATH.exists():
            print(f"[files] _list_feather_files: RESULTS_BASE_PATH не существует: {cfg.RESULTS_BASE_PATH}", flush=True)
            return []
        files = []
        for p in cfg.RESULTS_BASE_PATH.glob("*.feather"):
            try:
                st = p.stat()
                files.append({
                    "name": p.name,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": st.st_mtime,
                })
            except Exception:
                continue
        files.sort(key=lambda x: x["mtime"], reverse=True)
        if not files:
            print(f"[files] _list_feather_files: в {cfg.RESULTS_BASE_PATH} нет *.feather", flush=True)
        return files
    except Exception as e:
        print(f"[files] _list_feather_files: ошибка: {e}", flush=True)
        return []


@bp.route("/api/feather-files")
def api_feather_files():
    try:
        files = _list_feather_files()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"files": [], "error": str(e)})
    return jsonify({"files": files})


@bp.route("/api/load-feather", methods=["POST"])
def api_load_feather():
    """Load a feather file into the user's session and return first 100 rows preview."""
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name")
    if not name:
        return jsonify({"error": "Имя файла не указано"}), 400
    p = cfg.RESULTS_BASE_PATH / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        import pandas as pd
        df = pd.read_feather(p)
    except Exception as e:
        return jsonify({"error": f"Ошибка загрузки: {e}"}), 500
    sid = _sid()
    state.set_session_value(sid, "current_feather", name)
    state.set_session_value(sid, "feather_rows", len(df))
    state.set_session_value(sid, "feather_columns", list(df.columns))
    # ВАЖНО: сохраняем префикс исходного файла, чтобы export-feather использовал
    # то же имя, а не "results_results_<ts>.feather".
    base_stem = p.stem
    for suffix in ("_results_", "_result_"):
        if suffix in base_stem:
            base_stem = base_stem.split(suffix)[0]
            break
    state.set_session_value(sid, "current_folder_name", base_stem or "results")

    # Preview
    preview = df.head(100).copy()
    for c in preview.columns:
        if preview[c].dtype == "object":
            preview[c] = preview[c].astype(str).str.slice(0, 200)
    preview_records = preview.to_dict(orient="records")
    return jsonify({
        "name": name,
        "rows": len(df),
        "total_rows": len(df),
        "preview_limit": 100,
        "columns": list(df.columns),
        "preview": preview_records,
    })


@bp.route("/api/export", methods=["POST"])
def api_export():
    """Export the currently loaded feather to CSV or XLSX. Returns the file as a download."""
    data = request.get_json(force=True, silent=True) or {}
    fmt = data.get("format", "csv").lower()
    name = data.get("name") or state.get_session_value(_sid(), "current_feather")
    if not name:
        return jsonify({"error": "Сначала загрузите feather файл"}), 400
    p = cfg.RESULTS_BASE_PATH / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        import pandas as pd
        from plugins.manage_files import clean_dataframe_for_excel
        df = pd.read_feather(p)
    except Exception as e:
        return jsonify({"error": f"Ошибка загрузки: {e}"}), 500
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if fmt == "csv":
        buf = io.BytesIO(df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"))
        return send_file(
            buf, as_attachment=True,
            download_name=f"documents_{ts}.csv",
            mimetype="text/csv",
        )
    elif fmt == "xlsx":
        out_buf = io.BytesIO()
        df_clean = clean_dataframe_for_excel(df)
        with pd.ExcelWriter(out_buf, engine="openpyxl") as w:
            df_clean.to_excel(w, index=False, sheet_name="Документы")
        out_buf.seek(0)
        return send_file(
            out_buf, as_attachment=True,
            download_name=f"documents_{ts}.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    elif fmt == "feather":
        from plugins.manage_files import save_results_to_feather
        folder_name = (
            state.get_session_value(_sid(), "current_folder_name")
            or p.stem.replace("_results_", "")
            or "results"
        )
        saved = save_results_to_feather(df, folder_name)
        if saved:
            return jsonify({"ok": True, "saved_path": saved, "filename": os.path.basename(saved)})
        return jsonify({"error": "Не удалось сохранить"}), 500
    return jsonify({"error": f"Неизвестный формат: {fmt}"}), 400


@bp.route("/api/merge-ocr", methods=["POST"])
def api_merge_ocr():
    """Merge OCR text into the scan rows of the currently loaded feather."""
    name = state.get_session_value(_sid(), "current_feather")
    if not name:
        return jsonify({"error": "Сначала загрузите feather файл"}), 400
    p = cfg.RESULTS_BASE_PATH / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        import pandas as pd
        from plugins.manage_files import merge_ocr_into_results, save_results_to_feather
        df = pd.read_feather(p)
        df_new, hit, total = merge_ocr_into_results(df)
        folder_name = state.get_session_value(_sid(), "current_folder_name", "results")
        saved = save_results_to_feather(df_new, folder_name)
        return jsonify({"hit": hit, "total": total, "saved": saved})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
@bp.route("/api/search", methods=["POST"])
def api_search():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name")
    query = (data.get("query") or "").strip()
    search_type = data.get("search_type", "exact")
    if not name:
        return jsonify({"error": "Сначала загрузите feather файл"}), 400
    if not query:
        return jsonify({"error": "Пустой запрос"}), 400
    p = cfg.RESULTS_BASE_PATH / name
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    try:
        import pandas as pd
        from plugins.manage_files import search_in_content, create_zip_from_search_results
        df = pd.read_feather(p)
        results = search_in_content(df, query, search_type)
        zip_path = create_zip_from_search_results(results, query, search_type) if results else None
        return jsonify({
            "count": len(results),
            "results": [
                {
                    "file_name": r.get("file_name"),
                    "file_path": r.get("file_path"),
                    "file_type": r.get("file_type"),
                    "document_type": r.get("document_type"),
                    "content_length": r.get("content_length"),
                    "match_count": r.get("match_count"),
                    "highlights": r.get("highlights", [])[:5],
                }
                for r in results
            ],
            "zip_path": zip_path,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/api/search/download-zip")
def api_search_download_zip():
    """Download the ZIP archive of the last search. Caller passes ?path=..."""
    p_str = request.args.get("path")
    if not p_str:
        return jsonify({"error": "Параметр path обязателен"}), 400
    p = Path(p_str)
    # Validate path is inside SEARCH_BASE_PATH
    try:
        p.resolve().relative_to(cfg.SEARCH_BASE_PATH.resolve())
    except Exception:
        return jsonify({"error": "Запрещённый путь"}), 400
    if not p.exists():
        return jsonify({"error": "Файл не найден"}), 404
    return send_file(p, as_attachment=True, download_name=p.name, mimetype="application/zip")


@bp.route("/api/search/download-file")
def api_search_download_file():
    """Download an individual file from a search result."""
    p_str = request.args.get("path")
    if not p_str:
        return jsonify({"error": "Параметр path обязателен"}), 400
    p = Path(p_str)
    # Validate path is inside one of the allowed base paths
    allowed_bases = [cfg.BASE_PATH, cfg.SCANS_BASE_PATH, cfg.RESULTS_BASE_PATH, cfg.TARGET_BASE]
    ok = False
    for b in allowed_bases:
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

# ---------------------------------------------------------------------------
# Debug — проверить, куда реально смотрит приложение
# ---------------------------------------------------------------------------
@bp.route("/api/debug/paths")
def api_debug_paths():
    """Открыть /files/api/debug/paths в браузере — покажет все пути + их содержимое."""
    import os
    out = {}
    for name in ["BASE_PATH", "TARGET_BASE", "RESULTS_BASE_PATH", "SCANS_BASE_PATH",
                 "SEARCH_BASE_PATH", "DATA_DIR", "OUTPUT_DIR", "TMP_DIR", "MODELS_DIR",
                 "TEMPLATES_DIR", "CONFIG_DIR"]:
        p = getattr(cfg, name, None)
        if not p:
            continue
        try:
            exists = p.exists()
            is_dir = p.is_dir() if exists else False
            entries = []
            if exists and is_dir:
                try:
                    entries = sorted(os.listdir(p))[:30]
                except Exception as e:
                    entries = [f"<ошибка: {e}>"]
            out[name] = {
                "path": str(p),
                "exists": exists,
                "is_dir": is_dir,
                "entries": entries,
            }
        except Exception as e:
            out[name] = {"path": str(p), "error": str(e)}
    return jsonify(out)
