"""Enhancements blueprint — новые эндпоинты для UI/обработки (фичи 2–8).

Содержит:
  - /api/model-status        — глобальный статус локальной модели (для шапки)
  - /api/settings GET/POST    — тема + ширина сайдбара (персистентно)
  - /api/tesseract            — доступность tesseract + языки
  - /api/scan-dfs             — список распознанных df (RESULTS_BASE_PATH)
  - /api/primary-dfs          — список первичных df (DATA_DIR)
  - /api/merge-dfs POST       — объединение первичного df с распознанным,
                                 замена заглушек 'Сканированные'/'СКАН' текстом
  - /gigachat/api/start_v2    — расширенный старт GigaChat: llm_params +
                                 чанки промежуточных результатов + автосохранение
  - /templates/api/get_v2     — шаблон с extra_fields (произвольный JSON)
  - /templates/api/save_v2    — сохранение шаблона с extra_fields

Блюпринт зарегистрирован отдельно, чтобы не трогать большой llm.py.
"""
import io
import json
import os
import threading
from datetime import datetime
from pathlib import Path

from flask import Blueprint, jsonify, request, send_file, abort

from app import state
from plugins import config as cfg

bp = Blueprint("enhancements", __name__)


# ===========================================================================
# /api/model-status — глобальный статус локальной модели (фича 6)
# ===========================================================================
@bp.route("/api/model-status")
def api_model_status():
    """Лёгкий статус для индикатора в шапке. Возвращает status/model_name."""
    if not cfg.LOCAL_MODE_AVAILABLE:
        return jsonify({"status": "disabled", "model_name": None, "vllm_running": False})
    try:
        from app.blueprints.llm import _vllm_http_ready, _vllm_model_id_via_http
        ready = _vllm_http_ready(cfg.VLLM_HOST, cfg.VLLM_PORT)
        mid = _vllm_model_id_via_http(cfg.VLLM_HOST, cfg.VLLM_PORT) if ready else None
        return jsonify({
            "status": "ready" if ready else "idle",
            "model_name": mid,
            "vllm_running": ready,
        })
    except Exception as e:
        return jsonify({"status": "error", "model_name": None, "vllm_running": False, "error": str(e)})


# ===========================================================================
# /api/settings — тема + ширина сайдбара (фича 7)
# ===========================================================================
_SETTINGS_PATH = cfg.CONFIG_DIR / "ui_settings.json"

_DEFAULT_SETTINGS = {"theme": "beige", "sidebar_width": 280}


@bp.route("/api/settings")
def api_settings_get():
    try:
        if _SETTINGS_PATH.exists():
            with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            # дополняем дефолтами, чтобы не было пропусков
            merged = dict(_DEFAULT_SETTINGS)
            merged.update(data)
            return jsonify(merged)
    except Exception:
        pass
    return jsonify(_DEFAULT_SETTINGS)


@bp.route("/api/settings", methods=["POST"])
def api_settings_set():
    data = request.get_json(force=True, silent=True) or {}
    # не перезаписываем целиком — мерджим с существующим файлом
    current = dict(_DEFAULT_SETTINGS)
    try:
        if _SETTINGS_PATH.exists():
            with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
                current.update(json.load(f))
    except Exception:
        pass
    current.update(data)
    try:
        _SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2)
        return jsonify({"ok": True, "settings": current})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ===========================================================================
# /api/tesseract — доступность tesseract (фича 3)
# ===========================================================================
@bp.route("/api/tesseract")
def api_tesseract_info():
    try:
        from plugins.tesseract_bridge import diagnose
        return jsonify(diagnose())
    except Exception as e:
        return jsonify({"available": False, "error": str(e)})


# ===========================================================================
# /api/scan-dfs + /api/primary-dfs — списки df для merge (фича 5)
# ===========================================================================
def _list_feathers(base_dir):
    out = []
    try:
        for p in base_dir.glob("*.feather"):
            if p.name.startswith("."):
                continue
            try:
                st = p.stat()
                out.append({
                    "name": p.name,
                    "path": str(p),
                    "size_mb": round(st.st_size / (1024 ** 2), 2),
                    "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": st.st_mtime,
                })
            except Exception:
                continue
    except Exception:
        pass
    out.sort(key=lambda x: x.get("mtime", 0), reverse=True)
    return out


@bp.route("/api/scan-dfs")
def api_scan_dfs():
    """Распознанные df (результаты OCR/сканов) из RESULTS_BASE_PATH."""
    return jsonify({"files": _list_feathers(cfg.RESULTS_BASE_PATH), "dir": str(cfg.RESULTS_BASE_PATH)})


@bp.route("/api/primary-dfs")
def api_primary_dfs():
    """Первичные df (после загрузки/обработки файлов) из DATA_DIR."""
    return jsonify({"files": _list_feathers(cfg.DATA_DIR), "dir": str(cfg.DATA_DIR)})


@bp.route("/api/df-preview")
def api_df_preview():
    """Предпросмотр df (первые строки + колонки) для UI merge."""
    import pandas as pd
    path = request.args.get("path")
    if not path:
        return jsonify({"error": "параметр path обязателен"}), 400
    p = Path(path)
    if not p.exists():
        # пробуем относительно RESULTS_BASE_PATH / DATA_DIR
        for base in (cfg.RESULTS_BASE_PATH, cfg.DATA_DIR):
            cand = base / path
            if cand.exists():
                p = cand
                break
    if not p.exists():
        return jsonify({"error": "файл не найден"}), 404
    try:
        df = pd.read_feather(p)
        preview = df.head(50).copy()
        for c in preview.columns:
            if preview[c].dtype == "object":
                preview[c] = preview[c].astype(str).str.slice(0, 150)
        return jsonify({
            "rows": len(df),
            "columns": list(df.columns),
            "preview": preview.to_dict(orient="records"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ===========================================================================
# /api/merge-dfs — объединение первичного df с распознанным (фича 5)
# ===========================================================================
@bp.route("/api/merge-dfs", methods=["POST"])
def api_merge_dfs():
    """Объединяет первичный df с распознанным scan df, заменяя заглушки
    'Сканированные'/'СКАН' распознанным текстом по совпадению file_name.

    Параметры JSON:
      primary_df     — имя feather в DATA_DIR (первичная обработка)
      scan_df        — имя или путь feather с распознанным текстом (RESULTS_BASE_PATH)
      match_column   — колонка-ключ (по умолчанию 'file_name')
      content_column — колонка с текстом в первичном df (по умолчанию 'content')
      stub_markers   — список маркеров заглушек (по умолчанию ['Сканированные','СКАН','SCAN','сканирован'])
    """
    data = request.get_json(force=True, silent=True) or {}
    primary_name = data.get("primary_df")
    scan_name = data.get("scan_df")
    match_col = data.get("match_column", "file_name")
    content_col = data.get("content_column", "content")
    stub_markers = data.get("stub_markers", ["Сканированные", "СКАН", "SCAN", "сканирован"])
    if not primary_name or not scan_name:
        return jsonify({"error": "Укажите primary_df и scan_df"}), 400

    import pandas as pd

    primary_p = cfg.DATA_DIR / primary_name
    if not primary_p.exists():
        return jsonify({"error": f"Первичный df не найден: {primary_p}"}), 404

    scan_p = Path(scan_name)
    if not scan_p.is_absolute() or not scan_p.exists():
        scan_p = cfg.RESULTS_BASE_PATH / scan_name
    if not scan_p.exists():
        return jsonify({"error": f"Распознанный df не найден: {scan_name}"}), 404

    try:
        df_primary = pd.read_feather(primary_p)
        df_scan = pd.read_feather(scan_p)
    except Exception as e:
        return jsonify({"error": f"Не удалось прочитать feather: {e}"}), 500

    # Колонка-ключ в scan df
    match_col_scan = match_col
    if match_col not in df_scan.columns:
        for alt in ("relative_path", "file_name", "file_path"):
            if alt in df_scan.columns:
                match_col_scan = alt
                break
        else:
            return jsonify({"error": f"В распознанном df нет колонки '{match_col}'"}), 400

    # Колонка с распознанным текстом в scan df
    scan_content_col = "content"
    if scan_content_col not in df_scan.columns:
        for alt in ("text", "ocr_text", "recognized_text"):
            if alt in df_scan.columns:
                scan_content_col = alt
                break
        else:
            return jsonify({"error": "В распознанном df нет колонки с текстом"}), 400

    # Колонка с контентом в первичном df
    if content_col not in df_primary.columns:
        for alt in ("content", "text", "ocr_text", "recognized_text"):
            if alt in df_primary.columns:
                content_col = alt
                break
        else:
            return jsonify({"error": "В первичном df нет колонки с контентом"}), 400

    # Колонка-ключ в первичном df
    if match_col not in df_primary.columns:
        for alt in ("file_name", "relative_path", "file_path"):
            if alt in df_primary.columns:
                match_col = alt
                break
        else:
            return jsonify({"error": "В первичном df нет колонки-ключа для сопоставления"}), 400

    # Lookup: имя файла -> распознанный текст
    scan_lookup = {}
    for _, row in df_scan.iterrows():
        key = str(row.get(match_col_scan, "")).strip()
        if key:
            scan_lookup[key] = row.get(scan_content_col, "")

    replaced = 0
    matched = 0
    no_match = 0
    stubs_found = 0
    markers_low = [str(m).lower() for m in stub_markers]

    for idx, row in df_primary.iterrows():
        val = str(row.get(content_col, ""))
        is_stub = (not val.strip()) or any(m in val.lower() for m in markers_low) or val.strip() in ("—", "-", "None", "nan")
        if not is_stub:
            continue
        stubs_found += 1
        key = str(row.get(match_col, "")).strip()
        # пробуем точное совпадение, затем только имя файла
        candidate = None
        if key in scan_lookup:
            candidate = scan_lookup[key]
        else:
            key_basename = Path(key).name if key else ""
            for sl_key, sl_val in scan_lookup.items():
                if sl_key == key or Path(sl_key).name == key_basename:
                    candidate = sl_val
                    break
        if candidate is not None and str(candidate).strip():
            df_primary.at[idx, content_col] = candidate
            replaced += 1
            matched += 1
        else:
            no_match += 1

    # Сохранение объединённого df
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_feather = cfg.DATA_DIR / f"merged_{primary_p.stem}_{ts}.feather"
    try:
        df_primary.to_feather(out_feather)
    except Exception as e:
        return jsonify({"error": f"Не удалось сохранить feather: {e}"}), 500

    out_excel = cfg.OUTPUT_DIR / f"merged_{primary_p.stem}_{ts}.xlsx"
    try:
        df_primary.to_excel(out_excel, index=False)
    except Exception as e:
        pass

    return jsonify({
        "ok": True,
        "rows": len(df_primary),
        "stubs_found": stubs_found,
        "replaced": replaced,
        "matched": matched,
        "no_match": no_match,
        "scan_rows": len(df_scan),
        "merged_feather": str(out_feather),
        "merged_excel": str(out_excel),
        "match_column": match_col,
        "content_column": content_col,
    })


# ===========================================================================
# /gigachat/api/start_v2 — расширенный старт: llm_params + чанки + автосохранение (фичи 2, 4)
# ===========================================================================
@bp.route("/gigachat/api/start_v2", methods=["POST"])
def api_gigachat_start_v2():
    """Расширенная обработка GigaChat:
      - llm_params: temperature, top_p, max_tokens, repetition_penalty (фича 4)
      - chunk_size: разбиение df на чанки с сохранением промежуточных результатов (фича 2)
      - save_chunks: сохранять каждый чанк в RESULTS_BASE_PATH/gigachat_chunks/
      - автосохранение финального результата в OUTPUT_DIR (xlsx) + RESULTS_BASE_PATH (feather)
    """
    data = request.get_json(force=True, silent=True) or {}
    template_id = data.get("template_id")
    name = data.get("feather_name")
    model_id = data.get("model_id")
    llm_params = data.get("llm_params", {}) or {}
    chunk_size = int(data.get("chunk_size", 0) or 0)
    save_chunks = bool(data.get("save_chunks", True))
    if not template_id or not name or not model_id:
        return jsonify({"error": "Заполните feather_name, template_id, model_id"}), 400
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
        # применяем оверрайды из запроса (description/system_prompt/rules/fields)
        for k in ("description", "system_prompt", "rules", "fields"):
            if data.get(k):
                if k == "fields":
                    template = {**template, "fields": {f["name"]: f["description"] for f in data["fields"] if f.get("name")}}
                else:
                    template = {**template, k: data[k]}
        # сохраняем extra_fields в шаблон-контекст (передаём дальше, если плагин умеет)
        if data.get("extra_fields"):
            template = {**template, "extra_fields": data["extra_fields"]}
        generated_prompt = generate_prompt_from_template(template)
        runtime_config = get_model_config(model_id)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    job = state.create_job(
        kind="gigachat",
        name=f"{name} / {model_id}",
        meta={"feather_name": name, "model_id": model_id, "template_id": template_id,
              "llm_params": llm_params, "chunk_size": chunk_size},
    )

    def worker(job, feather_name, template, generated_prompt, model_id, runtime_config, llm_params, chunk_size, save_chunks):
        import pandas as pd
        try:
            job.set_status("running", "Загрузка DataFrame...")
            df = pd.read_feather(cfg.DATA_DIR / feather_name)
            n = len(df)
            job.log(f"Загружено документов: {n}", "info")
            job.log(f"Модель: {model_id}", "info")
            job.log(f"Параметры LLM: {json.dumps(llm_params, ensure_ascii=False)}", "info")
            job.log(f"Размер чанка: {chunk_size if chunk_size else 'без чанков'}", "info")

            from plugins.gigachat import process_documents_gigachat_safe

            # мерджим llm_params в runtime_config
            merged_cfg = dict(runtime_config or {})
            if isinstance(merged_cfg, dict):
                merged_cfg.update(llm_params or {})
            else:
                merged_cfg = dict(llm_params or {})

            # разбиваем на чанки
            if chunk_size and chunk_size > 0:
                chunks = [df.iloc[i:i + chunk_size] for i in range(0, n, chunk_size)]
            else:
                chunks = [df]

            all_results = []
            chunks_dir = cfg.RESULTS_BASE_PATH / "gigachat_chunks"
            if save_chunks:
                try:
                    chunks_dir.mkdir(parents=True, exist_ok=True)
                except Exception:
                    pass

            n_chunks = len(chunks)
            last_stats = {}
            for ci, chunk_df in enumerate(chunks):
                if job.is_cancelled:
                    job.set_status("cancelled", "Прервано пользователем")
                    return
                base_prog = ci / max(n_chunks, 1)
                span = 1.0 / max(n_chunks, 1)
                job.set_progress(base_prog, f"Чанк {ci + 1}/{n_chunks} ({len(chunk_df)} док.)")
                job.log(f"── Чанк {ci + 1}/{n_chunks}: {len(chunk_df)} документов ──", "info")

                def prog_cb(p, d, _base=base_prog, _span=span, _ci=ci):
                    job.set_progress(min(0.99, _base + p * _span), f"[чанк {_ci + 1}] {d}")

                def stat_cb(t, _ci=ci):
                    job.log(f"[чанк {_ci + 1}] {t}", "info")

                results, stats = process_documents_gigachat_safe(
                    chunk_df, template, model_id=model_id, model_config=merged_cfg,
                    progress_callback=prog_cb, status_callback=stat_cb,
                )
                if results:
                    all_results.extend(results)
                if isinstance(stats, dict):
                    last_stats = stats

                # сохраняем промежуточный чанк (фича 2)
                if save_chunks and results:
                    try:
                        chunk_out = pd.DataFrame(results)
                        cp = chunks_dir / f"chunk_{ci + 1:04d}_{len(results)}rows_{datetime.now().strftime('%H%M%S')}.feather"
                        chunk_out.to_feather(cp)
                        job.log(f"💾 Чанк {ci + 1} сохранён: {cp.name}", "success")
                    except Exception as e:
                        job.log(f"⚠️ Чанк {ci + 1} не сохранён: {e}", "warn")

            if job.is_cancelled:
                job.set_status("cancelled", "Прервано")
                return

            if all_results:
                result_df = pd.DataFrame(all_results)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe = "".join(c if c.isalnum() else "_" for c in template.get("name", "gigachat"))[:30]

                # автосохранение финального результата (фича 2)
                feather_path = cfg.RESULTS_BASE_PATH / f"gigachat_{safe}_{ts}.feather"
                try:
                    result_df.to_feather(feather_path)
                    job.log(f"💾 Результаты (feather): {feather_path.name}", "success")
                except Exception as e:
                    job.log(f"⚠️ feather: {e}", "warn")
                    feather_path = None

                excel_path = cfg.OUTPUT_DIR / f"gigachat_{safe}_{ts}.xlsx"
                try:
                    from plugins.data import create_styled_excel
                    create_styled_excel(result_df, excel_path)
                    job.log(f"💾 Результаты (excel): {excel_path.name}", "success")
                except Exception:
                    try:
                        result_df.to_excel(excel_path, index=False)
                        job.log(f"💾 Результаты (excel): {excel_path.name}", "success")
                    except Exception as e:
                        job.log(f"⚠️ excel: {e}", "warn")
                        excel_path = None

                job.result = {
                    "rows": len(result_df),
                    "stats": last_stats,
                    "feather_path": str(feather_path) if feather_path else None,
                    "excel_path": str(excel_path) if excel_path else None,
                    "chunks_saved": (ci + 1) if save_chunks else 0,
                    "preview": result_df.head(100).astype(str).to_dict(orient="records"),
                    "columns": list(result_df.columns),
                }
                job.set_progress(1.0, "Готово")
                job.set_status("done", f"Обработано {len(result_df)} документов (чанков: {n_chunks})")
            else:
                job.set_status("done", "Нет результатов")
        except Exception as e:
            job.set_status("error", str(e))
            job.error = str(e)
            import traceback
            job.log(traceback.format_exc(), "error")

    t = threading.Thread(
        target=worker,
        args=(job, name, template, generated_prompt, model_id, runtime_config, llm_params, chunk_size, save_chunks),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job.id, "status": job.status})


@bp.route("/gigachat/api/download_v2", methods=["POST"])
def api_gigachat_download_v2():
    """Скачивание результатов GigaChat v2 (из job.result или файла)."""
    data = request.get_json(force=True, silent=True) or {}
    fmt = data.get("format", "xlsx").lower()
    job_id = data.get("job_id")
    job = state.get_job(job_id) if job_id else None

    # Если указан путь к файлу — отдаём файл напрямую
    file_path = data.get("path")
    if file_path and Path(file_path).exists():
        return send_file(file_path, as_attachment=True, download_name=Path(file_path).name)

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
    elif fmt == "feather":
        buf = io.BytesIO()
        df.to_feather(buf)
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name=f"gigachat_results_{ts}.feather", mimetype="application/octet-stream")
    else:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            df.to_excel(w, index=False, sheet_name="Результаты")
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name=f"gigachat_results_{ts}.xlsx", mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ===========================================================================
# /templates/api/get_v2 + /save_v2 — шаблоны с extra_fields (фича 8)
# ===========================================================================
@bp.route("/templates/api/get_v2/<tid>")
def api_template_get_v2(tid):
    """Возвращает шаблон с extra_fields (произвольный JSON)."""
    p = cfg.TEMPLATES_DIR / f"{tid}.json"
    if not p.exists():
        return jsonify({"error": "Шаблон не найден"}), 404
    try:
        with open(p, "r", encoding="utf-8") as f:
            tpl = json.load(f)
        fields_dict = tpl.get("fields", {}) or {}
        fields_list = [{"name": k, "description": v} for k, v in fields_dict.items()]
        out = {**tpl, "id": tid, "fields": fields_list, "extra_fields": tpl.get("extra_fields", {})}
        return jsonify({"template": out})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/templates/api/save_v2/<tid>", methods=["POST"])
def api_template_save_v2(tid):
    """Сохраняет шаблон с fields + extra_fields (произвольный JSON)."""
    data = request.get_json(force=True, silent=True) or {}
    template_data = {
        "name": data.get("name", tid),
        "info_prompt": data.get("info_prompt", ""),
        "description": data.get("description", ""),
        "system_prompt": data.get("system_prompt", ""),
        "rules": data.get("rules", ""),
        "fields": {f["name"]: f["description"] for f in data.get("fields", []) if f.get("name")},
        "extra_fields": data.get("extra_fields", {}) or {},
    }
    try:
        cfg.TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
        p = cfg.TEMPLATES_DIR / f"{tid}.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(template_data, f, ensure_ascii=False, indent=2)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
