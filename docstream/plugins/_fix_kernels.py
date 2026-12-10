"""Fix for transformers ↔ kernels incompatibility (vLLM startup).

Symptom:
  File ".../transformers/integrations/hub_kernels.py", line 89, in <module>
      "cuda": LayerRepository(...)
  File ".../kernels/_internals/layer/layer.py", line 132, in __init__
      raise ValueError("Either a revision or a version must be specified.")

Cause: transformers==5.5.3 builds LayerRepository(...) without revision/version,
       but newer `kernels` requires one.

Fix (idempotent, on-disk):
  1. kernels/_internals/layer/layer.py: заменить raise на revision="main" по умолчанию
  2. transformers/integrations/hub_kernels.py: вставить version="latest" в LayerRepository( вызовы

Запускается при импорте (подключён из plugins/__init__.py). Субпроцесс vLLM
читает пропатченные файлы с диска → фикс применяется и к нему.
"""
import re
from pathlib import Path

_FLAG_KERNELS = "# docstream-fix-kernels-default-revision"
_FLAG_TRANSFORMERS = "# docstream-fix-transformers-version-latest"

_RAISE_DQ = 'raise ValueError("Either a revision or a version must be specified.")'
_RAISE_SQ = "raise ValueError('Either a revision or a version must be specified.')"


def _patch_kernels_layer():
    """Патчит kernels: вместо raise — дефолт revision='main'."""
    try:
        import kernels._internals.layer.layer as mod
    except Exception:
        return {"ok": True, "skipped": "kernels not installed", "step": "kernels"}
    p = Path(mod.__file__)
    try:
        txt = p.read_text(encoding="utf-8")
    except Exception as e:
        return {"ok": False, "error": f"read: {e}", "path": str(p), "step": "kernels"}
    if _FLAG_KERNELS in txt:
        return {"ok": True, "already": True, "path": str(p), "step": "kernels"}
    needle = _RAISE_DQ if _RAISE_DQ in txt else _RAISE_SQ
    if needle not in txt:
        return {"ok": True, "skipped": "raise line not found (different version?)", "path": str(p), "step": "kernels"}
    replacement = 'revision = "main"  ' + _FLAG_KERNELS
    try:
        p.write_text(txt.replace(needle, replacement, 1), encoding="utf-8")
        import importlib
        try:
            importlib.invalidate_caches()
        except Exception:
            pass
        return {"ok": True, "patched": True, "path": str(p), "step": "kernels"}
    except Exception as e:
        return {"ok": False, "error": f"write: {e}", "path": str(p), "step": "kernels"}


def _patch_transformers_hub_kernels():
    """Патчит transformers: вставляет version='latest' в LayerRepository( без version=/revision=."""
    try:
        import transformers
    except Exception:
        return {"ok": True, "skipped": "transformers not installed", "step": "transformers"}
    p = Path(transformers.__file__).parent / "integrations" / "hub_kernels.py"
    if not p.exists():
        return {"ok": True, "skipped": "hub_kernels.py not found", "step": "transformers"}
    try:
        txt = p.read_text(encoding="utf-8")
    except Exception as e:
        return {"ok": False, "error": f"read: {e}", "path": str(p), "step": "transformers"}
    if _FLAG_TRANSFORMERS in txt:
        return {"ok": True, "already": True, "path": str(p), "step": "transformers"}
    if "LayerRepository(" not in txt:
        return {"ok": True, "skipped": "no LayerRepository calls", "path": str(p), "step": "transformers"}
    # Вставляем version="latest", в вызовы LayerRepository( где ещё нет version=/revision=
    new_txt = re.sub(
        r'LayerRepository\((?![^)]*\b(?:version|revision)=)',
        'LayerRepository(version="latest", ',
        txt,
    )
    new_txt = new_txt + "\n" + _FLAG_TRANSFORMERS + "\n"
    if new_txt == txt + "\n" + _FLAG_TRANSFORMERS + "\n":
        return {"ok": True, "skipped": "regex no match (already has version/revision?)", "path": str(p), "step": "transformers"}
    try:
        p.write_text(new_txt, encoding="utf-8")
        return {"ok": True, "patched": True, "path": str(p), "step": "transformers"}
    except Exception as e:
        return {"ok": False, "error": f"write: {e}", "path": str(p), "step": "transformers"}


def apply():
    """Применяет оба патча. Идемпотентно. Возвращает dict с результатами."""
    return {
        "kernels": _patch_kernels_layer(),
        "transformers": _patch_transformers_hub_kernels(),
    }


def diagnose():
    """Полная диагностика (без применения) — для эндпоинта /api/fix-kernels."""
    out = {"applied": apply()}
    try:
        import kernels
        out["kernels_version"] = getattr(kernels, "__version__", "?")
        out["kernels_file"] = getattr(kernels, "__file__", "?")
    except Exception as e:
        out["kernels_import_error"] = str(e)
    try:
        import transformers
        out["transformers_version"] = getattr(transformers, "__version__", "?")
    except Exception as e:
        out["transformers_import_error"] = str(e)
    return out


# Авто-применение при импорте
try:
    _RESULT = apply()
except Exception as _e:
    _RESULT = {"error": str(_e)}
