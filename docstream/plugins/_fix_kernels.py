"""Fix for transformers ↔ kernels incompatibility (vLLM startup).

Symptom (вариант 1 — LayerRepository):
  File ".../transformers/integrations/hub_kernels.py", line 89, in <module>
      "cuda": LayerRepository(...)
  File ".../kernels/_internals/layer/layer.py", line 132, in __init__
      raise ValueError("Either a revision or a version must be specified.")

Symptom (вариант 2 — FuncRepository, kernels >= 0.16):
  FuncRepository is deprecated and will be removed in kernels 0.17. Use LayerRepository instead.
  File ".../transformers/integrations/hub_kernels.py", line 223, in <module>
      Mode.INFERENCE: FuncRepository(...)
  File ".../kernels/_internals/layer/func.py", line 108, in __init__
      raise ValueError("Either a revision or a version must be specified.")

Cause: transformers==5.5.3 строит *Repository(...) без revision/version, а новый
       `kernels` требует один из них — и в LayerRepository (layer.py), и в
       FuncRepository (func.py).

Fix (идемпотентный, на диске):
  1. ВСЕ файлы в kernels/_internals/layer/*.py: заменить raise на revision="main"
     по умолчанию (покрывает layer.py + func.py + любые будущие).
  2. transformers/integrations/hub_kernels.py: вставить version="latest" в ЛЮБЫЕ
     *Repository( вызовы без version=/revision= (regex \w+Repository( — ловит
     LayerRepository, FuncRepository и т.д.).

Запускается при импорте (через plugins/__init__.py). Субпроцесс vLLM читает
пропатченные файлы с диска → фикс применяется и к нему.
"""
import re
from pathlib import Path

_FLAG_KERNELS = "# docstream-fix-kernels-default-revision"
_FLAG_TRANSFORMERS = "# docstream-fix-transformers-version-latest"

_RAISE_DQ = 'raise ValueError("Either a revision or a version must be specified.")'
_RAISE_SQ = "raise ValueError('Either a revision or a version must be specified.')"


def _patch_one_file(p: Path):
    """Патчит один .py файл kernels: raise → revision='main' default."""
    try:
        txt = p.read_text(encoding="utf-8")
    except Exception as e:
        return {"ok": False, "error": f"read: {e}", "path": str(p)}
    if _FLAG_KERNELS in txt:
        return {"ok": True, "already": True, "path": str(p)}
    needle = _RAISE_DQ if _RAISE_DQ in txt else (_RAISE_SQ if _RAISE_SQ in txt else None)
    if not needle:
        return {"ok": True, "skipped": "raise line not found", "path": str(p)}
    replacement = 'revision = "main"  ' + _FLAG_KERNELS
    try:
        p.write_text(txt.replace(needle, replacement, 1), encoding="utf-8")
        return {"ok": True, "patched": True, "path": str(p)}
    except Exception as e:
        return {"ok": False, "error": f"write: {e}", "path": str(p)}


def _patch_kernels_layer():
    """Патчит ВСЕ .py в kernels/_internals/layer/ (layer.py + func.py + ...)."""
    try:
        import kernels._internals.layer as layer_pkg
    except Exception:
        return {"ok": True, "skipped": "kernels._internals.layer not installed", "files": []}
    layer_dir = Path(layer_pkg.__file__).parent
    if not layer_dir.exists():
        return {"ok": False, "error": f"dir not found: {layer_dir}", "files": []}
    results = []
    patched_any = False
    for py in sorted(layer_dir.glob("*.py")):
        if py.name == "__init__":
            continue
        r = _patch_one_file(py)
        results.append({"file": py.name, **r})
        if r.get("patched"):
            patched_any = True
    try:
        import importlib
        importlib.invalidate_caches()
    except Exception:
        pass
    return {"ok": True, "patched_any": patched_any, "files": results, "dir": str(layer_dir)}


def _patch_transformers_hub_kernels():
    """Патчит transformers: вставляет version='latest' в ЛЮБЫЕ *Repository( вызовы."""
    try:
        import transformers
    except Exception:
        return {"ok": True, "skipped": "transformers not installed"}
    p = Path(transformers.__file__).parent / "integrations" / "hub_kernels.py"
    if not p.exists():
        return {"ok": True, "skipped": "hub_kernels.py not found"}
    try:
        txt = p.read_text(encoding="utf-8")
    except Exception as e:
        return {"ok": False, "error": f"read: {e}", "path": str(p)}
    if _FLAG_TRANSFORMERS in txt:
        return {"ok": True, "already": True, "path": str(p)}
    # Широкий regex: любой *Repository( без version=/revision= внутри аргументов
    new_txt = re.sub(
        r'(\w+Repository)\((?![^)]*\b(?:version|revision)=)',
        r'\1(version="latest", ',
        txt,
    )
    new_txt = new_txt + "\n" + _FLAG_TRANSFORMERS + "\n"
    if new_txt == txt + "\n" + _FLAG_TRANSFORMERS + "\n":
        return {"ok": True, "skipped": "regex no match (no *Repository calls or all have version/revision)", "path": str(p)}
    try:
        p.write_text(new_txt, encoding="utf-8")
        return {"ok": True, "patched": True, "path": str(p)}
    except Exception as e:
        return {"ok": False, "error": f"write: {e}", "path": str(p)}


def apply():
    """Применяет оба патча. Идемпотентно."""
    return {
        "kernels": _patch_kernels_layer(),
        "transformers": _patch_transformers_hub_kernels(),
    }


def diagnose():
    out = {"applied": apply()}
    try:
        import kernels
        out["kernels_version"] = getattr(kernels, "__version__", "?")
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
