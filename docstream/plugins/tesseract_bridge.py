"""Tesseract bridge — всегда доступный OCR для извлечения сущностей.

Резолвер бинарника Tesseract + tessdata, который:
  1. Проверяет bundled-бинарник в web_ui/tesseract/ (портабельный);
  2. Проверяет системный tesseract в PATH;
  3. Корректно выставляет TESSDATA_PREFIX;
  4. Предоставляет run_ocr_text(path, lang) для изображений и PDF.

Цель (фича 3): tesseract ВСЕГДА доступен для извлечения сущностей, даже если
vLLM / локальная модель не запущена. Используется как fallback-движок OCR
на странице сканов и как первичный распознаватель при API-only режиме.
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Возможные расположения bundled-бинарника tesseract
_BUNDLED_CANDIDATES = [
    _PROJECT_ROOT / "web_ui" / "tesseract" / "tesseract",
    _PROJECT_ROOT / "web_ui" / "tesseract" / "tesseract.exe",
    _PROJECT_ROOT / "web_ui" / "tesseract" / "bin" / "tesseract",
]

# Возможные расположения tessdata
_TESSDATA_CANDIDATES = [
    _PROJECT_ROOT / "web_ui" / "tesseract" / "tessdata",
    _PROJECT_ROOT / "web_ui" / "tesseract" / "share" / "tessdata",
    Path("/usr/share/tesseract-ocr/4.00/tessdata"),
    Path("/usr/share/tesseract-ocr/5/tessdata"),
    Path("/usr/share/tessdata"),
    Path("/usr/local/share/tessdata"),
]


def _find_binary():
    """Возвращает путь к tesseract (bundled или системный) или None."""
    for c in _BUNDLED_CANDIDATES:
        try:
            if c.exists() and os.access(c, os.X_OK):
                return str(c)
        except Exception:
            continue
    return shutil.which("tesseract")


def _find_tessdata():
    """Возвращает путь к папке tessdata с *.traineddata или None."""
    env_prefix = os.environ.get("TESSDATA_PREFIX")
    if env_prefix:
        p = Path(env_prefix)
        # env может указывать как на tessdata, так и на родителя
        for cand in (p, p / "tessdata"):
            if cand.exists() and any(cand.glob("*.traineddata")):
                return str(cand)
    for c in _TESSDATA_CANDIDATES:
        try:
            if c and c.exists() and any(c.glob("*.traineddata")):
                return str(c)
        except Exception:
            continue
    return None


def _ensure_env():
    """Выставляет TESSDATA_PREFIX, если найдена tessdata. Возвращает путь к tessdata."""
    td = _find_tessdata()
    if td:
        # tesseract ожидает TESSDATA_PREFIX = родитель tessdata
        parent = str(Path(td).parent)
        os.environ.setdefault("TESSDATA_PREFIX", parent)
        return td
    return None


def is_available():
    """True, если tesseract-бинарник доступен (bundled или системный)."""
    return _find_binary() is not None


def get_path():
    return _find_binary()


def get_tessdata_dir():
    return _ensure_env()


def get_version():
    binp = _find_binary()
    if not binp:
        return None
    try:
        r = subprocess.run([binp, "--version"], capture_output=True, text=True, timeout=5)
        line = (r.stdout or r.stderr or "").strip().splitlines()
        return line[0] if line else "unknown"
    except Exception:
        return None


def get_langs():
    binp = _find_binary()
    if not binp:
        return []
    _ensure_env()
    try:
        r = subprocess.run(
            [binp, "--list-langs"],
            capture_output=True, text=True, timeout=8,
            env={**os.environ},
        )
        lines = (r.stdout or r.stderr or "").strip().splitlines()
        # первая строка — заголовок "List of available languages..."
        return [ln.strip() for ln in lines[1:] if ln.strip() and not ln.startswith("List")]
    except Exception:
        return []


def _env_for_subprocess():
    """Полное окружение с гарантированным TESSDATA_PREFIX."""
    _ensure_env()
    return {**os.environ}


def run_ocr_text(image_path, lang="rus"):
    """OCR одного изображения -> текст. Возвращает (text, error)."""
    binp = _find_binary()
    if not binp:
        return "", "tesseract not found (ни bundled, ни в PATH)"
    try:
        r = subprocess.run(
            [binp, str(image_path), "-", "-l", lang, "--psm", "6"],
            capture_output=True, text=True, timeout=120,
            env=_env_for_subprocess(),
        )
        if r.returncode != 0:
            return "", (r.stderr or "").strip()[:300]
        return r.stdout or "", None
    except subprocess.TimeoutExpired:
        return "", "timeout (120s)"
    except Exception as e:
        return "", str(e)


def process_pdf_text(pdf_path, lang="rus", max_pages=0):
    """OCR PDF: страницы -> изображения -> tesseract. Возвращает (text, error).
    max_pages=0 → все страницы. Сначала пробует pdf2image, затем pdftoppm."""
    binp = _find_binary()
    if not binp:
        return "", "tesseract not found"
    pages_text = []
    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(
            str(pdf_path), dpi=200,
            first_page=1, last_page=(max_pages or None),
        )
        for i, img in enumerate(pages):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                img.save(tf.name, "PNG")
                tmp = tf.name
            try:
                t, err = run_ocr_text(tmp, lang=lang)
                pages_text.append(t if not err else f"[стр.{i+1}: {err}]")
            finally:
                try:
                    os.unlink(tmp)
                except Exception:
                    pass
        return "\n".join(pages_text), None
    except ImportError:
        pass
    # Fallback: pdftoppm
    try:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "200", str(pdf_path), str(Path(td) / "p")],
                check=True, timeout=300, capture_output=True,
            )
            page_files = sorted(Path(td).glob("p*.png"))
            if max_pages:
                page_files = page_files[:max_pages]
            for i, p in enumerate(page_files):
                t, err = run_ocr_text(p, lang=lang)
                pages_text.append(t if not err else f"[стр.{i+1}: {err}]")
        return "\n".join(pages_text), None
    except Exception as e:
        return "", f"pdftoppm fallback: {e}"


def diagnose():
    """Краткая диагностика для отладки."""
    return {
        "available": is_available(),
        "binary": get_path(),
        "tessdata": get_tessdata_dir(),
        "version": get_version(),
        "langs": get_langs(),
        "env_TESSDATA_PREFIX": os.environ.get("TESSDATA_PREFIX", "<не задан>"),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(diagnose(), ensure_ascii=False, indent=2))
