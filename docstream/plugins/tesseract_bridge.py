"""Tesseract bridge — всегда доступный OCR для извлечения сущностей.

Резолвер бинарника Tesseract + tessdata, который:
  1. Проверяет bundled-бинарник в web_ui/tesseract/;
  2. Проверяет системный tesseract в PATH;
  3. Корректно выставляет TESSDATA_PREFIX (force, не setdefault);
  4. get_langs() использует --tessdata-dir <абсолютный> → языки без префикса tessdata/;
  5. Предоставляет run_ocr_text/process_pdf_text.

Цель (фича 3): tesseract ВСЕГДА доступен для извлечения сущностей.
Фикс 0-символов: ранее get_langs() возвращал 'tessdata/rus' (через TESSDATA_PREFIX=parent),
фронт подставлял это в -l tessdata/rus → tesseract искал вложенный tessdata/rus.traineddata → 0 симв.
Теперь get_langs() использует --tessdata-dir <абсолютный> и возвращает чистые 'rus','eng'.
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_BUNDLED_CANDIDATES = [
    _PROJECT_ROOT / "web_ui" / "tesseract" / "tesseract",
    _PROJECT_ROOT / "web_ui" / "tesseract" / "tesseract.exe",
    _PROJECT_ROOT / "web_ui" / "tesseract" / "bin" / "tesseract",
]

_TESSDATA_CANDIDATES = [
    _PROJECT_ROOT / "web_ui" / "tesseract" / "tessdata",
    _PROJECT_ROOT / "web_ui" / "tesseract" / "share" / "tessdata",
    Path("/usr/share/tesseract-ocr/4.00/tessdata"),
    Path("/usr/share/tesseract-ocr/5/tessdata"),
    Path("/usr/share/tessdata"),
    Path("/usr/local/share/tessdata"),
]


def _find_binary():
    for c in _BUNDLED_CANDIDATES:
        try:
            if c.exists() and os.access(c, os.X_OK):
                return str(c)
        except Exception:
            continue
    return shutil.which("tesseract")


def _find_tessdata():
    """Возвращает абсолютный путь к папке tessdata с *.traineddata или None.
    Ищет в кандидатах; если в кандидате есть вложенный tessdata/ — берём его."""
    env_prefix = os.environ.get("TESSDATA_PREFIX")
    if env_prefix:
        for cand in (Path(env_prefix), Path(env_prefix) / "tessdata"):
            if cand.exists() and any(cand.glob("*.traineddata")):
                return str(cand)
    for c in _TESSDATA_CANDIDATES:
        try:
            if c and c.exists():
                if any(c.glob("*.traineddata")):
                    return str(c)
                # вложенный tessdata/ (double-nesting edge case)
                nested = c / "tessdata"
                if nested.exists() and any(nested.glob("*.traineddata")):
                    return str(nested)
        except Exception:
            continue
    return None


def _ensure_env():
    """Force-set TESSDATA_PREFIX к родителю tessdata (override существующего)."""
    td = _find_tessdata()
    if td:
        parent = str(Path(td).parent)
        os.environ["TESSDATA_PREFIX"] = parent  # force, не setdefault
        return td
    return None


def _env_for_subprocess():
    _ensure_env()
    return {**os.environ}


def is_available():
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


def _raw_list_langs():
    """Сырой вывод tesseract --list-langs (с --tessdata-dir если найден)."""
    binp = _find_binary()
    if not binp:
        return []
    td = _ensure_env()
    cmd = [binp, "--list-langs"]
    if td:
        cmd += ["--tessdata-dir", str(td)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10, env=_env_for_subprocess())
        out = (r.stdout or r.stderr or "").strip()
        return out.splitlines()
    except Exception:
        return []


def get_langs():
    """Возвращает ЧИСТЫЕ имена языков: ['rus','eng','osd','Cyrillic', ...].
    Использует --tessdata-dir <абсолютный> → tesseract выдаёт 'rus', не 'tessdata/rus'.
    Дополнительно страхуемся: убираем префикс 'tessdata/' и path-компоненты."""
    raw = _raw_list_langs()
    clean = []
    seen = set()
    for line in raw:
        l = line.strip()
        if not l or l.startswith("List of"):
            continue
        # убираем префикс tessdata/ (страховка)
        if l.startswith("tessdata/"):
            l = l[len("tessdata/"):]
        # пропускаем вложенные пути вроде RusTrainedData/Best/rus — оставляем простой basename
        if "/" in l:
            # для script/Cyrillic оставляем как есть (tesseract поддерживает script-языки),
            # для прочих вложенных берём basename
            if l.startswith("script/"):
                pass
            else:
                l = l.rsplit("/", 1)[-1]
        if l and l not in seen:
            seen.add(l)
            clean.append(l)
    # приоритет: rus, eng первыми
    priority = ["rus", "eng", "rus+eng", "osd"]
    clean.sort(key=lambda x: (priority.index(x) if x in priority else 99))
    # добавим комбо rus+eng если есть оба
    if "rus" in clean and "eng" in clean and "rus+eng" not in clean:
        clean.insert(2, "rus+eng")
    return clean


def run_ocr_text(image_path, lang="rus"):
    """OCR одного изображения -> текст. Возвращает (text, error)."""
    binp = _find_binary()
    if not binp:
        return "", "tesseract not found"
    td = _ensure_env()
    cmd = [binp, str(image_path), "-", "-l", lang, "--psm", "6"]
    if td:
        cmd += ["--tessdata-dir", str(td)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=_env_for_subprocess())
        if r.returncode != 0:
            return "", (r.stderr or "").strip()[:300]
        return r.stdout or "", None
    except Exception as e:
        return "", str(e)


def process_pdf_text(pdf_path, lang="rus", max_pages=0):
    binp = _find_binary()
    if not binp:
        return "", "tesseract not found"
    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(str(pdf_path), dpi=200, first_page=1, last_page=(max_pages or None))
        texts = []
        for i, img in enumerate(pages):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                img.save(tf.name, "PNG")
                tmp = tf.name
            try:
                t, err = run_ocr_text(tmp, lang=lang)
                texts.append(t if not err else f"[стр.{i+1}: {err}]")
            finally:
                try:
                    os.unlink(tmp)
                except Exception:
                    pass
        return "\n".join(texts), None
    except ImportError:
        pass
    try:
        with tempfile.TemporaryDirectory() as tdir:
            subprocess.run(["pdftoppm", "-png", "-r", "200", str(pdf_path), str(Path(tdir) / "p")],
                           check=True, timeout=300, capture_output=True)
            texts = []
            page_files = sorted(Path(tdir).glob("p*.png"))
            if max_pages:
                page_files = page_files[:max_pages]
            for i, p in enumerate(page_files):
                t, err = run_ocr_text(p, lang=lang)
                texts.append(t if not err else f"[стр.{i+1}: {err}]")
            return "\n".join(texts), None
    except Exception as e:
        return "", f"pdftoppm fallback: {e}"


def diagnose():
    return {
        "available": is_available(),
        "binary": get_path(),
        "tessdata": get_tessdata_dir(),
        "version": get_version(),
        "langs": get_langs(),
        "env_TESSDATA_PREFIX": os.environ.get("TESSDATA_PREFIX", "<не задан>"),
    }


# При импорте: применяем env + пытаемся пропатчить TESSERACT_DATA_DIR в оригинальном модуле
try:
    _ensure_env()
except Exception:
    pass
try:
    import web_ui.tesseract.tesseract as _tt
    _td = _find_tessdata()
    if _td:
        _tt.TESSERACT_DATA_DIR = str(_td) + "/"
except Exception:
    pass


if __name__ == "__main__":
    import json
    print(json.dumps(diagnose(), ensure_ascii=False, indent=2))
