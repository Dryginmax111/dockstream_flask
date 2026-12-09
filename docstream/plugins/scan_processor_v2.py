# plugins/scan_processor_v2.py
import math
import base64
import asyncio
import aiohttp
from aiohttp import TCPConnector
import requests
import fitz
from PIL import Image, ImageEnhance, ImageStat
import io
import re
import os
import signal
import subprocess
import tempfile
import hashlib
import numpy as np
from typing import Dict, Tuple, Optional, Callable, List
from pathlib import Path
import time
import sqlite3
import logging
import psutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from cachetools import TTLCache

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

# Абсолютный путь — не зависит от cwd
TESSERACT_DATA_DIR = str(
    Path(__file__).resolve().parent.parent / "web_ui" / "tesseract" / "tessdata"
)

# Бинарник — на случай нестандартного места
TESSERACT_BIN = os.environ.get("TESSERACT_BIN", "tesseract")

MAX_MEMORY_CACHE_SIZE = 500
CACHE_TTL_SECONDS = 3600
BLANK_PAGE_CACHE_SIZE = 1000

BATCH_SIZE = 10
MAX_CONCURRENT_SESSIONS = 10
MEMORY_WARNING_THRESHOLD_MB = 2000

# ============================================================================
# ЛОГИРОВАНИЕ
# ============================================================================

logger = logging.getLogger("scan_processor_v2")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# ============================================================================
# ОСНОВНОЙ КЛАСС
# ============================================================================

class EnhancedOCRProcessor:
    MIN_VALID_LENGTH = 15

    def __init__(self, host: str = "0.0.0.0", port: int = 5000, timeout_per_page: int = 180):
        self.host = host.strip()
        self.port = port
        self.base_url = f"http://{self.host}:{self.port}/v1"
        self.timeout_per_page = timeout_per_page
        self.current_model = None
        self.max_model_len = None
        self.tesseract_available = self._check_tesseract()

        self.rotation_cache_mem = TTLCache(maxsize=MAX_MEMORY_CACHE_SIZE, ttl=CACHE_TTL_SECONDS)
        self.blank_page_cache = TTLCache(maxsize=BLANK_PAGE_CACHE_SIZE, ttl=CACHE_TTL_SECONDS)

        self.cache_db_path = Path.home() / ".ocr_cache_vllm.sqlite"
        self._init_db()

        self._session_pool = None
        self._session_loop = None
        self._is_closed = False

        # 🔥 Выделенные executor'ы — изолируют медленные/блокирующие
        # операции друг от друга и от default asyncio pool.
        #
        # fitz — max_workers=1 НАМЕРЕННО. PyMuPDF не потокобезопасен,
        # все обращения к doc должны идти из одного потока.
        self._fitz_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fitz_worker"
        )
        # SQLite — max_workers=1. WAL-режим и так сериализует запись,
        # а один поток гарантирует отсутствие sqlite-lock contention.
        self._sqlite_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sqlite_worker"
        )
        # Tesseract — 4 воркера, изолированы от всего остального.
        self._tesseract_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="tess_worker"
        )

        if self.tesseract_available:
            logger.info("✅ Tesseract доступен (брутфорс углов 0/180/90/270)")
        else:
            logger.warning("⚠️ Tesseract НЕ ДОСТУПЕН, автоопределение поворота отключено")

        self._log_memory_usage("Инициализация")

    # ------------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------------

    def _log_memory_usage(self, context: str):
        try:
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            cache_size = len(self.rotation_cache_mem) + len(self.blank_page_cache)
            logger.debug(f"💾 [{context}] Память: {memory_mb:.1f}MB, Кэш: {cache_size} записей")
            if memory_mb > MEMORY_WARNING_THRESHOLD_MB:
                logger.warning(f"⚠️ Высокое использование памяти: {memory_mb:.1f}MB")
        except Exception:
            pass

    def _init_db(self):
        try:
            conn = sqlite3.connect(str(self.cache_db_path))
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA cache_size=10000;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ocr_cache (
                    img_hash TEXT PRIMARY KEY,
                    model_name TEXT,
                    recognized_text TEXT,
                    timestamp REAL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS rotation_cache (
                    file_path TEXT,
                    page_idx INTEGER,
                    angle INTEGER,
                    timestamp REAL,
                    PRIMARY KEY (file_path, page_idx)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ocr_hash ON ocr_cache(img_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rotation_file ON rotation_cache(file_path)")
            conn.commit()
            conn.close()
            logger.info("✅ База данных кэша инициализирована")
        except Exception as e:
            logger.error(f"❌ Ошибка инициализации БД: {e}")

    def _db_worker(self, query: str, params: tuple = (), fetch: bool = False, fetch_all: bool = False):
        conn = None
        try:
            conn = sqlite3.connect(str(self.cache_db_path), timeout=30)
            cur = conn.execute(query, params)
            # Коммит нужен только для модифицирующих запросов (INSERT/REPLACE)
            if not fetch and not fetch_all:
                conn.commit()
            
            if fetch_all:
                return cur.fetchall()
            if fetch:
                return cur.fetchone()
            return None
        except Exception as e:
            logger.warning(f"⚠️ Ошибка БД: {e}")
            return [] if fetch_all else (None if fetch else None)
        finally:
            if conn:
                conn.close()

    async def _db_execute(self, query: str, params: tuple = ()):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._sqlite_executor, self._db_worker, query, params)

    async def _db_fetch_one(self, query: str, params: tuple = ()) -> Optional[tuple]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._sqlite_executor, self._db_worker, query, params, True)

    async def _db_fetch_all(self, query: str, params: tuple = ()) -> List[tuple]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._sqlite_executor, self._db_worker, query, params, False, True)

    async def _get_cached_ocr(self, img_hash: str, model_name: str) -> Optional[str]:
        row = await self._db_fetch_one(
            "SELECT recognized_text FROM ocr_cache WHERE img_hash = ? AND model_name = ?",
            (img_hash, model_name)
        )
        return row[0] if row else None

    async def _set_cached_ocr(self, img_hash: str, model_name: str, text: str):
        await self._db_execute(
            "REPLACE INTO ocr_cache (img_hash, model_name, recognized_text, timestamp) VALUES (?, ?, ?, ?)",
            (img_hash, model_name, text, time.time())
        )

    async def _get_cached_angle(self, file_path: str, page_idx: int) -> Optional[int]:
        row = await self._db_fetch_one(
            "SELECT angle FROM rotation_cache WHERE file_path = ? AND page_idx = ?",
            (file_path, page_idx)
        )
        return row[0] if row else None

    async def _set_cached_angle(self, file_path: str, page_idx: int, angle: int):
        await self._db_execute(
            "REPLACE INTO rotation_cache (file_path, page_idx, angle, timestamp) VALUES (?, ?, ?, ?)",
            (file_path, page_idx, angle, time.time())
        )

    def _check_tesseract(self) -> bool:
        try:
            result = subprocess.run(
                [TESSERACT_BIN, '--version'],
                capture_output=True, timeout=5, text=True,
            )
            if result.returncode != 0:
                logger.error(
                    f"❌ tesseract --version вернул {result.returncode}: "
                    f"{(result.stderr or '').strip()[:200]}"
                )
                return False
        except FileNotFoundError:
            logger.error(f"❌ Tesseract не найден в PATH (TESSERACT_BIN={TESSERACT_BIN})")
            return False
        except Exception as e:
            logger.error(f"❌ Ошибка проверки Tesseract: {e}")
            return False

        # Проверяем tessdata
        if not os.path.isdir(TESSERACT_DATA_DIR):
            logger.error(f"❌ TESSERACT_DATA_DIR не существует: {TESSERACT_DATA_DIR}")
            return False
        if not os.path.isfile(os.path.join(TESSERACT_DATA_DIR, "rus.traineddata")):
            logger.error(
                f"❌ rus.traineddata не найден в {TESSERACT_DATA_DIR}. "
                f"Положите файл из tesseract-langpack-rus или официального репозитория."
            )
            return False

        # Список языков (если tesseract читает стандартный tessdata — проверка для диагностики)
        try:
            langs = subprocess.run(
                [TESSERACT_BIN, '--list-langs'],
                capture_output=True, text=True, timeout=5,
                env={**os.environ, "TESSDATA_PREFIX": os.path.dirname(TESSERACT_DATA_DIR)},
            )
            logger.info(f"Tesseract languages: {langs.stdout.strip()[:300]}")
        except Exception:
            pass

        logger.info(f"✅ Tesseract OK, tessdata: {TESSERACT_DATA_DIR}")
        return True

    def get_current_model(self) -> str:
        try:
            response = requests.get(f"{self.base_url}/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                models = data.get("data", [])
                if models:
                    self.current_model = models[0].get("id", "")
                    self.max_model_len = models[0].get("max_model_len")
                    return self.current_model
            return ""
        except Exception:
            return ""

    def is_available(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/models", timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def analyze_pdf(self, pdf_path: str) -> Dict:
        doc = None
        try:
            doc = fitz.open(pdf_path)
            page_count = len(doc)
            has_text = any(len(doc[i].get_text().strip()) > 100 for i in range(min(page_count, 3)))
            return {
                'page_count': page_count,
                'has_embedded_text': has_text,
                'likely_scanned': not has_text
            }
        except Exception as e:
            logger.error(f"Ошибка анализа PDF {pdf_path}: {e}")
            return {'error': str(e), 'page_count': 0, 'has_embedded_text': False, 'likely_scanned': False}
        finally:
            if doc:
                doc.close()

    def _get_page_aspect_ratio(self, doc: fitz.Document, page_idx: int) -> float:
        try:
            page = doc[page_idx]
            rect = page.rect
            return rect.width / rect.height if rect.height > 0 else 1.0
        except Exception:
            return 1.0

    def _resize_image(self, img_bytes: bytes, max_size: int = 1024, enhance_for_ocr: bool = True) -> bytes:
        img = None
        try:
            img = Image.open(io.BytesIO(img_bytes))
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            if enhance_for_ocr:
                img = ImageEnhance.Contrast(img).enhance(1.2)
                img = ImageEnhance.Sharpness(img).enhance(1.3)
            w, h = img.width, img.height
            ratio = min(max_size / w, max_size / h, 1.0)
            if ratio < 1.0:
                new_w, new_h = int(w * ratio), int(h * ratio)
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            img.save(output, format="PNG", optimize=True)
            return output.getvalue()
        except Exception as e:
            logger.debug(f"Ошибка ресайза: {e}")
            return img_bytes
        finally:
            if img:
                img.close()

    def _is_page_blank(self, img_bytes: bytes) -> bool:
        img_hash = hashlib.md5(img_bytes).hexdigest()
        if img_hash in self.blank_page_cache:
            return self.blank_page_cache[img_hash]
        
        img = None
        try:
            img = Image.open(io.BytesIO(img_bytes))
            if img.mode != 'L':
                img = img.convert('L')
            stat = ImageStat.Stat(img)
            stddev = stat.stddev[0] if stat.stddev else 0
            if stddev < 20:
                self.blank_page_cache[img_hash] = True
                return True
            pixels = list(img.getdata())
            total_pixels = len(pixels)
            dark_pixels = sum(1 for p in pixels if p < 80)
            dark_ratio = dark_pixels / total_pixels if total_pixels else 0
            if dark_ratio < 0.003:
                self.blank_page_cache[img_hash] = True
                return True
            mean_brightness = stat.mean[0] if stat.mean else 0
            if mean_brightness < 30 and stddev < 40:
                self.blank_page_cache[img_hash] = True
                return True
            self.blank_page_cache[img_hash] = False
            return False
        except Exception:
            return False
        finally:
            if img:
                img.close()

    def _rotate_image_bytes(self, img_bytes: bytes, angle: int) -> bytes:
        if angle == 0:
            return img_bytes
        img = None
        rotated = None
        try:
            img = Image.open(io.BytesIO(img_bytes))
            if angle == 90:
                rotated = img.transpose(Image.Transpose.ROTATE_90)
            elif angle == 180:
                rotated = img.transpose(Image.Transpose.ROTATE_180)
            elif angle == 270:
                rotated = img.transpose(Image.Transpose.ROTATE_270)
            else:
                rotated = img.rotate(-angle, expand=True, resample=Image.Resampling.BICUBIC)
            output = io.BytesIO()
            rotated.save(output, format="PNG", optimize=True)
            return output.getvalue()
        except Exception as e:
            logger.warning(f"⚠️ Ошибка поворота: {e}")
            return img_bytes
        finally:
            if img:
                img.close()
            if rotated:
                rotated.close()

    def _render_page(self, doc: fitz.Document, page_idx: int, dpi: float) -> bytes:
        """
        ВНИМАНИЕ: эту функцию можно вызывать ТОЛЬКО из self._fitz_executor
        (max_workers=1). PyMuPDF не потокобезопасен: одновременный доступ
        из нескольких потоков к одному Document ведёт к дедлоку.
        """
        try:
            if page_idx >= len(doc):
                raise ValueError(f"Page {page_idx} out of range")
            page = doc[page_idx]
            matrix = fitz.Matrix(dpi, dpi)
            pix = page.get_pixmap(matrix=matrix)
            data = pix.tobytes("png")
            pix = None  # явно отпускаем Pixmap
            return data
        except Exception as e:
            logger.warning(f"⚠️ Ошибка рендера страницы {page_idx}: {e}")
            return b""

    async def _render_page_async(self, doc: fitz.Document, page_idx: int, dpi: float) -> bytes:
        """
        Асинхронная обёртка. Все вызовы идут последовательно через один
        поток self._fitz_executor — это и есть сериализация доступа к doc.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._fitz_executor, self._render_page, doc, page_idx, dpi
        )
    
    def _estimate_image_tokens(self, img_bytes: bytes) -> int:
        # Qwen2.5-VL: 1 токен на патч 28x28 после выравнивания сторон до кратных 28
        try:
            with Image.open(io.BytesIO(img_bytes)) as im:
                w, h = im.size
            return math.ceil(w / 28) * math.ceil(h / 28)
        except Exception:
            return 3000

    def _calc_max_tokens(self, img_bytes: bytes, wanted: int = 8192) -> int:
        if not self.max_model_len:
            return 4096
        # 700 — запас на system/user промпты и chat template
        budget = self.max_model_len - self._estimate_image_tokens(img_bytes) - 700
        return max(256, min(wanted, budget))
    
    def _build_payload(self, img_bytes: bytes, model: str) -> dict:
        try:
            b64 = base64.b64encode(img_bytes).decode('utf-8')
            data_uri = f"data:image/png;base64,{b64}"
            system_prompt = (
                "Extract the text from the above document as if you were reading it naturally. Return the tables in html format. Return the equations in LaTeX representation. If there is an image in the document and image caption is not present, add a small description of the image inside the <img></img> tag; otherwise, add the image caption inside <img></img>. Watermarks should be wrapped in brackets. Ex: <watermark>OFFICIAL COPY</watermark>. Page numbers should be wrapped in brackets. Ex: <page_number>14</page_number> or <page_number>9/22</page_number>. Prefer using ☐ and ☑ for check boxes.!"
            )
            user_prompt = (
                "Преобразуй изображение документа, которое поступает тебе на вход в текст на РУССКОМ ЯЗЫКЕ. Тебе нужно выписать весь текст, каждый символ с самого верха документа и до самого низа. Учитывай даже функциональные символы, которые не явялются словами. Текст не оформляй, только разделяй на абзацы. Верни только текст без пояснений. Текст должен быть на русском языке. Если на изображении нет текста или текст не читаемый, ответьте 'Нет текста'. Убедитесь, что ваш ответ соответствует исходному тексту без дополнительных изменений."
            )
            return {
                "model": model,
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": user_prompt}
                    ]}
                ],
                "max_tokens": self._calc_max_tokens(img_bytes),
                "temperature": 0.0,
                "repetition_penalty": 1.2,
            }
        except Exception as e:
            logger.error(f"❌ Ошибка построения payload: {e}")
            return {
                "model": model or "unknown",
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "OCR assistant"}]},
                    {"role": "user", "content": [{"type": "text", "text": "Extract text."}]}
                ],
                "max_tokens": 4096,
                "temperature": 0.0,
            }

    # ------------------------------------------------------------------------
    # Управление сессией aiohttp
    # ------------------------------------------------------------------------

    def _reset_session_if_needed(self):
        """
        Безопасно сбрасывает _session_pool, если он привязан к другому loop.

        ВАЖНО: убрана прежняя ветка `create_task(...)` — она планировала задачу
        на loop, который либо закрыт, либо крутится в другом потоке, в результате
        задача никогда не выполнялась и сессия продолжала висеть с открытыми сокетами.
        Теперь мы:
          • если старый loop закрыт — просто сбрасываем ссылку (GC соберёт объекты);
          • если крутится в другом потоке — закрываем через run_coroutine_threadsafe;
          • если не крутится и не закрыт — кратко прогоняем run_until_complete.
        """
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if self._session_pool is None or self._session_loop is current_loop:
            return

        logger.debug("🔄 Session привязан к другому loop, пересоздаю...")
        old_pool = self._session_pool
        old_loop = self._session_loop

        # Сразу отвязываемся от старой сессии — даже если закрыть не удастся,
        # процессор больше не будет пытаться её использовать.
        self._session_pool = None
        self._session_loop = None

        if old_loop is None:
            return

        if old_loop.is_closed():
            logger.debug("Старый loop закрыт — просто сбрасываю ссылку на session")
            return

        if old_loop.is_running():
            # Старый loop крутится в другом потоке — закрываем thread-safe
            try:
                future = asyncio.run_coroutine_threadsafe(old_pool.close(), old_loop)
                future.result(timeout=5)
                logger.debug("Старая session закрыта через run_coroutine_threadsafe")
            except Exception as e:
                logger.debug(f"Не удалось закрыть старую session в другом потоке: {e}")
        else:
            # Старый loop не крутится и не закрыт — можно кратко прогнать
            try:
                old_loop.run_until_complete(
                    asyncio.wait_for(old_pool.close(), timeout=5)
                )
                logger.debug("Старая session закрыта через run_until_complete")
            except Exception as e:
                logger.debug(f"Не удалось закрыть старую session: {e}")

    @asynccontextmanager
    async def _get_session(self):
        if self._is_closed:
            raise RuntimeError("Processor is closed")
        self._reset_session_if_needed()
        current_loop = asyncio.get_running_loop()
        
        if self._session_pool is None:
            connector = TCPConnector(
                limit=MAX_CONCURRENT_SESSIONS,
                ttl_dns_cache=300,
                use_dns_cache=True,
                enable_cleanup_closed=True,
            )
            self._session_pool = aiohttp.ClientSession(connector=connector)
            self._session_loop = current_loop
            logger.debug("✅ Создан новый HTTP session")
            
        try:
            yield self._session_pool
        except Exception as e:
            logger.debug(f"Session error: {e}")
            if self._session_pool and not self._session_pool.closed:
                try:
                    await self._session_pool.close()
                except Exception:
                    pass
            self._session_pool = None
            self._session_loop = None
            raise

    # ------------------------------------------------------------------------
    # OCR через vLLM
    # ------------------------------------------------------------------------

    async def _ocr_async(self, session: aiohttp.ClientSession, img_bytes: bytes,
                         model: str, timeout: int, check_hallucination: bool = False,
                         page_idx: int = -1, pdf_path: str = "") -> str:
        img_hash = hashlib.sha256(img_bytes).hexdigest()
        cached = await self._get_cached_ocr(img_hash, model)
        if cached is not None:
            logger.debug(f"📦 [Стр {page_idx}] Использован кэш")
            return cached

        if self._is_page_blank(img_bytes):
            await self._set_cached_ocr(img_hash, model, "[BLANK_PAGE]")
            return "[BLANK_PAGE]"

        try:
            payload = self._build_payload(img_bytes, model)
            timeout_cfg = aiohttp.ClientTimeout(total=timeout, connect=30)
            async with session.post(f"{self.base_url}/chat/completions", json=payload, timeout=timeout_cfg) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    content = data["choices"][0]["message"]["content"]
                    lines = [line.strip() for line in content.splitlines() if line.strip()]
                    text_joined = " ".join(lines)

                    if check_hallucination:
                        if re.search(r'<(img|watermark|page_number)[^>]*>', text_joined, re.I):
                            logger.warning(f"⚠️ [Стр {page_idx}] Галлюцинация: теги")
                            return "[HALLUCINATION]"
                        
                        empty_phrases = [
                            "спасибо за внимание", "конец документа", "end of document",
                            "продолжение следует", "to be continued", "спасибо за просмотр",
                            "благодарю за внимание", "конец", "the end"
                        ]
                        if any(phrase in text_joined.lower() for phrase in empty_phrases):
                            logger.warning(f"⚠️ [Стр {page_idx}] Галлюцинация: пустая фраза")
                            return "[HALLUCINATION]"
                        
                        words = [w.lower() for w in re.findall(r'\w+', text_joined) if len(w) > 2][:150]
                        if len(words) > 15:
                            unique_ratio = len(set(words)) / len(words)
                            if unique_ratio < 0.25:
                                logger.warning(f"⚠️ [Стр {page_idx}] Галлюцинация: низкая уникальность")
                                return "[HALLUCINATION]"
                        
                        if len(lines) > 4:
                            for i in range(len(lines) - 3):
                                if lines[i] == lines[i+1] == lines[i+2] == lines[i+3]:
                                    logger.warning(f"⚠️ [Стр {page_idx}] Галлюцинация: 4 одинаковые строки")
                                    return "[HALLUCINATION]"
                            if len(set(lines)) < 5:
                                logger.warning(f"⚠️ [Стр {page_idx}] Галлюцинация: мало уникальных строк")
                                return "[HALLUCINATION]"

                    text = "\n".join(lines)
                    if len(text.strip()) < self.MIN_VALID_LENGTH:
                        logger.warning(f"⚠️ [Стр {page_idx}] Короткий текст")
                        return "__SHORT_TEXT__"

                    await self._set_cached_ocr(img_hash, model, text)
                    return text
                else:
                    error_text = await resp.text()
                    logger.error(f"❌ [Стр {page_idx}] Ошибка API {resp.status}: {error_text[:200]}")
                    return f"[ОШИБКА API: статус {resp.status}] {error_text[:300]}"
        except asyncio.TimeoutError:
            logger.error(f"⏱️ [Стр {page_idx}] Таймаут {timeout}с")
            return "__TIMEOUT__"
        except Exception as e:
            logger.error(f"💥 [Стр {page_idx}] Исключение: {e}")
            return f"[ОШИБКА: {str(e)[:80]}]"

    # ------------------------------------------------------------------------
    # Определение угла поворота
    # ------------------------------------------------------------------------

    def _run_tesseract_sync(self, img_bytes: bytes, psm: str = '6', extra_args: list = None) -> str:
        """
        Запускает Tesseract через Popen с ЖЁСТКИМ убийством группы процессов.

        Ключевое отличие от прежней версии:
          • был subprocess.run(..., timeout=15) — он посылает SIGTERM, который
            Tesseract на "плохом" изображении может проигнорировать, и процесс
            продолжает висеть;
          • теперь Popen + start_new_session=True + os.killpg(SIGKILL) — гарантированно
            убивает процесс и его потомков за ~0 секунд;
          • в finally также проверяем, что процесс не остался жив.
        """
        if not self.tesseract_available:
            return ""

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp.write(img_bytes)
            tmp_path = tmp.name

        proc = None
        try:
            cmd = [TESSERACT_BIN, tmp_path, 'stdout', '-l', 'rus+eng',
                   '--psm', psm, '--tessdata-dir', TESSERACT_DATA_DIR]
            if extra_args:
                cmd.extend(extra_args)

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,   # своя группа процессов — можно убить всю
            )

            try:
                stdout, _ = proc.communicate(timeout=15)
                return stdout
            except subprocess.TimeoutExpired:
                logger.warning(f"⏱️ Tesseract timeout (psm={psm}), убиваю группу процессов...")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
                return ""
        except Exception as e:
            logger.debug(f"Tesseract error: {e}")
            return ""
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                except Exception:
                    pass
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    async def _run_tesseract_async(self, img_bytes: bytes, psm: str = '6', extra_args: list = None) -> str:
        """
        Асинхронная обёртка с ЖЁСТКИМ таймаутом и выделенным пулом потоков.

        Раньше использовался run_in_executor(None, ...) — общий пул.
        Если Tesseract зависал, воркеры общего пула исчерпывались, и вместе с ними
        вставали ВСЕ run_in_executor в приложении (включая другие async-операции,
        если они полагались на default executor). Отсюда и "намертво зависает".

        Теперь:
          • собственный ThreadPoolExecutor (self._tesseract_executor, 4 воркера);
          • asyncio.wait_for(..., timeout=20) гарантирует, что корутина
            разблокируется максимум через 20 секунд, даже если поток завис.
        """
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            self._tesseract_executor,
            self._run_tesseract_sync,
            img_bytes, psm, extra_args,
        )
        try:
            return await asyncio.wait_for(future, timeout=20)
        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Tesseract asyncio timeout (psm={psm})")
            return ""

    def _count_russian_letters(self, text: str) -> int:
        return sum(1 for ch in text if 'а' <= ch <= 'я' or 'А' <= ch <= 'Я' or ch in 'ёЁ')

    def _count_unique_words(self, text: str) -> int:
        words = [w.lower() for w in re.findall(r'\w+', text) if len(w) > 2]
        return len(set(words))

    async def _score_angle_tesseract(self, base_img_bytes: bytes, angle: int) -> Tuple[int, int]:
        rotated = self._rotate_image_bytes(base_img_bytes, angle)
        resized = self._resize_image(rotated, max_size=600, enhance_for_ocr=False)
        # Пробуем русский+английский для более точного определения
        text = await self._run_tesseract_async(resized, psm='6')
        # Если результат пустой — пробуем только английский
        if not text.strip():
            text = await self._run_tesseract_async(resized, psm='6', extra_args=['-l', 'eng'])
        # Явное освобождение памяти
        del rotated, resized
        return self._count_russian_letters(text), self._count_unique_words(text)

    async def _get_rotation_angle(self, doc: fitz.Document, pdf_path: str,
                             page_idx: int, dpi: float, max_size: int) -> int:
        """
        Гибридное определение угла поворота:
        1. Проекционный анализ → группа (0/180) или (90/270)
        2. Tesseract для 2 кандидатов внутри группы
        3. VLM арбитраж если Tesseract не уверен
        """
        cache_key_mem = f"{pdf_path}_{page_idx}"
        if cache_key_mem in self.rotation_cache_mem:
            return self.rotation_cache_mem[cache_key_mem]

        angle_db = await self._get_cached_angle(pdf_path, page_idx)
        if angle_db is not None:
            self.rotation_cache_mem[cache_key_mem] = angle_db
            return angle_db

        # 🔥 ИСПРАВЛЕНО: было asyncio.to_thread(self._render_page, doc, ...)
        # Теперь рендер идёт через выделенный односоставный fitz-executor.
        try:
            base_img_bytes = await self._render_page_async(doc, page_idx, max(dpi, 1.0))
        except Exception as e:
            logger.warning(f"⚠️ Ошибка рендера стр {page_idx}: {e}")
            return 0

        if not base_img_bytes:
            return 0

        if self._is_page_blank(base_img_bytes):
            self.rotation_cache_mem[cache_key_mem] = 0
            await self._set_cached_angle(pdf_path, page_idx, 0)
            del base_img_bytes
            return 0

        # ===== ШАГ 1: Проекционный анализ =====
        try:
            proj_scores = self._get_projection_scores(base_img_bytes)
        except Exception as e:
            logger.warning(f"⚠️ Ошибка проекционного анализа стр {page_idx}: {e}")
            proj_scores = {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}

        score_0_180 = proj_scores[0] + proj_scores[180]
        score_90_270 = proj_scores[90] + proj_scores[270]

        if score_0_180 >= score_90_270:
            candidates = [0, 180]
            group_name = "книжная (0/180)"
        else:
            candidates = [90, 270]
            group_name = "альбомная (90/270)"

        logger.debug(f"📊 Стр {page_idx}: группа {group_name}, "
                     f"scores 0/180={score_0_180:.1f}, 90/270={score_90_270:.1f}")

        # ===== ШАГ 2: Tesseract для 2 кандидатов =====
        if not self.tesseract_available:
            best_angle = candidates[0]
            logger.info(f"✅ Страница {page_idx}: Tesseract недоступен, "
                        f"используем проекцию → {best_angle}°")
            self.rotation_cache_mem[cache_key_mem] = best_angle
            await self._set_cached_angle(pdf_path, page_idx, best_angle)
            del base_img_bytes
            return best_angle

        try:
            tasks = [self._score_angle_tesseract(base_img_bytes, angle)
                     for angle in candidates]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            best_angle = candidates[0]
            best_tess_score = -1
            scores_log = []
            for angle, res in zip(candidates, results):
                if isinstance(res, Exception):
                    logger.warning(f"Tesseract ошибка для угла {angle}: {res}")
                    continue
                ru, uniq = res
                score = ru * 2 + uniq * 10
                scores_log.append(f"{angle}°:{score}")
                if score > best_tess_score:
                    best_tess_score = score
                    best_angle = angle

            logger.debug(f"🔠 Стр {page_idx} Tesseract scores: {scores_log}")

            # ===== ШАГ 3: VLM арбитраж =====
            if best_tess_score < 20:
                logger.info(f"   ⚠️ Стр {page_idx}: низкий Tesseract score "
                            f"({best_tess_score}), VLM арбитраж...")
                best_angle = await self._vlm_arbitrate_angle(base_img_bytes, candidates)
            else:
                logger.info(f"✅ Страница {page_idx}: выбран угол {best_angle}° "
                            f"(score={best_tess_score})")
        except Exception as e:
            logger.error(f"❌ Ошибка Tesseract для стр {page_idx}: {e}")
            best_angle = candidates[0]

        self.rotation_cache_mem[cache_key_mem] = best_angle
        await self._set_cached_angle(pdf_path, page_idx, best_angle)
        del base_img_bytes
        return best_angle

    async def _get_rotation_angle_for_image(self, img_bytes: bytes) -> int:
        if not self.tesseract_available or self._is_page_blank(img_bytes):
            return 0
        candidates = [0, 90, 180, 270]
        tasks = [self._score_angle_tesseract(img_bytes, angle) for angle in candidates]
        
        # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: return_exceptions=True
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        best_angle = 0
        best_score = -1
        for angle, res in zip(candidates, results):
            if isinstance(res, Exception):
                continue
            ru, uniq = res
            score = ru * 2 + uniq * 10
            if score > best_score:
                best_score = score
                best_angle = angle
        return best_angle if best_score >= 10 else 0

    # ------------------------------------------------------------------------
    # Публичный метод обработки PDF
    # ------------------------------------------------------------------------

    async def process_pdf_async(self, pdf_path: str, max_pages: int = 10, max_concurrent: int = 3,
                            model_name: str = None, dpi: float = 1.5, max_size: int = 768,
                            check_rotation: bool = True, check_hallucination: bool = False,
                            use_fast_extraction: bool = True,
                            progress_callback: Optional[Callable] = None,
                            file_timeout: int = None) -> Tuple[str, Dict]:
        logger.info(f"🚀 Обработка PDF: {os.path.basename(pdf_path)}")

        if self._is_closed:
            return "ERROR: Processor is closed", {}

        if not model_name:
            model_name = self.get_current_model()
            if not model_name:
                return "ERROR: Model not loaded", {}

        doc = None
        try:
            doc = fitz.open(pdf_path)
            page_count = len(doc)

            pages_to_check = min(page_count, 3)
            has_embedded = any(len(doc[i].get_text().strip()) > 500 for i in range(pages_to_check))
            likely_scanned = not has_embedded or any(len(doc[i].get_text().strip()) < 50 for i in range(pages_to_check))

            if use_fast_extraction and has_embedded and not likely_scanned:
                actual_pages = min(page_count, max_pages)
                full_text_parts = [doc[i].get_text() for i in range(actual_pages)]
                stats = {
                    'processed_pages': actual_pages,
                    'successful_pages': actual_pages,
                    'failed_pages': 0,
                    'total_text_length': sum(len(p) for p in full_text_parts),
                    'mode': 'embedded_fast'
                }
                return "\n\n--- NEXT PAGE ---\n\n".join(full_text_parts), stats

            actual_total = min(page_count, max_pages)
            if actual_total == 0:
                return "", {'processed_pages': 0, 'successful_pages': 0, 'total_text_length': 0, 'mode': 'ocr'}

            start_time = asyncio.get_running_loop().time()
            semaphore = asyncio.Semaphore(max_concurrent)
            base_timeout = self.timeout_per_page

            rotation_angles = {}
            if check_rotation:
                logger.info(f"🔍 Определение углов для {actual_total} страниц...")
                for batch_start in range(0, actual_total, BATCH_SIZE):
                    batch_end = min(batch_start + BATCH_SIZE, actual_total)
                    batch_tasks = [
                        self._get_rotation_angle(doc, pdf_path, i, dpi, max_size)
                        for i in range(batch_start, batch_end)
                    ]
                    batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
                    for i, angle in zip(range(batch_start, batch_end), batch_results):
                        rotation_angles[i] = angle if not isinstance(angle, Exception) else 0
                    logger.info(f"   ✅ Определены углы {batch_end}/{actual_total}")
                    if batch_end % 20 == 0:
                        self._log_memory_usage(f"Определение углов {batch_end}/{actual_total}")

            async with self._get_session() as session:
                async def process_page(page_idx: int) -> Tuple[int, str]:
                    async with semaphore:
                        if file_timeout and (asyncio.get_running_loop().time() - start_time) > file_timeout:
                            return (page_idx, f"[ОШИБКА: таймаут файла ({file_timeout}с)]")

                        auto_angle = rotation_angles.get(page_idx, 0) if check_rotation else 0

                        if auto_angle in (0, 180):
                            paired = 180 if auto_angle == 0 else 0
                            other_group = [90, 270]
                        else:
                            paired = 270 if auto_angle == 90 else 90
                            other_group = [0, 180]

                        angles_to_try = [auto_angle, paired] + other_group
                        best_text = None
                        best_result_type = "none"
                        tried_angles = []

                        for cur_angle in angles_to_try:
                            if file_timeout and (asyncio.get_running_loop().time() - start_time) > file_timeout:
                                return (page_idx, f"[ОШИБКА: таймаут файла ({file_timeout}с)]")
                            if best_result_type == "success":
                                break

                            try:
                                tried_angles.append(cur_angle)

                                # 🔥 ИСПРАВЛЕНО: было asyncio.to_thread(self._render_page, ...)
                                base_img = await self._render_page_async(doc, page_idx, dpi)
                                if not base_img:
                                    continue

                                img_bytes = self._rotate_image_bytes(base_img, cur_angle)
                                img_bytes = self._resize_image(img_bytes, max_size, enhance_for_ocr=True)

                                text = await self._ocr_async(
                                    session, img_bytes, model_name,
                                    base_timeout + 10, check_hallucination,
                                    page_idx=page_idx, pdf_path=pdf_path
                                )
                                del base_img, img_bytes

                                if text == "[BLANK_PAGE]":
                                    logger.info(f"✅ Страница {page_idx}: пустая")
                                    return (page_idx, "")

                                if text not in ("__TIMEOUT__", "__SHORT_TEXT__", "[HALLUCINATION]"):
                                    logger.info(f"✅ Страница {page_idx}: успешно с углом {cur_angle}°")
                                    return (page_idx, text)

                                if text == "__TIMEOUT__":
                                    if best_result_type != "hallucination":
                                        best_text = text
                                        best_result_type = "timeout"
                                elif text == "[HALLUCINATION]":
                                    best_text = text
                                    best_result_type = "hallucination"
                                    logger.warning(f"⚠️ Стр {page_idx}: галлюцинация "
                                                   f"при угле {cur_angle}°, пробуем следующий")
                                elif text == "__SHORT_TEXT__":
                                    if best_text is None:
                                        best_text = text
                                        best_result_type = "short"
                            except asyncio.TimeoutError:
                                logger.warning(f"⏱️ Стр {page_idx}: таймаут при угле {cur_angle}°")
                                if best_text is None:
                                    best_text = "__TIMEOUT__"
                                    best_result_type = "timeout"
                            except Exception as e:
                                logger.warning(f"⚠️ Стр {page_idx} угол {cur_angle}°: {e}")
                                continue

                        logger.warning(f"❌ Стр {page_idx}: все углы {tried_angles} "
                                       f"провалились (тип: {best_result_type})")
                        return (page_idx, best_text if best_text else "[ОШИБКА]")

                tasks = [process_page(i) for i in range(actual_total)]
                page_results = []
                for coro in asyncio.as_completed(tasks):
                    idx, txt = await coro
                    page_results.append((idx, txt))
                    if progress_callback:
                        progress_callback(idx, actual_total)

            page_results.sort(key=lambda x: x[0])
            full_text = "\n\n--- NEXT PAGE ---\n\n".join(txt for _, txt in page_results)
            successful = sum(
                1 for _, txt in page_results
                if txt and not txt.startswith("[ОШИБКА")
                and txt not in ("__TIMEOUT__", "__SHORT_TEXT__")
            )
            stats = {
                'processed_pages': actual_total,
                'successful_pages': successful,
                'failed_pages': actual_total - successful,
                'total_text_length': len(full_text),
                'mode': 'ocr'
            }
            return full_text, stats

        except Exception as e:
            logger.error(f"Критическая ошибка: {e}")
            return f"CRITICAL ERROR: {e}", {}

        finally:
            if doc:
                # 🔥 КРИТИЧНО: перед doc.close() дожидаемся, пока в fitz-executor
                # не останется задач. Иначе doc.close() может гоняться с ещё
                # выполняющимся рендером — это либо крэш, либо зависание.
                # submit(lambda: None) в single-worker executor = барьер:
                # завершится только после всех предыдущих задач.
                try:
                    self._fitz_executor.submit(lambda: None).result(timeout=15)
                except Exception as e:
                    logger.warning(f"Drain fitz executor: {e}")
                try:
                    doc.close()
                except Exception as e:
                    logger.warning(f"doc.close(): {e}")

    async def _vlm_arbitrate_angle(self, base_img_bytes: bytes, candidates: List[int]) -> int:
        model_name = self.get_current_model()
        if not model_name:
            return candidates[0]

        try:
            async with self._get_session() as session:
                results = {}
                for angle in candidates:
                    rotated = self._rotate_image_bytes(base_img_bytes, angle)
                    resized = self._resize_image(rotated, enhance_for_ocr=True)

                    text = await self._ocr_async(
                        session, resized, model_name,
                        timeout=self.timeout_per_page,
                        check_hallucination=False
                    )

                    if text and text not in ("[BLANK_PAGE]", "__SHORT_TEXT__", "__TIMEOUT__"):
                        import re
                        words = re.findall(r'\w+', text.lower())
                        unique_ratio = len(set(words)) / len(words) if words else 0
                        ru_letters = self._count_russian_letters(text)
                        quality = len(text) * unique_ratio * (1 + ru_letters / 100)
                        results[angle] = quality
                        logger.debug(f"   🤖 VLM для {angle}°: score={quality:.1f}")
                    else:
                        results[angle] = 0

                    del rotated, resized

                best_angle = max(results.keys(), key=lambda a: results[a])
                logger.info(f"   🤖 VLM арбитраж: выбран {best_angle}°")
                return best_angle
        except Exception as e:
            logger.warning(f"   ⚠️ VLM fallback ошибка: {e}")
            return candidates[0]
    # ------------------------------------------------------------------------
    # Обработка изображений
    # ------------------------------------------------------------------------

    def process_images_from_folder(self, folder_path: str, max_images: Optional[int] = None,
                                   check_hallucination: bool = True) -> Dict:
        model_name = self.get_current_model()
        if not model_name:
            return {"error": "Model not loaded"}
        folder = Path(folder_path)
        if not folder.exists():
            return {"error": f"Папка {folder_path} не существует"}
        supported = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
        image_files = sorted([f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in supported])
        if max_images:
            image_files = image_files[:max_images]

        results = {}
        successful = 0
        
        async def process_all():
            nonlocal successful
            # ИСПРАВЛЕНО: используем self._get_session() вместо aiohttp.ClientSession()
            async with self._get_session() as session:
                for img_path in image_files:
                    try:
                        with open(img_path, "rb") as f:
                            img_bytes = f.read()
                        
                        angle = await self._get_rotation_angle_for_image(img_bytes)
                        if angle != 0:
                            logger.info(f"🔄 Поворот {img_path.name} на {angle}°")
                            img_bytes = self._rotate_image_bytes(img_bytes, angle)
                        
                        img_bytes = self._resize_image(img_bytes)
                        
                        text = await self._ocr_async(
                            session,  # <-- переиспользуемый session
                            img_bytes, model_name,
                            self.timeout_per_page, check_hallucination
                        )
                        
                        del img_bytes
                        
                        if text and len(text.strip()) >= self.MIN_VALID_LENGTH and not text.startswith("[ОШИБКА"):
                            results[str(img_path)] = {"success": True, "text": text, "length": len(text)}
                            successful += 1
                        else:
                            results[str(img_path)] = {"success": False, "error": text or "Empty"}
                    except Exception as e:
                        logger.error(f"Ошибка {img_path}: {e}")
                        results[str(img_path)] = {"success": False, "error": str(e)}
                    
                    if len(results) % 10 == 0:
                        self._log_memory_usage(f"Обработка изображений {len(results)}/{len(image_files)}")
        
        try:
            asyncio.run(process_all())
        except Exception as e:
            logger.error(f"Ошибка batch обработки: {e}")
            
        results["_summary"] = {
            "total_images": len(image_files),
            "successful": successful,
            "failed": len(image_files) - successful
        }
        return results

    # ------------------------------------------------------------------------
    # Закрытие ресурсов
    # ------------------------------------------------------------------------

    async def close(self):
        if self._is_closed:
            return
        logger.info("🔒 Закрытие ресурсов процессора...")

        # 1) Tesseract — не ждём зависших задач, процесс уже убит SIGKILL.
        if getattr(self, '_tesseract_executor', None) is not None:
            try:
                self._tesseract_executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.warning(f"Ошибка остановки tesseract executor: {e}")
            self._tesseract_executor = None

        # 2) SQLite — ждём, чтобы не потерять последние записи в кэш.
        if getattr(self, '_sqlite_executor', None) is not None:
            try:
                self._sqlite_executor.shutdown(wait=True)
            except Exception as e:
                logger.warning(f"Ошибка остановки sqlite executor: {e}")
            self._sqlite_executor = None

        # 3) Fitz — не ждём, doc уже закрыт внутри process_pdf_async.
        if getattr(self, '_fitz_executor', None) is not None:
            try:
                self._fitz_executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.warning(f"Ошибка остановки fitz executor: {e}")
            self._fitz_executor = None

        # 4) aiohttp session.
        if self._session_pool is not None and not self._session_pool.closed:
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None

            if current_loop is self._session_loop:
                try:
                    await asyncio.wait_for(self._session_pool.close(), timeout=10)
                except asyncio.TimeoutError:
                    logger.warning("⏱️ Timeout при закрытии session")
                except Exception as e:
                    logger.warning(f"Ошибка закрытия session: {e}")
            elif self._session_loop is not None and not self._session_loop.is_closed():
                try:
                    if self._session_loop.is_running():
                        future = asyncio.run_coroutine_threadsafe(
                            self._session_pool.close(), self._session_loop
                        )
                        future.result(timeout=5)
                    else:
                        self._session_loop.run_until_complete(
                            asyncio.wait_for(self._session_pool.close(), timeout=5)
                        )
                except Exception as e:
                    logger.warning(f"Не удалось закрыть session из другого loop: {e}")
            else:
                logger.warning("Loop закрыт — session будет утилизирован GC")

        self._session_pool = None
        self._session_loop = None
        self.rotation_cache_mem.clear()
        self.blank_page_cache.clear()
        self._is_closed = True
        logger.info("✅ Все ресурсы освобождены")
        self._log_memory_usage("После закрытия")

    def __del__(self):
        if not self._is_closed and self._session_pool:
            logger.warning("⚠️ Processor не был явно закрыт, возможна утечка session")
            self._session_pool = None
            self._session_loop = None

    def extract_text_from_pdf(self, pdf_path: str, max_pages: int = 10) -> Tuple[str, Dict]:
        try:
            return asyncio.run(self.process_pdf_async(pdf_path, max_pages))
        except Exception as e:
            logger.error(f"Ошибка extract_text_from_pdf: {e}")
            return f"CRITICAL ERROR: {e}", {}

