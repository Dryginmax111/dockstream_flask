# plugins/gigachat.py
"""
Извлечение сущностей через GigaChat API.

Модуль предоставляет:
  - выбор модели из /v1/models с fallback-списком;
  - автоматический конфиг под модель (MODEL_CONFIGS);
  - устойчивую к 429/truncated/таймаутам обработку через фоновый поток;
  - лёгкий, не мешающий UI экран прогресса (st.fragment).
"""

import streamlit as st
import os
import time
import json
from json import JSONDecoder as _JSONDecoder 
import io
import traceback
import threading
import warnings
from pathlib import Path
from typing import Optional, Callable
import re
import pandas as pd
import requests

warnings.filterwarnings("ignore")

from .ui_utils import log
from .data import get_feather_files, load_feather
from .templates import load_templates, generate_prompt_from_template
from .config import OUTPUT_DIR, title_name


# ================================================================
# КОНСТАНТЫ И КОНФИГУРАЦИЯ API
# ================================================================
GIGACHAT_API_URL = os.environ.get(
    "GIGACHAT_API_URL", "https://gigachat.devices.sberbank.ru/api/v1"
)
GIGACHAT_API_TOKEN = os.environ.get("JPY_API_TOKEN", "")
GIGACHAT_MODEL = os.environ.get("GIGACHAT_MODEL", "GigaChat-2")

DEFAULT_RATE_LIMIT_DELAY = 1.5

# Колонки, которые не показываем в предпросмотре (полный текст документов)
HEAVY_COLS = {"content", "raw", "text", "full_text", "fulltext", "ocr_text"}


# ================================================================
# СПИСОК МОДЕЛЕЙ И ДЕФОЛТНЫЕ КОНФИГИ
# ================================================================
DEFAULT_CHAT_MODEL = "GigaChat-2"

FALLBACK_CHAT_MODELS = [
    {"id": "GigaChat", "owned_by": "salutedevices"},
    {"id": "GigaChat-2", "owned_by": "salutedevices"},
    {"id": "GigaChat-2-Max", "owned_by": "salutedevices"},
    {"id": "GigaChat-3-Pro", "owned_by": "salutedevices"},
    {"id": "GigaChat-3-Ultra", "owned_by": "salutedevices"},
    {"id": "GigaChat-Max", "owned_by": "salutedevices"},
    {"id": "GigaChat-Pro", "owned_by": "salutedevices"},
    {"id": "Qwen3.5-397b", "owned_by": "salutedevices"},
    {"id": "glm-5.2", "owned_by": "salutedevices"},
]

DEFAULT_MAX_TOKENS = {
    "GigaChat": 1500,
    "GigaChat-2": 2000,
    "GigaChat-2-Max": 4000,
    "GigaChat-Max": 4000,
    "GigaChat-Pro": 3000,
    "GigaChat-3-Pro": 4000,
    "GigaChat-3-Ultra": 4000,
    "Qwen3.5-397b": 8000,
    "glm-5.2": 4000,
}

MODEL_CONFIGS = {
    "GigaChat": {
        "max_tokens": 1500,
        "max_tokens_retry": 3000,
        "temperature": 0.0,
        "rate_limit_delay": 2.0,
        "max_retries": 3,
        "timeout": 30,
        "max_input_chars": 15000,
        "description": "Базовая модель, ограниченный контекст",
    },
    "GigaChat-2": {
        "max_tokens": 2000,
        "max_tokens_retry": 4000,
        "temperature": 0.0,
        "rate_limit_delay": 1.5,
        "max_retries": 3,
        "timeout": 30,
        "max_input_chars": 30000,
        "description": "Универсальная, хороший баланс",
    },
    "GigaChat-2-Max": {
        "max_tokens": 4000,
        "max_tokens_retry": 8000,
        "temperature": 0.0,
        "rate_limit_delay": 2.0,
        "max_retries": 3,
        "timeout": 45,
        "max_input_chars": 60000,
        "description": "Увеличенный контекст и лимит вывода",
    },
    "GigaChat-Max": {
        "max_tokens": 4000,
        "max_tokens_retry": 8000,
        "temperature": 0.0,
        "rate_limit_delay": 2.0,
        "max_retries": 3,
        "timeout": 45,
        "max_input_chars": 60000,
        "description": "Max предыдущего поколения",
    },
    "GigaChat-Pro": {
        "max_tokens": 3000,
        "max_tokens_retry": 6000,
        "temperature": 0.0,
        "rate_limit_delay": 2.0,
        "max_retries": 3,
        "timeout": 45,
        "max_input_chars": 50000,
        "description": "Pro предыдущего поколения",
    },
    "GigaChat-3-Pro": {
        "max_tokens": 4000,
        "max_tokens_retry": 8000,
        "temperature": 0.0,
        "rate_limit_delay": 2.5,
        "max_retries": 3,
        "timeout": 60,
        "max_input_chars": 100000,
        "description": "Продвинутая, сложные инструкции",
    },
    "GigaChat-3-Ultra": {
        "max_tokens": 4000,
        "max_tokens_retry": 8000,
        "temperature": 0.0,
        "rate_limit_delay": 3.0,
        "max_retries": 2,
        "timeout": 90,
        "max_input_chars": 120000,
        "description": "Максимум качества, дороже в retry",
    },
    "Qwen3.5-397b": {
        "max_tokens": 8000,
        "max_tokens_retry": 16000,
        "temperature": 0.0,
        "rate_limit_delay": 2.0,
        "max_retries": 3,
        "timeout": 90,
        "max_input_chars": 100000,
        "description": "Qwen 397B, многоязычные документы (retry на truncated)",
    },
    "glm-5.2": {
        "max_tokens": 4000,
        "max_tokens_retry": 8000,
        "temperature": 0.0,
        "rate_limit_delay": 2.0,
        "max_retries": 3,
        "timeout": 60,
        "max_input_chars": 100000,
        "description": "GLM 5.2, структурное извлечение",
    },
}


def get_max_tokens(model_id: str) -> int:
    """Базовый лимит ответа для модели (без учёта retry)."""
    return DEFAULT_MAX_TOKENS.get(model_id, 2000)


def get_model_config(model_id: str) -> dict:
    """Рекомендуемый конфиг: значения из MODEL_CONFIGS + fallback."""
    base = {
        "max_tokens": get_max_tokens(model_id),
        "max_tokens_retry": get_max_tokens(model_id) * 2,
        "temperature": 0.0,
        "rate_limit_delay": DEFAULT_RATE_LIMIT_DELAY,
        "max_retries": 3,
        "timeout": 30,
        "max_input_chars": 30000,
        "description": "",
    }
    if model_id in MODEL_CONFIGS:
        base.update(MODEL_CONFIGS[model_id])
    return base


# ================================================================
# ЗАГОЛОВКИ И СПИСОК МОДЕЛЕЙ
# ================================================================
def _build_headers() -> dict:
    """Заголовки на каждый запрос: свежий токен из env."""
    token = os.environ.get("JPY_API_TOKEN", "") or GIGACHAT_API_TOKEN
    if not token:
        raise RuntimeError("JPY_API_TOKEN не задан в переменных окружения")
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


@st.cache_data(ttl=300, show_spinner=False)
def fetch_available_models(token: str) -> list:
    """
    Chat-модели из /v1/models. Токен в аргументе — чтобы кэш
    инвалидировался при его смене. При любой ошибке → [].
    """
    if not token:
        return []
    try:
        r = requests.get(
            f"{GIGACHAT_API_URL}/models",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            timeout=10,
        )
        if r.status_code != 200:
            return []
        items = (r.json().get("data") or [])
        return [
            {"id": m["id"], "owned_by": m.get("owned_by", "")}
            for m in items
            if m.get("type") == "chat"
        ]
    except Exception:
        return []


# ================================================================
# ЦЕНЗУРА ТЕКСТА
# ================================================================
class TextFileHandler:
    """Обрезка + цензура + нормализация пробелов."""

    _CENSOR_WORDS = [
        "специфика", "договор", "конфиденциальн", "внутренн",
        "украин", "бпла", "сво", "крым", "курск", "росси",
        "коррупц", "новак", "миллер",
    ]

    # \b — граница слова слева; \w* — окончания справа.
    # Не ломает "приговор", "GUIDE", "CIRCLE".
    _CENSOR_RE = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in _CENSOR_WORDS) + r")\w*",
        flags=re.IGNORECASE | re.UNICODE,
    )

    def process_text(self, text, max_length: int = 30000) -> str:
        if not text or not isinstance(text, str):
            return ""
        text = text[:max_length]
        text = self._CENSOR_RE.sub("****", text)
        return " ".join(text.split())


_CENSOR_HANDLER = TextFileHandler()


# ================================================================
# ВЫЗОВ API
# ================================================================
def call_gigachat_api_single(
    text: str,
    template: dict,
    model_id: str = DEFAULT_CHAT_MODEL,
    max_tokens: int = None,
    temperature: float = 0.0,
    timeout: int = 30,
    max_input_chars: int = 30000,
) -> dict:
    """Один запрос к GigaChat API. Возвращает dict-результат."""
    if max_tokens is None:
        max_tokens = get_max_tokens(model_id)

    try:
        prompt = generate_prompt_from_template(template)
        censored_text = _CENSOR_HANDLER.process_text(text, max_length=max_input_chars)

        # Список полей в snake_case, разделённый запятыми — для явной инструкции
        template_fields = list(template.get("fields", {}).keys())
        # Нормализуем для показа (те же правила, что в _normalize_field_key)
        normalized_fields = [
            re.sub(r"[^\w]", "", re.sub(r"[\s\-]+", "_", f.strip().lower()))
            for f in template_fields
        ]
        fields_inline = ", ".join(f'"{f}"' for f in normalized_fields)
        n_fields = len(normalized_fields)

        format_lock = (
            "ФОРМАТ ОТВЕТА — ЖЁСТКОЕ ТРЕБОВАНИЕ:\n"
            "Верни ТОЛЬКО JSON-массив. Без пояснений. Без ```json. Без обёрток.\n"
            "\n"
            f"Каждый элемент массива — объект РОВНО с этими {n_fields} ключами:\n"
            f"{fields_inline}\n"
            "\n"
            "Все ключи — строки в snake_case (нижний регистр, подчёркивания), "
            "как показано выше. НЕ переводи ключи, НЕ добавляй пробелы, "
            "НЕ меняй регистр.\n"
            "\n"
            "ЗАПРЕЩЕНО:\n"
            "— Возвращать массив строк вида [\"текст1\", \"текст2\"].\n"
            "— Оборачивать ответ в ключи entities, items, data, results, rows.\n"
            "— Сокращать до 1–2 «примеров». Верни ВСЕ строки документа.\n"
            "— Оставлять какой-либо ключ пустым (пиши \"\" если данных нет).\n"
            "\n"
            "Пример ПРАВИЛЬНОГО ответа с 2 сущностями "
            "(ключи — из вашего шаблона):\n"
            "[\n"
            f"  {{{fields_inline.replace(chr(34), chr(34))}}},\n"
            f"  {{{fields_inline.replace(chr(34), chr(34))}}}\n"
            "]\n"
            "\n"
            "Если в документе N строк таблицы — верни N объектов массива. "
            "Если данных нет — верни [].\n"
        )
        full_prompt = (
            f"{prompt}\n\n"
            f"{format_lock}\n\n"
            f"Спецификация на разработку для анализа:\n\n{censored_text}"
        )

        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": full_prompt}],
            "n": 1,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 0.1,
        }

        response = requests.post(
            url=f"{GIGACHAT_API_URL}/chat/completions",
            headers=_build_headers(),
            json=payload,
            timeout=timeout,
        )

        # --- HTTP-уровень ---
        if response.status_code != 200:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "")

            # 1. НОВАЯ ПРОВЕРКА: срабатывание фильтра безопасности
            if finish_reason == "blacklist":
                return {
                    "success": False,
                    "status": "content_filter",
                    "error": "Запрос заблокирован контент-фильтром GigaChat (blacklist)",
                    "entities": [],
                    "raw_content": content[:500],
                }

            # 2. Существующая проверка: нехватка токенов
            if finish_reason == "length":
                return {
                    "success": False,
                    "status": "truncated",
                    "error": f"max_tokens exhausted ({max_tokens})",
                    "entities": [],
                }
            
            status = f"http_{response.status_code}"
            retry_after = None
            if response.status_code == 429:
                status = "rate_limited"
                ra = response.headers.get("Retry-After", "")
                try:
                    retry_after = float(ra) if ra else None
                except ValueError:
                    retry_after = None
            return {
                "success": False,
                "status": status,
                "error": f"HTTP {response.status_code}: {response.text[:200]}",
                "entities": [],
                "retry_after": retry_after,
            }

        # --- JSON-парсинг ответа ---
        try:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "")

            if finish_reason == "length":
                return {
                    "success": False,
                    "status": "truncated",
                    "error": f"max_tokens exhausted ({max_tokens})",
                    "entities": [],
                }

            entities = extract_json_from_text(content)

            # Отличаем "пустой массив" от "нет JSON вообще"
            norm = content.strip()
            if norm.startswith("```"):
                norm = re.sub(r"^```\w*\s*\n?", "", norm)
                norm = re.sub(r"\n?```\s*$", "", norm)
            norm = norm.strip()
            has_json_shape = (
                (norm.startswith("[") and norm.endswith("]"))
                or (norm.startswith("{") and norm.endswith("}"))
            )

            if entities:
                return {
                    "success": True,
                    "status": "success",
                    "error": "",
                    "entities": entities,
                    "raw_content": content[:500],
                }
            if has_json_shape:
                # Модель ответила корректным пустым JSON — это не ошибка
                return {
                    "success": True,
                    "status": "no_entities",
                    "error": "Model returned empty JSON (no entities found)",
                    "entities": [],
                    "raw_content": content[:500],
                }
            return {
                "success": False,
                "status": "no_json",
                "error": "JSON not found in response",
                "entities": [],
                "raw_content": content[:500],
            }
        except json.JSONDecodeError as e:
            return {
                "success": False,
                "status": "json_error",
                "error": f"Invalid JSON response: {e}",
                "entities": [],
            }
        except KeyError as e:
            return {
                "success": False,
                "status": "format_error",
                "error": f"Unexpected response format: {e}",
                "entities": [],
            }
        except Exception as e:
            return {
                "success": False,
                "status": "parse_error",
                "error": f"Error parsing response: {e}",
                "entities": [],
            }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "status": "timeout",
            "error": f"Request timeout after {timeout}s",
            "entities": [],
        }
    except requests.exceptions.ConnectionError as e:
        return {
            "success": False,
            "status": "connection_error",
            "error": f"Connection error: {e}",
            "entities": [],
        }
    except Exception as e:
        return {
            "success": False,
            "status": "exception",
            "error": f"Unexpected error: {e}",
            "entities": [],
        }


# ================================================================
# ПАРСИНГ JSON ИЗ ОТВЕТА
# ================================================================
_DECODER = _JSONDecoder()


def extract_json_from_text(text: str) -> list:
    """
    Извлекает JSON из ответа модели.

    Правильный приоритет:
      1) Попытка распарсить ВЕСЬ текст как один JSON.
      2) Если не вышло — найти первый { или [ и распарсить оттуда
         через JSONDecoder.raw_decode (он корректно учитывает вложенность).
      3) Если не вышло — повторить с заменой одинарных кавычек на двойные.

    НЕ использует find("[") / rfind("]") наивно — это ломается на
    объектах с вложенными массивами (например, {"стороны": ["...", "..."]}).
    """
    if not text:
        return []

    # Снимаем markdown-обёртку ```json ... ```
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```\w*\s*\n?", "", stripped)
        stripped = re.sub(r"\n?```\s*$", "", stripped)
        stripped = stripped.strip()

    # ------------------------------------------------------------------
    # 1) Пробуем весь текст как один JSON
    # ------------------------------------------------------------------
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 2) Ищем первый валидный JSON от первого «{» или «[»
    # ------------------------------------------------------------------
    start_positions = []
    for ch in ("{", "["):
        idx = stripped.find(ch)
        if idx != -1:
            start_positions.append((idx, ch))
    start_positions.sort()  # ближайший к началу — первым

    for pos, _ch in start_positions:
        try:
            parsed, _end = _DECODER.raw_decode(stripped[pos:])
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            continue

    # ------------------------------------------------------------------
    # 3) Fallback: чиним одинарные кавычки и пробуем снова
    # ------------------------------------------------------------------
    fixed = stripped.replace("'", '"').replace('\\"', '"')
    for pos, _ch in start_positions:
        try:
            parsed, _end = _DECODER.raw_decode(fixed[pos:])
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            continue

    return []

def _normalize_field_key(key) -> str:
    """
    Нормализует имя поля для сопоставления:
    lower → пробелы/дефисы в _ → удаление спецсимволов.

    'Номер договора' → 'номер_договора'
    'Contract-Number' → 'contract_number'
    'дата_заключения' → 'дата_заключения'
    """
    if not isinstance(key, str):
        return ""
    key = key.strip().lower()
    key = re.sub(r"[\s\-]+", "_", key)
    key = re.sub(r"[^\w]", "", key, flags=re.UNICODE)
    return key


_ENTITY_WRAPPERS = (
    "entities", "entity", "items", "item",
    "data", "results", "result", "rows", "row",
    "records", "record", "objects", "list",
)


def _unwrap_entity(entity, max_depth: int = 5):
    """
    Разворачивает обёртки {"entities": [...]}, {"data": {"entities": [...]}} и т.д.
    Возвращает либо dict (плоская сущность), либо list (вложенный массив), либо исходное.
    Пустые списки НЕ разворачивает — иначе теряем данные.
    """
    for _ in range(max_depth):
        if not isinstance(entity, dict):
            return entity
        # Ищем только НЕПУСТЫЕ list внутри обёрток
        unwrapped = None
        for wrapper in _ENTITY_WRAPPERS:
            if wrapper in entity and isinstance(entity[wrapper], list) and entity[wrapper]:
                unwrapped = entity[wrapper]
                break
        if unwrapped is None:
            return entity
        entity = unwrapped
    return entity


def _map_entity_to_fields(entity: dict, field_names: list) -> dict:
    """Сопоставляет ключи entity с полями шаблона с учётом нормализации."""
    if not isinstance(entity, dict):
        return {}
    tmpl_by_norm = {_normalize_field_key(f): f for f in field_names}
    mapped = {}
    for key, value in entity.items():
        norm = _normalize_field_key(key)
        if norm in tmpl_by_norm:
            # Списки → строка через " ; " (чтобы не хранить Python-list в ячейке)
            if isinstance(value, list):
                value = " ; ".join(
                    "" if x is None else str(x) for x in value
                )
            elif isinstance(value, dict):
                value = json.dumps(value, ensure_ascii=False)
            mapped[tmpl_by_norm[norm]] = value
    return mapped

# ================================================================
# ОБРАБОТКА ДОКУМЕНТОВ
# ================================================================
def process_documents_gigachat_safe(
    df: pd.DataFrame,
    template: dict,
    model_id: str = DEFAULT_CHAT_MODEL,
    model_config: Optional[dict] = None,
    progress_callback: Optional[Callable] = None,
    status_callback: Optional[Callable] = None,
) -> tuple:
    """
    Обрабатывает df построчно, вызывая GigaChat.

    - model_config переопределяет значения get_model_config(model_id).
    - При status='truncated' и наличии повторов — автоматически
      повторяет с max_tokens_retry (x2).
    - При 429 и наличии Retry-After — ждёт указанное время.

    Возвращает: (results: list[dict], stats: dict)
    """
    cfg = {**get_model_config(model_id), **(model_config or {})}
    rate_limit_delay = cfg["rate_limit_delay"]
    max_retries_per_doc = cfg["max_retries"]

    results = []
    stats = {
        "total_documents": len(df),
        "model_id": model_id,
        "success": 0,
        "no_json": 0,
        "no_entities": 0,
        "truncated": 0,
        "truncated_retries": 0,
        "http_error": 0,
        "timeout": 0,
        "connection_error": 0,
        "parse_error": 0,
        "exception": 0,
        "total_entities": 0,
        "start_time": time.time(),
        "processed_count": 0,
    }

    field_names = list(template.get("fields", {}).keys())
    total = len(df)

    for pos, (_orig_idx, row) in enumerate(df.iterrows()):
        doc_start_time = time.time()
        doc_result = {
            "file_name": row.get("file_name", f"document_{pos}"),
            "processing_time": 0,
            "status": "pending",
            "success": False,
            "error": "",
            "entity_index": 0,
            "total_entities_in_file": 0,
        }
        for field_name in field_names:
            doc_result[field_name] = ""

        try:
            if status_callback:
                status_callback(
                    f"Обработка {pos + 1}/{total}: {doc_result['file_name']}"
                )
            if progress_callback:
                progress = (pos + 1) / total if total > 0 else 1.0
                progress_callback(progress, f"{pos + 1}/{total}")

            content = row.get("content", "")
            if pd.isna(content):
                content = ""
            elif not isinstance(content, str):
                content = str(content)

            if not content.strip():
                doc_result["status"] = "empty"
                doc_result["error"] = "Empty document content"
                results.append(doc_result)
                stats["processed_count"] += 1
                stats["exception"] += 1
                time.sleep(rate_limit_delay)
                continue

            api_response = None
            for attempt in range(max_retries_per_doc):
                current_max_tokens = (
                    cfg["max_tokens"]
                    if attempt == 0
                    else cfg.get("max_tokens_retry", cfg["max_tokens"] * 2)
                )
                try:
                    api_response = call_gigachat_api_single(
                        content, template,
                        model_id=model_id,
                        max_tokens=current_max_tokens,
                        temperature=cfg["temperature"],
                        timeout=cfg["timeout"],
                        max_input_chars=cfg["max_input_chars"],
                    )

                    # Успех / фатальная ошибка — выходим из цикла повторов
                    if api_response["success"] or api_response["status"] in (
                        "auth_error", "http_401", "http_403",
                    ):
                        break

                    # Truncated — модель не влезла в лимит
                    if api_response["status"] == "truncated":
                        if attempt < max_retries_per_doc - 1:
                            stats["truncated_retries"] += 1
                            next_tokens = cfg.get(
                                "max_tokens_retry", cfg["max_tokens"] * 2
                            )
                            log(
                                f"⚠️ {doc_result['file_name']}: truncated at "
                                f"{current_max_tokens} tokens → retry with {next_tokens}",
                                "warning",
                            )
                            continue
                        log(
                            f"❌ {doc_result['file_name']}: truncated even at "
                            f"{current_max_tokens} tokens. Document has too many "
                            f"entities for API limit.",
                            "error",
                        )
                        break

                    # 429 с Retry-After — ждём указанное время
                    if (
                        api_response["status"] == "rate_limited"
                        and api_response.get("retry_after")
                    ):
                        time.sleep(float(api_response["retry_after"]) + 1.0)
                        continue
                        
                    # Модель вернула массив строк вместо объектов — это
                    # ошибка формата, повторяем с явным напоминанием
                    if api_response.get("success") and api_response.get("entities"):
                        first = api_response["entities"][0]
                        if not isinstance(first, dict):
                            if attempt < max_retries_per_doc - 1:
                                log(
                                    f"⚠️ {doc_result['file_name']}: модель вернула "
                                    f"строки вместо объектов (attempt {attempt + 1}) "
                                    f"→ retry",
                                    "warning",
                                )
                                time.sleep(rate_limit_delay)
                                continue
                            else:
                                log(
                                    f"❌ {doc_result['file_name']}: после "
                                    f"{max_retries_per_doc} попыток модель "
                                    f"не выдала объекты. Смените модель "
                                    f"(GigaChat-3-Ultra / Qwen3.5-397b).",
                                    "error",
                                )

                    # Остальные ошибки — экспоненциальный backoff
                    if attempt < max_retries_per_doc - 1:
                        time.sleep(rate_limit_delay * (2 ** attempt))

                except Exception as e:
                    log(
                        f"⚠️ Попытка {attempt + 1} для "
                        f"{doc_result['file_name']} failed: {e}",
                        "warning",
                    )
                    if attempt < max_retries_per_doc - 1:
                        time.sleep(rate_limit_delay * (2 ** attempt))
                    continue

            doc_result["processing_time"] = round(
                time.time() - doc_start_time, 2
            )

            # Разбор ответа
            if api_response and api_response["success"]:
                raw_entities = api_response.get("entities", [])
                api_status = api_response.get("status", "success")

                # --- DEBUG первого документа: полная структура ответа ---
                if pos == 0:
                    try:
                        raw_content = api_response.get("raw_content", "")
                        log(
                            f"🔎 DEBUG[content]: {str(raw_content)[:800]}",
                            "info",
                        )
                        log(
                            f"🔎 DEBUG[type]={type(raw_entities).__name__} "
                            f"len={len(raw_entities) if hasattr(raw_entities, '__len__') else '—'}",
                            "info",
                        )
                        log(
                            f"🔎 DEBUG[repr]: {repr(raw_entities)[:1500]}",
                            "info",
                        )
                    except Exception as e:
                        log(f"🔎 DEBUG failed: {e}", "warning")

                # --- Разворачиваем обёртки на верхнем уровне ---
                flat_entities = []
                for raw in raw_entities:
                    unwrapped = _unwrap_entity(raw)
                    if isinstance(unwrapped, list):
                        for sub in unwrapped:
                            sub_unwrapped = _unwrap_entity(sub)
                            if isinstance(sub_unwrapped, dict):
                                flat_entities.append(sub_unwrapped)
                            elif isinstance(sub_unwrapped, list):
                                flat_entities.extend(
                                    x for x in sub_unwrapped if isinstance(x, dict)
                                )
                            # прочие типы (str/None) игнорируем
                    elif isinstance(unwrapped, dict):
                        flat_entities.append(unwrapped)
                    # non-dict/non-list (str/None) не теряем — оборачиваем
                    elif unwrapped is not None:
                        flat_entities.append({"_value": str(unwrapped)[:500]})

                if flat_entities:
                    stats["total_entities"] += len(flat_entities)
                    stats["success"] += 1

                    for entity_idx, entity in enumerate(flat_entities):
                        # ... (тело цикла — без изменений, оставьте как есть)
                        entity_record = doc_result.copy()

                        mapped = _map_entity_to_fields(entity, field_names)
                        for field_key, value in mapped.items():
                            entity_record[field_key] = (
                                "" if value is None else value
                            )

                        if not mapped:
                            raw_content_preview = str(
                                api_response.get("raw_content", "")
                            )[:400]
                            log(
                                f"⚠️ {doc_result['file_name']}: "
                                f"ключи {list(entity.keys())[:8]} не совпадают "
                                f"с полями шаблона. RAW MODEL RESPONSE: "
                                f"{raw_content_preview!r}",
                                "warning",
                            )
                            entity_record["_raw_keys"] = ", ".join(
                                str(k) for k in list(entity.keys())[:20]
                            )

                        entity_record["status"] = "success"
                        entity_record["success"] = True
                        entity_record["entity_index"] = entity_idx
                        entity_record["total_entities_in_file"] = len(flat_entities)
                        results.append(entity_record)

                    sample_content = str(api_response.get("raw_content", ""))[:300]
                    log(
                        f"✅ Документ {pos + 1}: {len(flat_entities)} сущностей, "
                        f"полей заполнено: "
                        f"{len(_map_entity_to_fields(flat_entities[0], field_names))}/{len(field_names)} "
                        f"| raw={sample_content!r}",
                        "info",
                    )
                else:
                    # Различаем три исхода:
                    #   no_entities  — модель вернула [] (нормально)
                    #   unwrap_fail  — модель вернула данные, но их не удалось развернуть
                    #   no_json      — модель вернула не-JSON
                    if api_status == "no_entities":
                        doc_result["status"] = "no_entities"
                        doc_result["error"] = "Model returned empty JSON"
                        stats["no_entities"] += 1
                    else:
                        doc_result["status"] = "no_entities"
                        doc_result["error"] = "Entities list empty after unwrap"
                        stats["no_entities"] += 1
                    results.append(doc_result)
            else:
                status = (
                    api_response.get("status", "unknown")
                    if api_response
                    else "no_response"
                )
                error = (
                    api_response.get("error", "Unknown error")
                    if api_response
                    else "No response from API"
                )
                doc_result["status"] = status
                doc_result["error"] = error
                results.append(doc_result)

                if status in ("timeout", "connection_error"):
                    stats["timeout"] += 1
                elif "http_" in status:
                    stats["http_error"] += 1
                elif status == "no_json":
                    stats["no_json"] += 1
                elif status == "truncated":
                    stats["truncated"] += 1
                elif status == "parse_error":
                    stats["parse_error"] += 1
                else:
                    stats["exception"] += 1

                raw_preview = str(api_response.get("raw_content", ""))[:300] if api_response else ""
                log(
                    f"⚠️ Документ {pos + 1}: {status} - {error[:100]} "
                    f"| raw={raw_preview!r}",
                    "warning",
                )

            stats["processed_count"] += 1
            if pos < total - 1:
                time.sleep(rate_limit_delay)

        except Exception as e:
            log(f"❌ Критическая ошибка для документа {pos + 1}: {e}", "error")
            doc_result["status"] = "critical_error"
            doc_result["error"] = str(e)[:200]
            doc_result["processing_time"] = round(
                time.time() - doc_start_time, 2
            )
            results.append(doc_result)
            stats["exception"] += 1
            stats["processed_count"] += 1
            continue

    stats["end_time"] = time.time()
    stats["total_time_sec"] = round(stats["end_time"] - stats["start_time"], 2)

    log("=" * 60, "info")
    log("📊 ИТОГОВАЯ СТАТИСТИКА GigaChat:", "info")
    log(f"   Модель: {stats['model_id']}", "info")
    log(f"   Всего документов: {stats['total_documents']}", "info")
    log(f"   Обработано: {stats['processed_count']}", "info")
    log(f"   Успешно: {stats['success']}", "info")
    log(f"   No JSON: {stats['no_json']}", "info")
    log(f"   Truncated: {stats['truncated']}", "info")
    log(f"   Truncated retries: {stats['truncated_retries']}", "info")
    log(f"   HTTP ошибки: {stats['http_error']}", "info")
    log(f"   Timeout: {stats['timeout']}", "info")
    log(f"   Connection errors: {stats['connection_error']}", "info")
    log(f"   Parse errors: {stats['parse_error']}", "info")
    log(f"   Другие ошибки: {stats['exception']}", "info")
    log(f"   Всего сущностей: {stats['total_entities']}", "info")
    log(f"   Общее время: {stats['total_time_sec']:.1f} сек", "info")
    log("=" * 60, "info")

    return results, stats


# ================================================================
# ФОНОВЫЙ ВОРКЕР
# ================================================================
def _gigachat_worker(df, template, shared, model_id, model_config):
    """
    Фоновый поток. Общается со Streamlit ТОЛЬКО через `shared` (dict).
    Внутри не трогаем st.* — иначе StreamlitAPIException из чужого потока.
    """

    def _progress(progress, desc):
        try:
            shared["progress"] = (float(progress), str(desc))
        except Exception:
            pass

    def _status(text):
        try:
            shared["status"] = str(text)
        except Exception:
            pass

    def _safe_log(msg, level="info"):
        try:
            logs = shared.setdefault("logs", [])
            logs.append(f"[{level}] {msg}")
            if len(logs) > 300:
                shared["logs"] = logs[-300:]
        except Exception:
            pass

    _orig_log = globals().get("log")

    def _log_wrapper(msg, level="info"):
        # Оригинальный log может дёргать st.* → упадёт в потоке. Глушим.
        _safe_log(msg, level)

    try:
        globals()["log"] = _log_wrapper
        results, stats = process_documents_gigachat_safe(
            df, template,
            model_id=model_id,
            model_config=model_config,
            progress_callback=_progress,
            status_callback=_status,
        )
        shared["results"] = results
        shared["stats"] = stats
        shared["error"] = None
    except Exception as e:
        shared["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        shared["results"] = None
        shared["stats"] = None
    finally:
        if _orig_log is not None:
            globals()["log"] = _orig_log
        shared["done"] = True


# ================================================================
# ЭКРАН ПРОГРЕССА
# ================================================================
def _render_gigachat_processing_screen():
    """
    Статичная карточка + параметры (рендерится один раз) и динамический
    фрагмент прогресса (обновляется автоматически через st.fragment).
    """
    shared = st.session_state.get("gigachat_shared") or {}

    st.markdown("## 🔄 Выполнение обработки")

    # --- Статичная карточка запуска ---
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**🤖 Модель**  \n`{shared.get('model_id') or '—'}`")
    c2.markdown(f"**📄 Шаблон**  \n{shared.get('template_name') or '—'}")
    c3.markdown(f"**📊 Документов**  \n{shared.get('total_docs') or '—'}")

    # Параметры — одна caption-строка (всегда одна, без дублей)
    st.caption(
        f"⚙️ delay={shared.get('rate_limit_delay', '—')}s · "
        f"retries={shared.get('max_retries', '—')} · "
        f"timeout={shared.get('timeout', '—')}s · "
        f"temp={shared.get('temperature', '—')} · "
        f"max_tokens={shared.get('max_tokens', '—')} · "
        f"input≤{shared.get('max_input_chars', '—')} симв."
    )

    st.markdown("---")

    # --- Динамическая часть ---
    _render_progress_fragment(shared)


@st.fragment(run_every=1.5)
def _render_progress_fragment(shared):
    """Только прогресс, статус, лог, отмена. Обновляется каждые 1.5 с."""
    p, d = shared.get("progress", (0.0, "Запуск..."))
    try:
        safe_p = max(0.0, min(float(p), 1.0))
    except (TypeError, ValueError):
        safe_p = 0.0

    st.progress(safe_p, text=d)
    st.text(shared.get("status", "Инициализация..."))

    logs = shared.get("logs", [])
    if logs:
        with st.expander(f"📋 Последние события ({len(logs)})", expanded=False):
            st.code("\n".join(logs[-40:]), language="text")

    if st.button("⏹️ Отменить / Сбросить", type="secondary", key="cancel_gigachat_btn"):
        st.session_state.gigachat_processing = False
        st.session_state.gigachat_thread = None
        st.session_state.gigachat_shared = None
        st.rerun()

    if shared.get("done"):
        st.session_state.gigachat_processing = False
        st.session_state.gigachat_results = shared.get("results")
        st.session_state.gigachat_stats = shared.get("stats")
        st.session_state.gigachat_error = shared.get("error")
        st.session_state.gigachat_thread = None
        st.rerun()


# ================================================================
# ГЛАВНЫЙ РЕНДЕР ВКЛАДКИ
# ================================================================
def render_gigachat_tab():
    """Рендеринг вкладки GigaChat."""
    title_name("🤖 Извлечение сущностей с GigaChat")

    # --- Инициализация состояний ---
    for key, default in (
        ("gigachat_processing", False),
        ("gigachat_confirm_start", False),
        ("gigachat_results", None),
        ("gigachat_stats", None),
        ("gigachat_error", None),
        ("gigachat_shared", None),
        ("gigachat_thread", None),
    ):
        if key not in st.session_state:
            st.session_state[key] = default

    # ============================================================
    # РАННИЙ ВЫХОД: во время обработки рисуем только экран прогресса
    # ============================================================
    if st.session_state.get("gigachat_processing"):
        _render_gigachat_processing_screen()
        return
    # ============================================================

    # === 1. ВЫБОР ДАННЫХ ===
    feather_files = get_feather_files()
    if not feather_files:
        st.info("📥 Поместите `.feather` файлы в папку `data/`")
        return

    col_df, col_load = st.columns([3, 1])

    with col_df:
        selected_feather = st.selectbox(
            "Выберите DataFrame",
            feather_files,
            key="gigachat_file_select",
        )

    with col_load:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button(
            "🔍 Загрузить данные",
            use_container_width=True,
            type="secondary",
            key="load_gigachat_data",
        ):
            try:
                df = load_feather(selected_feather)
                if not {"file_name", "content"}.issubset(df.columns):
                    st.error("❌ Нет колонок: 'file_name', 'content'")
                else:
                    st.session_state.input_df_gigachat = df
                    st.session_state.gigachat_load_ok = (
                        f"Загружено {len(df)} документов"
                    )
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Ошибка загрузки: {e}")

    if st.session_state.get("gigachat_load_ok"):
        st.success(f"✅ {st.session_state.gigachat_load_ok}")
        st.session_state.gigachat_load_ok = None

    # === 2. ПРЕДПРОСМОТР + ВЫБОР МОДЕЛИ ===
    if (
        "input_df_gigachat" in st.session_state
        and st.session_state.input_df_gigachat is not None
    ):
        df = st.session_state.input_df_gigachat

        with st.expander("📋 Предпросмотр данных", expanded=True):
            st.info(f"📊 Загружено: {len(df)} документов")
            preview_cols = [c for c in df.columns if c not in HEAVY_COLS]
            try:
                df_preview = df[preview_cols].head(100).copy()
                for col in df_preview.select_dtypes(include=["object"]).columns:
                    df_preview[col] = df_preview[col].apply(
                        lambda x: "" if x is None else str(x)[:200]
                    )
                st.dataframe(df_preview, use_container_width=True)
                hidden = sorted(set(df.columns) - set(preview_cols))
                if hidden:
                    st.caption(f"ℹ️ Скрыты тяжёлые колонки: {hidden}")
            except Exception as e:
                st.error(f"⚠️ Ошибка предпросмотра: {e}")

        st.markdown("#### 🤖 Модель для извлечения")

        token_for_models = os.environ.get("JPY_API_TOKEN", "")
        chat_models = fetch_available_models(token_for_models)
        if not chat_models:
            st.warning(
                "⚠️ Не удалось получить список моделей из API — используется fallback"
            )
            chat_models = FALLBACK_CHAT_MODELS

        model_ids = [m["id"] for m in chat_models]
        saved_model = st.session_state.get(
            "gigachat_selected_model", DEFAULT_CHAT_MODEL
        )
        default_idx = (
            model_ids.index(saved_model) if saved_model in model_ids else 0
        )

        col_model, col_info = st.columns([2, 3])
        with col_model:
            selected_model = st.selectbox(
                "Модель",
                model_ids,
                index=default_idx,
                key="gigachat_model_select",
            )
            st.session_state.gigachat_selected_model = selected_model
        with col_info:
            st.caption(f"Доступно моделей: {len(model_ids)}")
            info = next((m for m in chat_models if m["id"] == selected_model), None)
            if info:
                st.caption(
                    f"Владелец: `{info.get('owned_by', '—')}` · "
                    f"max_tokens: `{get_max_tokens(selected_model)}`"
                )

        # === 3. ВЫБОР ШАБЛОНА ===
        templates = load_templates()
        if not templates:
            st.error("❌ Нет доступных шаблонов")
            return

        template_options = list(templates.keys())
        template_names = [templates[t]["name"] for t in template_options]

        col_template, col_apply = st.columns([3, 1])

        with col_template:
            selected_idx = st.selectbox(
                "ВЫБЕРИТЕ ШАБЛОН",
                range(len(template_options)),
                format_func=lambda i: template_names[i],
                key="template_select_gigachat",
            )
            selected_template_id = template_options[selected_idx]
            selected_template = templates[selected_template_id]

        with col_apply:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(
                "💾 Применить шаблон",
                use_container_width=True,
                key="apply_template_gigachat",
            ):
                st.session_state.applied_template_gigachat = (
                    selected_template.copy()
                )
                st.session_state.applied_template_id_gigachat = (
                    selected_template_id
                )
                st.success("✔️ Шаблон применён")

        # === 4. НАСТРОЙКИ (auto-fill под модель) ===
        runtime_cfg = get_model_config(selected_model)
        with st.expander(
            f"⚙️ Настройки для `{selected_model}` — "
            f"{runtime_cfg.get('description', '')}",
            expanded=False,
        ):
            col1, col2 = st.columns(2)

            with col1:
                rate_limit_delay = st.number_input(
                    "Задержка между запросами (сек)",
                    min_value=0.5, max_value=30.0,
                    value=float(runtime_cfg["rate_limit_delay"]),
                    step=0.5,
                    key=f"gigachat_delay_{selected_model}",
                    help="Рекомендовано под модель",
                )
                max_retries = st.number_input(
                    "Попыток на документ",
                    min_value=1, max_value=10,
                    value=int(runtime_cfg["max_retries"]),
                    key=f"gigachat_retries_{selected_model}",
                )

            with col2:
                timeout = st.number_input(
                    "Таймаут запроса (сек)",
                    min_value=10, max_value=300,
                    value=int(runtime_cfg["timeout"]),
                    step=10,
                    key=f"gigachat_timeout_{selected_model}",
                )
                temperature = st.slider(
                    "Температура",
                    min_value=0.0, max_value=1.0,
                    value=float(runtime_cfg["temperature"]),
                    step=0.05,
                    key=f"gigachat_temp_{selected_model}",
                    help="0.0 — стабильный JSON",
                )
                max_tokens = st.number_input(
                    "Max tokens ответа",
                    min_value=500, max_value=16000,
                    value=int(runtime_cfg["max_tokens"]),
                    step=500,
                    key=f"gigachat_maxtok_{selected_model}",
                )

            st.caption(
                f"💡 Обрезка входного текста: "
                f"`{runtime_cfg['max_input_chars']:,}` симв. "
                f"(фиксировано контекстом модели). При truncated — "
                f"автоповтор с `{runtime_cfg.get('max_tokens_retry')}` токенами."
            )

        runtime_config = {
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "rate_limit_delay": float(rate_limit_delay),
            "max_retries": int(max_retries),
            "timeout": int(timeout),
            "max_input_chars": int(runtime_cfg["max_input_chars"]),
            "max_tokens_retry": int(runtime_cfg.get("max_tokens_retry", max_tokens)),
            "description": runtime_cfg.get("description", ""),
        }

        # === 5. КНОПКА ЗАПУСКА ===
        disabled = (
            "applied_template_gigachat" not in st.session_state
            or st.session_state.gigachat_processing
        )

        col_btn1, col_btn2 = st.columns(2)

        with col_btn1:
            if st.button(
                "🚀 Начать обработку",
                type="primary",
                use_container_width=True,
                disabled=disabled,
                key="start_gigachat",
            ):
                st.session_state.gigachat_confirm_start = True

        with col_btn2:
            if st.button(
                "🔄 Сбросить",
                type="secondary",
                use_container_width=True,
                key="reset_gigachat",
            ):
                st.session_state.gigachat_results = None
                st.session_state.gigachat_stats = None
                st.session_state.gigachat_confirm_start = False
                st.rerun()

        # === 6. ПОДТВЕРЖДЕНИЕ ===
        if (
            st.session_state.gigachat_confirm_start
            and not st.session_state.gigachat_processing
        ):
            st.markdown("---")
            st.markdown("## ⚠️ Подтверждение запуска")

            df_to_process = st.session_state.input_df_gigachat.copy()
            template = st.session_state.applied_template_gigachat

            st.warning(f"Будет обработано **{len(df_to_process)}** документов")

            info_c1, info_c2, info_c3 = st.columns(3)
            info_c1.markdown(f"**🤖 Модель**  \n`{selected_model}`")
            info_c2.markdown(f"**📄 Шаблон**  \n{template.get('name', '—')}")
            info_c3.markdown(f"**📊 Документов**  \n{len(df_to_process)}")

            with st.expander("⚙️ Параметры запуска", expanded=False):
                st.markdown(
                    f"- Задержка: `{runtime_config['rate_limit_delay']}` сек\n"
                    f"- Повторов: `{runtime_config['max_retries']}`\n"
                    f"- Таймаут: `{runtime_config['timeout']}` сек\n"
                    f"- Температура: `{runtime_config['temperature']}`\n"
                    f"- Max tokens: `{runtime_config['max_tokens']}`\n"
                    f"- Max tokens (retry при truncated): "
                    f"`{runtime_config['max_tokens_retry']}`\n"
                    f"- Обрезка входа: `{runtime_config['max_input_chars']:,}` симв."
                )

            col_yes, col_no = st.columns(2)

            with col_yes:
                if st.button(
                    "✅ Да, начать",
                    type="primary",
                    use_container_width=True,
                    key="confirm_yes",
                ):
                    # Метаданные, которые увидит экран прогресса
                    shared = {
                        "progress": (0.0, "Запуск..."),
                        "status": "Инициализация...",
                        "logs": [],
                        "results": None,
                        "stats": None,
                        "error": None,
                        "done": False,
                        "model_id": selected_model,
                        "template_name": template.get("name", "—"),
                        "template_id": st.session_state.get(
                            "applied_template_id_gigachat", "—"
                        ),
                        "total_docs": len(df_to_process),
                        "rate_limit_delay": runtime_config["rate_limit_delay"],
                        "max_retries": runtime_config["max_retries"],
                        "timeout": runtime_config["timeout"],
                        "temperature": runtime_config["temperature"],
                        "max_tokens": runtime_config["max_tokens"],
                        "max_input_chars": runtime_config["max_input_chars"],
                    }
                    st.session_state.gigachat_shared = shared
                    st.session_state.gigachat_results = None
                    st.session_state.gigachat_stats = None
                    st.session_state.gigachat_error = None
                    st.session_state.gigachat_results_ts = time.strftime(
                        "%Y%m%d_%H%M%S"
                    )

                    worker = threading.Thread(
                        target=_gigachat_worker,
                        args=(
                            df_to_process,
                            template,
                            shared,
                            selected_model,
                            runtime_config,
                        ),
                        daemon=True,
                        name="gigachat-worker",
                    )
                    st.session_state.gigachat_thread = worker
                    st.session_state.gigachat_processing = True
                    st.session_state.gigachat_confirm_start = False
                    worker.start()
                    st.rerun()

            with col_no:
                if st.button(
                    "❌ Отмена",
                    type="secondary",
                    use_container_width=True,
                    key="confirm_no",
                ):
                    st.session_state.gigachat_confirm_start = False
                    st.rerun()

        # === 7. ОШИБКА ОБРАБОТКИ (если была) ===
        if st.session_state.get("gigachat_error"):
            st.markdown("---")
            st.error(
                f"❌ Обработка завершилась с ошибкой: "
                f"{st.session_state.gigachat_error}"
            )
            if st.button("🗑️ Скрыть ошибку", key="clear_gigachat_error"):
                st.session_state.gigachat_error = None
                st.rerun()

        # === 8. РЕЗУЛЬТАТЫ ===
        if st.session_state.gigachat_results is not None:
            st.markdown("---")
            st.markdown("## 📋 Результаты обработки")

            results = st.session_state.gigachat_results
            stats = st.session_state.gigachat_stats or {}
            result_df = pd.DataFrame(results)

            st.markdown(
                f"**Модель:** `{stats.get('model_id', '—')}` · "
                f"**Документов:** {stats.get('total_documents', 0)} · "
                f"**Сущностей:** {stats.get('total_entities', 0)}"
            )

            with st.expander("📊 Статистика", expanded=True):
                cols = st.columns(5)
                cols[0].metric("Всего документов", stats.get("total_documents", 0))
                cols[1].metric("Успешно", stats.get("success", 0))
                cols[2].metric("No JSON", stats.get("no_json", 0))
                cols[3].metric("Сущностей", stats.get("total_entities", 0))
                cols[4].metric(
                    "Время (сек)", round(stats.get("total_time_sec", 0), 1)
                )
                tr = stats.get("truncated", 0)
                trr = stats.get("truncated_retries", 0)
                if tr or trr:
                    st.caption(
                        f"⚠️ Truncated: `{tr}` документов · "
                        f"`{trr}` повторных вызовов с увеличенным лимитом"
                    )

            st.markdown("#### 📊 Таблица результатов")
            result_preview = result_df.copy()
            for col in result_preview.select_dtypes(include=["object"]).columns:
                result_preview[col] = result_preview[col].apply(
                    lambda x: "" if x is None else str(x)[:200]
                )
            st.dataframe(
                result_preview.head(100), use_container_width=True, height=400
            )

            # --- Экспорт (в один клик) ---
            st.markdown("---")
            st.markdown("### 📥 Экспорт")

            ts = st.session_state.get(
                "gigachat_results_ts", time.strftime("%Y%m%d_%H%M%S")
            )
            col_exp1, col_exp2, col_exp3 = st.columns(3)

            with col_exp1:
                try:
                    buf = io.BytesIO()
                    result_df.to_excel(buf, index=False)
                    st.download_button(
                        "📥 Excel",
                        data=buf.getvalue(),
                        file_name=f"gigachat_results_{ts}.xlsx",
                        mime=(
                            "application/vnd.openxmlformats-officedocument"
                            ".spreadsheetml.sheet"
                        ),
                        use_container_width=True,
                        key="dl_excel_btn",
                    )
                except Exception as e:
                    st.error(f"Excel: {e}")

            with col_exp2:
                try:
                    csv_bytes = result_df.to_csv(
                        index=False, encoding="utf-8-sig"
                    ).encode("utf-8-sig")
                    st.download_button(
                        "📄 CSV",
                        data=csv_bytes,
                        file_name=f"gigachat_results_{ts}.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key="dl_csv_btn",
                    )
                except Exception as e:
                    st.error(f"CSV: {e}")

            with col_exp3:
                try:
                    buf = io.BytesIO()
                    result_df.to_feather(buf)
                    st.download_button(
                        "📁 Feather",
                        data=buf.getvalue(),
                        file_name=f"gigachat_results_{ts}.feather",
                        mime="application/octet-stream",
                        use_container_width=True,
                        key="dl_feather_btn",
                    )
                except Exception as e:
                    st.error(f"Feather: {e}")


# ================================================================
# ПУБЛИЧНАЯ ОБЁРТКА
# ================================================================
def gigachat_page():
    """Точка входа для вкладки GigaChat."""
    render_gigachat_tab()
