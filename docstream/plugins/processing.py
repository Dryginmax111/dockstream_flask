# processing.py    
import re
import json
import requests
import time
from datetime import datetime
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Callable, Optional
import subprocess
 
from .ui_utils import log, TimeEstimator
from .data import normalize_amount, normalize_date
from .config import VLLM_PORT, SYSTEM_PROMPT, OUTPUT_DIR, VLLM_HOST

LLM_PARAMS = {
    "temp_json": 0.3,
    "max_tokens_json": 40000,
    "top_p": 0.9,
}

def is_vllm_running() -> bool:
    """Проверяет, работает ли vLLM сервер"""
    try:
        response = requests.get(f"http://{VLLM_HOST}:{VLLM_PORT}/v1/models", timeout=5)
        return response.status_code == 200
    except:
        return False

def restart_vllm_server(model_name: str) -> bool:
    """Перезапускает vLLM сервер"""
    try:
        log("🔄 Пытаемся перезапустить vLLM сервер...", "warn")
        # Останавливаем старый процесс
        subprocess.run(["pkill", "-f", "vllm.entrypoints.openai.api_server"],
                       timeout=10, capture_output=True)
        time.sleep(5)
        # Запускаем новый
        from .models import start_vllm
        process = start_vllm(model_name, "default")
        # Ждем загрузки
        for _ in range(30):  # 30 попыток по 5 секунд = 150 секунд
            if is_vllm_running():
                log("✅ vLLM сервер перезапущен успешно", "ok")
                return True
            time.sleep(5)
        log("❌ Не удалось перезапустить vLLM сервер", "error")
        return False
    except Exception as e:
        log(f"❌ Ошибка при перезапуске сервера: {e}", "error")
        return False

def parse_model_response(response_text: str) -> List[Dict]:
    """
    Парсит ответ модели: пытается извлечь JSON-массив или объект.
    """
    json_objects = []
    if not response_text or not isinstance(response_text, str):
        return json_objects

    text = response_text.strip()

    # Убираем маркдаун-блоки
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    # Пробуем напрямую
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    json_objects.append(item)
        elif isinstance(parsed, dict):
            json_objects.append(parsed)
        return json_objects
    except json.JSONDecodeError:
        pass

    # Ищем JSON внутри текста: самый большой блок от { до }
    json_candidates = re.findall(r'\{.*?\}', text, re.DOTALL)
    for candidate in json_candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                json_objects.append(obj)
        except:
            continue

    # Ищем массив [{...}]
    array_candidates = re.findall(r'\[.*?\]', text, re.DOTALL)
    for candidate in array_candidates:
        try:
            arr = json.loads(candidate)
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, dict):
                        json_objects.append(item)
        except:
            continue

    return json_objects

def extract_all_jsons_simple(text: str) -> List[Dict]:
    """
    Простой поиск всех JSON-объектов в тексте.
    Использует новый парсер parse_model_response
    """
    return parse_model_response(text)

def process_documents(
    df: pd.DataFrame,
    template: dict,
    generated_prompt: str,
    model_name: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    log(f"▶️ Старт обработки {len(df)} документов по шаблону '{template['name']}'", "ok")
    log(f"📊 Статистика: {len(df)} документов, модель: {model_name}", "info")

    # Получаем реальный max_model_len от сервера vLLM
    # Получаем max_model_len от сервера (если не удалось — резерв 8192)
    max_model_len = None
    try:
        resp = requests.get(f"http://{VLLM_HOST}:{VLLM_PORT}/v1/models", timeout=5)
        if resp.status_code == 200:
            models_data = resp.json().get("data", [])
            for m in models_data:
                if m.get("id") == model_name:
                    max_model_len = m.get("max_model_len")
                    break
    except:
        pass
    if max_model_len is None:
        max_model_len = 8192
        log(f"⚠️ Используем резервный max_model_len = {max_model_len}", "warn")
    else:
        log(f"ℹ️ Максимальный контекст модели: {max_model_len} токенов", "info")

    # Параметры генерации
    max_tokens_output = 2000        # уменьшено для освобождения места под вход
    reserve_tokens = 150            # запас на промпт и служебные токены
    chars_per_token = 1.2           # консервативный коэффициент (1 токен ≈ 1.2 символов кириллицы)
    max_input_chars = int((max_model_len - max_tokens_output - reserve_tokens) * chars_per_token)
    if max_input_chars < 500:
        max_input_chars = 500
    log(f"🔒 Безопасный лимит входного текста: {max_input_chars} символов", "info")


    results = []
    time_estimator = TimeEstimator(len(df))

    success_count = 0
    json_error_count = 0
    no_json_count = 0
    api_error_count = 0
    total_entities = 0

    for idx, row in df.iterrows():
        file_name = row.get("file_name", f"row_{idx}")
        content = str(row.get("content", ""))
        original_content_length = len(content)

        # Базовая очистка: удаляем непечатные символы, нормализуем пробелы
        content = ''.join(ch if ch.isprintable() or ch in '\n\r\t' else ' ' for ch in content)
        content = re.sub(r'[ \t]+', ' ', content)
        content = re.sub(r'\n{3,}', '\n\n', content)

        # Обрезаем только если превышает максимальный безопасный лимит
        if len(content) > max_input_chars:
            content = content[:max_input_chars]
            log(f"✂️ {file_name}: обрезан до {max_input_chars} симв. (было {original_content_length})", "info")

        system_prompt = template.get("system_prompt", "").strip()
        # Подстановка контента в промпт
        if "{content}" in generated_prompt:
            user_prompt = generated_prompt.replace("{content}", content)
        else:
            user_prompt = generated_prompt + "\n\nДокумент:\n" + content

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        start_req = time.time()
        response = None
        last_error = ""

        # Повторные попытки при сетевых ошибках или 5xx
        for attempt in range(1, 4):
            try:
                response = requests.post(
                    f"http://{VLLM_HOST}:{VLLM_PORT}/v1/chat/completions",
                    json={
                        "model": model_name,
                        "messages": messages,
                        "temperature": LLM_PARAMS["temp_json"],
                        "max_tokens": max_tokens_output,
                        "top_p": LLM_PARAMS["top_p"]
                    },
                    headers={"Connection": "close"},
                    timeout=300           # увеличен для длинных документов
                )

                if response.status_code == 200:
                    break
                elif response.status_code in (400, 413):
                    last_error = f"HTTP {response.status_code}: {response.text[:300]}"
                    log(f"⚠️ {file_name}: {last_error}", "warn")
                    # Уменьшаем лимит для этого документа на 20%
                    max_input_chars = max(500, int(len(content) * 0.8))
                    content = content[:max_input_chars]
                    if "{content}" in generated_prompt:
                        user_prompt = generated_prompt.replace("{content}", content)
                    else:
                        user_prompt = generated_prompt + "\n\nДокумент:\n" + content
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": user_prompt})
                    log(f"  → контент сокращён до {max_input_chars} симв., повторная попытка", "info")
                    continue       # повторяем запрос с обрезанным контентом
           # клиентская ошибка (400, 413) – повторять смысла нет
            except requests.exceptions.Timeout:
                last_error = "Timeout"
                log(f"⏱️ {file_name}: таймаут, попытка {attempt}/3", "warn")
                time.sleep(2)
            except Exception as e:
                last_error = str(e)[:200]
                log(f"❌ {file_name}: исключение: {last_error}", "error")
                break

        elapsed_req = time.time() - start_req
        time_estimator.update(elapsed_req)

        if response is not None and response.status_code == 200:
            try:
                resp_json = response.json()
                if "choices" in resp_json and len(resp_json["choices"]) > 0:
                    text = resp_json["choices"][0]["message"]["content"]
                else:
                    text = ""
            except:
                text = ""

            if text:
                json_objects = extract_all_jsons_simple(text)
                # Если JSON не найден, делаем ещё одну попытку с более строгим промптом
                if not json_objects and attempt < 2:   # attempt ещё от цикла попыток, надо сохранить
                    log(f"🔄 {file_name}: нет JSON в ответе, пробуем усиленный запрос", "warn")
                    # Усиленный промпт: требуем ТОЛЬКО JSON
                    forced_prompt = ("Respond with ONLY a valid JSON array of objects. "
                                     "Do not include any other text, markdown, or explanation.\n\n" + generated_prompt)
                    if "{content}" in forced_prompt:
                        forced_user_prompt = forced_prompt.replace("{content}", content)
                    else:
                        forced_user_prompt = forced_prompt + "\n\nДокумент:\n" + content
                    
                    forced_messages = []
                    if system_prompt:
                        forced_messages.append({"role": "system", "content": system_prompt})
                    forced_messages.append({"role": "user", "content": forced_user_prompt})
                    
                    try:
                        forced_resp = requests.post(
                            f"http://{VLLM_HOST}:{VLLM_PORT}/v1/chat/completions",
                            json={
                                "model": model_name,
                                "messages": forced_messages,
                                "temperature": LLM_PARAMS["temp_json"],
                                "max_tokens": LLM_PARAMS["max_tokens_json"],
                                "top_p": LLM_PARAMS["top_p"]
                            },
                            headers={"Connection": "close"},
                            timeout=180
                        )
                        if forced_resp.status_code == 200:
                            forced_data = forced_resp.json()
                            if "choices" in forced_data and len(forced_data["choices"]) > 0:
                                forced_text = forced_data["choices"][0]["message"]["content"]
                                forced_objects = extract_all_jsons_simple(forced_text)
                                if forced_objects:
                                    json_objects = forced_objects
                                    log(f"✅ {file_name}: Усиленный запрос вернул JSON", "ok")
                                    text = forced_text  # на случай сохранения в raw
                    except Exception as e:
                        log(f"⚠️ {file_name}: усиленный запрос не удался: {e}", "warn")
                        
                if json_objects:
                    entities_found = 0
                    for json_idx, json_obj in enumerate(json_objects):
                        try:
                            data = json_obj.copy()
                            for key, value in list(data.items()):
                                if isinstance(value, str):
                                    if any(w in key.lower() for w in ["стоимость", "сумма", "цена", "amount", "price", "cost"]):
                                        data[key] = normalize_amount(value)
                                    elif any(w in key.lower() for w in ["дата", "date"]):
                                        data[key] = normalize_date(value)

                            data.update({
                                "file_name": file_name,
                                "content_length": original_content_length,
                                "processing_time_sec": round(elapsed_req, 2),
                                "status": "success",
                                "success": True,
                                "entity_index": json_idx + 1,
                                "total_entities_in_file": len(json_objects)
                            })
                            results.append(data)
                            entities_found += 1
                            success_count += 1
                            total_entities += 1
                        except Exception as e:
                            results.append({
                                "file_name": file_name,
                                "content_length": original_content_length,
                                "processing_time_sec": round(elapsed_req, 2),
                                "status": "json_error",
                                "error": str(e)[:100],
                                "success": False,
                                "raw": str(json_obj)[:200] if json_obj else ""
                            })
                            json_error_count += 1

                    if entities_found > 0:
                        log(f"✅ {file_name}: Найдено {entities_found} сущностей ({elapsed_req:.1f} сек)", "ok")
                    else:
                        results.append({
                            "file_name": file_name,
                            "content_length": original_content_length,
                            "processing_time_sec": round(elapsed_req, 2),
                            "status": "json_error",
                            "success": False,
                            "raw": text[:200]
                        })
                        json_error_count += 1
                else:
                    results.append({
                        "file_name": file_name,
                        "content_length": original_content_length,
                        "processing_time_sec": round(elapsed_req, 2),
                        "status": "no_json",
                        "success": False,
                        "raw": text[:500]   # увеличим длину сохраняемого ответа для диагностики
                    })
                    no_json_count += 1
                    log(f"⚠️ {file_name}: Нет JSON в ответе", "warn")
            else:
                results.append({
                    "file_name": file_name,
                    "content_length": original_content_length,
                    "processing_time_sec": round(elapsed_req, 2),
                    "status": "empty_response",
                    "success": False
                })
                api_error_count += 1
        else:
            results.append({
                "file_name": file_name,
                "content_length": original_content_length,
                "processing_time_sec": round(elapsed_req, 2),
                "status": "api_error",
                "success": False,
                "code": response.status_code if response is not None else "no_response",
                "error": last_error[:200],
                "raw": last_error[:200]
            })
            api_error_count += 1
            log(f"❌ {file_name}: api_error — {last_error[:100]}", "error")

        done = idx + 1
        prog = done / len(df)
        remaining_str = time_estimator.remaining(done)
        desc = f"{done}/{len(df)} | Осталось: {remaining_str}"
        if progress_callback:
            progress_callback(prog, desc)
        if status_callback:
            status_callback(f"📄 Обрабатывается: {file_name}")

    stats = {
        "total": len(df),
        "total_documents": len(df),
        "total_entities": total_entities,
        "success": success_count,
        "json_error": json_error_count,
        "no_json": no_json_count,
        "api_error": api_error_count
    }

    if results:
        system_cols = ["file_name", "content_length", "processing_time_sec",
                      "status", "success", "entity_index", "total_entities_in_file"]
        error_cols = ["error", "raw", "code"]
        prompt_cols = sorted(template.get("fields", {}).keys())
        all_keys = set()
        for r in results:
            all_keys.update(r.keys())
        other_cols = sorted(all_keys - set(system_cols + error_cols + prompt_cols))
        final_cols = system_cols + prompt_cols + other_cols + error_cols

        result_df = pd.DataFrame(results)
        for col in final_cols:
            if col not in result_df.columns:
                result_df[col] = None
        result_df = result_df[final_cols]
        
        # Удаляем дубликаты сущностей только по значимым полям шаблона
        prompt_cols = sorted(template.get("fields", {}).keys())
        existing_prompt_cols = [c for c in prompt_cols if c in result_df.columns]
        if existing_prompt_cols:
            # Приводим все значения в целевых столбцах к строке, чтобы избежать unhashable type
            for col in existing_prompt_cols:
                # Если значение - не строка, преобразуем в строку
                result_df[col] = result_df[col].apply(
                    lambda x: str(x) if not isinstance(x, str) else x
                )
                # Заменяем None/NaN на пустую строку
                result_df[col] = result_df[col].fillna("")
            
            before = len(result_df)
            result_df = result_df.drop_duplicates(subset=existing_prompt_cols, keep="first")
            removed = before - len(result_df)
            if removed > 0:
                log(f"🧹 Удалено дубликатов по полям шаблона: {removed}", "info")


                
        try:
            from .data import create_styled_excel
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            template_name = template.get("name", "unknown").replace(" ", "_").replace("/", "_")
            output_filename = f"results_{template_name}_{timestamp}.xlsx"
            output_path = Path(OUTPUT_DIR) / output_filename
            create_styled_excel(result_df, output_path)
            log(f"✅ Результаты автоматически сохранены: {output_filename}", "ok")
        except Exception as e:
            log(f"⚠️ Ошибка автосохранения: {e}", "warn")

    return results, stats

def process_documents_with_checkpoint(df, template, generated_prompt, model_name, 
                                      progress_callback=None, status_callback=None,
                                      checkpoint_config=None):

    results = []
    total_entities = 0
    stats = {
        'total_documents': 0,
        'total_entities': 0,
        'success': 0,
        'json_error': 0,
        'no_json': 0,
        'api_error': 0,
        'start_time': time.time()
    }
    
    # Настройки чекпоинтов
    checkpoint_enabled = checkpoint_config and checkpoint_config.get('enabled', False)
    save_partial = checkpoint_config and checkpoint_config.get('save_partial', False)
    checkpoint_path = checkpoint_config.get('checkpoint_path') if checkpoint_config else None
    results_path = checkpoint_config.get('results_path') if checkpoint_config else None
    processed_indices = checkpoint_config.get('processed_indices', set()) if checkpoint_config else set()
    existing_results = checkpoint_config.get('existing_results', []) if checkpoint_config else []
    stop_flag = checkpoint_config.get('stop_flag') if checkpoint_config else None
    
    # Загружаем существующие результаты
    if existing_results:
        results = existing_results.copy()
        total_entities = len(results)
        # Обновляем статистику из существующих результатов
        for r in results:
            if r.get('status') == 'success':
                stats['success'] += 1
            elif r.get('status') == 'json_error':
                stats['json_error'] += 1
            elif r.get('status') == 'no_json':
                stats['no_json'] += 1
            elif r.get('status') == 'api_error':
                stats['api_error'] += 1
    
    # Функция сохранения чекпоинта
    def save_checkpoint(processed_list):
        if not checkpoint_enabled or not checkpoint_path:
            return
        try:
            existing = set()
            if checkpoint_path.exists():
                with open(checkpoint_path, 'r', encoding='utf-8') as f:
                    existing = set(json.load(f).get('processed', []))
            existing.update(processed_list)
            with open(checkpoint_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "processed": list(existing),
                    "last_update": datetime.now().isoformat(),
                    "stats": stats
                }, f, indent=2, ensure_ascii=False)
        except Exception as e:
            log(f"⚠️ Ошибка записи чекпоинта: {e}", "warning")
    
    # Функция сохранения промежуточных результатов
    def save_partial_results(new_results):
        if not save_partial or not results_path:
            return
        try:
            temp_df = pd.DataFrame(results + new_results)
            temp_df.to_feather(results_path)
            log(f"💾 Промежуточное сохранение: {len(temp_df)} записей", "info")
        except Exception as e:
            log(f"⚠️ Ошибка сохранения промежуточных результатов: {e}", "warning")
    
    checkpoint_buffer = []
    new_results_buffer = []
    
    try:
        # Подготовка данных для обработки
        documents_to_process = []
        for idx, row in df.iterrows():
            entity_idx = f"{row.get('file_name', 'unknown')}_{idx}"
            if entity_idx not in processed_indices:
                documents_to_process.append((idx, row))
        
        stats['total_documents'] = len(documents_to_process)
        total_to_process = len(documents_to_process)
        
        if status_callback:
            status_callback(f"📊 Всего к обработке: {total_to_process} документов")
        
        # Обработка документов
        for proc_idx, (idx, row) in enumerate(documents_to_process):
            # Проверка сигнала остановки
            if stop_flag and stop_flag():
                if status_callback:
                    status_callback("⏹️ Получен сигнал остановки")
                break
            
            file_name = row.get('file_name', f'document_{idx}')
            content = row.get('content', '')
            
            if status_callback:
                status_callback(f"📄 [{proc_idx+1}/{total_to_process}] {file_name}")
            
            # Прогресс
            if progress_callback:
                progress = (len(results) + proc_idx) / (stats['total_documents'] + len(results))
                progress_callback(progress, f"Обработано: {len(results)}/{stats['total_documents']} документов")
            
            start_time = time.time()
            
            try:
                # Формирование запроса
                user_prompt = f"""
                                {template.get('description', '')}

                                Документ:
                                {content[:8000]}

                                {template.get('rules', '')}

                                Извлеките следующие поля в формате JSON:
                                {json.dumps(template.get('fields', {}), ensure_ascii=False, indent=2)}
                                """

                # Отправка запроса к модели
                response = requests.post(
                    f"http://{VLLM_HOST}:{VLLM_PORT}/v1/chat/completions",
                    json={
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": template.get('system_prompt', SYSTEM_PROMPT)},
                            {"role": "user", "content": user_prompt}
                        ],
                        "temperature": 0.1,
                        "max_tokens": 2000
                    },
                    timeout=120
                )
                
                processing_time = time.time() - start_time
                
                if response.status_code == 200:
                    response_data = response.json()
                    answer = response_data['choices'][0]['message']['content']
                    
                    # Извлечение JSON
                    import re
                    json_match = re.search(r'```json\s*(\{.*?\})\s*```', answer, re.DOTALL)
                    if not json_match:
                        json_match = re.search(r'(\{.*\})', answer, re.DOTALL)
                    
                    if json_match:
                        try:
                            extracted = json.loads(json_match.group(1))
                            result_item = {
                                'file_name': file_name,
                                'content_length': len(content),
                                'processing_time_sec': round(processing_time, 2),
                                'status': 'success',
                                'success': True,
                                'entity_index': f"{file_name}_{idx}",
                                'total_entities_in_file': 1,
                                **extracted
                            }
                            results.append(result_item)
                            new_results_buffer.append(result_item)
                            stats['success'] += 1
                            stats['total_entities'] += 1
                            
                            if status_callback:
                                status_callback(f"✅ {file_name}: успешно")
                                
                        except json.JSONDecodeError as e:
                            result_item = {
                                'file_name': file_name,
                                'content_length': len(content),
                                'processing_time_sec': round(processing_time, 2),
                                'status': 'json_error',
                                'success': False,
                                'error': f"JSON decode error: {str(e)}",
                                'raw': answer[:500],
                                'entity_index': f"{file_name}_{idx}",
                                'total_entities_in_file': 0
                            }
                            results.append(result_item)
                            new_results_buffer.append(result_item)
                            stats['json_error'] += 1
                            
                            if status_callback:
                                status_callback(f"⚠️ {file_name}: ошибка JSON")
                    else:
                        result_item = {
                            'file_name': file_name,
                            'content_length': len(content),
                            'processing_time_sec': round(processing_time, 2),
                            'status': 'no_json',
                            'success': False,
                            'error': 'No JSON found in response',
                            'raw': answer[:500],
                            'entity_index': f"{file_name}_{idx}",
                            'total_entities_in_file': 0
                        }
                        results.append(result_item)
                        new_results_buffer.append(result_item)
                        stats['no_json'] += 1
                        
                        if status_callback:
                            status_callback(f"⚠️ {file_name}: JSON не найден")
                else:
                    result_item = {
                        'file_name': file_name,
                        'content_length': len(content),
                        'processing_time_sec': round(processing_time, 2),
                        'status': 'api_error',
                        'success': False,
                        'error': f"API error: {response.status_code}",
                        'entity_index': f"{file_name}_{idx}",
                        'total_entities_in_file': 0
                    }
                    results.append(result_item)
                    new_results_buffer.append(result_item)
                    stats['api_error'] += 1
                    
                    if status_callback:
                        status_callback(f"❌ {file_name}: ошибка API {response.status_code}")
                        
            except Exception as e:
                processing_time = time.time() - start_time
                result_item = {
                    'file_name': file_name,
                    'content_length': len(content),
                    'processing_time_sec': round(processing_time, 2),
                    'status': 'api_error',
                    'success': False,
                    'error': str(e)[:200],
                    'entity_index': f"{file_name}_{idx}",
                    'total_entities_in_file': 0
                }
                results.append(result_item)
                new_results_buffer.append(result_item)
                stats['api_error'] += 1
                
                if status_callback:
                    status_callback(f"❌ {file_name}: {str(e)[:50]}")
            
            # Сохраняем чекпоинт каждые 5 документов
            checkpoint_buffer.append(f"{file_name}_{idx}")
            if checkpoint_enabled and len(checkpoint_buffer) >= 5:
                save_checkpoint(checkpoint_buffer)
                checkpoint_buffer.clear()
            
            # Сохраняем промежуточные результаты каждые 10 документов
            if save_partial and len(new_results_buffer) >= 10:
                save_partial_results(new_results_buffer)
                new_results_buffer.clear()
        
        # Финальное сохранение
        if checkpoint_buffer:
            save_checkpoint(checkpoint_buffer)
        if new_results_buffer:
            save_partial_results(new_results_buffer)
            
    except Exception as e:
        log(f"❌ Ошибка в процессе обработки: {e}", "error")
        raise
    
    stats['end_time'] = time.time()
    stats['total_time_seconds'] = stats['end_time'] - stats['start_time']
    
    return results, stats


