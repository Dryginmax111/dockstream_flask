# plugins/templates.py
import json
import time
from pathlib import Path
import streamlit as st
from .ui_utils import log, get_unique_key
from .config import TEMPLATES_DIR, DEFAULT_TEMPLATES_BASENAMES, SYSTEM_PROMPT
from typing import Dict, List, Optional, Any
import uuid


def load_templates() -> Dict[str, Dict]:
    """
    Загружает все шаблоны из папки TEMPLATES_DIR.
    Добавляем поле info_prompt по умолчанию, если его нет.
    """
    templates = {}
    
    if not TEMPLATES_DIR.exists():
        TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
        return templates
    
    for json_file in TEMPLATES_DIR.glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                template = json.load(f)
            
            # Добавляем поле info_prompt по умолчанию, если его нет
            if "info_prompt" not in template:
                template["info_prompt"] = ""
            
            # Сохраняем с ID = имя файла без расширения
            template_id = json_file.stem
            templates[template_id] = template
            
        except Exception as e:
            log(f"Ошибка загрузки шаблона {json_file.name}: {e}", "error")
    
    return templates


def save_template(template_id: str, template_data: Dict) -> bool:
    """
    Сохраняет шаблон в JSON файл.
    Убеждаемся, что поле info_prompt присутствует.
    """
    try:
        # Убедимся, что поле info_prompt есть в данных
        if "info_prompt" not in template_data:
            template_data["info_prompt"] = ""
        
        # Проверяем обязательные поля
        required_fields = ["name", "description", "fields"]
        for field in required_fields:
            if field not in template_data:
                log(f"❌ В шаблоне отсутствует обязательное поле: {field}", "error")
                return False
        
        # Сохраняем
        template_path = TEMPLATES_DIR / f"{template_id}.json"
        with open(template_path, 'w', encoding='utf-8') as f:
            json.dump(template_data, f, ensure_ascii=False, indent=2)
        
        log(f"✅ Шаблон сохранен: {template_data.get('name', template_id)}", "ok")
        return True
        
    except Exception as e:
        log(f"❌ Ошибка сохранения шаблона {template_id}: {e}", "error")
        return False
    
def delete_template(template_id: str) -> bool:
    if template_id in DEFAULT_TEMPLATES_BASENAMES:
        log(f"⚠️ Нельзя удалить системный шаблон: {template_id}", "warn")
        return False
    try:
        template_file = TEMPLATES_DIR / f"{template_id}.json"
        if template_file.exists():
            # Безопасно читаем текущее состояние шаблонов — если его нет,
            # не падаем с AttributeError, а просто удаляем файл.
            templates_in_state = st.session_state.get("templates") or {}
            template_name = (
                templates_in_state.get(template_id, {}).get('name', template_id)
                if isinstance(templates_in_state, dict) else template_id
            )
            template_file.unlink()
            if isinstance(templates_in_state, dict) and template_id in templates_in_state:
                del templates_in_state[template_id]
                st.session_state.templates = templates_in_state
            log(f"🗑️ Удален шаблон: {template_name}", "info")
            return True
    except Exception as e:
        log(f"❌ Ошибка удаления шаблона: {e}", "error")
    return False

def generate_prompt_from_template(template: Dict) -> str:
    """
    Генерирует промпт из шаблона.
    Поле info_prompt НЕ включается в промпт для модели.
    """
    prompt_parts = []
    
    # Добавляем описание промпта (если есть)
    if template.get("description"):
        prompt_parts.append(template["description"])
    
    # Добавляем системный промпт (если есть)
    if template.get("system_prompt"):
        prompt_parts.append(f"System: {template['system_prompt']}")
    
    # Добавляем правила извлечения (если есть)
    if template.get("rules"):
        rules_text = template["rules"]
        if isinstance(rules_text, str):
            # Если правила в виде строки, разбиваем на строки
            rules_lines = [line.strip() for line in rules_text.split("\n") if line.strip()]
            if rules_lines:
                prompt_parts.append("Правила извлечения:")
                for rule in rules_lines:
                    prompt_parts.append(f"- {rule}")
    
    # Добавляем поля для извлечения
    fields = template.get("fields", {})
    if fields:
        prompt_parts.append("Извлеки следующие поля:")
        for field_name, field_desc in fields.items():
            prompt_parts.append(f"- {field_name}: {field_desc}")
    
    # Добавляем формат вывода
    prompt_parts.append("\nВерни ответ в формате JSON:")
    prompt_parts.append("{")
    for field_name in fields.keys():
        prompt_parts.append(f'  "{field_name}": "<значение>",')
    prompt_parts.append('  "success": true/false,')
    prompt_parts.append('  "error": "сообщение об ошибке (если success=false)"')
    prompt_parts.append("}")
    
    # Объединяем все части
    return "\n".join(prompt_parts)

def extract_fields_from_template(template: dict) -> set:
    return set(template.get("fields", {}).keys())

def initialize_template_fields(template_id: str):
    """
    Инициализирует поля шаблона в session_state.
    Добавляем поле info_prompt.
    """
    if "template_fields" not in st.session_state:
        st.session_state.template_fields = {}
    
    if "templates" not in st.session_state:
        st.session_state.templates = load_templates()
    
    templates = st.session_state.templates
    
    if template_id not in templates:
        log(f"Шаблон {template_id} не найден", "error")
        return
    
    template = templates[template_id]
    
    # Инициализируем поля ввода для текстовых полей шаблона
    # info_prompt НЕ нужно инициализировать здесь, так как это поле только для отображения
    
    # Описание промпта
    if f"desc_{template_id}" not in st.session_state:
        st.session_state[f"desc_{template_id}"] = template.get("description", "")
    
    # Системный промпт
    if f"system_{template_id}" not in st.session_state:
        st.session_state[f"system_{template_id}"] = template.get("system_prompt", "")
    
    # Правила извлечения
    if f"rules_{template_id}" not in st.session_state:
        st.session_state[f"rules_{template_id}"] = template.get("rules", "")
    
    # Инициализируем список полей для извлечения
    if template_id not in st.session_state.template_fields:
        fields = template.get("fields", {})
        field_list = []
        
        for field_name, field_desc in fields.items():
            field_list.append({
                "id": str(uuid.uuid4())[:8],
                "name": field_name,
                "description": field_desc
            })
        
        st.session_state.template_fields[template_id] = field_list

def add_template_field(template_id: str):
    if template_id not in st.session_state.template_fields:
        st.session_state.template_fields[template_id] = []
    field_list = st.session_state.template_fields[template_id]
    field_list.append({"id": get_unique_key("field"), "name": "", "description": ""})


def remove_template_field(template_id: str, field_id: str):
    field_list = st.session_state.template_fields.get(template_id, [])
    field_list[:] = [f for f in field_list if f["id"] != field_id]


def get_template_fields_dict(template_id: str) -> dict:
    field_list = st.session_state.template_fields.get(template_id, [])
    return {
        f["name"].strip(): f["description"].strip()
        for f in field_list if f["name"].strip()
    }


def render_template_editor():
    """
    Рендерит интерфейс редактирования шаблонов.
    Добавляем поле для info_prompt.
    """
    st.markdown("---")
    st.markdown("### 📝 Редактор шаблонов")
    
    # Загружаем шаблоны
    templates = load_templates()
    
    if not templates:
        st.info("Нет шаблонов. Создайте новый.")
        return
    
    # Получаем список всех шаблонов
    template_names = list(templates.keys())
    
    # ИНИЦИАЛИЗАЦИЯ: если editing_template не установлен, устанавливаем первый шаблон
    if not hasattr(st.session_state, 'editing_template') or st.session_state.editing_template not in templates:
        st.session_state.editing_template = template_names[0] if template_names else None
    
    # ВАЖНО: Используем отдельный ключ для отслеживания предыдущего значения
    if 'prev_editing_template' not in st.session_state:
        st.session_state.prev_editing_template = st.session_state.editing_template
    
    # Определяем текущий выбранный шаблон
    current_template_id = st.session_state.editing_template
    
    # Показываем уведомление о выбранном шаблоне
    if current_template_id in templates:
        template_name = templates[current_template_id].get("name", current_template_id)
        st.success(f"📝 Редактирование шаблона: **{template_name}**")
    
    # Выбор шаблона для редактирования (выпадающий список)
    # ВАЖНО: Используем key с уникальным значением, чтобы принудительно обновлять selectbox
    selectbox_key = f"template_editor_select_{current_template_id}"
    
    # Находим индекс текущего шаблона в списке
    if current_template_id in template_names:
        current_index = template_names.index(current_template_id)
    else:
        current_index = 0
        if template_names:
            current_template_id = template_names[0]
            st.session_state.editing_template = current_template_id
    
    # Создаем selectbox с текущим индексом
    selected_index = st.selectbox(
        "Выберите шаблон для редактирования",
        options=range(len(template_names)),
        format_func=lambda i: templates[template_names[i]].get("name", template_names[i]),
        index=current_index,
        key=selectbox_key
    )
    
    # Получаем выбранный ID из индекса
    selected_in_select = template_names[selected_index]
    
    # Если выбор в выпадающем списке отличается от редактируемого шаблона
    if selected_in_select != current_template_id:
        st.session_state.editing_template = selected_in_select
        st.rerun()
    
    # Если текущий шаблон изменился с прошлого раза (например, через кнопку "Редактировать")
    if st.session_state.prev_editing_template != current_template_id:
        st.session_state.prev_editing_template = current_template_id
        # Здесь можно добавить дополнительную логику при смене шаблона
        # Например, очистку кэша полей
        st.rerun()
    
    # Проверяем, что шаблон существует
    if current_template_id not in templates:
        st.error(f"Шаблон {current_template_id} не найден")
        return
    
    template = templates[current_template_id]
    
    # Показываем дополнительную информацию о текущем шаблоне
    st.info(f"🔹 ID шаблона: `{current_template_id}`")
    
    st.markdown("---")
    
    # Поля редактирования
    col1, col2 = st.columns(2)
    
    with col1:
        template["name"] = st.text_input(
            "Название шаблона *",
            value=template.get("name", ""),
            key=f"name_{current_template_id}",
            help="Уникальное название шаблона"
        )
    
    with col2:
        template["info_prompt"] = st.text_area(
            "Описание для пользователя",
            value=template.get("info_prompt", ""),
            height=100,
            key=f"info_{current_template_id}",
            help="Это описание будет показано пользователю при выборе шаблона. НЕ включается в промпт для модели!"
        )
    
    # Основные поля промпта
    template["description"] = st.text_area(
        "Описание промпта (для модели) *",
        value=template.get("description", ""),
        height=150,
        key=f"desc_{current_template_id}",
        help="Это описание будет включено в промпт для модели"
    )
    
    template["system_prompt"] = st.text_area(
        "Системный промпт (опционально)",
        value=template.get("system_prompt", ""),
        height=100,
        key=f"system_{current_template_id}",
        help="Системные инструкции для модели"
    )
    
    template["rules"] = st.text_area(
        "Правила извлечения (по одному на строку)",
        value=template.get("rules", ""),
        height=200,
        key=f"rules_{current_template_id}",
        help="Дополнительные правила извлечения"
    )
    
    # Редактор полей для извлечения
    st.markdown("#### 📋 Поля для извлечения")
    
    # Инициализируем поля в session_state если нужно
    if "template_fields" not in st.session_state:
        st.session_state.template_fields = {}
    
    if current_template_id not in st.session_state.template_fields:
        # Загружаем поля из шаблона
        fields = template.get("fields", {})
        field_list = []
        for field_name, field_desc in fields.items():
            field_list.append({
                "id": str(uuid.uuid4())[:8],
                "name": field_name,
                "description": field_desc
            })
        st.session_state.template_fields[current_template_id] = field_list
    else:
        field_list = st.session_state.template_fields[current_template_id]
    
    # Отображаем поля
    for i, field in enumerate(field_list):
        col_name, col_desc, col_del = st.columns([2, 3, 1])
        
        with col_name:
            field["name"] = st.text_input(
                "Название поля",
                value=field.get("name", ""),
                key=f"field_name_{current_template_id}_{i}",
                placeholder="field_name"
            )
        
        with col_desc:
            field["description"] = st.text_input(
                "Описание поля",
                value=field.get("description", ""),
                key=f"field_desc_{current_template_id}_{i}",
                placeholder="что извлечь"
            )
        
        with col_del:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️", key=f"del_{current_template_id}_{i}", use_container_width=True):
                field_list.pop(i)
                st.rerun()
    
    # Кнопка добавления поля
    if st.button("➕ Добавить поле", key=f"add_field_{current_template_id}", use_container_width=True):
        field_list.append({
            "id": str(uuid.uuid4())[:8],
            "name": "",
            "description": ""
        })
        st.rerun()
    
    # Кнопки сохранения
    st.markdown("---")
    col_save, col_delete = st.columns(2)
    
    with col_save:
        if st.button("💾 Сохранить шаблон", type="primary", use_container_width=True, key=f"save_{current_template_id}"):
            # Собираем поля в словарь
            fields_dict = {}
            for field in field_list:
                if field["name"] and field["description"]:
                    fields_dict[field["name"]] = field["description"]
            
            template["fields"] = fields_dict
            
            # Сохраняем шаблон
            if save_template(current_template_id, template):
                st.success("✅ Шаблон сохранен!")
                # Обновляем список шаблонов в session_state
                st.session_state.templates = load_templates()
                st.rerun()
            else:
                st.error("❌ Ошибка сохранения шаблона")
    
    with col_delete:
        if st.button("🗑️ Удалить шаблон", type="secondary", use_container_width=True, key=f"delete_{current_template_id}"):
            if delete_template(current_template_id):
                st.success("✅ Шаблон удален!")
                if current_template_id in st.session_state.template_fields:
                    del st.session_state.template_fields[current_template_id]
                
                # Сбрасываем editing_template на первый доступный шаблон
                remaining_templates = load_templates()
                if remaining_templates:
                    st.session_state.editing_template = list(remaining_templates.keys())[0]
                else:
                    st.session_state.editing_template = None
                
                # Обновляем список шаблонов
                st.session_state.templates = remaining_templates
                st.rerun()
            else:
                st.error("❌ Ошибка удаления шаблона")



                
def render_template_management():
    """
    Рендерит интерфейс управления шаблонами.
    Красивый и компактный вид существующих шаблонов в общем стиле.
    """
    # st.markdown("### 📁 Управление шаблонами")
    
    # Создание нового шаблона
    with st.expander("➕ Создать новый шаблон", expanded=False):
        col_new1, col_new2 = st.columns([2, 1])
        
        with col_new1:
            new_template_name = st.text_input("Название нового шаблона")
        with col_new2:
            st.markdown("<br>", unsafe_allow_html=True)
            create_btn = st.button("Создать шаблон", type="primary", use_container_width=True)
        
        new_template_info = st.text_area(
            "Описание для пользователя",
            height=80,
            help="Это описание будет показано пользователю при выборе шаблона"
        )
        
        if create_btn:
            if not new_template_name:
                st.error("Введите название шаблона")
                return
            
            # Создаем базовую структуру шаблона
            template_id = new_template_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            template_data = {
                "name": new_template_name,
                "info_prompt": new_template_info,
                "description": "",
                "system_prompt": "",
                "rules": "",
                "fields": {}
            }
            
            # Сохраняем шаблон
            if save_template(template_id, template_data):
                st.success(f"✅ Шаблон '{new_template_name}' создан!")
                st.info("Теперь откройте редактор шаблонов, чтобы заполнить поля")
                st.rerun()
            else:
                st.error("❌ Ошибка создания шаблона")
    
    st.markdown("---")
    
    # Список существующих шаблонов
    templates = load_templates()
    
    if not templates:
        st.markdown("""
            <div style="
                background: rgba(59, 130, 246, 0.15);
                border-left: 4px solid #3b82f6;
                color: #FFD700;
                padding: 16px;
                border-radius: 8px;
                margin: 16px 0;
                text-align: center;
            ">
                <span style="font-size: 24px;">📭</span><br>
                <strong>Нет сохраненных шаблонов</strong><br>
                <small style="color: #94a3b8; font-size: 14px;">Создайте первый шаблон выше</small>
            </div>
        """, unsafe_allow_html=True)
        return
    
    # st.markdown(f"### 📋 Существующие шаблоны ({len(templates)})")
    with st.expander(f"📋 Существующие шаблоны ({len(templates)})", expanded=True):
        # Фильтр и сортировка
        col_filter, col_sort = st.columns([2, 2])

        with col_filter:
            search_term = st.text_input("🔍 Поиск по названию", placeholder="Введите название...")

        with col_sort:
            sort_option = st.selectbox(
                "Сортировка",
                ["По названию (А-Я)", "По названию (Я-А)", "По количеству полей", "По дате изменения"]
            )

        # Фильтрация шаблонов
        filtered_templates = {}
        for template_id, template in templates.items():
            if search_term:
                search_lower = search_term.lower()
                name_lower = template.get("name", "").lower()
                info_lower = template.get("info_prompt", "").lower()

                if search_lower not in name_lower and search_lower not in info_lower:
                    continue

            filtered_templates[template_id] = template

        if not filtered_templates:
            st.markdown("""
                <div style="
                    background: rgba(245, 158, 11, 0.15);
                    border-left: 4px solid #f59e0b;
                    color: #FFD700;
                    padding: 16px;
                    border-radius: 8px;
                    margin: 16px 0;
                    text-align: center;
                ">
                    <span style="font-size: 24px;">🔍</span><br>
                    <strong>Шаблоны не найдены</strong><br>
                    <small style="color: #94a3b8; font-size: 14px;">Попробуйте другой запрос поиска</small>
                </div>
            """, unsafe_allow_html=True)
            return

        # Сортировка шаблонов
        sorted_items = list(filtered_templates.items())

        if sort_option == "По названию (А-Я)":
            sorted_items.sort(key=lambda x: x[1].get("name", "").lower())
        elif sort_option == "По названию (Я-А)":
            sorted_items.sort(key=lambda x: x[1].get("name", "").lower(), reverse=True)
        elif sort_option == "По количеству полей":
            sorted_items.sort(key=lambda x: len(x[1].get("fields", {})), reverse=True)
        elif sort_option == "По дате изменения":
            sorted_items.sort(key=lambda x: x[0], reverse=True)

        # Отображение шаблонов в виде карточек
        template_cols = st.columns(2)

        for idx, (template_id, template) in enumerate(sorted_items):
            with template_cols[idx % 2]:
                # Определяем цвет и иконку в зависимости от количества полей
                field_count = len(template.get("fields", {}))

                if field_count == 0:
                    border_color = "#f59e0b"  # orange
                    status_icon = "⚠️"
                    status_color = "#f59e0b"
                    status_text = f"Пустой • {field_count} полей"
                elif field_count < 5:
                    border_color = "#3b82f6"  # blue
                    status_icon = "📄"
                    status_color = "#3b82f6"
                    status_text = f"Простой • {field_count} полей"
                else:
                    border_color = "#10b981"  # green
                    status_icon = "📊"
                    status_color = "#10b981"
                    status_text = f"Сложный • {field_count} полей"

                # Информация о шаблоне
                template_name = template.get("name", template_id)
                info_prompt = template.get("info_prompt", "")


                st.markdown(f"""
                    <div style="
                        background: rgba(59, 130, 246, 0.15);
                        border-left: 4px solid {border_color};
                        color: #FFD700;
                        padding: 14px;
                        border-radius: 8px;
                        margin: 10px 0;
                    ">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                            <div style="font-weight: 600; font-size: 16px; margin-bottom: 4px;">
                                {template_name}
                            </div>
                            <div style="color: #94a3b8; font-size: 11px;">
                                    {template_id}
                            </div>
                        </div>
                        <div style="color: #cbd5e1; font-size: 13px; line-height: 1.4; margin-top: 8px;">
                             {info_prompt[:120] + "..." if len(info_prompt) > 120 else info_prompt if info_prompt else "<em style='color: #64748b;'>Нет описания для пользователя</em>"}
                         </div>
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 8px;">
                            <div style="color: {status_color}; font-size: 12px; font-weight: 500;">
                                {status_icon} {status_text}
                            </div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                # Кнопки управления под карточкой
                col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])

                with col_btn1:
                    if st.button(
                        "✏️ Редактировать",
                        key=f"edit_btn_{template_id}",
                        use_container_width=True,
                        help="Редактировать этот шаблон"
                    ):
                        # Устанавливаем выбранный шаблон для редактирования
                        st.session_state.editing_template = template_id
                        # Устанавливаем флаг, что нужно перейти к редактору
                        st.session_state.show_template_editor = True
                        st.rerun()

                with col_btn2:
                    # Быстрый просмотр
                    with st.popover("👁️ Обзор", help="Быстрый просмотр",
                        use_container_width=True,):
                        st.markdown(f"**Название:** {template_name}")
                        st.markdown(f"**ID:** `{template_id}`")
                        st.markdown(f"**Статус:** {status_icon} {field_count} полей")

                        if info_prompt:
                            st.markdown("**Описание:**")
                            st.info(info_prompt)

                        description = template.get("description", "")
                        if description:
                            st.markdown("**Промпт для модели:**")
                            st.text(description[:150] + "..." if len(description) > 150 else description)

                        # Список полей
                        fields = template.get("fields", {})
                        if fields:
                            st.markdown("**Список полей:**")
                            for field_name, field_desc in fields.items():
                                st.text(f"• {field_name}: {field_desc[:40]}...")

                with col_btn3:
                    # Кнопка удаления
                    if st.button(
                        "🗑️ Удалить",
                        key=f"del_btn_{template_id}",
                        help="Удалить этот шаблон",
                        type="secondary",
                        use_container_width=True
                    ):
                        if delete_template(template_id):
                            st.success(f"✅ Шаблон '{template_name}' удален!")
                            st.rerun()
                        else:
                            st.error("❌ Ошибка удаления шаблона")
    
    # Статистика
    st.markdown("---")
    
    total_templates = len(templates)
    total_fields = sum(len(t.get("fields", {})) for t in templates.values())
    empty_templates = sum(1 for t in templates.values() if len(t.get("fields", {})) == 0)
    avg_fields = total_fields / total_templates if total_templates > 0 else 0
    
    # Красивые карточки статистики
    col_stats1, col_stats2, col_stats3, col_stats4 = st.columns(4)
    
    with col_stats1:
        st.markdown(f"""
            <div style="
                background: rgba(59, 130, 246, 0.15);
                border-left: 4px solid #3b82f6;
                color: #FFD700;
                padding: 12px;
                border-radius: 8px;
                text-align: center;
            ">
                <div style="font-weight: 600; font-size: 18px;">{total_templates}</div>
                <div style="color: #94a3b8; font-size: 12px;">Шаблонов</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col_stats2:
        st.markdown(f"""
            <div style="
                background: rgba(16, 185, 129, 0.15);
                border-left: 4px solid #10b981;
                color: #FFD700;
                padding: 12px;
                border-radius: 8px;
                text-align: center;
            ">
                <div style="font-weight: 600; font-size: 18px;">{total_fields}</div>
                <div style="color: #94a3b8; font-size: 12px;">Всего полей</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col_stats3:
        st.markdown(f"""
            <div style="
                background: rgba(245, 158, 11, 0.15);
                border-left: 4px solid #f59e0b;
                color: #FFD700;
                padding: 12px;
                border-radius: 8px;
                text-align: center;
            ">
                <div style="font-weight: 600; font-size: 18px;">{empty_templates}</div>
                <div style="color: #94a3b8; font-size: 12px;">Пустых</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col_stats4:
        st.markdown(f"""
            <div style="
                background: rgba(168, 85, 247, 0.15);
                border-left: 4px solid #a855f7;
                color: #FFD700;
                padding: 12px;
                border-radius: 8px;
                text-align: center;
            ">
                <div style="font-weight: 600; font-size: 18px;">{avg_fields:.1f}</div>
                <div style="color: #94a3b8; font-size: 12px;">Среднее полей</div>
            </div>
        """, unsafe_allow_html=True)
