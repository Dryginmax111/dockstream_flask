import streamlit as st
from enum import Enum
from typing import List, Dict, Optional

def render():
    class MenuItem:
        def __init__(self, id: str, title: str, icon: str = "", children: List = None):
            self.id = id
            self.title = title
            self.icon = icon
            self.children = children or []
            self.parent = None

            # Устанавливаем родителя для детей
            for child in self.children:
                child.parent = self

        def render(self, level: int = 0):
            """Рекурсивный рендеринг меню"""
            indent = "  " * level

            # Определяем стиль в зависимости от уровня
            button_style = {
                0: {"type": "primary", "icon": self.icon},
                1: {"type": "secondary", "icon": "  ▸"},
                2: {"type": "secondary", "icon": "    •"}
            }.get(level, {"type": "secondary", "icon": ""})

            # Создаем уникальный ключ
            button_key = f"{self.id}_{level}"

            # Проверяем, активен ли элемент
            is_active = st.session_state.get('active_menu') == self.id

            # Отображаем элемент
            if st.button(
                f"{button_style['icon']} {self.title}",
                key=button_key,
                use_container_width=True,
                type="primary" if is_active else button_style["type"]
            ):
                st.session_state.active_menu = self.id
                st.session_state.menu_path = self.get_path()
                st.rerun()

            # Если элемент активен и есть дети, показываем их
            if is_active and self.children:
                for child in self.children:
                    child.render(level + 1)

        def get_path(self) -> List[str]:
            """Получаем путь к элементу"""
            path = []
            current = self
            while current:
                path.insert(0, current.title)
                current = current.parent
            return path

    # Создаем структуру меню
    menu_structure = MenuItem("root", "Главное меню", "🏠", [
        MenuItem("dashboard", "Обработка", "🗳️"),
        MenuItem("documents", "Документы", "📄", [
            MenuItem("incoming", "Входящие", "📥", [
                MenuItem("incoming_new", "Новые"),
                MenuItem("incoming_pending", "На рассмотрении"),
                MenuItem("incoming_archive", "Архив")
            ]),
            MenuItem("outgoing", "Исходящие", "📤", [
                MenuItem("outgoing_drafts", "Черновики"),
                MenuItem("outgoing_sent", "Отправленные")
            ]),
            MenuItem("templates", "Шаблоны", "📋")
        ]),
        MenuItem("analytics", "Аналитика", "📈", [
            MenuItem("reports", "Отчеты", "📑"),
            MenuItem("charts", "Диаграммы", "📊"),
            MenuItem("export", "Экспорт", "💾")
        ]),
        MenuItem("settings", "Настройки", "⚙️", [
            MenuItem("profile", "Профиль", "👤"),
            MenuItem("notifications", "Уведомления", "🔔"),
            MenuItem("security", "Безопасность", "🔒")
        ])
    ])

    # Инициализация состояния
    if 'active_menu' not in st.session_state:
        st.session_state.active_menu = "dashboard"
    if 'menu_path' not in st.session_state:
        st.session_state.menu_path = ["Главное меню", "Дашборд"]

    # Приложение
    st.set_page_config(page_title="Рекурсивное меню", layout="wide")

    # Sidebar с рекурсивным меню
    with st.sidebar:
        st.header("🗺️ Навигация")

        # Рендерим все меню
        for child in menu_structure.children:
            child.render()

    # Хлебные крошки
    st.write(" → ".join(st.session_state.menu_path))
    st.divider()

    # Контент в зависимости от выбора
    active_id = st.session_state.active_menu

    # Находим активный элемент
    def find_menu_item(root: MenuItem, target_id: str) -> Optional[MenuItem]:
        if root.id == target_id:
            return root
        for child in root.children:
            result = find_menu_item(child, target_id)
            if result:
                return result
        return None

    active_item = find_menu_item(menu_structure, active_id)

    if active_item:
        st.title(f"{active_item.icon} {active_item.title}")

        # Пример контента
        if active_id == "dashboard":
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Показатель 1", "123", "+12%")
            with col2:
                st.metric("Показатель 2", "456", "-3%")

        elif "incoming" in active_id:
            st.info(f"Раздел: {active_item.title}")
            # Тут можно добавить таблицу или форму

        elif active_id == "reports":
            st.success("Генерация отчетов")
            report_type = st.selectbox("Тип отчета", ["Ежедневный", "Еженедельный", "Ежемесячный"])
