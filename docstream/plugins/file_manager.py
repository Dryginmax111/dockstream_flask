import streamlit as st
import os
import pandas as pd
import time
import datetime
import warnings
import shutil

warnings.filterwarnings('ignore')

from streamlit_option_menu import option_menu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pathlib import Path
from .config import VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR, MODELS_DIR, PROJECT_ROOT, SEARCH_BASE_PATH, SCANS_BASE_PATH, RESULTS_BASE_PATH, BASE_PATH, CONFIG_DIR, TARGET_BASE, title_name, sidebar_title_name, TMP_DIR

def render():
    st.set_page_config(
        page_title="📁 Файлы и папки",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items=None
    )
    # Кастомные стили
    st.markdown("""
    <style>
    .log-container {
        background: #0a0a0a;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 12px;
        max-height: 400px;
        overflow-y: auto;
        font-family: monospace;
        font-size: 14px;
        white-space: pre-wrap;
    }
    .file-row {
        display: flex; align-items: center; gap: 12px;
        padding: 8px 0;
        border-bottom: 1px solid #222;
    }
    .file-name { font-weight: 500; }
    .file-size { color: #777; font-size: 13px; }
    .file-date { color: #555; font-size: 12px; }
    .delete-btn { background: #dc2626; color: white; border: none; 
                  padding: 4px 10px; border-radius: 4px; cursor: pointer; }
    .delete-btn:hover { background: #b91c1c; }
    .checkbox-label { display: flex; align-items: center; gap: 6px; }
    </style>
    """, unsafe_allow_html=True)
    
    main()
    
    
def init_session_state():
    defaults = {
        'processing': False,
        'logs': [],
        'results': None,
        'stats': {},
        'current_progress': 0,
        'current_file': '',
        'selected_folder': '',
        'processing_complete': False,
        'processing_start_time': None,
        'supported_extensions': ['.pdf', '.doc', '.docx', '.txt', '.xlsx', '.xls', '.csv'],
        # ВАЖНО: было жёстко '/home/datalab/nfs/files' — теперь берём из config.py,
        # чтобы учитывались DOCSTREAM_DATA_ROOT / .local_root.
        'base_folder': str(BASE_PATH),
        'available_folders': [],
        'last_saved_path': None,
        'scans_copied': False,
        'scans_count': 0,
        'search_results': None,
        'search_query': '',
        'search_type': 'any',
        'excluded_folders': ['.ipynb_checkpoints', '.git', '.svn', '.hg', '__pycache__',
                            '.idea', '.vscode', 'node_modules', '.DS_Store', 'Thumbs.db']
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# === Функции ===
def get_free_gb(path: Path) -> float:
    try:
        s = os.statvfs(path)
        return (s.f_frsize * s.f_bavail) / (1024**3)
    except:
        return 0.0

def sizeof_fmt(num, suffix="B"):
    for unit in ["", "K", "M", "G", "T"]:
        if abs(num) < 1024.0:
            return f"{num:3.1f} {unit}{suffix}"
        num /= 1024.0
    return f"{num:.1f} P{suffix}"

def get_dir_size(path: Path) -> int:
    total = 0
    try:
        for entry in path.rglob("*"):
            if entry.is_file():
                total += entry.stat().st_size
    except:
        pass
    return total            

def info_blok(path):
    free_gb = get_free_gb(path)
    st.sidebar.metric("💾 Свободное место в DataLab", f"{free_gb:.1f} ГБ")
    # st.sidebar.markdown(f"`{path}`")
    st.markdown("---")  

            
def folder_data(files_names, path_name, unique_prefix=""):
    # === НОВЫЙ ЭКСПАНДЕР ДЛЯ УПРАВЛЕНИЯ ФАЙЛАМИ В NFS/DATA ===
    with st.expander(files_names, expanded=True):
        # Создаем контейнер для кнопки обновления
        refresh_container = st.container()

        # st.error(f"Внимание! Действие удаления безвозвратно удалит выбранный архив")
        st.warning("⚠️ Внимание! Действие удаления безвозвратно удалит выбранный архив")
        # Получаем список всех файлов в path_name RESULTS_BASE_PATH
        data_files = []
        try:
            for root, dirs, files in os.walk(path_name):
                # Пропускаем системные папки
                dirs[:] = [d for d in dirs if not d.startswith('.')]

                for file in files:
                    # Пропускаем системные файлы
                    if file.startswith('.') or file.startswith('_'):
                        continue

                    file_path = Path(root) / file
                    rel_path = file_path.relative_to(path_name)
                    data_files.append({
                        'path': file_path,
                        'relative_path': str(rel_path),
                        'name': file,
                        'size': file_path.stat().st_size,
                        'modified': file_path.stat().st_mtime
                    })

            # Сортируем по дате изменения (новые сверху)
            data_files.sort(key=lambda x: x['modified'], reverse=True)

            if data_files:
                # Фильтр по расширениям
                file_exts = sorted(set(Path(f['name']).suffix.lower() for f in data_files))
                selected_exts = st.multiselect(
                    "Фильтр по типам файлов:",
                    options=file_exts,
                    default=[],
                    key=f"{unique_prefix}_filter_exts"  # Уникальный ключ
                )

                # Применяем фильтры
                filtered_files = data_files
                if selected_exts:
                    filtered_files = [f for f in filtered_files 
                                    if Path(f['name']).suffix.lower() in selected_exts]

                if filtered_files:
                    # Пагинация
                    items_per_page = 50
                    total_pages = (len(filtered_files) + items_per_page - 1) // items_per_page

                    if total_pages > 1:
                        page_num = st.number_input(
                            "Страница:",
                            min_value=1,
                            max_value=total_pages,
                            value=1,
                            key=f"{unique_prefix}_page_num"  # Уникальный ключ
                        )
                        start_idx = (page_num - 1) * items_per_page
                        end_idx = min(start_idx + items_per_page, len(filtered_files))
                        display_files = filtered_files[start_idx:end_idx]
                    else:
                        display_files = filtered_files

                    # Таблица файлов
                    for file_info in display_files:
                        file_path = file_info['path']
                        file_name = file_info['name']
                        rel_path = file_info['relative_path']
                        size_mb = file_info['size'] / (1024 * 1024)
                        mod_time = time.strftime("%d.%m.%Y %H:%M", 
                                                time.localtime(file_info['modified']))

                        # Уникальный ключ для каждой записи файла с префиксом
                        file_key = f"{unique_prefix}_file_{file_name}_{int(file_info['modified'])}"

                        # Проверяем, нужно ли показывать подтверждение для этого файла
                        if f"confirm_delete_{file_key}" in st.session_state and st.session_state[f"confirm_delete_{file_key}"]:
                            # Режим подтверждения удаления
                            st.markdown(f"### ❗ Подтверждение удаления")
                            st.warning(f"Вы уверены, что хотите удалить файл `{file_name}`?")

                            col_confirm1, col_confirm2 = st.columns(2)
                            with col_confirm1:
                                if st.button("✅ Да, удалить",
                                           use_container_width=True,
                                           key=f"yes_del_{file_key}", 
                                           type="primary"):
                                    try:
                                        # Удаляем файл
                                        file_path.unlink()

                                        # Показываем сообщение об успехе
                                        success_placeholder = st.empty()
                                        # success_placeholder.success(f"✅ Файл `{file_name}` успешно удален")

                                        # Очищаем состояние подтверждения
                                        st.session_state[f"confirm_delete_{file_key}"] = False

                                        # Обновляем список файлов
                                        time.sleep(1)
                                        st.rerun()
                                    except Exception as e:
                                        st.error(f"❌ Ошибка удаления: {e}")
                            with col_confirm2:
                                if st.button("❌ Отмена",
                                           use_container_width=True,
                                           key=f"no_del_{file_key}"):
                                    st.session_state[f"confirm_delete_{file_key}"] = False
                                    st.rerun()

                            st.markdown("---")
                        else:
                            # Обычный режим отображения файла
                            col_info, col_dl, col_del = st.columns([5, 1, 1], gap="small")

                            with col_info:
                                # Определяем иконку по типу файла
                                ext = Path(file_name).suffix.lower()
                                icon = "📄"
                                if ext in ['.pdf']:
                                    icon = "📕"
                                elif ext in ['.xlsx', '.xls']:
                                    icon = "📊"
                                elif ext in ['.csv']:
                                    icon = "📋"
                                elif ext in ['.feather']:
                                    icon = "🐦"
                                elif ext in ['.json']:
                                    icon = "⚙️"
                                elif ext in ['.txt']:
                                    icon = "📝"
                                elif ext in ['.zip']:
                                    icon = "📦"

                                # st.markdown(f"""
                                # `{file_name}`  \n<small>📏 {size_mb:.2f} МБ • 📅 {mod_time}</small>
                                # """, 
                                #           unsafe_allow_html=True)
                                
                                st.markdown(f"""<div style="
                                    background: rgba(59, 130, 246, 0.15);
                                    border-left: 4px solid #3b82f6;
                                    color: #93c5fd;
                                    padding: 10px;
                                    border-radius: 8px;
                                    margin: 10px 0;
                                ">{file_name}<br>
                                <small style="font-size: 10px;" >📏 {size_mb:.2f} МБ   📅 {mod_time}</small>
                                </div>
                               """, unsafe_allow_html=True)
                                
                                
                                
                                # st.markdown("---")
                            with col_dl:
                                st.markdown("<br>", unsafe_allow_html=True)
                                # Кнопка скачивания
                                try:
                                    with open(file_path, "rb") as f:
                                        st.download_button(
                                            "⬇️ Скачать",
                                            data=f.read(),
                                            file_name=file_name,
                                            use_container_width=True,
                                            mime="application/octet-stream",
                                            key=f"dl_{file_key}",  # Уникальный ключ
                                            help="Скачать файл"
                                        )
                                except Exception as e:
                                    st.error("❌")

                            with col_del:
                                st.markdown("<br>", unsafe_allow_html=True)
                                # Кнопка удаления - переключает в режим подтверждения
                                if st.button("🗑️ Удалить",
                                           use_container_width=True,
                                           key=f"init_del_{file_key}",  # Уникальный ключ
                                           help="Удалить файл"):
                                    # Устанавливаем флаг подтверждения для этого файла
                                    st.session_state[f"confirm_delete_{file_key}"] = True
                                    st.rerun()

                    # Статистика и кнопка обновления
                    st.markdown("---")

                    # Контейнер для статистики и кнопки обновления
                    # stat_col, refresh_col = st.columns([3, 1])

                    # with stat_col:
                    total_size_mb = sum(f['size'] for f in filtered_files) / (1024 * 1024)
                    st.caption(f"📊 Показано: `{len(display_files)}` из `{len(filtered_files)}` файлов • "
                             f"Общий размер: `{total_size_mb:.2f}` МБ")

                    # with refresh_col:
                    # Кнопка обновления списка файлов
                    if st.button("🔄 Обновить", 
                               use_container_width=True,
                               key=f"{unique_prefix}_refresh_btn",  # Уникальный ключ
                               help="Обновить список файлов в папке"):
                        # Очищаем кэш и перезагружаем страницу
                        st.rerun()

                else:
                    st.warning("📭 Файлы не найдены по указанным критериями")

                    # Добавляем кнопку обновления
                    if st.button("🔄 Обновить", 
                               use_container_width=True,
                               key=f"{unique_prefix}_refresh_empty",
                               help="Обновить список файлов"):
                        st.rerun()
            else:
                st.info("📭 Папка пуста")

                # Добавляем кнопку обновления даже если папка пуста
                if st.button("🔄 Обновить", 
                           use_container_width=True,
                           key=f"{unique_prefix}_refresh_empty_folder",
                           help="Обновить список файлов"):
                    st.rerun()

        except Exception as e:
            st.error(f"❌ Ошибка при сканировании папки: {e}")
            st.info(f"Проверьте путь: `{path_name}`")

            # Кнопка обновления при ошибке
            if st.button("🔄 Повторить попытку", 
                       use_container_width=True,
                       key=f"{unique_prefix}_retry_error",
                       help="Повторить сканирование папки"):
                st.rerun()

                
def folder_manager(base_path, title="📁 Управление папками", unique_prefix=""):
        """
        Отображает и управляет папками верхнего уровня в указанной директории
        """
        base_path = Path(base_path)

        with st.expander(title, expanded=True):
            st.warning("⚠️ Внимание! Удаление папки приведет к безвозвратному удалению всех файлов внутри")

            try:
                # Проверяем существование базового пути
                if not base_path.exists():
                    base_path.mkdir(parents=True, exist_ok=True)
                    st.info(f"📁 Создана базовая директория: `{base_path}`")

                # Получаем список папок верхнего уровня
                folders = []
                for item in base_path.iterdir():
                    if item.is_dir() and not item.name.startswith(('.', '_')):
                        # Пропускаем системные папки
                        folder_info = {
                            'path': item,
                            'name': item.name,
                            'size_bytes': 0,
                            'file_count': 0,
                            'modified': item.stat().st_mtime,
                            'created': item.stat().st_ctime
                        }

                        # Считаем размер и количество файлов
                        try:
                            total_size = 0
                            total_files = 0
                            for root, dirs, files in os.walk(item):
                                # Пропускаем системные папки
                                dirs[:] = [d for d in dirs if not d.startswith('.')]

                                for file in files:
                                    if not file.startswith(('.', '_')):
                                        file_path = Path(root) / file
                                        total_size += file_path.stat().st_size
                                        total_files += 1

                            folder_info['size_bytes'] = total_size
                            folder_info['file_count'] = total_files
                        except Exception as e:
                            st.warning(f"Не удалось прочитать папку {item.name}: {e}")

                        folders.append(folder_info)

                # Сортируем папки по дате изменения (новые сверху)
                folders.sort(key=lambda x: x['modified'], reverse=True)

                # Создание новой папки - простой вариант
                # with st.container():
                    # col_create1, col_create2 = st.columns([3, 1])
                    # with col_create1:
                    #     new_folder_name = st.text_input(
                    #         "Название новой папки:",
                    #         placeholder="Введите имя папки",
                    #         key=f"{unique_prefix}_new_folder_name",
                    #         label_visibility="collapsed"
                    #     )
                    # with col_create2:
                    # if st.button("📁 Создать", 
                    #            use_container_width=True,
                    #            key=f"{unique_prefix}_create_btn"):
                    #     if new_folder_name and new_folder_name.strip():
                    #         if any(c in new_folder_name for c in '/\\:*?"<>|'):
                    #             st.error("❌ Имя содержит запрещенные символы")
                    #         else:
                    #             new_folder_path = base_path / new_folder_name
                    #             if new_folder_path.exists():
                    #                 st.error(f"❌ Папка уже существует")
                    #             else:
                    #                 try:
                    #                     new_folder_path.mkdir(parents=True, exist_ok=True)
                    #                     st.success(f"✅ Папка создана")
                    #                     st.rerun()
                    #                 except Exception as e:
                    #                     st.error(f"❌ Ошибка: {e}")

                # st.markdown("---")

                if folders:
                    # Поиск по имени папки
                    search_term = st.text_input(
                        "🔍 Поиск:",
                        placeholder="Введите часть имени папки...",
                        key=f"{unique_prefix}_search"
                    )

                    # Применяем поиск
                    display_folders = folders
                    if search_term:
                        display_folders = [f for f in folders if search_term.lower() in f['name'].lower()]

                    # Отображение папок
                    for folder_info in display_folders:
                        folder_path = folder_info['path']
                        folder_name = folder_info['name']
                        size_mb = folder_info['size_bytes'] / (1024 * 1024) if folder_info['size_bytes'] > 0 else 0
                        file_count = folder_info['file_count']
                        mod_time = time.strftime("%d.%m.%Y %H:%M", time.localtime(folder_info['modified']))

                        folder_key = f"{unique_prefix}_folder_{folder_name}_{int(folder_info['modified'])}"

                        # Проверяем режим подтверждения удаления
                        if f"confirm_delete_{folder_key}" in st.session_state and st.session_state[f"confirm_delete_{folder_key}"]:
                            # Режим подтверждения удаления
                            st.markdown(f"### ⚠️ ПОДТВЕРЖДЕНИЕ УДАЛЕНИЯ")
                            st.error(f"Вы собираетесь удалить папку `{folder_name}`")

                            st.warning(f"""
                            📂 **Содержимое папки:**
                            - Файлов: **{file_count}** шт.
                            - Общий размер: **{size_mb:.2f} МБ**

                            ❗ **Удаление необратимо!**
                            """)

                            col_confirm1, col_confirm2 = st.columns(2)

                            with col_confirm1:
                                if st.button("✅ Да, удалить", 
                                           type="primary",
                                           key=f"yes_del_{folder_key}",
                                           use_container_width=True):
                                    try:
                                        # Удаляем папку рекурсивно
                                        shutil.rmtree(folder_path)

                                        # Очищаем состояние
                                        st.session_state.pop(f"confirm_delete_{folder_key}", None)

                                        # Показываем сообщение
                                        # st.success(f"✅ Папка `{folder_name}` удалена")

                                        # Обновляем список
                                        time.sleep(1)
                                        st.rerun()
                                    except Exception as e:
                                        st.error(f"❌ Ошибка удаления: {e}")

                            with col_confirm2:
                                if st.button("❌ Отмена", 
                                           key=f"cancel_del_{folder_key}",
                                           use_container_width=True):
                                    st.session_state.pop(f"confirm_delete_{folder_key}", None)
                                    st.rerun()

                            st.markdown("---")
                        else:
                            # Обычный режим отображения папки
                            col_info, col_del = st.columns([5, 1], gap="small")

                            with col_info:
                                # Определяем иконку по содержимому
                                icon = "📁"
                                if file_count == 0:
                                    icon = "📂"
                                elif file_count > 50:
                                    icon = "🗂️"
                                elif size_mb > 100:
                                    icon = "💾"
    
                                # Информация о папке
                                # st.markdown(f"""
                                # **{icon} `{folder_name}`**
                                # <small>
                                # \n 📄 {file_count} файлов • 📏 {size_mb:.2f} МБ • 📅 {mod_time}
                                # </small>
                                # """, unsafe_allow_html=True)

                                st.markdown(f"""<div style="
                                    background: rgba(59, 130, 246, 0.15);
                                    border-left: 4px solid #3b82f6;
                                    color: #FFD700;
                                    padding: 10px;
                                    border-radius: 8px;
                                    margin: 10px 0;
                                ">{icon} {folder_name}<br>
                                <small style="font-size: 10px;" >📄 {file_count} файлов • 📏 {size_mb:.2f} МБ • 📅 {mod_time}</small>
                                </div>
                               """, unsafe_allow_html=True)
            
            
                            with col_del:
                                st.markdown("<br>", unsafe_allow_html=True)
                                # Кнопка удаления
                                if st.button("🗑️ Удалить",
                                           key=f"init_del_{folder_key}",
                                           use_container_width=True,
                                           help="Удалить папку"):
                                    st.session_state[f"confirm_delete_{folder_key}"] = True
                                    st.rerun()

                    # Статистика
                    st.markdown("---")

                    # Рассчитываем общую статистику
                    total_folders = len(folders)
                    total_displayed = len(display_folders)
                    total_files_all = sum(f['file_count'] for f in folders)
                    total_size_gb = sum(f['size_bytes'] for f in folders) / (1024 * 1024 * 1024)

                    # Отображаем статистику в одной строке
                    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)

#                     with stat_col1:
#                         st.metric("📁 Папок", f"{total_displayed}/{total_folders}")

#                     with stat_col2:
#                         st.metric("📄 Файлов", f"{total_files_all:,}")

#                     with stat_col3:
#                         st.metric("💾 Размер", f"{total_size_gb:.2f} ГБ")
                    
                    # st.markdown(f"📁 `{total_displayed}/{total_folders}` <small>📄 {total_files_all} • 💾 {total_size_gb:.2f} ГБ</small>", unsafe_allow_html=True)
                    st.caption(f"""📁 Папок `{total_displayed}` из `{total_folders}`, 📄 Файлов `{total_files_all}`, 💾 Размер `{total_size_gb:.2f}` ГБ""")
                    # st.markdown("---")
                    # with stat_col4:
                        # Кнопка обновления
                    if st.button("🔄 Обновить", 
                               key=f"{unique_prefix}_refresh",
                               use_container_width=True,
                               help="Обновить список"):
                        st.rerun()

                else:
                    st.info("📭 В базовой директории нет папок")

#                     # Простая кнопка создания тестовой папки
#                     if st.button("📁 Создать тестовую папку",
#                                key=f"{unique_prefix}_create_test",
#                                use_container_width=True):
#                         test_folder_name = f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
#                         test_folder_path = base_path / test_folder_name
#                         test_folder_path.mkdir(parents=True, exist_ok=True)

#                         # Создаем тестовый файл
#                         test_file = test_folder_path / "README.txt"
#                         test_file.write_text(f"Тестовая папка создана {datetime.now()}")

#                         st.success(f"✅ Папка '{test_folder_name}' создана")
#                         st.rerun()

            except Exception as e:
                st.error(f"❌ Ошибка: {e}")
                st.info(f"Путь: `{base_path}`")

                if st.button("🔄 Повторить",
                           key=f"{unique_prefix}_retry",
                           use_container_width=True):
                    st.rerun()                
                
def set_sidebar_width(width_px=300):
    """
    Устанавливает ширину sidebar в пикселях
    """
    css = f"""
    <style>
        section[data-testid="stSidebar"] {{
            width: {width_px}px !important;
            min-width: {width_px}px !important;
            max-width: {width_px}px !important;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def my_log(msg: str, level="info"):
    
    log_lines = []   
    log_container = st.empty() 
    icon = {"info": "🔹", "warn": "⚠️", "error": "❌", "ok": "✅"}.get(level, "🔹")
    line = f"{icon} [{datetime.datetime.now():%H:%M:%S}] {msg}"
    log_lines.append(line)
    display = log_lines[-200:]
    log_container.markdown(f'<div class="log-container">{"<br>".join(display)}</div>', unsafe_allow_html=True)    


def system_path():
    # Информация о путях
    with st.expander("📁 Пути системы", expanded=False):
        st.info(f"""
        **Пути**
        - Загруженные файлы: `{BASE_PATH}`
        - Выявленные сканы: `{SCANS_BASE_PATH}`
        - DataFrame: `{DATA_DIR}`
        - Результаты поиска: `{SEARCH_BASE_PATH}`

        **vLLM**
        - Сервер: http://{VLLM_HOST}:{VLLM_PORT}
        - Модели: `{MODELS_DIR}`
        - Шаблоны: `{TEMPLATES_DIR}`
        - Конфигурации LM: `{CONFIG_DIR}`
        - Результаты LM: `{OUTPUT_DIR}`
                """)

def msq_view(info):
    # Инициализация состояния
    if "modal_open" not in st.session_state:
        st.session_state.modal_open = False

    def open_modal():
        st.session_state.modal_open = True

    def close_modal():
        st.session_state.modal_open = False

    # Кнопка для открытия модального окна
    if st.button("ℹ️ Показать информацию", key="open_modal_btn"):
        open_modal()

    # Модальное окно
    if st.session_state.modal_open:
        # CSS для модального окна
        st.markdown("""
        <style>
        .modal-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.7);
            display: flex;
            justify-content: center;
            align-items: center;
            z-index: 1000;
        }
        .modal-content {
            background: white;
            padding: 30px;
            border-radius: 15px;
            max-width: 500px;
            width: 90%;
            color: #333;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }
        .modal-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            border-bottom: 1px solid #eee;
            padding-bottom: 10px;
        }
        </style>
        """, unsafe_allow_html=True)

        # Создаем контейнер для модального окна
        with st.container():
            # Сам контент модального окна
            st.markdown(f"""
            <div class="modal-overlay">
                <div class="modal-content">
                    <div class="modal-header">
                        <h2 style="margin: 0; color: #333;">ℹ️ Информационное окно</h2>
                    </div>
                    <div style="color: #555; line-height: 1.6;">
                        {info}
                        <p><strong>Важно:</strong> Это временное уведомление.</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Кнопки управления ВНУТРИ Streamlit (они будут поверх модального окна)
        col1, col2, col3 = st.columns([1, 1, 1])

        # Прозрачная кнопка для закрытия кликом вне окна (занимает весь экран)
        with st.container():
            if st.button("", key="close_overlay", 
                        help="Кликните для закрытия"):
                close_modal()
                st.rerun()

        # Кнопки внутри модального окна (используем columns для позиционирования)
        with st.container():
            # Создаем колонки для центрирования кнопок
            col1, col2, col3 = st.columns([2, 1, 2])
            with col2:
                if st.button("✅ Понятно", key="close_modal_btn", 
                            use_container_width=True):
                    close_modal()
                    st.rerun()


        
      
        
if __name__ == "__main__":
    render()
    
def main():
    """Основная функция приложения"""
    init_session_state()
        
    
    with st.sidebar:

        info_blok(BASE_PATH)

        sidebar_title_name('📁 Файловый менеджер')
        
        menu_options = ["DataFrame", "Результаты обрабоки LM", "Папка с файлами", "Сканы", "Результаты поиска", "Временные файлы", "Управление моделями"]
        menu_icons = ["save", "bar-chart", "folder", "files", "search", "files", "gear",]
        selected = option_menu(
            menu_title=None,
            options=menu_options,
            icons=menu_icons,
            default_index=0,
            styles={
                "container": {
                    "padding": "0!important", 
                    "background-color": "transparent",
                    "border": "none"
                },
                "icon": {"color": "#CBD5E0", "font-size": "20px"},
                "nav-link": {
                    "font-size": "16px",
                    "text-align": "left",
                    "margin": "0.5rem 0",
                    "border-radius": "10px",
                    "color": "#CBD5E0",
                    "background-color": "rgba(45, 55, 72, 0.7)",
                    "padding": "0.8rem 1rem"
                },
                "nav-link-selected": {
                    "background": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
                    "color": "white",
                    "font-weight": "600",
                    "box-shadow": "0 4px 6px rgba(0,0,0,0.1)"
                }
            }
        )
        
        
        tab_options = [
            "DataFrame",
            "Результаты обрабоки LM",
            "Папка с файлами",
            "Сканы",
            "Результаты поиска",
            "Временные файлы",
            "Управление моделями",
        ]
        
        # Информация о путях
        with st.expander("📁 Пути системы", expanded=True):
            st.info(f"""
            **Пути**
            - Загруженные файлы: `{BASE_PATH}`
            - Выявленные сканы: `{SCANS_BASE_PATH}`
            - DataFrame: `{DATA_DIR}`
            - Результаты поиска: `{SEARCH_BASE_PATH}`
            
            **vLLM**
            - Сервер: http://{VLLM_HOST}:{VLLM_PORT}
            - Модели: `{MODELS_DIR}`
            - Шаблоны: `{TEMPLATES_DIR}`
            - Конфигурации LM: `{CONFIG_DIR}`
            - Результаты LM: `{OUTPUT_DIR}`
            """)
            
    if selected == "Папка с файлами":
        title_name("📁 Управление загруженными файлами")
        folder_manager(
            base_path=TARGET_BASE,
            title="🧹 Управление загрузками",
            unique_prefix="files"
        )
    elif selected == "Сканы":
        title_name("📕 Управление PDF-сканами")
        folder_manager(
            base_path=SCANS_BASE_PATH,
            title="🧹 Управление папками",
            unique_prefix="scans_3"
        )
        st.markdown("---")
        folder_data("🧹 Управление файлами", SCANS_BASE_PATH, unique_prefix="scans")   
    elif selected == "DataFrame":
        title_name("🎯 Управление DataFrame")
        folder_data("🧹 Управление файлами", RESULTS_BASE_PATH, unique_prefix="results")
    elif selected == "Результаты поиска":
        title_name("🔍 Управление файлами")
        folder_data("🧹 Управление файлами", SEARCH_BASE_PATH, unique_prefix="data")
    elif selected == "Результаты обрабоки LM":
        title_name("🚀 Управление результатами обработки LM")
        folder_data("🧹 Управление файлами", OUTPUT_DIR, unique_prefix="output")
    elif selected == "Временные файлы":
        title_name("📦 Управление временными файлами (zip-архивы)")
        folder_manager(
            base_path=TMP_DIR,
            title="🧹 Управление папками",
            unique_prefix="tmp"
        )
    elif selected == "Управление моделями":
        title_name("🚀 Управление LM-моделями")
        folder_manager(
            base_path=MODELS_DIR,
            title="⚙️ Управление моделями",
            unique_prefix="files"
        )

        
