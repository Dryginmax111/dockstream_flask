import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # 3 = только ошибки
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "3")
import sys
import json
import html as html_lib
import getpass
import time
import threading
from pathlib import Path
from IPython.display import display, HTML, Javascript
import ipywidgets as widgets

project_root = Path.cwd()
sys.path.insert(0, str(project_root))

controller = None
ui = None

# ==================== КОНТРОЛЛЕР ====================
class InstallerController:
    """Контроллер установщика"""
    def __init__(self):
        self.installer = None
        self.current_token = ''
        # Логин в JupyterHub: JUPYTERHUB_USER — это реальный логин пользователя
        # (JupyterHub выставляет его в окружении ячейки). getpass.getuser()
        # возвращает контейнерного юзера (datalab/jovyan), что НЕ подходит
        # для proxy URL — отсюда редиректы на /hub/user/datalab/...
        self.login = os.environ.get('JUPYTERHUB_USER') or getpass.getuser()
        # Результат проверки токена на сервере: 'valid' | 'invalid' | 'unreachable' | None
        self.token_state = None
        self.token_message = ''

        try:
            from core.installer import RealInstaller
            self.installer = RealInstaller(project_root)

            saved_config = self.installer.load_config()
            if saved_config:
                self.current_token = saved_config.get('token', '').strip()
        except Exception as e:
            print(f"❌ Ошибка инициализации установщика: {e}")

        # Проверка при каждом старте, в т.ч. повторном, до установки библиотек
        if self.current_token:
            self.validate_current_token()
        else:
            self.token_state = None
            self.token_message = 'Токен не найден'
    
    def validate_current_token(self):
        """Проверяет текущий токен тестовым запросом и кэширует результат."""
        from core.installer import RealInstaller
        self.token_state, self.token_message = RealInstaller.validate_token(self.current_token)
        return self.token_state, self.token_message

    def has_valid_token(self):
        """True только если токен подтверждён сервером."""
        return self.token_state == 'valid'

    def apply_token(self, token):
        """Проверяет токен на сервере и сохраняет только непротухший."""
        try:
            if not self.installer:
                return False, "Установщик не инициализирован"

            token = (token or '').strip()
            from core.installer import RealInstaller
            state, message = RealInstaller.validate_token(token)

            if state == 'invalid':
                # Неверный токен не сохраняем, старый конфиг не трогаем
                self.token_state, self.token_message = state, message
                return False, message

            # 'valid' или 'unreachable': сохраняем, при 'unreachable' UI покажет предупреждение
            success, env_message = self.installer.create_env_file(token)
            if not success:
                return False, env_message

            if not self.installer.save_config({'token': token}):
                return False, "Не удалось сохранить конфигурацию"

            self.current_token = token
            self.token_state, self.token_message = state, message
            return True, message

        except Exception as e:
            return False, f"Ошибка: {str(e)}"
    
    def check_system(self):
        """Выполняет проверку системы с учетом версий пакетов"""
        try:
            if not self.installer:
                return {'error': 'Установщик не инициализирован', 'all_ready': False}
            
            # Получаем информацию о всех пакетах с проверкой версий
            packages = self.installer.check_all_packages()
            
            # Получаем список отсутствующих ИЛИ несоответствующих версиям пакетов
            invalid = self.installer.get_invalid_packages()
            
            models = self.installer.check_models()
            
            # Подсчитываем статистику
            total_required = len(packages)
            installed_correct = sum(1 for p in packages.values() if p['installed'])
            version_mismatch = sum(1 for p in packages.values() 
                                  if p.get('version') and not p['installed'] 
                                  and p['spec'] != p.get('version', ''))
            
            return {
                'packages': packages,
                'invalid': invalid,  # Переименовано с missing на invalid для ясности
                'missing_count': len(invalid),
                'installed_correct': installed_correct,
                'version_mismatch': version_mismatch,
                'total_required': total_required,
                'models': models,
                'all_ready': len(invalid) == 0,
                'has_token': self.has_valid_token()
            }
        except Exception as e:
            return {'error': str(e), 'all_ready': False}
    
    def get_system_info(self):
        """Возвращает системную информацию для отображения."""
        try:
            if not self.installer:
                return {'error': 'Установщик не инициализирован'}
            return self.installer.get_system_info()
        except Exception as e:
            return {'error': str(e)}
    
    def install_packages(self, progress_callback=None, log_callback=None):
        """Устанавливает отсутствующие и обновляет несоответствующие пакеты"""
        try:
            if not self.installer:
                return {'error': 'Установщик не инициализирован', 'success': False}

            def wrapped_callback(current, total, message):
                if progress_callback:
                    progress_callback(current, total, message)

            results = self.installer.install_all_missing(
                self.current_token,
                callback=wrapped_callback if progress_callback else None,
                log_callback=log_callback,
            )

            if results.get('success'):
                all_ok, verified_packages = self.installer.verify_all_packages()
                results['verified'] = all_ok
                results['verification_details'] = verified_packages
            return results
        except Exception as e:
            return {'error': str(e), 'success': False}

    
    def launch_app(self):
        """Запускает приложение"""
        try:
            if not self.installer:
                return False, 'Установщик не инициализирован'
            
            success, streamlit_url = self.installer.launch_streamlit()
            return success, streamlit_url
            
        except Exception as e:
            return False, str(e)

# ==================== ИНТЕРФЕЙС ====================
class LinearInstallerUI:
    """Линейный интерфейс установщика"""
    
    def __init__(self):
        self.styles = """
        <style>
        .installer-container {
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
        }
        
        .step-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.95));
            border: 1px solid rgba(148, 163, 184, 0.3);
            border-radius: 16px;
            padding: 30px;
            margin: 30px 0;
            backdrop-filter: blur(12px);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
        }
        
        .step-header {
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 25px;
        }
        
        .step-icon {
            font-size: 32px;
            background: linear-gradient(135deg, #3b82f6, #8b5cf6);
            width: 60px;
            height: 60px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        .step-title {
            color: #f1f5f9;
            font-size: 24px;
            font-weight: 700;
            margin: 0;
        }
        
        .step-description {
            color: #94a3b8;
            font-size: 16px;
            line-height: 1.6;
            margin-bottom: 25px;
        }
        
        .input-field {
            background: rgba(15, 23, 42, 0.8);
            border: 2px solid rgba(148, 163, 184, 0.4);
            border-radius: 12px;
            color: #f1f5f9;
            padding: 15px 20px;
            font-size: 15px;
            width: 100%;
            box-sizing: border-box;
            margin-bottom: 20px;
        }
        
        .primary-button {
            background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 18px 40px;
            font-weight: 600;
            font-size: 16px;
            cursor: pointer;
            transition: all 0.3s ease;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            width: 100%;
            margin-top: 10px;
        }
        
        .primary-button:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(59, 130, 246, 0.4);
        }
        
        .primary-button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        
        .success-button {
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        }
        
        .warning-button {
            background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        }
        
        .progress-container {
            background: #334155;
            border-radius: 10px;
            overflow: hidden;
            margin: 25px 0;
            height: 12px;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #3b82f6, #8b5cf6);
            border-radius: 10px;
            transition: width 0.3s ease;
        }
        
        .status-success {
            background: rgba(16, 185, 129, 0.15);
            border-left: 4px solid #10b981;
            color: #34d399;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
        }
        
        .status-error {
            background: rgba(239, 68, 68, 0.15);
            border-left: 4px solid #ef4444;
            color: #fca5a5;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
        }
        
        .status-warning {
            background: rgba(245, 158, 11, 0.15);
            border-left: 4px solid #f59e0b;
            color: #fbbf24;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
        }
        
        .status-info {
            background: rgba(59, 130, 246, 0.15);
            border-left: 4px solid #3b82f6;
            color: #93c5fd;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
        }
        .status-version-mismatch {
            background: rgba(245, 158, 11, 0.25);
            border-left: 4px solid #f59e0b;
            border-top: 1px solid rgba(245, 158, 11, 0.3);
            border-right: 1px solid rgba(245, 158, 11, 0.3);
            border-bottom: 1px solid rgba(245, 158, 11, 0.3);
            color: #fcd34d;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
        }
        
        .package-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 16px;
            margin: 8px 0;
            background: rgba(30, 41, 59, 0.6);
            border-radius: 10px;
        }
        .package-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 16px;
            margin: 8px 0;
            background: rgba(30, 41, 59, 0.6);
            border-radius: 10px;
        }
        .package-version-mismatch {
            border-left: 4px solid #f59e0b;
            background: rgba(245, 158, 11, 0.1);
        }
        .model-option {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 16px 20px;
            margin: 10px 0;
            background: rgba(30, 41, 59, 0.6);
            border-radius: 12px;
            border: 2px solid rgba(148, 163, 184, 0.2);
            cursor: pointer;
            transition: all 0.2s ease;
        }
        
        .model-option:hover {
            border-color: #3b82f6;
            background: rgba(59, 130, 246, 0.1);
        }
        
        .model-option.selected {
            border-color: #10b981;
            background: rgba(16, 185, 129, 0.1);
        }
        
        .spinner {
            width: 24px;
            height: 24px;
            border: 3px solid rgba(59, 130, 246, 0.3);
            border-top: 3px solid #3b82f6;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            display: inline-block;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .url-display {
            font-family: monospace;
            color: #60a5fa;
            word-break: break-all;
            padding: 15px;
            background: rgba(15, 23, 42, 0.7);
            border-radius: 10px;
            margin: 15px 0;
            border: 1px solid rgba(59, 130, 246, 0.3);
            font-size: 14px;
        }
        
        .footer-note {
            text-align: center;
            color: #64748b;
            font-size: 14px;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid rgba(148, 163, 184, 0.2);
        }
        .version-badge {
            display: inline-block;
            background: rgba(59, 130, 246, 0.2);
            color: #93c5fd;
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 12px;
            font-family: monospace;
            margin-left: 8px;
        }
        .version-required {
            color: #f59e0b;
            font-size: 12px;
            font-family: monospace;
        }
        </style>
        """
        
        self.current_step = 0
        self.steps = [
            "token_check",
            "mode_select",       # ← выбор full/api
            "system_check",
            "package_install",
            "launch_app",
        ]
        
        self.selected_models = []
        self.output_widget = widgets.Output()
        self.install_result = None
        self.installer_mode = "full"   # "api" | "full"
        
        # Виджеты для шага токена
        self.token_input = None
        self.apply_button = None
        self.token_status = None
        self.token_form = None
        
        # Виджеты для других шагов
        self.next_button = None

        # ============================================================
        # СИНХРОННОЕ определение начального шага
        # ============================================================
        # Если токен уже сохранён и валиден — пропускаем страницу
        # "Проверка токена" и сразу показываем выбор режима.
        # Если токена нет — начинаем с шага 0 (форма токена).
        #
        # Всё делается в ГЛАВНОМ потоке до первого render(), чтобы
        # не было мерцания "Проверка токена → Режим работы".
        # ============================================================
        try:
            token_ok = bool(controller and controller.has_valid_token())
        except Exception as e:
            print(f"[__init__] has_valid_token failed: {e}")
            token_ok = False

        # print(f"[__init__] token_present={token_ok}, starting at step "
              # f"{'mode_select' if token_ok else 'token_check'}")

        if token_ok:
            self.current_step = 1  # mode_select
        # else: current_step остаётся 0 (token_check)

        # Начинаем показ
        try:
            self.render()
        except Exception as e:
            import traceback
            print("❌ Ошибка в render():", e)
            traceback.print_exc()

        # Показываем output_widget ОДИН раз. Дальше render() только
        # обновляет содержимое (clear_output + новая отрисовка внутри).
        display(self.output_widget)
    
    def delayed_token_check(self):
        """Заглушка. Авто-проверка токена теперь синхронно в __init__."""
        return
    
    def show_step(self, step_index):
        """Показывает конкретный шаг."""
        self.current_step = step_index
        self.render()

        # Автоматически запускаем соответствующий процесс.
        # Шаг 0 (token_check) сюда не входит: возврат на него всегда
        # означает "пользователь хочет сменить токен" — авто-переход
        # тут был бы вреден.
        if step_index == 1:
            pass  # mode_select — ждём выбора пользователя
        elif step_index == 2:
            self.check_system_auto()
        elif step_index == 3:
            self.install_packages_auto()
        elif step_index == 4:
            self.launch_app_auto()
    
    def next_step(self):
        """Переходит к следующему шагу"""
        if self.current_step < len(self.steps) - 1:
            self.show_step(self.current_step + 1)
    
    def render(self):
        """Отрисовывает текущий шаг. НЕ вызывает display(output_widget) —
        виджет уже показан в __init__, render() только перерисовывает содержимое."""
        self.output_widget.clear_output()

        with self.output_widget:
            display(HTML(self.styles))
            display(HTML('<div class="installer-container">'))
            
            # Заголовок
            display(HTML(f'''
            <div style="text-align: center; margin-bottom: 0px;">
                <h1 style="color: #f1f5f9; font-size: 24px; margin-bottom: 10px;">
                    💼 DocStream Installer
                </h1>
                <!--<p style="color: #94a3b8; font-size: 18px;">
                    Установка и настройка
                </p>-->
                
                <div style="display: flex; justify-content: center; gap: 10px; margin-top: 20px;">
                    <div style="background: rgba(16, 185, 129, 0.15); color: #10b981; padding: 8px 16px; border-radius: 20px; font-size: 14px; font-weight: 700;">
                       <a href="https://sberosc.ca.sbrf.ru/dashboard/profile/">Получить OSC ТОКЕН</a>
                    </div>
                    <div style="background: rgba(59, 130, 246, 0.25); color: #60a5fa; padding: 8px 16px; border-radius: 20px; font-size: 14px;">
                        👤 {controller.login if controller else "Пользователь"}
                    </div>
                    <div style="background: rgba(148, 163, 184, 0.15); color: #cbd5e1; padding: 8px 16px; border-radius: 20px; font-size: 14px;">
                        Шаг {self.current_step + 1} из {len(self.steps)}
                    </div>
                </div>
            </div>
            '''))
            
            # Отображаем текущий шаг
            step_name = self.steps[self.current_step]
            
            if step_name == "token_check":
                self.render_token_step()
            elif step_name == "mode_select":
                self.render_mode_select_step()
            elif step_name == "system_check":
                self.render_system_check_step()
            elif step_name == "package_install":
                self.render_package_install_step()
            # elif step_name == "model_install":
            #     self.render_model_install_step()
            elif step_name == "launch_app":
                self.render_launch_step()
            
            display(HTML('</div>'))
    
    def render_token_step(self):
        """Шаг проверки токена"""
        # Берём токен из уже существующего controller.installer —
        # НЕ создаём новый RealInstaller (иначе теряется mode=api/full
        # и зря тратятся 200 мс).
        try:
            saved_config = controller.installer.load_config() if controller.installer else {}
            xxx = saved_config.get('token', '') if saved_config else ''
        except Exception:
            xxx = ''

        # Очищаем предыдущие виджеты
        self.token_input = widgets.ПАССВОРД(
            value=xxx,
            placeholder='Вставьте ваш OSC токен...',
            layout=widgets.Layout(width='99%', height='45px'),
            style={'description_width': 'initial'}
        )
        
        self.apply_button = widgets.Button(
            description='✅ Применить токен',
            button_style='success',
            layout=widgets.Layout(width='99%', height='50px', margin='10px 0')
        )

        self.token_status = widgets.Output(layout={'margin': '10px 0'})

        # Постоянная кнопка «Далее» (создаётся ОДИН раз, показывается после apply)
        self.token_next_btn = widgets.Button(
            description='Далее →',
            button_style='primary',
            layout=widgets.Layout(width='99%', height='45px'),
        )
        self.token_next_btn.on_click(lambda _b: self.next_step())

        # ОБЁРТКА: прячем/показываем HBox, а не саму кнопку.
        # Если выставить display='flex' прямо на Button — она станет
        # flex-контейнером, и текст внутри уедет влево (justify-content
        # по умолчанию = flex-start). У HBox display:flex — штатный режим,
        # поэтому обёртка центрирует кнопку корректно.
        self.token_next_wrap = widgets.HBox(
            [self.token_next_btn],
            layout=widgets.Layout(
                justify_content='center',
                margin='10px 0 0 0',
                display='none',
            ),
        )

        # Обработчик кнопки
        def on_apply_button_clicked(b):
            with self.token_status:
                self.token_status.clear_output()
                self.token_next_wrap.layout.display = 'none'

                token = self.token_input.value.strip()
                if not token:
                    display(HTML('<div class="status-error">❌ Токен не может быть пустым</div>'))
                    return
                if len(token) < 10:
                    display(HTML('<div class="status-error">❌ Токен слишком короткий. Минимум 10 символов</div>'))
                    return

                display(HTML('''
                <div class="status-info">
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <div class="spinner"></div>
                        <span>Проверяю токен на сервере OSC...</span>
                    </div>
                </div>
                '''))

                self.apply_button.disabled = True
                try:
                    success, message = controller.apply_token(token)
                finally:
                    self.apply_button.disabled = False

                self.token_status.clear_output()
                safe_msg = html_lib.escape(message)

                if not success:
                    display(HTML(f'<div class="status-error">❌ {safe_msg}</div>'))
                elif controller.token_state == 'valid':
                    display(HTML(
                        '<div class="status-success">'
                        '✅ Токен проверен и сохранён. Нажмите «Далее» чтобы продолжить.'
                        '</div>'
                    ))
                    self.token_next_wrap.layout.display = 'flex'
                else:  # unreachable
                    display(HTML(
                        '<div class="status-warning">'
                        f'⚠️ Токен сохранён, но проверить его не удалось: {safe_msg}<br>'
                        'Можно продолжить, но установка пакетов может не пройти.'
                        '</div>'
                    ))
                    self.token_next_wrap.layout.display = 'flex'
        
        self.apply_button.on_click(on_apply_button_clicked)
        
        # Собираем интерфейс
        # Форма всегда видна — не скрываем через layout.display.
        # Если токен есть — авто-переход произойдёт, а форма исчезнет при
        # render() следующего шага (output_widget.clear_output()).
        # Если токена нет — пользователь сразу видит поле ввода.
        self.token_form = widgets.VBox([
            widgets.HTML('<div style="margin: 15px 0 10px 0; color: #e2e8f0; font-weight: 600;">OSC токен (Вставить в поле CTRL + V):</div>'),
            self.token_input,
            self.apply_button,
            self.token_status,
            self.token_next_wrap,
        ], layout={'display': 'block'})
        
        display(HTML('''
        <div class="step-card">
            <div class="step-header">
                <div class="step-icon" >🔑</div>
                <h1 class="step-title">Проверка токена</h1>
            </div>
            
            <div class="step-description">
                OSC токен требуется для установки необходимых библиотек. Если токен уже сохранен, он будет использован автоматически.
            </div>
            
            <div id="auto-check-status"></div>
        </div>
        '''))
        
        display(self.token_form)
        
        # Показываем, почему открылся шаг токена при старте
        if controller and controller.current_token and controller.token_state in ('invalid', 'unreachable'):
            css = 'status-error' if controller.token_state == 'invalid' else 'status-warning'
            icon = '❌' if controller.token_state == 'invalid' else '⚠️'
            with self.token_status:
                display(HTML(
                    f'<div class="{css}">{icon} Сохранённый токен: '
                    f'{html_lib.escape(controller.token_message)}</div>'
                ))
            if controller.token_state == 'unreachable':
                # Сервер недоступен: даём продолжить с сохранённым токеном
                self.token_next_wrap.layout.display = 'flex'
                
    def check_token_auto(self):
        """Заглушка. Авто-проверка токена теперь синхронно в __init__."""
        return
    
    def render_mode_select_step(self):
        """Шаг выбора режима: полный (с локальной LLM) или минимальный (API)."""
        if not hasattr(self, "installer_mode"):
            self.installer_mode = "full"

        display(HTML('''
        <div class="step-card">
            <div class="step-header">
                <div class="step-icon">⚙️</div>
                <h2 class="step-title">Режим работы</h2>
            </div>
            <div class="step-description">
                Выберите, как сервис будет работать. Минимальный режим
                устанавливает значительно меньше библиотек (без vLLM, torch,
                transformers) и запускается в 5–10 раз быстрее.
            </div>
        </div>
        '''))

        mode_radio = widgets.RadioButtons(
            options=[
                ("Полный — GigaChat API + локальная LLM (vLLM)", "full"),
                ("Минимальный — только GigaChat API", "api"),
            ],
            value=self.installer_mode,
            layout=widgets.Layout(width="100%"),
        )

        info_html = widgets.HTML(value="")

        # Кнопки: «← Назад» (к токену) и «Далее →»
        back_btn = widgets.Button(
            description="← Назад к токену",
            button_style="",
            layout=widgets.Layout(width="48%", height="45px", margin="20px 0 0 0"),
        )
        next_btn = widgets.Button(
            description="Далее →",
            button_style="primary",
            layout=widgets.Layout(width="48%", height="45px", margin="20px 0 0 2%"),
        )

        def _update_info(change=None):
            mode = mode_radio.value
            if mode == "api":
                info_html.value = (
                    "<div class='status-info' style='margin-top:14px;'>"
                    "<b>Минимальный режим:</b><br>"
                    "• ~15 пакетов вместо ~50<br>"
                    "• Без vLLM / torch / transformers<br>"
                    "• Извлечение сущностей через GigaChat API<br>"
                    "• Локальные вкладки скрыты в UI<br>"
                    "• Старт сервиса — 5–10 сек вместо 60–120 сек"
                    "</div>"
                )
            else:
                info_html.value = (
                    "<div class='status-warning' style='margin-top:14px;'>"
                    "<b>Полный режим:</b><br>"
                    "• ~50 пакетов, включая vLLM + torch (~3 GB)<br>"
                    "• Можно запускать локальные модели<br>"
                    "• Первый старт сервиса — 1–3 минуты<br>"
                    "• Требуется NVIDIA GPU с 40+ GB VRAM"
                    "</div>"
                )

        _update_info()
        mode_radio.observe(_update_info, names="value")

        def on_next(b):
            self.installer_mode = mode_radio.value
            # Пересоздаём installer с правильным requirements-файлом
            try:
                from core.installer import RealInstaller
                controller.installer = RealInstaller(
                    project_root, mode=mode_radio.value
                )
            except Exception as e:
                with self.output_widget:
                    display(HTML(
                        f"<div class='status-error'>❌ Ошибка: {e}</div>"
                    ))
                return
            self.next_step()

        back_btn.on_click(lambda _b: self.show_step(0))
        next_btn.on_click(on_next)

        display(widgets.VBox([
            mode_radio,
            info_html,
            widgets.HBox([back_btn, next_btn],
                         layout={"justify_content": "center"}),
        ]))
    
    def render_system_check_step(self):
        """Шаг проверки системы"""
        mode_label = (
            "Минимальный (только GigaChat API)"
            if self.installer_mode == "api"
            else "Полный (с локальной LLM)"
        )
        display(HTML(f'''
        <div class="step-card">
            <div class="step-header">
                <div class="step-icon">🔍</div>
                <h2 class="step-title">Проверка системы</h2>
            </div>

            <div class="step-description">
                Проверяю установленные пакеты и системные требования...
            </div>

            <div class="status-info" style="margin-bottom:18px;">
                Режим установки: <b>{mode_label}</b>
            </div>

            <div id="check-progress">
                <div class="progress-container">
                    <div id="check-progress-fill" class="progress-fill" style="width: 0%"></div>
                </div>
                <div id="check-status" style="text-align: center; color: #94a3b8; margin-top: 10px;">
                    Начинаю проверку...
                </div>
            </div>

            <div id="system-info"></div>
            <div id="check-results"></div>
        </div>
        '''))
    
    def check_system_auto(self):
        """Проверка системы: summary + сворачиваемые пакеты/модели.
        Если установка не требуется — «Далее» ведёт сразу к запуску приложения."""
        # Кнопка создаётся заранее, обработчик назначается после проверки
        self.next_button = widgets.Button(
            description="Далее →",
            button_style="primary",
            layout=widgets.Layout(width="99%", height="45px", margin="20px auto 0 auto"),
            style={"font_weight": "bold"},
        )

        with self.output_widget:
            # Фаза 1 (короткая): сбор системной информации
            for i in (10, 20, 30):
                time.sleep(0.2)
                display(Javascript(f'''
                document.getElementById("check-progress-fill").style.width = "{i}%";
                document.getElementById("check-status").textContent =
                    "Сбор системной информации... {i}%";
                '''))

            # --- Системная информация ---
            try:
                sys_info = controller.get_system_info()
            except Exception as e:
                sys_info = {"error": str(e)}
            try:
                sys_html = self._build_system_info_html(sys_info)
                display(Javascript(
                    "document.getElementById('system-info').innerHTML = "
                    + json.dumps(sys_html) + ";"
                ))
            except Exception as e:
                display(Javascript(
                    "document.getElementById('system-info').innerHTML = "
                    + json.dumps(
                        f'<div class="status-warning">⚠️ Системная информация: {e}</div>'
                    ) + ";"
                ))

            # --- Фаза 2: проверка пакетов (метаданные + тяжёлые импорты в субпроцессах) ---
            display(Javascript('''
            document.getElementById("check-progress-fill").style.width = "50%";
            document.getElementById("check-status").textContent =
                "Проверяю пакеты и импорты (включая тяжёлые: vllm, torch, transformers)...";
            '''))

            result = controller.check_system()

            if "error" in result:
                display(Javascript(
                    "document.getElementById('check-results').innerHTML = "
                    + json.dumps(
                        '<div class="status-error">'
                        f'❌ Ошибка проверки: {result["error"]}'
                        '</div>'
                    ) + ";"
                ))
                return

            packages = result.get("packages", {})
            invalid = result.get("invalid", [])
            installed_correct = result.get("installed_correct", 0)
            version_mismatch = result.get("version_mismatch", 0)
            total_required = result.get("total_required", 0)
            models = result.get("models", {})

            # Нужна ли установка: есть неустановленные пакеты
            install_required = bool(invalid)

            if install_required:
                self.next_button.description = "Далее →"
                self.next_button.on_click(lambda b: self.next_step())
            else:
                launch_idx = self.steps.index("launch_app")
                self.next_button.description = "🚀 Запустить приложение →"
                self.next_button.button_style = "success"
                self.next_button.on_click(lambda b: self.show_step(launch_idx))

            # Пакеты установлены, но импорт падает — важно отдельно,
            # потому что install_all_missing() их не починит.
            import_failures = [
                pkg for pkg, info in packages.items()
                if info.get("installed") and info.get("import_ok") is False
            ]

            # === ВЕРХНИЙ БЛОК: только summary (всегда виден) ===
            top = []
            if result.get("has_token"):
                top.append(
                    '<div class="status-success">✅ Токен настроен</div>'
                )
            else:
                top.append(
                    '<div class="status-warning">'
                    '⚠️ Токен не настроен — часть пакетов может не установиться'
                    '</div>'
                )

            top.append(f'''
            <div style="background: rgba(30, 41, 59, 0.6); border-radius: 12px;
                        padding: 18px; margin: 18px 0;">
                <div style="display: flex; justify-content: space-around;
                            text-align: center;">
                    <div>
                        <div style="font-size: 26px; color: #10b981;
                                    font-weight: 700;">{installed_correct}</div>
                        <div style="color: #94a3b8; font-size: 13px;">Установлено</div>
                    </div>
                    <div>
                        <div style="font-size: 26px; color: #f59e0b;
                                    font-weight: 700;">{version_mismatch}</div>
                        <div style="color: #94a3b8; font-size: 13px;">Несоответствие</div>
                    </div>
                    <div>
                        <div style="font-size: 26px; color: #ef4444;
                                    font-weight: 700;">{len(invalid)}</div>
                        <div style="color: #94a3b8; font-size: 13px;">Требуют установки</div>
                    </div>
                    <div>
                        <div style="font-size: 26px; color: #3b82f6;
                                    font-weight: 700;">{total_required}</div>
                        <div style="color: #94a3b8; font-size: 13px;">Всего</div>
                    </div>
                </div>
            </div>
            ''')

            if install_required:
                top.append(
                    '<div class="status-warning" style="margin-top: 12px;">'
                    f'⚠️ {len(invalid)} пакетов требуют установки/обновления — '
                    'будут обработаны на следующем шаге.'
                    '</div>'
                )
            else:
                top.append(
                    '<div class="status-success" style="margin-top: 12px;">'
                    '✅ Все пакеты установлены и соответствуют требованиям. '
                    'Установка не требуется — следующий шаг: запуск приложения.'
                    '</div>'
                )

            if import_failures:
                preview = ", ".join(import_failures[:5])
                more = f" и ещё {len(import_failures) - 5}" if len(import_failures) > 5 else ""
                top.append(
                    '<div class="status-warning" style="margin-top: 12px;">'
                    f'⚠️ {len(import_failures)} пакетов установлены, но их '
                    f'импорт падает: <code>{preview}{more}</code>. '
                    '<span style="font-size:12px;color:#94a3b8;">'
                    '(наведите на «импорт падает» в списке пакетов — увидите причину)'
                    '</span>'
                    '</div>'
                )

            # === DETAILS: Пакеты ===
            pkg_items = []
            for pkg_name, info in packages.items():
                spec = info.get("spec", pkg_name)
                ver = info.get("version", "не установлен")
                installed = info.get("installed", False)
                import_ok = info.get("import_ok", True)

                if not installed:
                    need = spec.split("==")[-1] if "==" in spec else spec
                    pkg_items.append(
                        '<div class="package-item">'
                        f'<span>{pkg_name} '
                        f'<span class="version-required">'
                        f'(требуется: {need})</span></span>'
                        '<span style="color: #ef4444; font-weight: 600;">'
                        '❌ Отсутствует</span>'
                        '</div>'
                    )
                elif pkg_name in str(invalid):
                    pkg_items.append(
                        '<div class="package-item package-version-mismatch">'
                        f'<span>{pkg_name} '
                        f'<span class="version-badge">v{ver}</span></span>'
                        '<span style="color: #f59e0b; font-weight: 600;">'
                        '⚠️ Не соответствует</span>'
                        '</div>'
                    )
                else:
                    if import_ok is None:
                        warn = ' <span style="color:#94a3b8;font-size:11px;">' \
                               '(не проверялся)</span>'
                    elif import_ok is False:
                        err = info.get("import_error", "")
                        err_short = (err[:120] + "…") if len(err) > 120 else err
                        warn = (
                            ' <span style="color:#f59e0b;font-size:11px;" '
                            f'title="{html_lib.escape(err_short, quote=True)}">'
                            '(импорт падает)'
                            '</span>'
                        )
                    else:
                        warn = ""
                    pkg_items.append(
                        '<div class="package-item">'
                        f'<span>{pkg_name} '
                        f'<span class="version-badge">v{ver}</span>{warn}</span>'
                        '<span style="color: #10b981; font-weight: 600;">✅</span>'
                        '</div>'
                    )

            # === DETAILS: Модели ===
            model_items = []
            for name, info in models.items():
                exists = info.get("exists", False)
                desc = info.get("description") or name
                color = "#10b981" if exists else "#f59e0b"
                label = "✅ Найдена" if exists else "⚠️ Отсутствует"
                model_items.append(
                    '<div class="package-item">'
                    f'<span>{desc}</span>'
                    f'<span style="color: {color}; font-weight: 600;">'
                    f'{label}</span>'
                    '</div>'
                )

            full_html = "".join(top)
            full_html += (
                '<details style="margin-top: 14px; background: rgba(15, 23, 42, 0.55); '
                'border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 10px; '
                'padding: 14px;">'
                '<summary style="cursor: pointer; color: #93c5fd; font-weight: 600; '
                'user-select: none;">'
                f'📦 Пакеты ({total_required} всего, {installed_correct} установлено, '
                f'{len(invalid)} требуют)'
                '</summary>'
                '<div style="margin-top: 12px; display: grid; gap: 6px;">'
                f'{"".join(pkg_items)}'
                '</div>'
                '</details>'
            )
            if model_items:
                full_html += (
                    '<details style="margin-top: 10px; background: rgba(15, 23, 42, 0.55); '
                    'border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 10px; '
                    'padding: 14px;">'
                    '<summary style="cursor: pointer; color: #93c5fd; font-weight: 600; '
                    'user-select: none;">'
                    '🤖 AI модели'
                    '</summary>'
                    '<div style="margin-top: 12px; display: grid; gap: 6px;">'
                    f'{"".join(model_items)}'
                    '</div>'
                    '</details>'
                )

            # Единая инъекция результата
            display(Javascript(f'''
            document.getElementById("check-progress-fill").style.width = "100%";
            document.getElementById("check-status").textContent = "Проверка завершена";
            document.getElementById("check-results").innerHTML = {json.dumps(full_html)};
            '''))

            display(widgets.HBox([self.next_button], layout={"justify_content": "center"}))
            
    
    def _build_system_info_html(self, info: dict) -> str:
        """Компактная карточка системной информации: summary + <details>."""
        if "error" in info and not info.get("platform"):
            return (
                '<div class="status-warning" style="margin-top: 15px;">'
                f'⚠️ Системная информация недоступна: {info["error"]}'
                '</div>'
            )

        os_info = f"{info.get('platform', '')} {info.get('platform_release', '')}".strip()
        mem = info.get("memory") or {}
        disk = info.get("disk") or {}
        gpus = info.get("gpu") or []

        summary_line = (
            f"Python {info.get('python_version', '?')} · "
            f"{os_info or '?'} · "
            f"CPU: {info.get('cpu_count', 0)} · "
            f"RAM: {mem.get('used_gb', '?')}/{mem.get('total_gb', '?')} GB · "
            f"Disk: {disk.get('used_gb', '?')}/{disk.get('total_gb', '?')} GB · "
            f"GPU: {len(gpus)} шт"
        )

        details = []
        details.append(
            '<div style="display: grid; '
            'grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); '
            'gap: 8px;">'
        )
        basic = [
            ("🐍 Python", info.get("python_version", "unknown")),
            ("🖥️ ОС", os_info or "unknown"),
            ("🏗️ Архитектура", info.get("architecture", "unknown")),
            ("🖧 Hostname", info.get("hostname", "unknown")),
            ("👤 Пользователь", info.get("user", "unknown")),
            ("⚙️ CPU", f"{info.get('cpu_count', 0)} ядер"),
            ("📁 Проект", info.get("project_root", "")),
            ("🔑 Токен", "✅ настроен" if info.get("has_token") else "⚠️ отсутствует"),
        ]
        for label, value in basic:
            val = str(value)
            if len(val) > 38:
                val = "…" + val[-37:]
            details.append(
                '<div class="package-item" style="padding:8px 12px;">'
                f'<span style="font-size:13px;">{label}</span>'
                '<span style="color: #60a5fa; font-weight: 600; '
                'font-family: monospace; font-size: 12px; word-break: break-all;">'
                f'{val}</span>'
                '</div>'
            )
        details.append("</div>")

        if mem:
            pct = mem.get("percent", 0)
            color = "#10b981" if pct < 70 else ("#f59e0b" if pct < 90 else "#ef4444")
            details.append(
                '<div class="package-item" style="margin-top:8px;">'
                '<span>💾 RAM</span>'
                f'<span style="color: {color}; font-weight: 600;">'
                f'{mem.get("used_gb")}/{mem.get("total_gb")} GB ({pct}%)</span>'
                '</div>'
            )

        if disk:
            pct = disk.get("percent", 0)
            color = "#10b981" if pct < 70 else ("#f59e0b" if pct < 90 else "#ef4444")
            details.append(
                '<div class="package-item">'
                '<span>💿 Диск</span>'
                f'<span style="color: {color}; font-weight: 600;">'
                f'{disk.get("used_gb")}/{disk.get("total_gb")} GB ({pct}%)</span>'
                '</div>'
            )

        if gpus:
            for gpu in gpus:
                total_mb = gpu.get("memory_total_mb", 0) or 0
                used_mb = gpu.get("memory_used_mb", 0) or 0
                mem_pct = (used_mb / total_mb * 100) if total_mb else 0
                color = "#10b981" if mem_pct < 70 else ("#f59e0b" if mem_pct < 90 else "#ef4444")
                name = (gpu.get("name") or "GPU")[:30]
                details.append(
                    '<div class="package-item">'
                    f'<span>🎮 GPU {gpu.get("id", 0)}: {name}</span>'
                    f'<span style="color: {color}; font-weight: 600; font-size: 13px;">'
                    f'{used_mb / 1024:.1f}/{total_mb / 1024:.1f} GB · '
                    f'util {gpu.get("utilization", 0)}%</span>'
                    '</div>'
                )
        else:
            details.append(
                '<div class="status-warning" style="margin-top:8px;">'
                '⚠️ GPU не обнаружены'
                '</div>'
            )

        return (
            '<details style="margin-top: 18px; background: rgba(15, 23, 42, 0.55); '
            'border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 10px; '
            'padding: 14px;">'
            '<summary style="cursor: pointer; color: #93c5fd; font-weight: 600; '
            'user-select: none; outline: none;">'
            '🖥️ Системная информация'
            '<span style="color: #64748b; font-weight: 400; font-size: 13px; '
            'margin-left: 8px;">'
            f'{summary_line}'
            '</span>'
            '</summary>'
            f'<div style="margin-top: 12px;">{"".join(details)}</div>'
            '</details>'
        )
    
    
    def render_package_install_step(self):
        """Шаг установки пакетов"""
        display(HTML('''
        <div class="step-card">
            <div class="step-header">
                <div class="step-icon">📦</div>
                <h2 class="step-title">Установка пакетов</h2>
            </div>
            
            <div class="step-description" id="install-description">
                Подготовка к установке...
            </div>
            
            <div id="install-progress">
                <div class="progress-container">
                    <div id="install-progress-fill" class="progress-fill" style="width: 0%"></div>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 10px;">
                    <span id="install-percent" style="color: #60a5fa; font-weight: 600;">0%</span>
                    <span id="install-status" style="color: #94a3b8;">Ожидание...</span>
                </div>
            </div>
            
            <div id="install-results"></div>
        </div>
        '''))
    
    def install_packages_auto(self):
        """Автоматическая установка пакетов"""
        # Создаем кнопку Далее заранее
        self.next_button = widgets.Button(
            description='Далее →',
            button_style='primary',
            layout=widgets.Layout(width='99%', height='45px', margin='20px auto 0 auto'),
            style={'font_weight': 'bold'}
        )
        
        def on_next_clicked(b):
            self.next_step()
        
        self.next_button.on_click(on_next_clicked)
        
        with self.output_widget:
            # Получаем список пакетов, требующих установки или обновления
            result = controller.check_system()
            invalid = result.get('invalid', [])
            
            if not invalid:
                # Нет пакетов для установки/обновления
                display(Javascript('''
                document.getElementById("install-description").textContent = "✅ Все пакеты уже установлены и имеют корректные версии";
                document.getElementById("install-progress-fill").style.width = "100%";
                document.getElementById("install-percent").textContent = "100%";
                document.getElementById("install-status").textContent = "Готово";
                document.getElementById("install-results").innerHTML = 
                    '<div class="status-success" style="margin-top: 20px;">' +
                    '✅ Установка не требуется. Все пакеты уже установлены и соответствуют требованиям.' +
                    '</div>';
                '''))
                time.sleep(1)
                # Показываем кнопку Далее
                display(widgets.HBox([self.next_button], layout={'justify_content': 'center'}))
                return
            
            # Есть пакеты для установки/обновления
            display(Javascript(f'''
            document.getElementById("install-description").textContent = "Установка и обновление {len(invalid)} пакетов...";
            '''))
            
            def progress_callback(current, total, message):
                percent = (current / total) * 100 if total > 0 else 0
                safe_message = message.replace("'", "\\'").replace('"', '\\"')
                display(Javascript(f'''
                document.getElementById("install-progress-fill").style.width = "{percent}%";
                document.getElementById("install-percent").textContent = "{int(percent)}%";
                document.getElementById("install-status").textContent = "{safe_message}";
                '''))

            # Live-виджет логов
            import html as _html
            log_buffer = []
            log_widget = widgets.HTML(
                value="<div style='color:#64748b; font-size:13px;'>"
                      "Логи pip появятся здесь…</div>"
            )
            display(log_widget)

            def _refresh_log_widget():
                tail = log_buffer[-200:]
                escaped = _html.escape("\n".join(tail))
                log_widget.value = (
                    "<details open style='background:rgba(15,23,42,0.5);"
                    "border:1px solid rgba(148,163,184,0.25);border-radius:10px;"
                    "padding:12px;margin-top:14px;'>"
                    f"<summary style='cursor:pointer;color:#93c5fd;font-weight:600;'>"
                    f"📋 Логи установки в реальном времени ({len(log_buffer)} строк)"
                    f"</summary>"
                    "<pre style='color:#cbd5e1;font-size:12px;"
                    "font-family:ui-monospace,monospace;white-space:pre-wrap;"
                    "word-break:break-word;max-height:380px;overflow-y:auto;"
                    "margin:10px 0 0;background:rgba(0,0,0,0.35);padding:10px;"
                    "border-radius:6px;'>"
                    f"{escaped}"
                    "</pre></details>"
                )

            def log_callback(line):
                log_buffer.append(line)
                if len(log_buffer) > 2000:
                    del log_buffer[:-2000]
                try:
                    _refresh_log_widget()
                except Exception:
                    pass

            # Запускаем установку с потоковым логом
            install_result = controller.install_packages(
                progress_callback, log_callback=log_callback
            )
            
            # Показываем результаты
            if 'error' in install_result:
                error_msg = install_result['error']
                safe_error_msg = error_msg.replace("'", "\\'").replace('"', '\\"')
                
                # Проверяем, связана ли ошибка с токеном
                token_related = any(keyword in error_msg.lower() for keyword in 
                                  ['token', 'авторизац', 'доступ', 'permission', 'authentication', '403', '401'])
                
                if token_related and controller.has_valid_token():
                    # Ошибка связана с токеном
                    retry_button = widgets.Button(
                        description='🔄 Ввести новый токен',
                        button_style='warning',
                        layout=widgets.Layout(width='200px', height='45px', margin='10px')
                    )
                    
                    skip_button = widgets.Button(
                        description='⏭️ Пропустить',
                        button_style='',
                        layout=widgets.Layout(width='200px', height='45px', margin='10px')
                    )
                    
                    def on_retry_clicked(b):
                        self.show_step(0)
                    
                    def on_skip_clicked(b):
                        self.next_step()
                    
                    retry_button.on_click(on_retry_clicked)
                    skip_button.on_click(on_skip_clicked)
                    
                    display(Javascript(f'''
                    document.getElementById("install-results").innerHTML = 
                        '<div class="status-error">' +
                        '❌ Ошибка установки: {safe_error_msg}' +
                        '</div>' +
                        '<div class="status-warning" style="margin-top: 15px;">' +
                        '⚠️ Возможно, токен недействителен или устарел.' +
                        '</div>';
                    '''))
                    
                    # Показываем кнопки
                    display(widgets.HBox([retry_button, skip_button], layout={'justify_content': 'center'}))
                else:
                    # Другая ошибка
                    retry_button = widgets.Button(
                        description='🔄 Повторить установку',
                        button_style='primary',
                        layout=widgets.Layout(width='250px', height='45px', margin='20px auto 0 auto')
                    )
                    
                    def on_retry_clicked(b):
                        self.install_packages_auto()
                    
                    retry_button.on_click(on_retry_clicked)
                    
                    display(Javascript(f'''
                    document.getElementById("install-results").innerHTML = 
                        '<div class="status-error">' +
                        '❌ Ошибка установки: {safe_error_msg}' +
                        '</div>';
                    '''))
                    
                    display(widgets.HBox([retry_button], layout={'justify_content': 'center'}))
            else:
                # Успешная установка
                installed_count = len(install_result.get('installed', []))
                failed_count = len(install_result.get('failed', []))
                
                # Проверяем результаты верификации
                verified = install_result.get('verified', False)
                
                if failed_count == 0 and verified:
                    message = f'✅ Успешно установлено и проверено {installed_count} пакетов'
                    status_class = 'status-success'
                elif failed_count == 0 and not verified:
                    message = f'⚠️ Пакеты установлены, но повторная проверка выявила проблемы'
                    status_class = 'status-warning'
                else:
                    message = f'⚠️ Установлено {installed_count} из {len(invalid)} пакетов'
                    status_class = 'status-warning'
                
                # Формируем HTML для результатов
                results_html = f'<div class="{status_class}" style="margin-top: 20px;">{message}</div>'
                
                if install_result.get('installed'):
                    results_html += f'''
                    <div class="status-success" style="margin-top: 15px;">
                        <div>✅ Установлены/обновлены: {", ".join(install_result["installed"])}</div>
                    </div>
                    '''
                
                if install_result.get('failed'):
                    failed_list = ", ".join(install_result['failed'])
                    results_html += f'''
                    <div class="status-warning" style="margin-top: 15px;">
                        <div>⚠️ Не удалось установить/обновить: {failed_list}</div>
                        <div style="font-size: 14px; margin-top: 8px;">Эти пакеты могут потребовать ручной установки.</div>
                    </div>
                    '''
                
                # --- КРАСИВЫЙ СВЁРНУТЫЙ ЛОГ УСТАНОВКИ ---
                install_logs = install_result.get('logs', '') or ''
                if install_logs.strip():
                    logs_escaped = html_lib.escape(install_logs)
                    installed_n = len(install_result.get('installed', []))
                    failed_n = len(install_result.get('failed', []))
                    results_html += f'''
                    <details style="margin-top: 18px; background: rgba(15, 23, 42, 0.55); border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 10px; padding: 14px;">
                        <summary style="cursor: pointer; color: #93c5fd; font-weight: 600; user-select: none; outline: none;">
                            📋 Показать полный лог установки
                            <span style="color: #64748b; font-weight: 400; font-size: 13px; margin-left: 8px;">
                                ({installed_n} успешно, {failed_n} с ошибками)
                            </span>
                        </summary>
                        <pre style="color: #cbd5e1; font-size: 12px; font-family: ui-monospace, monospace; white-space: pre-wrap; word-break: break-word; max-height: 380px; overflow-y: auto; margin: 12px 0 0 0; background: rgba(0, 0, 0, 0.35); padding: 12px; border-radius: 6px; border: 1px solid rgba(148, 163, 184, 0.15);">{logs_escaped}</pre>
                    </details>
                    '''
                
                # Используем json.dumps для корректного экранирования (сохраняет \n внутри <pre>)
                display(Javascript(
                    "document.getElementById('install-results').innerHTML = "
                    + json.dumps(results_html) + ";"
                ))
                
                # Показываем кнопку Далее
                display(widgets.HBox([self.next_button], layout={'justify_content': 'center'}))
    
    def render_model_install_step(self):
        """Шаг установки моделей"""
        display(HTML('''
        <div class="step-card">
            <div class="step-header">
                <div class="step-icon">🤖</div>
                <h2 class="step-title">AI модели (опционально)</h2>
            </div>
            
            <div class="step-description">
                Выберите AI модели для установки. Эти модели необязательны, но улучшают возможности приложения.
            </div>
            
            <div id="models-list">
                <div class="model-option" onclick="toggleModel('qwen')">
                    <div>
                        <div style="font-weight: 600; color: #f1f5f9;">Qwen LLM</div>
                        <div style="color: #94a3b8; font-size: 14px;">Модель для анализа текста (~2GB)</div>
                    </div>
                    <div id="qwen-status" style="color: #94a3b8;">⚪ Не выбрана</div>
                </div>
                
                <div class="model-option" onclick="toggleModel('nanonets')">
                    <div>
                        <div style="font-weight: 600; color: #f1f5f9;">Nanonets OCR</div>
                        <div style="color: #94a3b8; font-size: 14px;">OCR для сканированных документов (~1.5GB)</div>
                    </div>
                    <div id="nanonets-status" style="color: #94a3b8;">⚪ Не выбрана</div>
                </div>
            </div>
            
            <div id="model-install-status" style="margin-top: 25px;"></div>
        </div>
        '''))
        
        # Создаем кнопки
        install_button = widgets.Button(
            description='📥 Установить выбранные модели',
            button_style='warning',
            layout=widgets.Layout(width='300px', height='45px', margin='10px')
        )
        
        skip_button = widgets.Button(
            description='⏭️ Пропустить и продолжить',
            button_style='primary',
            layout=widgets.Layout(width='300px', height='45px', margin='10px')
        )
        
        def on_install_clicked(b):
            with self.output_widget:
                # Проверяем выбор (имитация)
                display(Javascript('''
                document.getElementById("model-install-status").innerHTML = 
                    '<div class="status-info">' +
                    '<div style="display: flex; align-items: center; gap: 10px;">' +
                    '<div class="spinner"></div>' +
                    '<span>Устанавливаю выбранные модели...</span>' +
                    '</div>' +
                    '</div>';
                '''))
                
                time.sleep(2)
                
                display(Javascript('''
                document.getElementById("model-install-status").innerHTML = 
                    '<div class="status-success">' +
                    '✅ Модели успешно установлены (имитация)' +
                    '</div>';
                '''))
                
                # Через секунду переходим дальше
                time.sleep(1)
                self.next_step()
        
        def on_skip_clicked(b):
            self.next_step()
        
        install_button.on_click(on_install_clicked)
        skip_button.on_click(on_skip_clicked)
        
        # JavaScript для выбора моделей
        display(Javascript('''
        window.selectedModels = [];
        
        function toggleModel(modelName) {
            var element = document.querySelector('.model-option[onclick="toggleModel(\\'' + modelName + '\\')"]');
            var statusElement = document.getElementById(modelName + '-status');
            
            if (window.selectedModels.includes(modelName)) {
                window.selectedModels = window.selectedModels.filter(m => m !== modelName);
                element.classList.remove('selected');
                statusElement.textContent = '⚪ Не выбрана';
                statusElement.style.color = '#94a3b8';
            } else {
                window.selectedModels.push(modelName);
                element.classList.add('selected');
                statusElement.textContent = '✅ Выбрана';
                statusElement.style.color = '#10b981';
            }
        }
        '''))
        
        # Показываем кнопки
        display(widgets.HBox([install_button, skip_button], layout={'justify_content': 'center'}))
    
    def render_launch_step(self):
        """Шаг запуска приложения"""
        display(HTML('''
        <div class="step-card">
            <div class="step-header">
                <div class="step-icon">🚀</div>
                <h2 class="step-title">Запуск приложения</h2>
            </div>
            
            <div class="step-description">
                Запускаю веб-интерфейс приложения...
            </div>
            
            <div id="launch-status">
                <div style="text-align: center; padding: 30px;">
                    <div class="spinner" style="width: 50px; height: 50px; margin: 0 auto 20px;"></div>
                    <div style="color: #94a3b8;">Подготовка к запуску...</div>
                </div>
            </div>
            
            <div id="launch-results"></div>
        </div>
        
        <div class="footer-note">
            После запуска приложение будет доступно в новой вкладке браузера.
            Оставьте этот ноутбук открытым для работы приложения.
        </div>
        '''))
    
    def launch_app_auto(self):
        """Автоматический запуск приложения"""
        with self.output_widget:
            time.sleep(1)
            
            success, message = controller.launch_app()
            
            if success:
                # Формируем URL для отображения.
                # Приоритет:
                #   1) JUPYTERHUB_SERVICE_PREFIX — готовый путь проксирования JupyterHub
                #      (обычно /user/{login}/), JupyterHub выставляет в окружении ячейки.
                #   2) Fallback на controller.login — это либо JUPYTERHUB_USER (если задан),
                #      либо getpass.getuser() (оригинальная логика).
                # Без этого — если controller.login = 'datalab' (контейнерный юзер),
                # JupyterHub редиректит на /hub/user/datalab/... и страница не открывается.
                service_prefix = os.environ.get('JUPYTERHUB_SERVICE_PREFIX', '').rstrip('/')
                if service_prefix:
                    streamlit_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru{service_prefix}/proxy/8501/"
                else:
                    streamlit_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru/user/{controller.login}/proxy/8501/"
                safe_url = streamlit_url.replace("'", "\\'").replace('"', '\\"')
                
                success_html = f'''
                <div class="status-success" style="text-align: center; padding: 20px;">
                    <div style="font-size: 48px; margin-bottom: 15px;">🎉</div>
                    <h3 style="color: #10b981; margin: 0 0 15px 0;">Приложение запущено успешно!</h3>
                    <p style="color: #34d399; text-align: center;">Ссылка откроется автоматически...</p>
                </div>
                <div style="margin: 25px 0;">
                    <div style="color: #e2e8f0; font-weight: 600; margin-bottom: 10px;">URL приложения:</div>
                    <div class="url-display">{streamlit_url}</div>
                </div>
                <div class="status-info">
                    <p>✨ Установка завершена! Приложение готово к использованию.</p>
                    <p style="font-size: 14px; margin-top: 10px;">Оставьте этот ноутбук открытым для работы приложения.</p>
                </div>
                '''
                
                safe_html = success_html.replace("'", "\\'").replace('\n', ' ')
                
                display(Javascript(f'''
                document.getElementById("launch-status").innerHTML = "";
                document.getElementById("launch-results").innerHTML = '{safe_html}';
                
                // Автоматически открываем URL
                setTimeout(function() {{
                    window.open("{safe_url}", "_blank");
                }}, 2000);
                '''))
            else:
                safe_message = message.replace("'", "\\'").replace('"', '\\"')
                
                error_html = f'''
                <div class="status-error">
                    <div style="font-size: 48px; margin-bottom: 15px;">❌</div>
                    <h3 style="color: #ef4444; margin: 0 0 15px 0;">Ошибка запуска</h3>
                    <p style="color: #fca5a5;">{message}</p>
                </div>
                '''
                
                safe_error_html = error_html.replace("'", "\\'").replace('\n', ' ')
                
                retry_button = widgets.Button(
                    description='🔄 Повторить запуск',
                    button_style='primary',
                    layout=widgets.Layout(width='200px', height='45px', margin='20px auto 0 auto')
                )
                
                def on_retry_clicked(b):
                    self.launch_app_auto()
                
                retry_button.on_click(on_retry_clicked)
                
                display(Javascript(f'''
                document.getElementById("launch-status").innerHTML = "";
                document.getElementById("launch-results").innerHTML = '{safe_error_html}';
                '''))
                
                display(widgets.HBox([retry_button], layout={'justify_content': 'center'}))

# ==================== ЗАПУСК ====================
def main():
    """Основная функция"""
    global controller, ui
    
    try:
        # Создаем контроллер
        controller = InstallerController()
        
        # Создаем интерфейс
        ui = LinearInstallerUI()
        
        # Делаем глобально доступным
        globals()['ui'] = ui
        globals()['controller'] = controller
        
        return controller, ui
        
    except Exception as e:
        # Показываем ошибку в красивом виде
        display(HTML(f'''
        <style>
        .error-container {{
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.1), rgba(220, 38, 38, 0.1));
            border: 1px solid rgba(239, 68, 68, 0.3);
            border-radius: 16px;
            padding: 40px;
            margin: 50px auto;
            max-width: 600px;
            text-align: center;
        }}
        </style>
        
        <div class="error-container">
            <div style="font-size: 64px; margin-bottom: 20px;">❌</div>
            <h2 style="color: #ef4444; margin: 0 0 15px 0;">Ошибка инициализации</h2>
            <p style="color: #fca5a5; font-size: 16px;">{str(e)}</p>
            <button onclick="location.reload()" style="
                background: linear-gradient(135deg, #3b82f6, #2563eb);
                color: white;
                border: none;
                border-radius: 12px;
                padding: 15px 30px;
                font-weight: 600;
                font-size: 15px;
                cursor: pointer;
                margin-top: 25px;
            ">
                🔄 Перезагрузить
            </button>
        </div>
        '''))
        return None, None

# Запуск установщика
if __name__ == "__main__":
    controller, ui = main()
