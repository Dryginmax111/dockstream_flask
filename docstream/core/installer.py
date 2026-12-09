import base64
import ssl
import urllib.request
import urllib.error

import os
import sys
import json
import importlib
import platform
import socket
import shutil
import subprocess
import getpass
from pathlib import Path
from typing import Dict, Tuple, Optional, List

# Добавляем путь к корню проекта
sys.path.insert(0, str(Path(__file__).parent.parent))

# Импортируем KickstartInstaller
from kickstart_installer import KickstartInstaller

OSC_HOST = "sberosc.ca.sbrf.ru"
# Маленькая страница индекса: проверяет авторизацию в том же репозитории, откуда ставятся пакеты
TOKEN_CHECK_URL = f"https://{OSC_HOST}/repo/pypi/simple/pip/"

class RealInstaller:
    def __init__(self, project_root: Path, mode: str = "full"):
        """
        mode = "full"  → requirements.txt (с vllm, torch, transformers)
        mode = "api"   → requirements-api.txt (только HTTP + UI)
        """
        self.project_root = project_root
        self.mode = mode if mode in ("full", "api") else "full"
        self.requirements_file = project_root / (
            "requirements-api.txt" if self.mode == "api" else "requirements.txt"
        )
        self.config_file = project_root / "config" / "installer_config.json"
        
        # Создаём директорию для конфигов
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Загружаем токен
        self.token = self._load_token()

        # Кэш результатов проверки пакетов:
        # check_all_packages() вызывается дважды (из system_check и из install),
        # без кэша тяжёлые импорты гонялись бы повторно.
        self._pkg_cache = None
        self._pkg_cache_ts = 0
        
        # Создаём экземпляр KickstartInstaller
        self.kickstart = None
        if self.token:
            self.kickstart = KickstartInstaller(token_uzer=self.token, only_wheels=False)
        else:
            print(f"⚠️ Токен не загружен")
    
    def _load_token(self) -> str:
        """Загружает токен из конфига"""
        try:
            if self.config_file.exists():
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    token = config.get("token", "").strip()
                    if token:
                        return token
                    else:
                        print(f"⚠️ Токен пустой в {self.config_file}")
            else:
                print(f"⚠️ Файл не найден: {self.config_file}")
        except Exception as e:
            print(f"❌ Ошибка загрузки токена: {e}")
        return ""
    
    @staticmethod
    def validate_token(token: str, timeout: int = 10) -> Tuple[str, str]:
        """Проверяет токен тестовым запросом к PyPI-репозиторию OSC.
        Только stdlib: работает до установки библиотек.
        Возвращает (status, message), status: 'valid' | 'invalid' | 'unreachable'.
        """
        token = (token or "").strip()
        if not token:
            return "invalid", "Токен не задан"

        auth = base64.b64encode(f"token:{token}".encode()).decode()
        req = urllib.request.Request(
            TOKEN_CHECK_URL,
            method="GET",
            headers={
                "Authorization": f"Basic {auth}",
                "User-Agent": "docstream-installer",
            },
        )
        # Корпоративный сертификат: проверку отключаем, как и curl -k в остальном коде
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                final_url = resp.geturl().lower()
                if "login" in final_url or "signin" in final_url or "/auth" in final_url:
                    return "invalid", "Токен не принят: сервер перенаправил на страницу входа"
                return "valid", "Токен действителен"
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                return "invalid", f"Токен недействителен или устарел (HTTP {e.code})"
            if e.code == 404:
                return "unreachable", f"Тестовый адрес не найден (HTTP 404): {TOKEN_CHECK_URL}"
            return "unreachable", f"Сервер OSC ответил HTTP {e.code}"
        except urllib.error.URLError as e:
            return "unreachable", f"Нет соединения с {OSC_HOST}: {e.reason}"
        except (socket.timeout, TimeoutError):
            return "unreachable", f"Таймаут {timeout} с при обращении к {OSC_HOST}"
        except Exception as e:
            return "unreachable", f"Ошибка проверки токена: {e}"
    
    def load_config(self) -> Dict:
        """Загружает конфигурацию - для совместимости со старым кодом"""
        try:
            if self.config_file.exists():
                with open(self.config_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            print(f"Ошибка загрузки конфига: {e}")
        return {}
    
    def save_config(self, config: Dict) -> bool:
        """Сохраняет конфигурацию - для совместимости со старым кодом"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            self.token = config.get("token", "")
            # Обновляем kickstart с новым токеном
            if self.token:
                self.kickstart = KickstartInstaller(token_uzer=self.token, only_wheels=False)
            return True
        except Exception as e:
            print(f"Ошибка сохранения конфига: {e}")
            return False
    
    def create_env_file(self, token: str) -> Tuple[bool, str]:
        """Создаёт .env файл - для совместимости"""
        try:
            organization = 'sberosc.ca.sbrf.ru'
            # JUPYTERHUB_USER — реальный логин JupyterHub (JupyterHub выставляет
            # в окружении ячейки). USER/getpass.getuser() возвращает контейнерного
            # юзера (datalab/jovyan), что НЕ подходит для proxy URL.
            login = os.environ.get('JUPYTERHUB_USER') or os.environ.get('USER', 'datalab')

            if token:
                pypi_url = f"https://token:{token}@{organization}/repo/pypi/simple"
            else:
                pypi_url = f"https://{organization}/repo/pypi/simple"

            # Если есть JUPYTERHUB_SERVICE_PREFIX — это уже готовый путь
            # проксирования JupyterHub вида /user/{login}/, используем напрямую.
            service_prefix = os.environ.get('JUPYTERHUB_SERVICE_PREFIX', '').rstrip('/')
            if service_prefix:
                streamlit_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru{service_prefix}/proxy/8501/"
            else:
                streamlit_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru/user/{login}/proxy/8501/"
            
            env_content = f"""OSC_LOGIN={login}
OSC_ORGANIZATION={organization}
OSC_PYPI_TOKEN={token}
OSC_PYPI_URL={pypi_url}
STREAMLIT_PORT=8501
STREAMLIT_HOST=0.0.0.0
STREAMLIT_URL={streamlit_url}
"""
            env_file = self.project_root / ".env"
            with open(env_file, 'w', encoding='utf-8') as f:
                f.write(env_content)
            
            os.environ['OSC_PYPI_TOKEN'] = token
            return True, "Конфигурация сохранена"
        except Exception as e:
            return False, f"Ошибка: {str(e)}"
    
    def _invalidate_pkg_cache(self):
        """Сбрасывает кэш — вызывать после установки/обновления пакетов."""
        self._pkg_cache = None
        self._pkg_cache_ts = 0
    
    def check_package_installed(self, package_spec: str) -> bool:
        """Проверяет, установлен ли пакет"""
        try:
            package_name = package_spec.split('>=')[0].split('==')[0].split('<=')[0].strip()
            import importlib
            
            import_mapping = {
            "pillow": "PIL",
            "python-docx": "docx",
            "docx": "docx",
            "pyyaml": "yaml",
            "pymupdf": "fitz",
            "scikit-learn": "sklearn",
            "streamlit-option-menu": "streamlit_option_menu",
            "python-pptx": "pptx",
            "pypdf2": "PyPDF2",
            "opencv-python-headless": "cv2",
            "opencv-python": "cv2",
            "opencv-contrib-python": "cv2",
            "extract-msg": "extract_msg",
            "python-dotenv": "dotenv",
            "paddlepaddle-gpu": "paddle",
            "paddlepaddle": "paddle",
            "paddleocr": "paddleocr",
            "faiss-cpu": "faiss",
            "faiss-gpu-cu12": "faiss",
            "langchain-text-splitters": "langchain_text_splitters",
            "rank_bm25": "rank_bm25",
            "docx2txt": "docx2txt",
        }
            
            module_name = import_mapping.get(package_name, package_name.replace('-', '_'))
            importlib.import_module(module_name)
            return True
        except:
            return False
    
    def check_all_packages(self) -> Dict:
        """Проверяет пакеты из requirements-файла.

        — installed: из importlib.metadata (источник истины, без импорта).
        — import_ok:  диагностика.
            * лёгкие пакеты — import_module() в текущем процессе (быстро);
            * тяжёлые (vllm, torch, transformers, …) — deep_check_import()
              в изолированных субпроцессах (TF/CUDA warnings не долетают,
              ложных «не установлен» нет). Параллельно, max_workers=2.

        Кэш на 120 секунд: check_system() вызывается дважды подряд
        (system_check → install_packages), а тяжёлые импорты — дорогие.
        """
        from importlib.metadata import version as _version, PackageNotFoundError
        import importlib
        import re
        import time as _t

        # Кэш
        if self._pkg_cache and (_t.time() - self._pkg_cache_ts) < 120:
            return self._pkg_cache

        results: Dict = {}
        requirements_file = self.requirements_file
        if not requirements_file.exists():
            return results

        import_mapping = {
            "pillow": "PIL",
            "python-docx": "docx",
            "docx": "docx",
            "pyyaml": "yaml",
            "pymupdf": "fitz",
            "scikit-learn": "sklearn",
            "streamlit-option-menu": "streamlit_option_menu",
            "python-pptx": "pptx",
            "pypdf2": "PyPDF2",
            "opencv-python-headless": "cv2",
            "opencv-python": "cv2",
            "opencv-contrib-python": "cv2",
            "extract-msg": "extract_msg",
            "python-dotenv": "dotenv",
            "paddlepaddle-gpu": "paddle",
            "paddlepaddle": "paddle",
            "paddleocr": "paddleocr",
            "faiss-cpu": "faiss",
            "faiss-gpu-cu12": "faiss",
            "langchain-text-splitters": "langchain_text_splitters",
            "rank_bm25": "rank_bm25",
            "docx2txt": "docx2txt",
        }

        HEAVY_PACKAGES = {
            "vllm", "torch", "tensorflow", "transformers",
            "sentence-transformers", "xformers", "flash-attn",
            "datasets", "triton", "nvidia-cublas-cu12",
        }

        # ------------------------------------------------------------------
        # Проход 1: метаданные (installed/version) — для всех пакетов
        # ------------------------------------------------------------------
        heavy_to_check = []
        with open(requirements_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("-"):
                    continue
                match = re.match(r"^([a-zA-Z0-9\-_.]+)", line)
                if not match:
                    continue
                pkg_name = match.group(1).lower()

                try:
                    installed_version = _version(pkg_name)
                    installed = True
                except (PackageNotFoundError, Exception):
                    installed_version = None
                    installed = False

                results[pkg_name] = {
                    "installed": installed,
                    "version": installed_version or "не установлен",
                    "import_ok": None,
                    "import_error": "",
                    "required": True,
                    "spec": line,
                }
                if installed and pkg_name in HEAVY_PACKAGES:
                    heavy_to_check.append(pkg_name)

        # ------------------------------------------------------------------
        # Проход 2: лёгкие пакеты — импорт в текущем процессе
        # ------------------------------------------------------------------
        import io as _io
        import contextlib as _ctx
        for pkg_name, info in results.items():
            if not info["installed"]:
                continue
            if pkg_name in HEAVY_PACKAGES:
                continue
            module_name = import_mapping.get(pkg_name, pkg_name.replace("-", "_"))
            try:
                _buf = _io.StringIO()
                with _ctx.redirect_stdout(_buf), _ctx.redirect_stderr(_buf):
                    importlib.import_module(module_name)
                info["import_ok"] = True
            except Exception as e:
                info["import_ok"] = False
                info["import_error"] = f"{type(e).__name__}: {str(e)[:120]}"

        # ------------------------------------------------------------------
        # Проход 3: тяжёлые пакеты — импорт в изолированных субпроцессах
        # Параллельно, но не больше 2 сразу — чтобы не устроить OOM
        # при одновременной загрузке torch + vllm + transformers.
        # ------------------------------------------------------------------
        from concurrent.futures import ThreadPoolExecutor, as_completed
        if heavy_to_check:
            with ThreadPoolExecutor(max_workers=2) as ex:
                futures = {
                    ex.submit(self.deep_check_import, pkg): pkg
                    for pkg in heavy_to_check
                }
                for fut in as_completed(futures):
                    pkg = futures[fut]
                    try:
                        ok, err = fut.result()
                        results[pkg]["import_ok"] = ok
                        results[pkg]["import_error"] = err
                    except Exception as e:
                        results[pkg]["import_ok"] = False
                        results[pkg]["import_error"] = f"deep_check: {e}"

        self._pkg_cache = results
        self._pkg_cache_ts = _t.time()
        return results
    
    def get_invalid_packages(self) -> List[str]:
        """Возвращает список неустановленных пакетов"""
        packages = self.check_all_packages()
        invalid = []
        for pkg, info in packages.items():
            if info.get('required', False) and not info['installed']:
                invalid.append(pkg)
        return invalid
    
    def install_requirements(self, requirements_path: str = "requirements.txt", verbose: bool = True) -> Dict:
        """Устанавливает все библиотеки из requirements.txt"""
        if not self.kickstart:
            return {
                'success': False,
                'error': 'Токен не найден. Сначала настройте токен в config/installer_config.json'
            }
        
        full_path = self.project_root / requirements_path
        
        if not full_path.exists():
            return {
                'success': False,
                'error': f'Файл {requirements_path} не найден'
            }
        
        print(f"\n🚀 Запуск установки через Kickstart...")
        print(f"📁 Файл: {full_path}")
        
        self.kickstart.install_from_file(str(full_path), verbose=verbose)
        
        return {
            'success': True,
            'message': 'Установка завершена'
        }
    
    def install_package(self, package_name: str, verbose: bool = True) -> Tuple[bool, str]:
        """Устанавливает один пакет"""
        if not self.kickstart:
            return False, "Токен не найден"
        
        success, was_recursive = self.kickstart.install(package_name, verbose=verbose)
        
        if success:
            return True, f"✅ {package_name} установлен"
        else:
            return False, f"❌ {package_name} не установлен"
    
    def install_all_missing(self, token=None, callback=None,
                            log_callback=None, verbose=True) -> Dict:
        """Устанавливает пакеты из requirements.txt.

        log_callback(line: str) вызывается на КАЖДУЮ строку stdout
        pip/kickstart в реальном времени. verbose=True означает, что
        kickstart печатает в stdout (мы его перехватываем и стримим).
        """
        if token and token != self.token:
            self.token = token
            self.kickstart = KickstartInstaller(token_uzer=self.token)
            self.save_config({"token": token})

        if not self.kickstart:
            return {"success": False, "message": "Токен не найден",
                    "installed": [], "failed": [], "total": 0, "logs": ""}

        requirements_file = self.requirements_file
        if not requirements_file.exists():
            return {"success": False,
                    "message": f"{requirements_file.name} не найден",
                    "installed": [], "failed": [], "total": 0, "logs": ""}

        packages_to_install = []
        with open(requirements_file, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and not line.startswith("-"):
                    packages_to_install.append(line)

        total = len(packages_to_install)
        installed, failed = [], []
        all_log_lines = []

        # Потоковый буфер: каждая \n-завершённая строка → log_callback
        class _StreamingBuffer:
            def __init__(self, sink_lines, cb):
                self.lines = sink_lines
                self.cb = cb
                self.buf = ""
            def write(self, s):
                self.buf += s
                while "\n" in self.buf:
                    line, self.buf = self.buf.split("\n", 1)
                    self.lines.append(line)
                    if self.cb:
                        try:
                            self.cb(line)
                        except Exception:
                            pass
                return len(s)
            def flush(self):
                if self.buf:
                    self.lines.append(self.buf)
                    if self.cb:
                        try:
                            self.cb(self.buf)
                        except Exception:
                            pass
                    self.buf = ""

        import contextlib
        for idx, package_spec in enumerate(packages_to_install):
            if callback:
                callback(current=idx, total=total,
                         message=f"Установка: {package_spec[:50]}...")

            if log_callback:
                log_callback(f"━━━ [{idx + 1}/{total}] {package_spec} ━━━")

            stream = _StreamingBuffer(all_log_lines, log_callback)
            success = False
            try:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    success, _was_recursive = self.kickstart.install(
                        package_spec, verbose=verbose
                    )
            except Exception as e:
                stream.write(f"\nEXCEPTION: {e}\n")
                success = False
            finally:
                stream.flush()

            if success:
                installed.append(package_spec)
                if log_callback:
                    log_callback(f"✅ OK: {package_spec}")
            else:
                failed.append(package_spec)
                if log_callback:
                    log_callback(f"❌ FAILED: {package_spec}")

        if callback:
            callback(current=total, total=total, message="Установка завершена")

        # После установки кэш невалиден — verify_all_packages() должен
        # получить свежие данные, а не старые из TTL.
        self._invalidate_pkg_cache()

        return {
            "success": len(failed) == 0,
            "message": f"Установлено {len(installed)} из {total} пакетов",
            "installed": installed,
            "failed": failed,
            "total": total,
            "logs": "\n".join(all_log_lines),
        }

    
    def deep_check_import(self, pkg_name: str, timeout: int = 25) -> tuple:
        """
        Проверяет импорт пакета в ИЗОЛИРОВАННОМ субпроцессе.
        TF/CUDA-warnings идут в stderr субпроцесса и не долетают до нас.
        Возвращает (ok: bool, error: str).
        """
        import subprocess
        import sys as _sys

        import_mapping = {
            "opencv-contrib-python": "cv2", "opencv-python": "cv2",
            "opencv-python-headless": "cv2", "paddlepaddle-gpu": "paddle",
            "paddlepaddle": "paddle", "faiss-cpu": "faiss",
            "faiss-gpu-cu12": "faiss", "pillow": "PIL",
            "python-docx": "docx", "pymupdf": "fitz",
            "scikit-learn": "sklearn", "python-pptx": "pptx",
            "extract-msg": "extract_msg", "python-dotenv": "dotenv",
            "pyyaml": "yaml", "streamlit-option-menu": "streamlit_option_menu",
            "langchain-text-splitters": "langchain_text_splitters",
        }
        module_name = import_mapping.get(
            pkg_name.lower(), pkg_name.lower().replace("-", "_")
        )
        try:
            r = subprocess.run(
                [_sys.executable, "-c",
                 f"import {module_name}; print('IMPORT_OK')"],
                capture_output=True, text=True, timeout=timeout,
                env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3",
                     "GRPC_VERBOSITY": "ERROR", "GLOG_minloglevel": "3"},
            )
            if r.returncode == 0 and "IMPORT_OK" in r.stdout:
                return True, ""
            err = (r.stderr or r.stdout or "unknown error").strip()
            return False, err[:300]
        except subprocess.TimeoutExpired:
            return False, f"timeout {timeout}s"
        except Exception as e:
            return False, str(e)[:200]
        
    def check_models(self) -> Dict:
        """Проверяет наличие моделей"""
        models_base = Path("/home/datalab/nfs/models")
        return {
            'qwen': {
                'exists': (models_base / "Qwen").exists(),
                'required': False,
                'description': 'Qwen LLM (локальная)',
            },
            'nanonets': {
                'exists': (models_base / "nanonets").exists(),
                'required': False,
                'description': 'Nanonets OCR (локальная)',
            },
        }
    
    def get_system_info(self) -> Dict:
        """Собирает системную информацию для отображения в установщике."""
        info: Dict = {}

        # Python
        try:
            info['python_version'] = sys.version.split()[0]
        except Exception:
            info['python_version'] = 'unknown'

        # OS
        try:
            info['platform'] = platform.system()
            info['platform_release'] = platform.release()
            info['architecture'] = platform.machine()
        except Exception:
            info['platform'] = 'unknown'
            info['platform_release'] = ''
            info['architecture'] = ''

        # Host
        try:
            info['hostname'] = socket.gethostname()
        except Exception:
            info['hostname'] = 'unknown'

        # User
        try:
            info['user'] = getpass.getuser()
        except Exception:
            info['user'] = os.environ.get('USER', 'unknown')

        # Paths
        try:
            info['cwd'] = str(Path.cwd())
        except Exception:
            info['cwd'] = ''
        info['project_root'] = str(self.project_root)

        # CPU
        try:
            info['cpu_count'] = os.cpu_count() or 0
        except Exception:
            info['cpu_count'] = 0

        # Memory / Disk / GPU
        try:
            info['memory'] = self._get_memory_info()
        except Exception:
            info['memory'] = None

        try:
            disk = shutil.disk_usage(str(self.project_root))
            info['disk'] = {
                'total_gb': round(disk.total / (1024 ** 3), 1),
                'used_gb': round(disk.used / (1024 ** 3), 1),
                'free_gb': round(disk.free / (1024 ** 3), 1),
                'percent': round((disk.used / disk.total) * 100, 1) if disk.total else 0.0,
            }
        except Exception:
            info['disk'] = None

        try:
            info['gpu'] = self._get_gpu_info()
        except Exception:
            info['gpu'] = []

        # Jupyter / Datalab context
        try:
            info['in_jupyter'] = bool(
                os.environ.get('JPY_SESSION_NAME') or os.environ.get('JPY_PARENT_PID')
            )
            info['jupyter_session'] = os.environ.get('JPY_SESSION_NAME', '')
        except Exception:
            info['in_jupyter'] = False
            info['jupyter_session'] = ''

        # Token
        info['has_token'] = bool(self.token and len(self.token) == 40)

        return info

    def _get_memory_info(self) -> Optional[Dict]:
        """RAM: через psutil, иначе через /proc/meminfo."""
        try:
            import psutil  # type: ignore
            mem = psutil.virtual_memory()
            return {
                'total_gb': round(mem.total / (1024 ** 3), 1),
                'available_gb': round(mem.available / (1024 ** 3), 1),
                'used_gb': round(mem.used / (1024 ** 3), 1),
                'percent': mem.percent,
            }
        except Exception:
            pass

        try:
            with open('/proc/meminfo', 'r') as f:
                meminfo = {}
                for line in f:
                    parts = line.split(':')
                    if len(parts) == 2:
                        key = parts[0].strip()
                        try:
                            value = int(parts[1].strip().split()[0])
                        except Exception:
                            continue
                        meminfo[key] = value

            total_kb = meminfo.get('MemTotal', 0)
            available_kb = meminfo.get('MemAvailable', meminfo.get('MemFree', 0))
            if total_kb > 0:
                used_kb = total_kb - available_kb
                return {
                    'total_gb': round(total_kb / (1024 ** 2), 1),
                    'available_gb': round(available_kb / (1024 ** 2), 1),
                    'used_gb': round(used_kb / (1024 ** 2), 1),
                    'percent': round((used_kb / total_kb) * 100, 1),
                }
        except Exception:
            pass

        return None

    def _get_gpu_info(self) -> List[Dict]:
        """GPU: через nvidia-smi. Возвращает [] если утилиты нет."""
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                return []

            gpus: List[Dict] = []
            for line in result.stdout.strip().split("\n"):
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    continue
                try:
                    gpus.append({
                        'id': int(parts[0]),
                        'name': parts[1],
                        'memory_total_mb': int(parts[2]),
                        'memory_used_mb': int(parts[3]),
                        'memory_free_mb': int(parts[4]),
                        'utilization': int(parts[5]),
                    })
                except ValueError:
                    continue
            return gpus
        except Exception:
            return []
    
    
    def verify_all_packages(self) -> Tuple[bool, Dict]:
        """Проверяет все пакеты после установки"""
        packages = self.check_all_packages()
        critical_packages = ['vllm', 'transformers', 'torch']
        critical_ok = True
        
        for pkg in critical_packages:
            for pkg_name, info in packages.items():
                if pkg in pkg_name:
                    if not info['installed']:
                        critical_ok = False
        
        return critical_ok, packages
    
    def launch_streamlit(self, app_path: Path = None) -> Tuple[bool, str]:
        """Запускает Flask приложение (DocStream Flask port).

        Структура запуска **полностью сохранена из оригинала**:
          - app_path:  `self.project_root / "web_ui" / "app.py"` (оригинальный путь)
          - cmd:        `[python, app_path, "--server.port", "8501", "--server.address", "0.0.0.0",
                         "--server.headless", "true", "--server.maxUploadSize", "20000"]`
          - subprocess.Popen(cmd, stdout=PIPE, stderr=STDOUT)  — без env=, наследует окружение
          - URL:        `https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru/user/{login}/proxy/8501/`

        Единственное отличие от оригинала: вместо `python -m streamlit run` вызываем
        `python` напрямую — `web_ui/app.py` сам парсит Streamlit-style флаги и
        прокидывает их в Flask через env-переменные.

        Имя метода `launch_streamlit` сохранено для совместимости со старым UI
        (`main_installer_10.py::launch_app_auto`), который вызывает именно его.
        """
        import threading
        import subprocess
        import time

        try:
            if app_path is None:
                # ОРИГИНАЛЬНЫЙ путь (без изменений):
                app_path = self.project_root / "web_ui" / "app.py"

            if not app_path.exists():
                return False, f"Файл не найден: {app_path}"

            login = os.environ.get('JUPYTERHUB_USER') or os.environ.get('USER', 'datalab')
            # ОРИГИНАЛЬНЫЙ URL (без изменений): /user/{login}/proxy/8501/
            # Если есть JUPYTERHUB_SERVICE_PREFIX, используем его напрямую —
            # это уже готовый путь проксирования JupyterHub вида /user/{login}/.
            service_prefix = os.environ.get('JUPYTERHUB_SERVICE_PREFIX', '').rstrip('/')
            if service_prefix:
                streamlit_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru{service_prefix}/proxy/8501/"
            else:
                streamlit_url = f"https://jupyterhub-datalab.apps.prom-datalab.ca.sbrf.ru/user/{login}/proxy/8501/"

            def run_streamlit():
                # Структура команды сохранена 1:1 с оригиналом — те же флаги,
                # тот же порт 8501, тот же maxUploadSize 20000.
                # web_ui/app.py парсит эти флаги и применяет к Flask.
                cmd = [
                    sys.executable, str(app_path),
                    "--server.port", "8501",
                    "--server.address", "0.0.0.0",
                    "--server.headless", "true",
                    "--server.maxUploadSize", "20000"
                ]
                # ОРИГИНАЛЬНОЕ поведение: subprocess.Popen БЕЗ env= — наследует
                # окружение родительского процесса (это важно, т.к. installer
                # мог выставить JPY_API_TOKEN, OSC_PYPI_TOKEN и т.д.).
                #
                # ВАЖНО: stdout/stderr процесса перенаправляются в лог-файл
                # logs/flask_server.log (а не в PIPE, как в оригинале), чтобы
                # в Datalab можно было диагностировать падения Flask. Без этого
                # если что-то падает при запуске — процесс просто умирает и
                # check_port_status() показывает "все порты свободны".
                log_path = self.project_root / "logs" / "flask_server.log"
                try:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_file = open(log_path, "ab")  # binary, append
                except Exception:
                    log_file = subprocess.DEVNULL

                subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

            thread = threading.Thread(target=run_streamlit, daemon=True)
            thread.start()
            # time.sleep(3) — оригинал; в Datalab с тяжёлыми импортами (vllm/torch)
            # Flask может стартовать дольше. Даём 6 секунд — это компромисс между
            # отзывчивостью UI и надёжностью. Если за 6 сек Flask не поднялся —
            # проверяйте logs/flask_launch.log и logs/flask_server.log.
            time.sleep(6)

            return True, streamlit_url
        except Exception as e:
            return False, f"Ошибка: {str(e)}"


# Функция для быстрого запуска
def auto_install_requirements(project_root: Path = None):
    if project_root is None:
        project_root = Path(__file__).parent.parent
    
    installer = RealInstaller(project_root)
    return installer.install_requirements()


if __name__ == "__main__":
    auto_install_requirements()
