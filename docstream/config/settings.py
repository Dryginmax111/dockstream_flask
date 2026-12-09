import os
from pathlib import Path
from typing import Dict, Any


class Settings:
    """Глобальные настройки проекта — preserved from the original Streamlit project.

    В Datalab все пути по умолчанию указывают на /home/datalab/nfs/...
    В локальной песочнице (когда /home/datalab недоступен) автоматически
    переключаются на подкаталог .sandbox_data внутри проекта.
    """

    def __init__(self):
        self.project_root = Path.cwd()
        self.load_from_env()

    def load_from_env(self):
        self.OSC_LOGIN = os.environ.get('OSC_LOGIN', 'datalab')
        self.OSC_ORGANIZATION = os.environ.get('OSC_ORGANIZATION', 'sberosc.ca.sbrf.ru')
        self.OSC_PYPI_TOKEN = os.environ.get('OSC_PYPI_TOKEN', '')
        self.OSC_PYPI_URL = os.environ.get('OSC_PYPI_URL', f'https://{self.OSC_ORGANIZATION}/repo/pypi/simple')

        # Порт 8501 — оригинальный Streamlit-порт из Datalab. Flask-порт
        # запускается на том же порту, чтобы proxy-URL `proxy/8501/` работал
        # без изменений. Переменные сохранены для совместимости со старым кодом.
        self.STREAMLIT_PORT = int(os.environ.get('STREAMLIT_PORT', '8501'))
        self.STREAMLIT_HOST = os.environ.get('STREAMLIT_HOST', '0.0.0.0')
        self.FLASK_PORT = int(os.environ.get('DOCSTREAM_PORT', '8501'))
        self.FLASK_HOST = os.environ.get('DOCSTREAM_HOST', '0.0.0.0')
        self.LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
        self.MAX_FILE_SIZE_MB = int(os.environ.get('MAX_FILE_SIZE_MB', '50'))
        self.DEFAULT_ENCODING = os.environ.get('DEFAULT_ENCODING', 'utf-8')

        # Paths — все берутся из env-переменных с дефолтами в /home/datalab
        self.MODELS_BASE_PATH = Path(os.environ.get('MODELS_BASE_PATH', '/home/datalab/nfs/models'))
        self.QWEN_PATH = Path(os.environ.get('QWEN_PATH', self.MODELS_BASE_PATH / 'Qwen'))
        self.NANONETS_PATH = Path(os.environ.get('NANONETS_PATH', self.MODELS_BASE_PATH / 'nanonets'))
        self.EXPORTS_PATH = Path(os.environ.get('EXPORTS_PATH', '/home/datalab/exports'))
        self.TEMP_PATH = Path(os.environ.get('TEMP_PATH', '/home/datalab/temp'))
        self.SEARCH_BASE_PATH = Path(os.environ.get('SEARCH_BASE_PATH', '/home/datalab/nfs/search'))

        self.create_directories()

    def create_directories(self):
        """Создаёт все необходимые директории.

        В локальной песочнице (когда /home/datalab недоступен) — fallback
        на .sandbox_data внутри проекта. В Datalab — оригинальное поведение.
        """
        dirs = [
            self.MODELS_BASE_PATH,
            self.QWEN_PATH,
            self.NANONETS_PATH,
            self.EXPORTS_PATH,
            self.TEMP_PATH,
            self.project_root / 'logs',
            self.project_root / 'config',
            self.SEARCH_BASE_PATH,
        ]
        for directory in dirs:
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except (PermissionError, OSError):
                # Fallback для локальной песочницы: создаём внутри проекта
                try:
                    sandbox_root = self.project_root / '.sandbox_data'
                    sandbox_root.mkdir(parents=True, exist_ok=True)
                    # Перепривязываем атрибут к sandbox-пути, если он является одним
                    # из абсолютных путей выше
                    try:
                        rel = directory.relative_to('/')
                        sandbox_path = sandbox_root / str(rel).lstrip('/')
                        sandbox_path.mkdir(parents=True, exist_ok=True)
                        # Найти имя атрибута и перепривязать
                        for attr_name in ('MODELS_BASE_PATH', 'QWEN_PATH', 'NANONETS_PATH',
                                          'EXPORTS_PATH', 'TEMP_PATH', 'SEARCH_BASE_PATH'):
                            if getattr(self, attr_name) == directory:
                                setattr(self, attr_name, sandbox_path)
                                break
                    except ValueError:
                        pass
                except Exception:
                    pass

    def to_dict(self) -> Dict[str, Any]:
        return {
            'OSC_LOGIN': self.OSC_LOGIN,
            'OSC_ORGANIZATION': self.OSC_ORGANIZATION,
            'OSC_PYPI_TOKEN': '***' if self.OSC_PYPI_TOKEN else '',
            'OSC_PYPI_URL': self.OSC_PYPI_URL,
            'STREAMLIT_PORT': self.STREAMLIT_PORT,
            'STREAMLIT_HOST': self.STREAMLIT_HOST,
            'FLASK_PORT': self.FLASK_PORT,
            'FLASK_HOST': self.FLASK_HOST,
            'LOG_LEVEL': self.LOG_LEVEL,
            'MAX_FILE_SIZE_MB': self.MAX_FILE_SIZE_MB,
            'DEFAULT_ENCODING': self.DEFAULT_ENCODING,
            'MODELS_BASE_PATH': str(self.MODELS_BASE_PATH),
            'SEARCH_BASE_PATH': str(self.SEARCH_BASE_PATH),
            'QWEN_PATH': str(self.QWEN_PATH),
            'NANONETS_PATH': str(self.NANONETS_PATH),
            'EXPORTS_PATH': str(self.EXPORTS_PATH),
            'TEMP_PATH': str(self.TEMP_PATH),
            'PROJECT_ROOT': str(self.project_root)
        }


settings = Settings()
