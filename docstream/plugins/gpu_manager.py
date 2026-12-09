import subprocess
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
import streamlit as st
from .config import (
    VLLM_PORT, VLLM_HOST, TEMPLATES_DIR, DATA_DIR, OUTPUT_DIR,
    MODELS_DIR, PROJECT_ROOT, CONFIG_DIR
)
from .ui_utils import log
from packaging import version as pkg_version


class GPUDetector:
    """Класс для автоматического определения конфигурации GPU"""
    
    @staticmethod
    def get_gpu_info() -> List[Dict]:
        """Получает информацию о всех GPU в системе"""
        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            
            if result.returncode != 0:
                raise Exception(f"nvidia-smi вернул код {result.returncode}")
            
            gpus = []
            for line in result.stdout.strip().split('\n'):
                if not line.strip():
                    continue
                
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 5:
                    idx = parts[0]
                    name = parts[1]
                    memory_total = int(parts[2])
                    memory_free = int(parts[3])
                    compute_cap = parts[4]
                    
                    gpu_type = GPUDetector._classify_gpu(name, memory_total)
                    
                    gpus.append({
                        "index": idx,
                        "name": name,
                        "memory_total_mb": memory_total,
                        "memory_total_gb": memory_total / 1024,
                        "memory_free_mb": memory_free,
                        "memory_free_gb": memory_free / 1024,
                        "compute_capability": compute_cap,
                        "type": gpu_type,
                        "detected_config": GPUDetector._get_config_key(gpu_type, memory_total)
                    })
            
            return gpus
            
        except FileNotFoundError:
            log("nvidia-smi не найден. GPU недоступны.", "warning")
            return []
        except Exception as e:
            log(f"Ошибка получения информации о GPU: {e}", "error")
            return []
    
    @staticmethod
    def _classify_gpu(name: str, memory_mb: int) -> str:
        """Классифицирует GPU по названию и памяти"""
        name_lower = name.lower()
        
        if "a100" in name_lower:
            if "80gb" in name_lower or memory_mb >= 80000:
                return "nvidia_a100_80gb"
            elif "40gb" in name_lower or memory_mb >= 40000:
                return "nvidia_a100_40gb"
            else:
                return "nvidia_a100"
        
        elif "v100" in name_lower:
            if memory_mb >= 32000:
                return "nvidia_v100_32gb"
            elif memory_mb >= 16000:
                return "nvidia_v100_16gb"
            else:
                return "nvidia_v100"
        
        elif "h100" in name_lower:
            return "nvidia_h100"
        
        elif "tesla" in name_lower:
            if memory_mb >= 32000:
                return "nvidia_tesla_32gb"
            elif memory_mb >= 16000:
                return "nvidia_tesla_16gb"
            else:
                return "nvidia_tesla"
        
        elif "t4" in name_lower:
            return "nvidia_t4_16gb"
        
        if memory_mb >= 80000:
            return "high_end_80gb"
        elif memory_mb >= 40000:
            return "mid_end_40gb"
        elif memory_mb >= 32000:
            return "server_32gb"
        elif memory_mb >= 16000:
            return "server_16gb"
        elif memory_mb >= 12000:
            return "consumer_12gb"
        elif memory_mb >= 8000:
            return "consumer_8gb"
        else:
            return "unknown"
    
    @staticmethod
    def _get_config_key(gpu_type: str, memory_mb: int) -> str:
        """Определяет ключ конфигурации для GPU"""
        memory_gb = memory_mb / 1024
        
        # Специальные конфигурации для конкретных GPU
        if gpu_type in ["nvidia_a100_80gb", "nvidia_h100"]:
            return "a100_80gb"
        elif gpu_type == "nvidia_a100_40gb":
            return "a100_40gb"
        elif gpu_type == "nvidia_v100_32gb":
            return "v100_32gb"
        elif gpu_type == "nvidia_v100_16gb":
            return "v100_16gb"
        elif gpu_type == "nvidia_t4_16gb":
            return "t4_16gb"
        else:
            # Общие конфигурации по объему памяти
            if memory_gb >= 80:
                return "a100_80gb"
            elif memory_gb >= 40:
                return "a100_40gb"
            elif memory_gb >= 32:
                return "v100_32gb"
            elif memory_gb >= 16:
                return "v100_16gb"
            else:
                return "default"
    
    @staticmethod
    def get_system_gpu_summary() -> Dict:
        """Получает сводную информацию о GPU в системе с учетом парных конфигураций"""
        gpus = GPUDetector.get_gpu_info()

        if not gpus:
            return {
                "detected": False,
                "gpu_count": 0,
                "total_memory_gb": 0,
                "recommended_config": "default",
                "message": "GPU не обнаружены",
                "gpu_types": {},
                "gpu_configurations": []
            }

        # Группируем GPU по типам
        gpu_types = {}
        for gpu in gpus:
            gpu_type = gpu["type"]
            if gpu_type not in gpu_types:
                gpu_types[gpu_type] = []
            gpu_types[gpu_type].append(gpu)

        # Определяем возможные конфигурации
        configurations = []
        
        # Если есть 2 одинаковые карты A100 40GB, предлагаем двойную конфигурацию
        if len(gpus) == 2:
            # Проверяем, одинаковые ли GPU
            if (gpus[0]["type"] == gpus[1]["type"] and 
                gpus[0]["memory_total_gb"] == gpus[1]["memory_total_gb"]):
                
                memory_per_gpu = gpus[0]["memory_total_gb"]
                total_memory = memory_per_gpu * 2
                
                if "a100" in gpus[0]["type"].lower() and memory_per_gpu >= 40:
                    # Конфигурация 2x A100 40GB
                    configurations.append({
                        "type": "dual_a100_40gb",
                        "name": "Две карты A100 40GB",
                        "gpu_count": 2,
                        "total_memory_gb": total_memory,
                        "memory_per_gpu_gb": memory_per_gpu,
                        "gpus": gpus
                    })
                elif "v100" in gpus[0]["type"].lower() and memory_per_gpu >= 32:
                    # Конфигурация 2x V100 32GB
                    configurations.append({
                        "type": "dual_v100_32gb",
                        "name": "Две карты V100 32GB",
                        "gpu_count": 2,
                        "total_memory_gb": total_memory,
                        "memory_per_gpu_gb": memory_per_gpu,
                        "gpus": gpus
                    })

        # Добавляем конфигурацию по умолчанию (все GPU как отдельные)
        configurations.append({
            "type": "default",
            "name": f"{len(gpus)} отдельных GPU",
            "gpu_count": len(gpus),
            "total_memory_gb": sum(gpu["memory_total_gb"] for gpu in gpus),
            "memory_per_gpu_gb": sum(gpu["memory_total_gb"] for gpu in gpus) / len(gpus),
            "gpus": gpus
        })

        # Выбираем рекомендуемую конфигурацию
        recommended_config = "default"
        if configurations and len(configurations) > 1:
            # Предпочитаем двойные конфигурации для больших моделей
            for config in configurations:
                if config["type"] == "dual_a100_40gb":
                    recommended_config = "a100_40gb_dual"
                    break
                elif config["type"] == "dual_v100_32gb":
                    recommended_config = "v100_32gb_dual"
                    break

        return {
            "detected": True,
            "gpu_count": len(gpus),
            "gpus": gpus,
            "gpu_types": gpu_types,
            "gpu_configurations": configurations,
            "total_memory_gb": sum(gpu["memory_total_gb"] for gpu in gpus),
            "recommended_config": recommended_config,
            "message": f"Обнаружено {len(gpus)} GPU, {len(gpu_types)} различных типов",
            "config_details": configurations[0] if configurations else None
        }
    
    @staticmethod
    def get_recommended_config_for_model(model_name: str, gpu_summary: Dict = None) -> str:
        """Получает рекомендуемую конфигурацию для модели с приоритетом мощных GPU"""

        if gpu_summary is None:
            gpu_summary = GPUDetector.get_system_gpu_summary()

        if not gpu_summary["detected"]:
            return "default"

        model_lower = model_name.lower()

        # Определяем минимальные требования к памяти
        min_memory_gb = 8
        if "72b" in model_lower or "70b" in model_lower:
            min_memory_gb = 80  # Для 72B моделей нужно 80GB
        elif "14b" in model_lower or "13b" in model_lower:
            min_memory_gb = 32
        elif "7b" in model_lower or "8b" in model_lower:
            min_memory_gb = 16
        elif "3b" in model_lower or "ocr" in model_lower or "nanonets" in model_lower:
            min_memory_gb = 8

        # Если у нас есть конфигурации двойных карт, проверяем их пригодность
        if "gpu_configurations" in gpu_summary:
            for config in gpu_summary["gpu_configurations"]:
                if config["type"] == "dual_a100_40gb" and config["total_memory_gb"] >= min_memory_gb:
                    return "a100_40gb_dual"
                elif config["type"] == "dual_v100_32gb" and config["total_memory_gb"] >= min_memory_gb:
                    return "v100_32gb_dual"

        # Обычная логика выбора
        available_configs = [
            ("a100_80gb", 80),
            ("a100_40gb_dual", 80),
            ("a100_40gb", 40),
            ("v100_32gb", 32),
            ("v100_16gb", 16),
            ("t4_16gb", 16),
            ("default", 8)
        ]

        # Находим самую мощную конфигурацию, удовлетворяющую требованиям
        for config_key, memory_gb in available_configs:
            if gpu_summary["total_memory_gb"] >= memory_gb and memory_gb >= min_memory_gb:
                return config_key

        return "default"


class ConfigManager:
    """Менеджер конфигураций GPU и моделей"""
    
    def __init__(self):
        self.config_dir = CONFIG_DIR
        self.gpu_configs_dir = self.config_dir / "gpu_configs"
        self.model_configs_dir = self.config_dir / "model_configs"
        self.ensure_directories()
    
    def ensure_directories(self):
        """Создает необходимые директории"""
        self.gpu_configs_dir.mkdir(parents=True, exist_ok=True)
        self.model_configs_dir.mkdir(parents=True, exist_ok=True)
        
        (self.model_configs_dir / "qwen").mkdir(exist_ok=True)
        (self.model_configs_dir / "llama").mkdir(exist_ok=True)
        (self.model_configs_dir / "nanonets").mkdir(exist_ok=True)
        (self.model_configs_dir / "other").mkdir(exist_ok=True)
    
    def get_gpu_config(self, config_key: str) -> Dict:
        """Получает конфигурацию GPU по ключу"""
        config_path = self.gpu_configs_dir / f"{config_key}.json"
        
        if not config_path.exists():
            log(f"Конфигурация {config_key} не найдена, создаем дефолтную", "warning")
            return self.create_default_gpu_config(config_key)
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            config["_key"] = config_key
            return config
        except Exception as e:
            log(f"Ошибка загрузки конфигурации {config_key}: {e}", "error")
            return self.create_default_gpu_config(config_key)
    
    def get_all_gpu_configs(self) -> Dict[str, Dict]:
        """Получает все доступные конфигурации GPU"""
        configs = {}
        
        for config_file in self.gpu_configs_dir.glob("*.json"):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                configs[config_file.stem] = config
            except Exception as e:
                log(f"Ошибка загрузки {config_file}: {e}", "error")
        
        if not configs:
            configs = self.create_default_gpu_configs()
        
        return configs
    
    def create_default_gpu_config(self, config_key: str) -> Dict:
        """Создает дефолтную конфигурацию GPU"""
        default_configs = {
            "a100_80gb": {
                "name": "NVIDIA A100 80GB",
                "description": "Мощная карта A100 SXM4 с 80GB памяти",
                "gpu_count": 1,
                "total_memory_gb": 80,
                "per_gpu_memory_gb": 80,
                "is_dual": False,
                "vllm_params": {
                    "gpu_memory_utilization": 0.95,
                    "tensor_parallel_size": 1,
                    "dtype": "bfloat16",
                    "max_model_len": 122880
                },
                "recommended_models": [
                    "Qwen2-72B-Instruct",
                    "Llama-3-70B",
                    "Qwen-VL-Chat",
                    "Mixtral-8x7B"
                ]
            },
            "a100_40gb_dual": {
                "name": "Две карты NVIDIA A100 40GB",
                "description": "Две карты A100 PCIe с 40GB памяти каждая (всего 80GB)",
                "gpu_count": 2,
                "total_memory_gb": 80,
                "per_gpu_memory_gb": 40,
                "is_dual": True,
                "dual_configuration": True,
                "vllm_params": {
                    "gpu_memory_utilization": 0.9,
                    "tensor_parallel_size": 2,
                    "dtype": "bfloat16",
                    "max_model_len": 122880,
                },
                "recommended_models": [
                    "Qwen2-72B-Instruct",
                    "Llama-3-70B",
                    "Qwen-VL-Chat",
                    "Mixtral-8x7B",
                    "Qwen2-7B-Instruct",
                    "Llama-3-8B-Instruct"
                ]
            },
            "a100_40gb": {
                "name": "NVIDIA A100 40GB",
                "description": "Карта A100 PCIe с 40GB памяти",
                "gpu_count": 1,
                "total_memory_gb": 40,
                "per_gpu_memory_gb": 40,
                "is_dual": False,
                "vllm_params": {
                    "gpu_memory_utilization": 0.9,
                    "tensor_parallel_size": 1,
                    "dtype": "bfloat16"
                },
                "recommended_models": [
                    "Qwen2-7B-Instruct",
                    "Qwen-VL-Chat",
                    "Llama-3-8B-Instruct",
                    "Nanonets-OCR2-3B"
                ]
            },
            "v100_32gb_dual": {
                "name": "Две карты NVIDIA V100 32GB",
                "description": "Две карты V100 с 32GB памяти каждая (всего 64GB)",
                "gpu_count": 2,
                "total_memory_gb": 64,
                "per_gpu_memory_gb": 32,
                "is_dual": True,
                "dual_configuration": True,
                "vllm_params": {
                    "gpu_memory_utilization": 0.85,
                    "tensor_parallel_size": 2,
                    "dtype": "float16",
                    "max_model_len": 65536,
                    "swap_space": 8,
                    "max_num_seqs": 32,
                    "max_num_batched_tokens": 4096,
                    "block_size": 16
                },
                "recommended_models": [
                    "Qwen2-7B-Instruct",
                    "Llama-3-8B-Instruct",
                    "Qwen-VL-Chat",
                    "Nanonets-OCR2-3B"
                ]
            },
            "v100_32gb": {
                "name": "NVIDIA V100 32GB",
                "description": "Карта V100 PCIe с 32GB памяти",
                "gpu_count": 1,
                "total_memory_gb": 32,
                "per_gpu_memory_gb": 32,
                "is_dual": False,
                "vllm_params": {
                    "gpu_memory_utilization": 0.85,
                    "tensor_parallel_size": 1,
                    "dtype": "float16",
                    "max_model_len": 32768,
                    "swap_space": 4,
                    "max_num_seqs": 16,
                    "max_num_batched_tokens": 2048,
                    "block_size": 16
                },
                "recommended_models": [
                    "Qwen2-7B-Instruct",
                    "Llama-3-8B-Instruct",
                    "Qwen-VL-Chat",
                    "Nanonets-OCR2-3B"
                ]
            },
            "v100_16gb": {
                "name": "NVIDIA V100 16GB",
                "description": "Карта V100 PCIe с 16GB памяти",
                "gpu_count": 1,
                "total_memory_gb": 16,
                "per_gpu_memory_gb": 16,
                "is_dual": False,
                "vllm_params": {
                    "gpu_memory_utilization": 0.8,
                    "tensor_parallel_size": 1,
                    "dtype": "float16",
                    "max_model_len": 16384,
                    "swap_space": 2,
                    "max_num_seqs": 8,
                    "max_num_batched_tokens": 1024,
                    "block_size": 16
                },
                "recommended_models": [
                    "Qwen2-7B-Instruct",
                    "Nanonets-OCR2-3B",
                    "Llama-3-8B-Instruct",
                    "Qwen-VL-Chat"
                ]
            },
            "t4_16gb": {
                "name": "NVIDIA T4 16GB",
                "description": "Карта T4 с 16GB памяти",
                "gpu_count": 1,
                "total_memory_gb": 16,
                "per_gpu_memory_gb": 16,
                "is_dual": False,
                "vllm_params": {
                    "gpu_memory_utilization": 0.8,
                    "tensor_parallel_size": 1,
                    "dtype": "float16",
                    "max_model_len": 8192,
                    "swap_space": 2,
                    "max_num_seqs": 4,
                    "max_num_batched_tokens": 512,
                    "block_size": 16
                },
                "recommended_models": [
                    "Nanonets-OCR2-3B",
                    "Qwen2-1.5B",
                    "Llama-3-8B-Instruct"
                ]
            },
            "default": {
                "name": "Конфигурация по умолчанию",
                "description": "Базовая конфигурация для любых GPU",
                "gpu_count": 1,
                "total_memory_gb": 8,
                "per_gpu_memory_gb": 8,
                "is_dual": False,
                "vllm_params": {
                    "gpu_memory_utilization": 0.8,
                    "tensor_parallel_size": 1,
                    "dtype": "auto",
                    "max_model_len": 4096,
                    "swap_space": 1,
                    "max_num_seqs": 4,
                    "max_num_batched_tokens": 512,
                    "block_size": 16
                },
                "recommended_models": ["*"]
            }
        }
        
        config = default_configs.get(config_key, default_configs["default"])
        config["_key"] = config_key
        self.save_gpu_config(config_key, config)
        return config
    
    def create_default_gpu_configs(self) -> Dict[str, Dict]:
        """Создает все дефолтные конфигурации GPU"""
        configs = {}
        default_keys = [
            "a100_80gb", "a100_40gb_dual", "a100_40gb",
            "v100_32gb_dual", "v100_32gb", "v100_16gb",
            "t4_16gb", "default"
        ]
        for key in default_keys:
            configs[key] = self.create_default_gpu_config(key)
        return configs
    
    def save_gpu_config(self, config_key: str, config_data: Dict):
        """Сохраняет конфигурацию GPU"""
        config_path = self.gpu_configs_dir / f"{config_key}.json"
        save_data = {k: v for k, v in config_data.items() if not k.startswith("_")}
        
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            log(f"Конфигурация {config_key} сохранена", "ok")
        except Exception as e:
            log(f"Ошибка сохранения конфигурации {config_key}: {e}", "error")
    
    def get_model_config(self, model_name: str) -> Dict:
        """Получает конфигурацию для модели"""
        model_lower = model_name.lower()
        
        if "qwen" in model_lower:
            family = "qwen"
        elif "llama" in model_lower:
            family = "llama"
        elif "nanonets" in model_lower or "ocr" in model_lower:
            family = "nanonets"
        else:
            family = "other"
        
        config_path = self.model_configs_dir / family / f"{model_name}.json"
        
        if not config_path.exists():
            log(f"Конфигурация модели {model_name} не найдена", "warning")
            return self.create_default_model_config(model_name, family)
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            config["_model_name"] = model_name
            config["_family"] = family
            config["_config_path"] = str(config_path)
            return config
        except Exception as e:
            log(f"Ошибка загрузки конфигурации модели {model_name}: {e}", "error")
            return self.create_default_model_config(model_name, family)
    
    def _detect_model_type(self, model_name_lower: str) -> str:
        """Определяет тип модели"""
        if "vl" in model_name_lower or "vision" in model_name_lower:
            return "multimodal"
        elif "ocr" in model_name_lower:
            return "vision"
        elif "chat" in model_name_lower or "instruct" in model_name_lower:
            return "chat"
        else:
            return "base"
    
    def _find_model_path(self, model_name: str) -> Optional[str]:
        """Ищет правильный путь к модели"""

        # Пробуем несколько вариантов
        possible_paths = [
            MODELS_DIR / model_name,
             MODELS_DIR / "nanonets" / model_name,
            MODELS_DIR / "Qwen" / model_name,
            MODELS_DIR / "Qwen2" / model_name,
            MODELS_DIR / "Qwen3" / model_name,
            MODELS_DIR / "qwen" / model_name,
        ]

        for path in possible_paths:
            if path.exists() and path.is_dir():
                # Проверяем наличие config.json
                config_file = path / "config.json"
                if config_file.exists():
                    log(f"✅ Найден путь к модели: {path}", "info")
                    return str(path)

        log(f"❌ Модель {model_name} не найдена в стандартных путях", "error")
        return None
    
    def create_default_model_config(self, model_name: str, family: str = "other") -> Dict:
        """Создает дефолтную конфигурацию для модели"""
        model_lower = model_name.lower()
        config = {
            "name": model_name,
            "family": family,
            "description": f"Конфигурация для модели {model_name}",
            "type": self._detect_model_type(model_lower),
            "path": "",
            "base_args": [],
            "gpu_configs": {}
        }

        # Qwen-specific параметры
        if family == "qwen":
            if "14b" in model_lower or "7b" in model_lower:
                config["base_args"] = []
                config["base_memory_requirement_gb"] = 16 if "7b" in model_lower else 32
            elif "72b" in model_lower or "70b" in model_lower:
                config["base_args"] = ["--enforce-eager"]
                config["base_memory_requirement_gb"] = 80
            else:
                config["base_args"] = []
                config["base_memory_requirement_gb"] = 16

        # Для мультимодальных моделей
        if "vl" in model_lower or "vision" in model_lower:
            config["type"] = "multimodal"
            config["vision_support"] = True
            config["base_memory_requirement_gb"] = max(config.get("base_memory_requirement_gb", 8), 24)
            config["base_args"].extend(["--image-input-type", "pixel_values"])

        # Для OCR моделей
        if "ocr" in model_lower:
            config["type"] = "vision"
            config["ocr_capable"] = True
        if "hunyuan" in model_lower and "ocr" in model_lower:
            config["type"] = "vision"
            config["ocr_capable"] = True
            config["base_memory_requirement_gb"] = 8
            config["base_args"] = [
            "--trust-remote-code",
            "--max-model-len", "8192",
            "--max-num-seqs", "4",
            "--swap-space", "2"
            ]
        config["path"] = str(MODELS_DIR / model_name)
        log(f"🔧 Настроена специальная конфигурация для HunyuanOCR", "info")
        # Находим реальный путь к модели
        real_path = self._find_model_path(model_name)
        if real_path:
            config["path"] = real_path
        else:
            config["path"] = str(MODELS_DIR / model_name)

        self.save_model_config(model_name, config)
        return config
    
    def save_model_config(self, model_name: str, config_data: Dict):
        """Сохраняет конфигурацию модели"""
        family = config_data.get("family", "other")
        config_path = self.model_configs_dir / family / f"{model_name}.json"
        save_data = {k: v for k, v in config_data.items() if not k.startswith("_")}
        
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            log(f"Конфигурация модели {model_name} сохранена", "ok")
        except Exception as e:
            log(f"Ошибка сохранения конфигурации модели {model_name}: {e}", "error")

    def get_optimized_command(self, model_name: str, gpu_config_key: str = None) -> Dict:
        """Генерирует оптимизированную команду запуска с учетом версии vLLM"""
        from .models import get_vllm_version  # Импортируем новую функцию

        log(f"?? Получаем конфиг для модели: {model_name}, GPU: {gpu_config_key}", "info")

        # Получаем конфигурации
        model_config = self.get_model_config(model_name)

        if gpu_config_key is None:
            gpu_detector = GPUDetector()
            gpu_summary = gpu_detector.get_system_gpu_summary()
            gpu_config_key = gpu_detector.get_recommended_config_for_model(model_name, gpu_summary)

        gpu_config = self.get_gpu_config(gpu_config_key)
        vllm_params = gpu_config.get("vllm_params", {})

        # Базовые параметры
        tp_size = vllm_params.get("tensor_parallel_size", 1)
        gpu_mem_util = vllm_params.get("gpu_memory_utilization", 0.85)
        dtype = vllm_params.get("dtype", "bfloat16")

        # Путь к модели
        model_path = model_config.get("path") or self._find_model_path(model_name)
        if not model_path:
            model_path = str(MODELS_DIR / model_name)

        # Определяем версию vLLM
        vllm_version = get_vllm_version()
        is_new_vllm = vllm_version and pkg_version.parse(vllm_version) >= pkg_version.parse("0.19")

        model_lower = model_name.lower()

        # ===== ФОРМИРУЕМ КОМАНДУ В ЗАВИСИМОСТИ ОТ ВЕРСИИ =====
        if is_new_vllm:
            # ===== vLLM >= 0.19 =====
            log(f"?? Генерация команды для vLLM {vllm_version} (>= 0.19)", "info")

            # Определяем max_model_len в зависимости от модели
            if "qwen" in model_lower:
                if "14b" in model_lower or "7b" in model_lower:
                    max_len = 122880
                    rope_config = '{"rope_parameters": {"rope_type": "yarn", "factor": 3.0, "original_max_position_embeddings": 40960}}'
                elif "72b" in model_lower:
                    max_len = 81920
                    rope_config = '{"rope_parameters": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 40960}}'
                else:
                    max_len = 32768
                    rope_config = None
            else:
                max_len = vllm_params.get("max_model_len", 8192)
                rope_config = None

            cmd_parts = [
                "vllm", "serve", model_path,
                "--host", "0.0.0.0",
                "--port", "5000",
                "--tensor-parallel-size", str(tp_size),
                "--gpu-memory-utilization", str(gpu_mem_util),
                "--dtype", dtype,
                "--max-model-len", str(max_len),
                "--trust-remote-code",
                "--max-num-seqs", str(vllm_params.get("max_num_seqs", 256)),
                "--enable-prefix-caching"
            ]

            # Добавляем rope-параметры для Qwen
            if rope_config:
                cmd_parts.extend(["--hf-overrides", rope_config])

            # Добавляем enforce-eager если нужно
            if vllm_params.get("enforce_eager"):
                cmd_parts.append("--enforce-eager")

            # Переменные окружения (без VLLM_USE_V1=0)
            env = {}

        else:
            # ===== vLLM < 0.19 (0.16-0.18) =====
            if vllm_version:
                log(f"?? Генерация команды для vLLM {vllm_version} (< 0.19)", "info")
            else:
                log(f"?? Генерация команды для vLLM (версия не определена, используем старый формат)", "warning")

            # Определяем max_model_len (ограниченный для старых версий)
            if "qwen" in model_lower:
                if "72b" in model_lower:
                    max_len = 8192
                elif "14b" in model_lower or "7b" in model_lower:
                    max_len = 8192  # Безопасное значение
                else:
                    max_len = 8192
            else:
                max_len = vllm_params.get("max_model_len", 8192)

            cmd_parts = [
                "vllm", "serve", model_path,
                "--host", "0.0.0.0",
                "--port", "5000",
                "--tensor-parallel-size", str(tp_size),
                "--gpu-memory-utilization", str(gpu_mem_util),
                "--dtype", dtype,
                "--max-model-len", str(max_len)
            ]

            # Переменные окружения для старых версий
            env = {
                "VLLM_USE_V1": "0",
                "VLLM_WORKER_MULTIPROC_METHOD": "fork"
            }

            # Дополнительные параметры из конфига
            extra_params = {
                "swap_space": "--swap-space",
                "max_num_seqs": "--max-num-seqs",
                "max_num_batched_tokens": "--max-num-batched-tokens",
                "block_size": "--block-size"
            }
            for param, flag in extra_params.items():
                if param in vllm_params:
                    cmd_parts.extend([flag, str(vllm_params[param])])

            if vllm_params.get("enforce_eager"):
                cmd_parts.append("--enforce-eager")

        # Убираем возможные пустые строки
        cmd_parts = [p for p in cmd_parts if p.strip()]

        # Формируем строку команды
        command_str = " ".join(cmd_parts)

        # Добавляем переменные окружения если есть
        if env:
            env_prefix = " ".join([f"{k}={v}" for k, v in env.items()])
            full_command = f"{env_prefix} {command_str}"
        else:
            full_command = command_str

        log(f"? Сформирована команда:", "ok")
        log(f"?? {full_command}", "info")

        return {
            "model": model_name,
            "gpu_config": gpu_config_key,
            "gpu_config_name": gpu_config.get("name", ""),
            "command": full_command,
            "command_parts": cmd_parts,
            "env": env,
            "vllm_version": vllm_version,
            "estimated_memory_gb": gpu_config.get("total_memory_gb", 0),
            "compatibility": self.check_compatibility(model_config, gpu_config),
            "warnings": self.get_warnings(model_config, gpu_config)
        }
    def check_compatibility(self, model_config: Dict, gpu_config: Dict) -> Dict:
        """Проверяет совместимость модели и конфигурации GPU"""
        model_memory_req = model_config.get("base_memory_requirement_gb", 8)
        gpu_memory = gpu_config.get("total_memory_gb", 0)
        gpu_count = gpu_config.get("gpu_count", 1)

        is_compatible = True
        issues = []

        if model_memory_req > gpu_memory:
            is_compatible = False
            issues.append(f"Модель требует {model_memory_req}GB, доступно {gpu_memory}GB")

        # Дополнительные проверки для 72B моделей
        if "72b" in model_config.get("name", "").lower() and gpu_memory < 40:
            issues.append("72B модели требуют минимум 40GB памяти")

        # Проверка поддержки tensor parallelism
        if gpu_count > 1 and "tensor_parallel_size" in gpu_config.get("vllm_params", {}):
            tp_size = gpu_config["vllm_params"]["tensor_parallel_size"]
            if tp_size != gpu_count:
                issues.append(f"Настроен tensor_parallel_size={tp_size}, но доступно GPU={gpu_count}")

        return {
            "compatible": is_compatible,
            "score": 100 if is_compatible else 50,
            "issues": issues,
            "recommendations": self.get_recommendations(model_config, gpu_config)
        }
    
    def get_warnings(self, model_config: Dict, gpu_config: Dict) -> List[str]:
        """Получает предупреждения для комбинации модель+GPU"""
        warnings = []
        model_name = model_config.get("name", "")
        gpu_memory = gpu_config.get("total_memory_gb", 0)
        
        if gpu_memory < 16 and ("72b" in model_name.lower() or "70b" in model_name.lower()):
            warnings.append("72B модели могут работать медленно на GPU с < 16GB памяти")
        
        if gpu_memory < 8 and ("nanonets" in model_name.lower() or "ocr" in model_name.lower()):
            warnings.append("OCR модели могут работать медленно на GPU с < 8GB памяти")
        
        return warnings
    
    def get_recommendations(self, model_config: Dict, gpu_config: Dict) -> List[str]:
        """Получает рекомендации для оптимизации"""
        recommendations = []
        gpu_memory = gpu_config.get("total_memory_gb", 0)
        
        if gpu_memory >= 24:
            recommendations.append("Можно увеличить --max-model-len для более длинного контекста")
            recommendations.append("Можно увеличить --max-num-seqs для параллельной обработки")
        
        if gpu_memory < 16:
            recommendations.append("Рассмотрите использование --swap-space для расширения памяти")
        
        return recommendations
