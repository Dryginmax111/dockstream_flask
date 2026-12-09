# config/model_manager.py
import json
from pathlib import Path
from typing import Dict, Any, List
import streamlit as st

class ModelConfigManager:
    """Менеджер конфигураций моделей"""
    
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.config_data = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Загружает конфигурацию из файла"""
        if not self.config_path.exists():
            return self.create_default_config()
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            st.error(f"Ошибка загрузки конфига: {e}")
            return self.create_default_config()
    
    def create_default_config(self) -> Dict[str, Any]:
        """Создаёт конфигурацию по умолчанию"""
        default_config = {
            "gpu_configs": {
                "80GB": {
                    "name": "Одна карта 80GB",
                    "description": "Для GPU с 80GB памяти (A100/H100)",
                    "total_memory_gb": 80,
                    "gpu_count": 1
                },
                "2x40GB": {
                    "name": "Две карты по 40GB",
                    "description": "Для двух GPU по 40GB памяти (A40/L40)",
                    "total_memory_gb": 80,
                    "gpu_count": 2
                }
            },
            "models": {
                "qwen": {
                    "base_args": ["--gpu-memory-utilization", "0.9", "--dtype", "bfloat16"],
                    "memory_configs": {
                        "80GB": {
                            "name": "Qwen на 80GB GPU",
                            "description": "Максимальный контекст, один GPU",
                            "args": [
                                "--tensor-parallel-size", "1",
                                "--rope-scaling", '{"rope_type":"yarn", "factor":3.0, "original_max_position_embeddings":40960}',
                                "--max-model-len", "122880"
                            ]
                        },
                        "2x40GB": {
                            "name": "Qwen на 2×40GB GPU",
                            "description": "Распределение между двумя GPU",
                            "args": [
                                "--tensor-parallel-size", "2",
                                "--rope-scaling", '{"rope_type":"yarn", "factor":1.0, "original_max_position_embeddings":40960}',
                                "--max-model-len", "40960"
                            ]
                        }
                    }
                },
                "nanonets": {
                    "base_args": ["--gpu-memory-utilization", "0.9", "--dtype", "float16"],
                    "memory_configs": {
                        "80GB": {
                            "name": "NanoNets на 80GB GPU",
                            "description": "Максимальная производительность OCR",
                            "args": [
                                "--tensor-parallel-size", "1",
                                "--max-num-batched-tokens", "16384"
                            ]
                        },
                        "2x40GB": {
                            "name": "NanoNets на 2×40GB GPU",
                            "description": "Баланс между памятью и скоростью",
                            "args": [
                                "--tensor-parallel-size", "2",
                                "--max-num-batched-tokens", "8192"
                            ]
                        }
                    }
                }
            }
        }
        
        # Сохраняем конфиг
        self.save_config(default_config)
        return default_config
    
    def save_config(self, config_data: Dict[str, Any] = None) -> bool:
        """Сохраняет конфигурацию в файл"""
        if config_data is None:
            config_data = self.config_data
        
        try:
            # Создаём резервную копию
            backup_path = self.config_path.with_suffix('.json.backup')
            if self.config_path.exists():
                import shutil
                shutil.copy2(self.config_path, backup_path)
            
            # Сохраняем новый конфиг
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=2, ensure_ascii=False)
            
            # Обновляем внутренние данные
            self.config_data = config_data
            return True
        except Exception as e:
            st.error(f"Ошибка сохранения конфига: {e}")
            return False
    
    def get_gpu_configs(self) -> Dict[str, Any]:
        """Возвращает конфигурации GPU"""
        return self.config_data.get("gpu_configs", {})
    
    def get_model_configs(self) -> Dict[str, Any]:
        """Возвращает конфигурации моделей"""
        return self.config_data.get("models", {})
    
    def get_available_gpu_profiles(self) -> List[str]:
        """Возвращает список доступных профилей GPU"""
        return list(self.get_gpu_configs().keys())
    
    def get_model_config(self, model_type: str) -> Dict[str, Any]:
        """Возвращает конфигурацию для конкретного типа модели"""
        return self.get_model_configs().get(model_type, {})
