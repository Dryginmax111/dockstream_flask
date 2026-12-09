# plugins/utils/config_utils.py - новые утилиты
def get_available_gpu_configs():
    """Получает список доступных конфигураций GPU"""
    config_dir = CONFIG_DIR / "gpu_configs"
    configs = {}
    
    if not config_dir.exists():
        config_dir.mkdir(parents=True, exist_ok=True)
    
    for config_file in config_dir.glob("*.json"):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
                configs[config_file.stem] = config
        except:
            continue
    
    # Если нет конфигов, создаем дефолтные
    if not configs:
        configs = create_default_gpu_configs()
    
    return configs

def create_default_gpu_configs():
    """Создает дефолтные конфигурации GPU"""
    default_configs = {
        "a100_80gb": {
            "name": "NVIDIA A100 80GB",
            "gpu_count": 1,
            "total_memory_mb": 81920,
            "per_gpu_memory_mb": 81920,
            "vllm_params": {
                "gpu_memory_utilization": 0.95,
                "tensor_parallel_size": 1,
                "dtype": "bfloat16",
                "max_model_len": 131072
            }
        },
        "a100_40gb": {
            "name": "NVIDIA A100 40GB",
            "gpu_count": 1,
            "total_memory_mb": 40960,
            "per_gpu_memory_mb": 40960,
            "vllm_params": {
                "gpu_memory_utilization": 0.9,
                "tensor_parallel_size": 1,
                "dtype": "bfloat16",
                "max_model_len": 65536
            }
        },
        "rtx_3090_24gb": {
            "name": "NVIDIA RTX 3090 24GB",
            "gpu_count": 1,
            "total_memory_mb": 24576,
            "per_gpu_memory_mb": 24576,
            "vllm_params": {
                "gpu_memory_utilization": 0.85,
                "tensor_parallel_size": 1,
                "dtype": "float16",
                "max_model_len": 32768
            }
        },
        "default": {
            "name": "Конфигурация по умолчанию",
            "gpu_count": 1,
            "total_memory_mb": 16384,
            "per_gpu_memory_mb": 16384,
            "vllm_params": {
                "gpu_memory_utilization": 0.8,
                "tensor_parallel_size": 1,
                "dtype": "auto",
                "max_model_len": 8192
            }
        }
    }
    
    # Сохраняем дефолтные конфиги
    config_dir = CONFIG_DIR / "gpu_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    
    for config_name, config_data in default_configs.items():
        config_path = config_dir / f"{config_name}.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)
    
    return default_configs
