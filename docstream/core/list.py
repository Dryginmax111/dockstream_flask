"""Выводит список установленных пакетов из requirements.txt.

Оригинал использовал pkg_resources (устарел в Python 3.12+). Здесь —
переход на importlib.metadata с сохранением оригинального формата вывода
и возвращаемого значения.
"""
from pathlib import Path
from typing import Dict, Any
import re


def _parse_requirements(req_file: Path):
    """Возвращает [(spec_line, name_only)] из requirements.txt."""
    items = []
    with open(req_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('-'):
                continue
            m = re.match(r'^([a-zA-Z0-9\-_.]+)', line)
            if not m:
                continue
            name = m.group(1)
            items.append((line, name))
    return items


def list_requirements_packages() -> Dict[str, Any]:
    """Печатает таблицу пакетов из requirements.txt и возвращает сводку.

    Использует importlib.metadata (современная замена pkg_resources).
    Возвращает:
        {'total': int, 'installed': [str], 'missing': [str],
         'installed_count': int, 'missing_count': int}
    """
    req_file = Path("requirements.txt")
    if not req_file.exists():
        print("requirements.txt не найден")
        return {'total': 0, 'installed': [], 'missing': [],
                'installed_count': 0, 'missing_count': 0}

    items = _parse_requirements(req_file)
    req_names = [name for _, name in items]

    try:
        from importlib.metadata import distributions
    except ImportError:
        print("importlib.metadata недоступен (нужен Python 3.8+)")
        return {'total': len(req_names), 'installed': [], 'missing': req_names,
                'installed_count': 0, 'missing_count': len(req_names)}

    # Снимок установленных пакетов
    installed_map: Dict[str, str] = {}
    for dist in distributions():
        try:
            n = (dist.metadata['Name'] or '').lower().replace('-', '_')
            installed_map[n] = dist.version
        except Exception:
            continue

    installed_packages = []
    missing_packages = []

    print(f"\n{'Пакет':<30} {'Версия':<15} {'Требуется':<20}")
    print("-" * 75)

    for spec_line, name in items:
        norm = name.lower().replace('-', '_')
        ver = installed_map.get(norm)
        # Требуемая версия: всё, что после имени пакета
        required_version = spec_line[len(name):]
        if required_version.startswith(('>=', '==', '<=', '>', '<', '!=')):
            required_display = required_version
        else:
            required_display = 'any'

        if ver:
            print(f"{name:<30} {ver:<15} {required_display:<20}")
            installed_packages.append(f"{name} (v{ver})")
        else:
            print(f"{name:<30} {'❌ НЕ УСТАНОВЛЕН':<15} {required_display:<20}")
            missing_packages.append(f"{name}{required_version}")

    print("-" * 75)
    print(f"\n📊 СТАТИСТИКА:")
    print(f"   Всего пакетов в requirements: {len(req_names)}")
    print(f"   ✅ Установлено: {len(installed_packages)}")
    print(f"   ❌ Отсутствует: {len(missing_packages)}")

    if missing_packages:
        print(f"\n📦 ОТСУТСТВУЮТ СЛЕДУЮЩИЕ ПАКЕТЫ:")
        for pkg in missing_packages:
            print(f"   • {pkg}")

    if installed_packages:
        print(f"\n✅ УСТАНОВЛЕННЫЕ ПАКЕТЫ:")
        for pkg in installed_packages[:10]:
            print(f"   • {pkg}")
        if len(installed_packages) > 10:
            print(f"   ... и ещё {len(installed_packages) - 10} пакетов")

    return {
        'total': len(req_names),
        'installed': installed_packages,
        'missing': missing_packages,
        'installed_count': len(installed_packages),
        'missing_count': len(missing_packages)
    }


if __name__ == "__main__":
    list_requirements_packages()
