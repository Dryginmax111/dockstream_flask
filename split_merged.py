#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Разворачивает flask_docstream_merged.txt обратно в структуру проекта."""
import re
import sys
from pathlib import Path

SRC = Path(__file__).parent / "flask_docstream_merged.txt"
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "docstream"

SEP = "\n" + "─" * 78 + "\n"

def main():
    text = SRC.read_text(encoding="utf-8")
    # ищем заголовки вида: [i/n] ФАЙЛ: path\nРазмер: ...\n
    pattern = re.compile(r"\[\d+/\d+\] ФАЙЛ: (.+)\nРазмер: .*\n" + "─" * 78 + "\n")
    matches = list(pattern.finditer(text))
    print(f"Найдено файлов: {len(matches)}")
    written = 0
    for i, m in enumerate(matches):
        rel = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end]
        # обрезаем хвостовую часть (итоговый блок) у последнего файла
        tail_idx = content.rfind("\n" + "=" * 78 + "\nИТОГО:")
        if tail_idx != -1 and i == len(matches) - 1:
            content = content[:tail_idx]
        # убираем ровно один перевод строки, добавленный merge-скриптом
        if content.endswith("\n"):
            content = content[:-1]
        target = DST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.write_text(content, encoding="utf-8")
            written += 1
        except Exception as e:
            print(f"Ошибка записи {rel}: {e}")
    print(f"Записано файлов: {written} -> {DST}")

if __name__ == "__main__":
    main()
