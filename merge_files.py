#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт объединяет все файлы из указанной папки в один .txt,
подписывая каждый файл его путём от корня папки.

Использование:
    python merge_files.py <папка> [-o output.txt] [--max-size МБ] [--include-binary]
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path


# Расширения, которые считаем текстовыми (для остальных выведем только метку)
TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".html", ".htm", ".css", ".scss",
    ".json", ".xml", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".toml",
    ".csv", ".log", ".sh", ".bat", ".ps1", ".sql", ".c", ".cpp", ".h",
    ".hpp", ".java", ".kt", ".go", ".rs", ".rb", ".php", ".env", ".gitignore",
    ".dockerfile", ".mk", ".make", ".tsx", ".jsx", ".vue", ".svelte",
}

# Папки, которые обычно не нужно включать
DEFAULT_EXCLUDES = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea", ".vscode"}


def is_text_file(path: Path) -> bool:
    """Проверяем, текстовый ли файл — по расширению или по первым байтам."""
    if path.suffix.lower() in TEXT_EXTENSIONS:
        return True
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico",
                               ".pdf", ".zip", ".gz", ".tar", ".7z", ".rar",
                               ".exe", ".dll", ".so", ".dylib", ".bin", ".mp3",
                               ".mp4", ".avi", ".mov", ".woff", ".woff2", ".ttf"}:
        return False
    # Пробуем прочитать первые 1024 байта
    try:
        with open(path, "rb") as f:
            chunk = f.read(1024)
        if b"\x00" in chunk:
            return False
        chunk.decode("utf-8")
        return True
    except (UnicodeDecodeError, OSError):
        return False


def read_text_safely(path: Path) -> str:
    """Пытаемся прочитать текст в нескольких кодировках."""
    for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        except OSError as e:
            return f"[Ошибка чтения: {e}]"
    return "[Не удалось декодировать файл]"


def collect_files(root: Path, excludes):
    """Собираем все файлы, пропуская исключённые папки."""
    result = []
    for dirpath, dirnames, filenames in os.walk(root):
        # фильтруем папки на месте, чтобы os.walk не заходил в них
        dirnames[:] = [d for d in dirnames if d not in excludes]
        for name in filenames:
            result.append(Path(dirpath) / name)
    return sorted(result)


def format_size(num_bytes: int) -> str:
    for unit in ("B", "КБ", "МБ", "ГБ"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} ТБ"


def main():
    parser = argparse.ArgumentParser(description="Объединяет файлы папки в один txt с подписями путей.")
    parser.add_argument("folder", help="Папка-источник")
    parser.add_argument("-o", "--output", default=None,
                        help="Имя выходного файла (по умолчанию <папка>_merged.txt рядом с папкой)")
    parser.add_argument("--max-size", type=float, default=2.0,
                        help="Максимальный размер текстового файла для включения, МБ (по умолчанию 2)")
    parser.add_argument("--include-binary", action="store_true",
                        help="Включать бинарные файлы (только с меткой, без содержимого)")
    parser.add_argument("--exclude", nargs="*", default=list(DEFAULT_EXCLUDES),
                        help="Папки для исключения")
    args = parser.parse_args()

    root = Path(args.folder).resolve()
    if not root.is_dir():
        print(f"Ошибка: '{root}' — не папка или не существует", file=sys.stderr)
        sys.exit(1)

    if args.output:
        output = Path(args.output).resolve()
    else:
        output = root.parent / f"{root.name}_merged.txt"

    # Не включаем сам выходной файл, если он лежит внутри папки
    files = [f for f in collect_files(root, set(args.exclude)) if f.resolve() != output]

    max_size_bytes = int(args.max_size * 1024 * 1024)
    total_files = len(files)
    included = 0
    skipped = 0

    with open(output, "w", encoding="utf-8", newline="\n") as out:
        # Шапка
        out.write("=" * 78 + "\n")
        out.write(f"ОБЪЕДИНЁННЫЙ АРХИВ ФАЙЛОВ\n")
        out.write(f"Папка:      {root}\n")
        out.write(f"Дата:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        out.write(f"Файлов:     {total_files}\n")
        out.write("=" * 78 + "\n\n")

        for i, file_path in enumerate(files, 1):
            try:
                rel_path = file_path.relative_to(root).as_posix()
            except ValueError:
                rel_path = str(file_path)

            try:
                size = file_path.stat().st_size
            except OSError:
                size = -1

            # Заголовок файла
            out.write("\n" + "─" * 78 + "\n")
            out.write(f"[{i}/{total_files}] ФАЙЛ: {rel_path}\n")
            if size >= 0:
                out.write(f"Размер: {format_size(size)}\n")
            out.write("─" * 78 + "\n")

            # Бинарный — пропускаем содержимое
            is_text = is_text_file(file_path)
            if not is_text:
                if args.include_binary:
                    out.write("[БИНАРНЫЙ ФАЙЛ — содержимое не включено]\n")
                    included += 1
                else:
                    out.write("[БИНАРНЫЙ ФАЙЛ — пропущен]\n")
                    skipped += 1
                continue

            if size > max_size_bytes:
                out.write(f"[ПРОПУЩЕН: размер {format_size(size)} больше лимита {args.max_size} МБ]\n")
                skipped += 1
                continue

            content = read_text_safely(file_path)
            out.write(content)
            if not content.endswith("\n"):
                out.write("\n")
            included += 1

        # Итоги
        out.write("\n" + "=" * 78 + "\n")
        out.write(f"ИТОГО: включено файлов — {included}, пропущено — {skipped}\n")
        out.write("=" * 78 + "\n")

    print(f"Готово: {output}")
    print(f"Файлов обработано: {total_files}, включено: {included}, пропущено: {skipped}")


if __name__ == "__main__":
    main()
