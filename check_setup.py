# -*- coding: utf-8 -*-
"""Проверка окружения в VS Code: версия Python, библиотеки, файл данных. Запустите кнопкой ▶ первым."""
import importlib
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
print("Python:", sys.version.split()[0], "| интерпретатор:", sys.executable)
bad = False
if sys.version_info < (3, 9):
    print("[FAIL] нужен Python 3.9 или новее"); bad = True
for lib, required in [("numpy", True), ("pandas", True), ("scipy", True), ("matplotlib", True), ("openpyxl", True),
                      ("sklearn", False), ("statsmodels", False)]:
    try:
        m = importlib.import_module(lib)
        print(f"[OK  ] {lib} {getattr(m, '__version__', '')}")
    except ImportError:
        tag = "FAIL" if required else "--  "
        print(f"[{tag}] {lib} не установлен" + ("" if required else " (необязательно)"))
        bad |= required
data = [p for p in BASE.glob("Все_данные_итог*.xlsx")]
print("[OK  ] файл данных:", data[0].name if data else "")
if not data:
    print("[FAIL] файл Все_данные_итог.xlsx не найден в папке", BASE); bad = True
for f in ["pca_method.py", "unemployment_models.py", "verify_models.py"]:
    ok = (BASE / f).exists()
    print(f"[{'OK  ' if ok else 'FAIL'}] {f}")
    bad |= not ok
print("\nВсё готово к работе." if not bad else "\nИсправьте пункты FAIL (см. README_VSCode.md, раздел «Если что-то не работает»).")
