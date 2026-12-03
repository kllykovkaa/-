# -*- coding: utf-8 -*-
"""
ПОШАГОВЫЙ ЗАПУСК В VS CODE (ячейки).

Как пользоваться: откройте файл в VS Code. Над каждой строкой «# %%» появятся кнопки «Run Cell» (запустить ячейку)
и «Run Below». Нажимайте Shift+Enter, чтобы выполнять ячейки по очереди сверху вниз.
Результаты и графики показываются в окне Interactive Window справа (нужно расширение Jupyter).
Если расширения нет, просто запустите файл целиком кнопкой ▶ — он выполнится как обычный скрипт.
"""

# %% 1. Подготовка: библиотеки и данные
import numpy as np
import pandas as pd

import unemployment_models as um
from pca_method import (ECON, load_data, fit_pca, pc_scores, kmo_bartlett, pca_report,
                        run_self_tests, BASE_DIR)

df, path = load_data()
print("Файл данных:", path.name, "| строк:", len(df), "| регионов:", df.region.nunique(),
      "| годы:", df.year.min(), "-", df.year.max())
df.head(12)

# %% 2. Самопроверка метода главных компонент (должны быть только OK)
assert run_self_tests(), "Самопроверка не пройдена — результатам доверять нельзя"

# %% 3. Метод главных компонент на данных: тесты, число компонент, нагрузки
res, load = pca_report(df)

# %% 4. Индекс PC1 по регионам и годам (баллы главной компоненты)
pca = fit_pca(df)
df["PC1"] = pc_scores(df, pca, 0)
pivot = df.pivot(index="year", columns="region", values="PC1").round(2)
pivot

# %% 5. Лаги и выборка для моделей (2016–2025, 70 наблюдений)
df = um.add_lags(df)
df["PC1_lag"] = df.groupby("id")["PC1"].shift()
sample = df.dropna(subset=["lnU_lag", "gi_lag", "PC1_lag"]).copy()
print("Наблюдений в регрессии:", len(sample))
sample[["region", "year", "unemp", "lnU_lag", "PC1_lag", "gi_lag"]].head(10)

# %% 6. МОДЕЛЬ 2 (на главной компоненте): ln U_t = c + rho·ln U_{t-1} + beta·PC1_{t-1}
f2, d2, c2 = um.estimate(sample, ["lnU_lag", "PC1_lag"], ["const", "ln U(t-1)", "PC1(t-1)"],
                         "МОДЕЛЬ 2 (МГК): ln U_t = c + rho*ln U_t-1 + beta*PC1_t-1")
c2

# %% 7. Проверка модели 2 прогнозом на шаг вперёд и устойчивость
r2 = um.rolling_check(df, 2)
print(f"RMSE модели {r2[0]:.3f} п.п. против {r2[1]:.3f} п.п. у наивного прогноза ({r2[3]} прогнозов)")
um.robustness(sample, ["lnU_lag", "PC1_lag"], ["const", "rho", "beta"]).round(3)

# %% 8. Прогноз безработицы на 2026 год по модели 2
last = df[df.year == df.year.max()].sort_values("id")
fc2 = um.forecast_next(df, f2, last["PC1"].values, "PC1")
fc2.round(2)

# %% 9. (по желанию) МОДЕЛЬ 1 без МГК: ln U_t = c + rho·ln U_{t-1} + beta·(Доходы_{t-1} − 100)
f1, d1, c1 = um.estimate(sample, ["lnU_lag", "gi_lag"], ["const", "ln U(t-1)", "Рост доходов(t-1)-100"],
                         "МОДЕЛЬ 1: ln U_t = c + rho*ln U_t-1 + beta*(Доходы_t-1 - 100)")
c1

# %% 10. Полный расчёт одной командой: таблицы results.xlsx, results.json и графики
um.main()
