# -*- coding: utf-8 -*-
"""
ПРОВЕРКА ПРАВИЛЬНОСТИ РАСЧЁТОВ (запускать в VS Code кнопкой ▶).

Что проверяется:
  A. Данные: размер панели, соответствие столбцов Приложению А прошлой работы, лаги считаются внутри региона.
  B. МНК: коэффициенты и кластерные ошибки совпадают с независимыми реализациями
     (QR-разложение, расчёт через pandas; statsmodels — если установлен).
  C. Эталонные значения: оценки моделей 1 и 2 совпадают с теми, что приведены в тексте курсовой.
  D. Wild cluster bootstrap: размер теста (ложные срабатывания ≈ 5%) и мощность на смоделированных данных.
  E. Прогноз: нет «заглядывания в будущее» (исправление данных 2025 года не меняет оценку прогнозов до 2024),
     формула прогноза пересчитана вручную.
Все пункты должны быть [OK]. Если есть [FAIL], результатами пользоваться нельзя.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import unemployment_models as um
from pca_method import fit_pca, pc_scores, load_data

RESULTS = []


def check(name, cond, info=""):
    RESULTS.append(bool(cond))
    print(f"  [{'OK  ' if cond else 'FAIL'}] {name} {info}")


def prepare():
    df, _ = load_data()
    df = um.add_lags(df)
    pca = fit_pca(df)
    df["PC1"] = pc_scores(df, pca, 0)
    df["PC1_lag"] = df.groupby("id")["PC1"].shift()
    sample = df.dropna(subset=["lnU_lag", "gi_lag", "PC1_lag"]).copy()
    return df, pca, sample


def test_data(df):
    print("\nA. ДАННЫЕ")
    check("77 наблюдений = 7 регионов x 11 лет", len(df) == 77 and df.region.nunique() == 7 and df.year.nunique() == 11)
    check("нет пропусков в показателях", not df[["gdp", "unemp", "inv", "inc", "ind"]].isna().any().any())
    check("в каждом регионе годы 2015–2025 без пропусков",
          all(list(g.year) == list(range(2015, 2026)) for _, g in df.groupby("id")))
    mn = df[(df.id == 1) & (df.year == 2015)].iloc[0]
    mg = df[(df.id == 7) & (df.year == 2022)].iloc[0]
    check("Минск-2015 совпадает с Приложением А (ВРП 95,5; U 4,7; инвест. 69,5; доходы 96; пром. 86,8)",
          (mn.gdp, mn.unemp, mn.inv, mn.inc, mn.ind) == (95.5, 4.7, 69.5, 96.0, 86.8))
    check("Могилёвская-2022 совпадает с Приложением А (97,5; 4,9; 87,2; 96; 94,7)",
          (mg.gdp, mg.unemp, mg.inv, mg.inc, mg.ind) == (97.5, 4.9, 87.2, 96.0, 94.7))
    first = df.groupby("id").head(1).index
    check("лаги: ровно 7 пропусков (первый год каждого региона)", df.lnU_lag.isna().sum() == 7 and df.loc[first, "lnU_lag"].isna().all())
    ok = True
    for i, g in df.groupby("id"):
        ok &= np.allclose(g.lnU_lag.values[1:], np.log(g.unemp.values[:-1]))
        ok &= np.allclose(g.gi_lag.values[1:], g.inc.values[:-1] - 100)
    check("лаг = значение предыдущего года ТОГО ЖЕ региона (нет «перетекания» между регионами)", ok)


def test_ols(sample):
    print("\nB. МНК И КЛАСТЕРНЫЕ ОШИБКИ")
    y = sample.lnU.values
    X = np.column_stack([np.ones(len(sample)), sample.lnU_lag.values, sample.PC1_lag.values])
    g = sample.id.values
    fit = um.ols_fit(y, X, g)
    Q, Rm = np.linalg.qr(X)
    b_qr = np.linalg.solve(Rm, Q.T @ y)
    check("коэффициенты = решение через QR-разложение", np.allclose(fit["b"], b_qr, atol=1e-10))
    # независимый расчёт кластерной ковариации через pandas
    e = y - X @ fit["b"]
    sc = pd.DataFrame(X * e[:, None]).groupby(g).sum().values
    meat = sc.T @ sc
    G, (n, k) = len(np.unique(g)), X.shape
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ meat @ bread * G / (G - 1) * (n - 1) / (n - k)
    check("кластерные ошибки = независимый расчёт (CR1)", np.allclose(np.sqrt(np.diag(cov)), fit["se_cl"], atol=1e-10))
    check("классические ошибки = формула s^2 (X'X)^-1", np.allclose(fit["se"], np.sqrt(np.diag(fit["s2"] * bread))))
    try:
        import statsmodels.api as sm
        r = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g})
        check("statsmodels: коэффициенты совпадают", np.allclose(r.params, fit["b"], atol=1e-8))
        check("statsmodels: кластерные ошибки совпадают", np.allclose(r.bse, fit["se_cl"], atol=1e-8))
    except ImportError:
        print("  [--  ] statsmodels не установлен: сверка с ним пропущена (необязательно; pip install statsmodels)")
    return fit


def test_golden(sample):
    print("\nC. ЭТАЛОННЫЕ ЗНАЧЕНИЯ (как в тексте курсовой)")
    f1, d1, c1 = _quiet(lambda: um.estimate(sample, ["lnU_lag", "gi_lag"], ["const", "rho", "beta"], "m1"))
    f2, d2, c2 = _quiet(lambda: um.estimate(sample, ["lnU_lag", "PC1_lag"], ["const", "rho", "beta"], "m2"))
    check("Модель 1: rho = 0,869", abs(f1["b"][1] - 0.8685) < 0.002, f"({f1['b'][1]:.4f})")
    check("Модель 1: beta(доходы) = −0,0131", abs(f1["b"][2] + 0.0131) < 0.0005, f"({f1['b'][2]:.4f})")
    check("Модель 2: rho = 0,901", abs(f2["b"][1] - 0.9010) < 0.002, f"({f2['b'][1]:.4f})")
    check("Модель 2: beta(PC1) = −0,040", abs(f2["b"][2] + 0.0400) < 0.001, f"({f2['b'][2]:.4f})")
    check("Модель 2: R2 = 0,85", abs(d2["R2"] - 0.851) < 0.003, f"({d2['R2']:.3f})")
    check("Модель 2: wild-bootstrap p(beta) < 0,01", c2.loc[2, "p (wild cluster bootstrap)"] < 0.01,
          f"({c2.loc[2, 'p (wild cluster bootstrap)']:.4f})")
    return f1, f2


def test_bootstrap_size(n_sim=800, B=299):
    print("\nD. WILD CLUSTER BOOTSTRAP: РАЗМЕР И МОЩНОСТЬ (7 кластеров, 10 периодов)")
    rng = np.random.default_rng(12345)
    G, T = 7, 10
    groups = np.repeat(np.arange(G), T)

    def one(beta):
        u = np.repeat(rng.standard_normal(G), T)               # общий для региона шок -> корреляция внутри кластера
        x = np.repeat(rng.standard_normal(G), T) * 0.7 + rng.standard_normal(G * T)   # x тоже частично региональный
        y = beta * x + u + 0.7 * rng.standard_normal(G * T)
        X = np.column_stack([np.ones(G * T), x])
        fit = um.ols_fit(y, X, groups)
        p_wild = um.wild_cluster_p(y, X, groups, 1, B=B, seed=int(rng.integers(1e9)))
        p_cl = fit["p_cl"][1]
        p_cls = 2 * stats.norm.sf(abs(fit["b"][1] / fit["se"][1]))          # обычный МНК (игнорирует кластеры)
        return p_wild, p_cl, p_cls
    h0 = np.array([one(0.0) for _ in range(n_sim)])
    size = (h0 < 0.05).mean(0)
    print(f"  размер при уровне 5% (доля ложных отклонений): wild bootstrap {size[0]:.3f}; "
          f"кластерный t(6) {size[1]:.3f}; обычный МНК {size[2]:.3f}")
    check("wild bootstrap держит заявленный уровень (≈5%; допуск ±2,5 ст.ошибки симуляции)", 0.03 <= size[0] <= 0.075, f"({size[0]:.3f})")
    check("обычный МНК без учёта кластеров завышает значимость (для контраста)", size[2] > 0.10, f"({size[2]:.3f})")
    h1 = np.array([one(0.9) for _ in range(150)])
    power = (h1[:, 0] < 0.05).mean()
    check("мощность wild bootstrap при заметном эффекте > 50%", power > 0.5, f"({power:.2f})")


def test_forecast(df, f2):
    print("\nE. ПРОГНОЗ И ОТСУТСТВИЕ «ЗАГЛЯДЫВАНИЯ В БУДУЩЕЕ»")
    # 1) исправим ВСЕ данные 2025 года и проверим, что оценка прогнозов до 2024 не изменилась
    dirty = df.copy()
    mask = dirty.year == 2025
    for c in ["gdp", "inv", "ind", "inc", "unemp"]:
        dirty.loc[mask, c] = dirty.loc[mask, c] * 3
    dirty["lnU"] = np.log(dirty["unemp"])
    dirty["gi"] = dirty["inc"] - 100
    dirty["lnU_lag"] = dirty.groupby("id")["lnU"].shift()
    dirty["gi_lag"] = dirty.groupby("id")["gi"].shift()
    base = df.drop(columns=["PC1", "PC1_lag"])
    for mdl in (1, 2):
        a = um.rolling_check(base, mdl, last_year=2024)
        b = um.rolling_check(dirty, mdl, last_year=2024)
        check(f"модель {mdl}: порча данных 2025 года не меняет RMSE прогнозов 2020–2024 (нет утечки)",
              np.isclose(a[0], b[0]) and np.isclose(a[1], b[1]), f"({a[0]:.4f} = {b[0]:.4f})")
    # 2) ручной пересчёт прогноза на 2026
    last = df[df.year == 2025].sort_values("id")
    fc = um.forecast_next(df, f2, last["PC1"].values, "PC1")
    manual = np.exp(f2["b"][0] + f2["b"][1] * last["lnU"].values + f2["b"][2] * last["PC1"].values + f2["s2"] / 2)
    check("прогноз 2026 = exp(c + rho·lnU2025 + beta·PC1_2025 + sigma²/2), ручной пересчёт",
          np.allclose(fc["прогноз 2026, %"].values, manual))
    # интервал: ручной пересчёт с кластерной ковариационной матрицей параметров
    xm = np.column_stack([np.ones(len(last)), last["lnU"].values, last["PC1"].values])
    se_manual = np.sqrt(f2["s2"] + np.einsum("ij,jk,ik->i", xm, f2["cov_cl"], xm))
    t_ = stats.t.ppf(0.975, f2["n"] - f2["k"])
    lo = np.exp(xm @ f2["b"] - t_ * se_manual)
    hi = np.exp(xm @ f2["b"] + t_ * se_manual)
    check("границы интервала = ручной пересчёт (ошибка модели + кластерная неопределённость параметров)",
          np.allclose(fc["нижняя 95%"].values, lo) and np.allclose(fc["верхняя 95%"].values, hi))
    check("интервал содержит точечный прогноз и положителен",
          ((fc["нижняя 95%"] < fc["прогноз 2026, %"]) & (fc["прогноз 2026, %"] < fc["верхняя 95%"]) & (fc["нижняя 95%"] > 0)).all())
    check("прогнозы 2026 лежат в разумных пределах 1–6 %", fc["прогноз 2026, %"].between(1, 6).all())


def _quiet(fn):
    """Подавляет печать внутри estimate(), чтобы вывод проверок был компактным."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def main():
    print("=" * 78)
    print("ПРОВЕРКА ПРАВИЛЬНОСТИ РАСЧЁТОВ МОДЕЛЕЙ")
    df, pca, sample = prepare()
    test_data(df)
    test_ols(sample)
    f1, f2 = test_golden(sample)
    test_bootstrap_size()
    test_forecast(df, f2)
    print("\n" + "=" * 78)
    print(f"Итого проверок: {len(RESULTS)}; пройдено: {sum(RESULTS)}")
    if not all(RESULTS):
        sys.exit("Есть непройденные проверки — результаты использовать нельзя.")
    print("Все проверки пройдены.")


if __name__ == "__main__":
    main()
