# -*- coding: utf-8 -*-
"""
Курсовая: моделирование уровня безработицы в регионах Республики Беларусь
Данные: 7 регионов x 2015-2025, файл «Все_данные_итог.xlsx».

Строятся ДВЕ самостоятельные модели (каждая — одна модель, без перебора вариантов в тексте работы):

  МОДЕЛЬ 1 (лучшая по статистическим критериям, без МГК):
      ln U_it = c + rho * ln U_i,t-1 + beta * (Доходы_i,t-1 - 100) + e_it

  МОДЕЛЬ 2 (на основе метода главных компонент):
      ln U_it = c + rho * ln U_i,t-1 + beta * PC1_i,t-1 + e_it
      где PC1 — первая главная компонента четырёх темпов роста (ВРП, инвестиции, промышленность, доходы).

Оценка: МНК по панели 2016-2025 (70 наблюдений), общий свободный член
(F-тест не отвергает отсутствие региональных эффектов), стандартные ошибки,
устойчивые к кластеризации по регионам, p-значения wild cluster bootstrap (7 кластеров).

Зависимости: pandas, numpy, scipy, matplotlib, openpyxl.
"""
import sys
from pathlib import Path

import json

import numpy as np
import pandas as pd
from scipy import stats

# Метод главных компонент и загрузка данных вынесены в отдельный модуль pca_method.py
# (он же выбирает режим графиков SHOW_PLOTS до импорта pyplot)
from pca_method import (BASE_DIR, ECON, ECON_RU, load_data, fit_pca, pc_scores, kmo_bartlett, finish_fig,
                        pca_report as pca_full_report)
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- настройки
OUT_DIR = BASE_DIR
SEED = 20261127
N_BOOT = 4000          # число повторов wild cluster bootstrap
FIRST_TEST_YEAR = 2020  # с какого года считать прогнозы «на шаг вперёд» для проверки адекватности
np.set_printoptions(suppress=True, linewidth=140)
pd.set_option("display.width", 160)


# ---------------------------------------------------------------- данные (загрузка — в pca_method.py)
def add_lags(d):
    d = d.copy()
    g = d.groupby("id")
    d["lnU"] = np.log(d["unemp"])
    d["lnU_lag"] = g["lnU"].shift()            # лаг считается ВНУТРИ региона
    d["gi"] = d["inc"] - 100                   # темп роста доходов, % (сверх 100)
    d["gi_lag"] = d.groupby("id")["gi"].shift()
    return d


# ---------------------------------------------------------------- МНК с робастными ошибками
def ols_fit(y, X, groups):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    s2 = e @ e / (n - k)
    cov_cl = _cluster_cov(X, e, groups, XtXi)
    G = len(np.unique(groups))
    se_cl = np.sqrt(np.diag(cov_cl))
    p_cl = 2 * stats.t.sf(np.abs(b / se_cl), G - 1)
    return {"b": b, "e": e, "s2": s2, "XtXi": XtXi, "cov_cl": cov_cl, "se_cl": se_cl, "p_cl": p_cl,
            "se": np.sqrt(np.diag(s2 * XtXi)), "n": n, "k": k, "fitted": X @ b}


def _cluster_cov(X, e, groups, XtXi):
    n, k = X.shape
    ug = np.unique(groups)
    meat = np.zeros((k, k))
    for g in ug:
        s = X[groups == g].T @ e[groups == g]
        meat += np.outer(s, s)
    G = len(ug)
    return XtXi @ meat @ XtXi * G / (G - 1) * (n - 1) / (n - k)


def wild_cluster_p(y, X, groups, j, B=N_BOOT, seed=SEED):
    """wild cluster bootstrap-t (веса Вебба, нулевая гипотеза b_j = 0) — надёжнее при малом числе кластеров."""
    rng = np.random.default_rng(seed + j)
    fit = ols_fit(y, X, groups)
    t_obs = fit["b"][j] / fit["se_cl"][j]
    Xr = np.delete(X, j, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fr, er = Xr @ br, y - Xr @ br
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    XtXi, cnt = fit["XtXi"], 0
    for _ in range(B):
        wts = rng.choice(webb, size=len(ug))
        wv = np.empty(len(y))
        for gi, g in enumerate(ug):
            wv[idx[g]] = wts[gi]
        ys = fr + er * wv
        bb = XtXi @ X.T @ ys
        ee = ys - X @ bb
        cv = _cluster_cov(X, ee, groups, XtXi)
        if abs(bb[j] / np.sqrt(cv[j, j])) >= abs(t_obs):
            cnt += 1
    return (cnt + 1) / (B + 1)


def diagnostics(sample, y, X, fit, label):
    n, k = X.shape
    e = fit["e"]
    sst = ((y - y.mean()) ** 2).sum()
    r2 = 1 - e @ e / sst
    adj = 1 - (e @ e / (n - k)) / (sst / (n - 1))
    aic = n * np.log(e @ e / n) + 2 * k
    bic = n * np.log(e @ e / n) + k * np.log(n)
    u = e ** 2 / (e ** 2).mean()                       # тест Бройша-Пагана (Кёнкер)
    bb = np.linalg.lstsq(X, u, rcond=None)[0]
    r2b = 1 - ((u - X @ bb) ** 2).sum() / ((u - u.mean()) ** 2).sum()
    bp_p = stats.chi2.sf(n * r2b, k - 1)
    jb_p = stats.jarque_bera(e).pvalue
    d = sample.assign(res=e)                           # панельный DW: разности считаются внутри региона
    dw = sum((g.res.diff() ** 2).sum() for _, g in d.groupby("id")) / (e @ e)
    same = d["id"].values[1:] == d["id"].values[:-1]
    ar1 = np.corrcoef(e[1:][same], e[:-1][same])[0, 1]
    # F-тест: нужны ли региональные эффекты (константы по областям)?
    D = pd.get_dummies(sample["id"]).astype(float).values
    Xf = np.column_stack([D, X[:, 1:]])
    ef = y - Xf @ np.linalg.lstsq(Xf, y, rcond=None)[0]
    kf = Xf.shape[1]
    F = ((e @ e - ef @ ef) / (kf - k)) / (ef @ ef / (n - kf))
    pF = stats.f.sf(F, kf - k, n - kf)
    return {"R2": r2, "R2adj": adj, "sigma": np.sqrt(fit["s2"]), "AIC": aic, "BIC": bic, "BP_p": bp_p,
            "JB_p": jb_p, "DW_panel": dw, "AR1_resid": ar1, "F_FE": F, "p_FE": pF}


def estimate(sample, xcols, names, label):
    y = sample["lnU"].values
    X = np.column_stack([np.ones(len(sample)), sample[xcols].values])
    groups = sample["id"].values
    fit = ols_fit(y, X, groups)
    dg = diagnostics(sample, y, X, fit, label)
    rows = []
    for j, nm in enumerate(names):
        rows.append({"параметр": nm, "оценка": fit["b"][j], "ст.ошибка (кластерная)": fit["se_cl"][j],
                     "p (кластерная, t(6))": fit["p_cl"][j],
                     "p (wild cluster bootstrap)": wild_cluster_p(y, X, groups, j)})
    coef = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print(label)
    print("n =", fit["n"], "| выборка: 2016-2025, 7 регионов")
    print(coef.round(4).to_string(index=False))
    rho, beta = fit["b"][1], fit["b"][2]
    print(f"\nR2 = {dg['R2']:.3f}, скорр. R2 = {dg['R2adj']:.3f}, sigma = {dg['sigma']:.3f}, "
          f"AIC = {dg['AIC']:.1f}, BIC = {dg['BIC']:.1f}")
    print(f"Диагностика остатков: Бройш-Паган p = {dg['BP_p']:.3f}; Харке-Бера p = {dg['JB_p']:.3f}; "
          f"панельный DW = {dg['DW_panel']:.2f}; автокорреляция остатков r = {dg['AR1_resid']:+.2f}")
    print(f"F-тест региональных эффектов: F = {dg['F_FE']:.2f}, p = {dg['p_FE']:.3f} "
          f"-> {'эффекты не нужны (общий свободный член)' if dg['p_FE'] > 0.05 else 'нужны региональные эффекты'}")
    print(f"Инерция безработицы rho = {rho:.3f}; период полураспада шока = {np.log(0.5) / np.log(rho):.1f} лет")
    print(f"Краткосрочный эффект фактора: {100 * (np.exp(beta) - 1):+.2f}% к уровню безработицы за единицу; "
          f"долгосрочный: {100 * (np.exp(beta / (1 - rho)) - 1):+.2f}%")
    return fit, dg, coef


# ---------------------------------------------------------------- проверка прогнозом «на шаг вперёд»
def rolling_check(d, model, last_year=None):
    errs, naive = [], []
    for T in range(FIRST_TEST_YEAR, int(last_year or d.year.max()) + 1):
        train_raw = d[d.year <= T - 1].copy()
        if model == 2:
            pca = fit_pca(train_raw)
            d2 = d.copy()
            d2["PC1"] = pc_scores(d2, pca)
            d2["PC1_lag"] = d2.groupby("id")["PC1"].shift()
            xcol = "PC1_lag"
        else:
            d2, xcol = d.copy(), "gi_lag"
        tr = d2[(d2.year <= T - 1)].dropna(subset=["lnU_lag", xcol])
        te = d2[d2.year == T]
        X = np.column_stack([np.ones(len(tr)), tr["lnU_lag"].values, tr[xcol].values])
        b = np.linalg.lstsq(X, tr["lnU"].values, rcond=None)[0]
        s2 = ((tr["lnU"].values - X @ b) ** 2).sum() / (len(tr) - 3)
        pr = np.exp(np.column_stack([np.ones(len(te)), te["lnU_lag"].values, te[xcol].values]) @ b + s2 / 2)
        errs.append(pr - te["unemp"].values)
        naive.append(np.exp(te["lnU_lag"].values) - te["unemp"].values)
    e, nv = np.concatenate(errs), np.concatenate(naive)
    # RMSE, RMSE наивного, смещение, число прогнозов, MAE, MAE наивного
    return (np.sqrt((e ** 2).mean()), np.sqrt((nv ** 2).mean()), e.mean(), len(e),
            np.abs(e).mean(), np.abs(nv).mean())


def robustness(sample, xcols, names):
    out = []
    y_all = sample
    for lab, s in [("вся выборка", sample), ("без 2016", sample[sample.year != 2016]),
                   ("без 2016-2017", sample[sample.year > 2017]), ("без 2022", sample[sample.year != 2022]),
                   ("без 2025", sample[sample.year != 2025])]:
        X = np.column_stack([np.ones(len(s)), s[xcols].values])
        f = ols_fit(s["lnU"].values, X, s["id"].values)
        out.append((lab, f["b"][1], f["b"][2], f["p_cl"][2]))
    Y = pd.get_dummies(sample["year"], drop_first=True).astype(float).values
    X = np.column_stack([np.ones(len(sample)), sample[xcols].values, Y])
    f = ols_fit(sample["lnU"].values, X, sample["id"].values)
    out.append(("+ годовые эффекты", f["b"][1], f["b"][2], f["p_cl"][2]))
    return pd.DataFrame(out, columns=["вариант", "rho", names[2], "p (кластерная)"])


# ---------------------------------------------------------------- прогноз 2026
def forecast_next(d, fit, xcol_values, xcols_label):
    last = d[d.year == d.year.max()].sort_values("id")
    x = np.column_stack([np.ones(len(last)), last["lnU"].values, xcol_values])
    mean_log = x @ fit["b"]
    # Неопределённость параметров берём из той же кластерно-устойчивой ковариационной матрицы, что и в проверке
    # коэффициентов (группировка по регионам); к ней добавляется дисперсия случайной ошибки модели.
    V = fit["cov_cl"]
    se_pred = np.sqrt(fit["s2"] + np.einsum("ij,jk,ik->i", x, V, x))
    tcrit = stats.t.ppf(0.975, fit["n"] - fit["k"])
    # Точечный прогноз — ожидаемое значение уровня безработицы (поправка sigma^2/2 при обратном переходе от логарифма);
    # границы интервала — квантили 2,5% и 97,5% логнормального прогнозного распределения.
    pt = np.exp(mean_log + fit["s2"] / 2)
    return pd.DataFrame({"регион": last["region"].values, "U 2025, %": last["unemp"].values,
                         "прогноз 2026, %": pt, "нижняя 95%": np.exp(mean_log - tcrit * se_pred),
                         "верхняя 95%": np.exp(mean_log + tcrit * se_pred)})


# ---------------------------------------------------------------- основная программа
def main():
    df, path = load_data()
    print("Файл:", path, "| наблюдений:", len(df), "| годы:", df.year.min(), "-", df.year.max())
    print(df.groupby("region")["unemp"].agg(["mean", "min", "max"]).round(2))
    df = add_lags(df)

    # ---------- МГК (подробный отчёт и график критериев — в pca_method.py)
    res_pca, load = pca_full_report(df, out_dir=OUT_DIR)
    pca = fit_pca(df)
    share = res_pca["share"] * 100
    kmo, _, chi2, dfb, pb, _ = kmo_bartlett(pca["R"], len(df))
    df["PC1"] = pc_scores(df, pca, 0)
    df["PC1_lag"] = df.groupby("id")["PC1"].shift()
    sample = df.dropna(subset=["lnU_lag", "gi_lag", "PC1_lag"]).copy()   # 2016-2025, 70 наблюдений

    # ---------- МОДЕЛЬ 1
    f1, d1, c1 = estimate(sample, ["lnU_lag", "gi_lag"],
                          ["const", "ln U(t-1)", "Рост доходов(t-1) - 100, п.п."],
                          "МОДЕЛЬ 1: ln U_t = c + rho*ln U_t-1 + beta*(Доходы_t-1 - 100)")
    r1 = rolling_check(df, 1)
    print(f"Проверка прогнозом на шаг вперёд {FIRST_TEST_YEAR}-{df.year.max()} ({r1[3]} прогнозов): "
          f"RMSE модели = {r1[0]:.3f} п.п. против {r1[1]:.3f} п.п. у наивного прогноза «как в прошлом году»; "
          f"MAE {r1[4]:.3f} против {r1[5]:.3f}")
    rb1 = robustness(sample, ["lnU_lag", "gi_lag"], ["const", "rho", "beta"])
    print("\nУстойчивость модели 1:")
    print(rb1.round(3).to_string(index=False))
    fc1 = forecast_next(df, f1, (df[df.year == df.year.max()].sort_values("id")["gi"].values), "доходы")

    # ---------- МОДЕЛЬ 2
    f2, d2, c2 = estimate(sample, ["lnU_lag", "PC1_lag"],
                          ["const", "ln U(t-1)", "PC1(t-1)"],
                          "МОДЕЛЬ 2 (МГК): ln U_t = c + rho*ln U_t-1 + beta*PC1_t-1")
    r2 = rolling_check(df, 2)
    print(f"Проверка прогнозом на шаг вперёд {FIRST_TEST_YEAR}-{df.year.max()} ({r2[3]} прогнозов): "
          f"RMSE модели = {r2[0]:.3f} п.п. против {r2[1]:.3f} п.п. у наивного прогноза; "
          f"MAE {r2[4]:.3f} против {r2[5]:.3f}")
    rb2 = robustness(sample, ["lnU_lag", "PC1_lag"], ["const", "rho", "beta"])
    print("\nУстойчивость модели 2:")
    print(rb2.round(3).to_string(index=False))
    fc2 = forecast_next(df, f2, (df[df.year == df.year.max()].sort_values("id")["PC1"].values), "PC1")

    print("\n" + "=" * 78)
    print("ПРОГНОЗ УРОВНЯ БЕЗРАБОТИЦЫ НА 2026 ГОД, %")
    print("Модель 1:\n", fc1.round(2).to_string(index=False))
    print("Модель 2 (МГК):\n", fc2.round(2).to_string(index=False))

    # ---------- проверка: нужна ли PC2 (для обоснования выбора одной компоненты)
    df["PC2"] = pc_scores(df, pca, 1)
    df["PC2_lag"] = df.groupby("id")["PC2"].shift()
    s2_ = df.dropna(subset=["lnU_lag", "PC1_lag", "PC2_lag"])
    Xp = np.column_stack([np.ones(len(s2_)), s2_["lnU_lag"], s2_["PC1_lag"], s2_["PC2_lag"]])
    fp = ols_fit(s2_["lnU"].values, Xp, s2_["id"].values)
    print(f"\nПроверка добавления PC2 в модель 2: beta2 = {fp['b'][3]:+.3f}, p (кластерная) = {fp['p_cl'][3]:.3f} "
          f"-> {'значима' if fp['p_cl'][3] < 0.05 else 'незначима, остаётся одна компонента'}")

    # ---------- графики и таблицы
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(range(1, 5), pca["w"], "o-")
    ax[0].axhline(1, ls="--", c="gray", lw=1)
    ax[0].set_title("Каменистая осыпь (scree plot)")
    ax[0].set_xlabel("Номер компоненты")
    ax[0].set_ylabel("Собственное значение")
    ax[0].grid(alpha=.3)
    ax[1].bar([ECON_RU[c] for c in ECON], load["PC1"], color="#4C78A8")
    ax[1].set_title(f"Нагрузки PC1 (объясняет {share[0]:.1f}% дисперсии)")
    ax[1].tick_params(axis="x", rotation=20)
    ax[1].grid(alpha=.3, axis="y")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_pca.png", dpi=160)
    finish_fig(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for r, (title, f, xc, fc) in enumerate([("Модель 1 (доходы)", f1, "gi_lag", fc1), ("Модель 2 (PC1)", f2, "PC1_lag", fc2)]):
        a = axes[r, 0]
        a.scatter(np.exp(sample["lnU"]), np.exp(f["fitted"]), s=18, alpha=.7)
        lim = [1.5, 8.5]
        a.plot(lim, lim, "r--", lw=1)
        a.set_title(f"{title}: факт и модель, %")
        a.set_xlabel("Факт")
        a.set_ylabel("Модель")
        a.grid(alpha=.3)
        b = axes[r, 1]
        yy = np.arange(len(fc))
        b.errorbar(fc["прогноз 2026, %"], yy, xerr=[fc["прогноз 2026, %"] - fc["нижняя 95%"], fc["верхняя 95%"] - fc["прогноз 2026, %"]],
                   fmt="o", capsize=3, label="прогноз 2026 (95% интервал)")
        b.scatter(fc["U 2025, %"], yy, marker="x", c="red", label="факт 2025")
        b.set_yticks(yy)
        b.set_yticklabels(fc["регион"])
        b.set_title(f"{title}: прогноз на 2026 год, %")
        b.legend(fontsize=8)
        b.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_models.png", dpi=160)
    finish_fig(fig)

    with pd.ExcelWriter(OUT_DIR / "results.xlsx") as xw:
        df.drop(columns=["lnU_lag", "gi_lag", "PC1_lag", "PC2_lag"], errors="ignore").to_excel(xw, sheet_name="данные_PC", index=False)
        pd.concat([load.round(4), pd.DataFrame({"доля дисперсии, %": share}, index=load.columns).T]).to_excel(xw, sheet_name="МГК_нагрузки")
        pd.DataFrame([{"KMO": kmo, "Бартлетт chi2": chi2, "df": dfb, "p": pb}]).to_excel(xw, sheet_name="МГК_тесты", index=False)
        c1.to_excel(xw, sheet_name="Модель1_коэф", index=False)
        pd.DataFrame([d1]).T.rename(columns={0: "значение"}).to_excel(xw, sheet_name="Модель1_диагностика")
        rb1.to_excel(xw, sheet_name="Модель1_устойчивость", index=False)
        fc1.to_excel(xw, sheet_name="Модель1_прогноз2026", index=False)
        c2.to_excel(xw, sheet_name="Модель2_коэф", index=False)
        pd.DataFrame([d2]).T.rename(columns={0: "значение"}).to_excel(xw, sheet_name="Модель2_диагностика")
        rb2.to_excel(xw, sheet_name="Модель2_устойчивость", index=False)
        fc2.to_excel(xw, sheet_name="Модель2_прогноз2026", index=False)
    # ---------- выгрузка в JSON: понадобится для будущей визуализации на HTML-странице
    def native(o):
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    export = {
        "regions": sorted(df["region"].unique().tolist()),
        "years": [int(y) for y in sorted(df["year"].unique())],
        "pca": {"eigenvalues": pca["w"], "share_percent": share, "kmo": kmo, "bartlett_chi2": chi2, "bartlett_p": pb,
                "loadings_PC1": dict(zip(ECON, load["PC1"].values)), "loadings_PC2": dict(zip(ECON, load["PC2"].values))},
        "panel": df[["region", "year", "unemp", "gdp", "inv", "ind", "inc", "PC1"]].round(4).to_dict("records"),
        "model1": {"coefficients": c1.to_dict("records"), "diagnostics": d1, "rmse_oos": r1[0], "rmse_naive": r1[1], "mae_oos": r1[4], "mae_naive": r1[5],
                   "forecast_2026": fc1.round(3).to_dict("records")},
        "model2": {"coefficients": c2.to_dict("records"), "diagnostics": d2, "rmse_oos": r2[0], "rmse_naive": r2[1], "mae_oos": r2[4], "mae_naive": r2[5],
                   "forecast_2026": fc2.round(3).to_dict("records")},
    }
    with open(OUT_DIR / "results.json", "w", encoding="utf-8") as fh:
        json.dump(export, fh, ensure_ascii=False, indent=1, default=native)
    print("\nСохранено:", OUT_DIR / "results.xlsx", OUT_DIR / "results.json", OUT_DIR / "fig1_pca.png", OUT_DIR / "fig2_models.png")


if __name__ == "__main__":
    main()
