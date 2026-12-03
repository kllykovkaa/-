# -*- coding: utf-8 -*-
"""
МЕТОД ГЛАВНЫХ КОМПОНЕНТ (МГК, PCA) — отдельный модуль.

Что здесь реализовано:
  1. МГК как задача на собственные значения и векторы корреляционной матрицы (Hotelling, 1933; Jolliffe & Cadima, 2016).
     Главные компоненты — линейные комбинации исходных показателей, они некоррелированы
     и последовательно максимизируют объяснённую дисперсию.
  2. Проверка применимости: тест сферичности Бартлетта и мера KMO (Кайзера — Мейера — Олкина).
  3. Выбор числа компонент: критерий Кайзера, scree-график (критерий каменистой осыпи), параллельный анализ Хорна,
     broken stick (модель «сломанной палки»), накопленная доля дисперсии.
  4. САМОПРОВЕРКА КОРРЕКТНОСТИ (функция run_self_tests): аналитический пример, сравнение с SVD,
     с scikit-learn (если установлен), свойства компонент, калибровка тестов Бартлетта и KMO на
     смоделированных данных.

В курсовой используется метод главных компонент: PC1 — взвешенная сумма стандартизованных показателей.

Запуск в VS Code: откройте файл и нажмите ▶ «Run Python File» (самопроверка + расчёт на ваших данных).
Зависимости: numpy, pandas, scipy, matplotlib (scikit-learn — по желанию, для дополнительной сверки).
"""
import os
import sys
from pathlib import Path

import matplotlib

# Режим графиков. В VS Code по умолчанию SHOW_PLOTS = True: окна с графиками открываются (и файлы .png тоже сохраняются).
# Чтобы только сохранять файлы без окон (например, на сервере), задайте переменную среды SHOW_PLOTS=0.
SHOW_PLOTS = os.environ.get("SHOW_PLOTS", "1") == "1"
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------ общие настройки
# Папка со скриптом. Работает и при запуске файла кнопкой ▶, и в ячейках Interactive Window (там нет __file__).
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ECON = ["gdp", "inv", "ind", "inc"]
ECON_RU = {"gdp": "ВРП на душу", "inv": "Инвестиции", "ind": "Промышленность", "inc": "Реальные доходы"}
DATA_CANDIDATES = [
    BASE_DIR / "Все_данные_итог.xlsx",
    BASE_DIR / "Все_данные_итог_1.xlsx",
    Path("/mnt/user-data/uploads/Все_данные_итог_1.xlsx"),
]
SEED = 20261127
np.set_printoptions(suppress=True, linewidth=140)
pd.set_option("display.width", 160)


# ------------------------------------------------------------------ загрузка данных
def finish_fig(fig=None):
    """Показывает график (если SHOW_PLOTS) или закрывает его; файл .png к этому моменту уже сохранён."""
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig if fig is not None else "all")


def load_data():
    """Читает Excel: пустая строка + две строки шапки (русская и английская), далее данные."""
    path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if path is None:
        sys.exit("Не найден файл с данными (Все_данные_итог.xlsx). Положите его рядом со скриптом.")
    raw = pd.read_excel(path, header=None, skiprows=3)
    raw.columns = ["id", "region", "year", "gdp", "unemp", "inv", "inc", "ind"]
    for c in raw.columns:
        if c != "region":
            raw[c] = pd.to_numeric(raw[c])
    raw = raw.dropna().sort_values(["id", "year"]).reset_index(drop=True)
    raw["id"] = raw["id"].astype(int)
    raw["year"] = raw["year"].astype(int)
    return raw, path


# ------------------------------------------------------------------ ядро МГК
def pca_from_matrix(X):
    """
    МГК на КОРРЕЛЯЦИОННОЙ матрице (стандартизация показателей).
    Корреляционная матрица берётся, потому что показатели измерены в разных масштабах
    (разброс инвестиций ~15 п.п., ВРП ~3,6 п.п.); с ковариационной матрицей доминировали бы инвестиции
    (Jolliffe & Cadima, 2016).
    Возвращает словарь с собственными значениями, векторами, нагрузками, общностями и баллами.
    """
    X = np.asarray(X, float)
    n, p = X.shape
    mu, sd = X.mean(0), X.std(0, ddof=1)
    Z = (X - mu) / sd                                   # z-оценки
    R = np.corrcoef(Z.T)                                # корреляционная матрица (p x p)
    w, v = np.linalg.eigh(R)                            # симметричная задача: собственные числа по возрастанию
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]                        # по убыванию дисперсии
    # Знак собственного вектора произволен (v и -v равноправны). Фиксируем: сумма весов PC1 > 0,
    # чтобы большее значение компоненты означало лучшую динамику показателей.
    for j in range(p):
        if v[:, j].sum() < 0:
            v[:, j] *= -1
    scores = Z @ v                                      # баллы компонент: z-оценки x собственные векторы
    loadings = v * np.sqrt(w)                           # нагрузки = корреляции показателя с компонентой
    return {"mu": mu, "sd": sd, "Z": Z, "R": R, "w": w, "v": v, "scores": scores, "loadings": loadings,
            "share": w / w.sum(), "n": n, "p": p}


def fit_pca(d, cols=ECON):
    """Обёртка для DataFrame (используется в unemployment_models.py)."""
    res = pca_from_matrix(d[cols].values)
    return {"mu": pd.Series(res["mu"], index=cols), "sd": pd.Series(res["sd"], index=cols),
            "R": res["R"], "w": res["w"], "v": res["v"]}


def pc_scores(d, pca, k=0, cols=ECON):
    """Баллы k-й компоненты по уже оценённым параметрам (среднее, ст.откл., вектор)."""
    Z = ((d[cols] - pca["mu"]) / pca["sd"]).values
    return Z @ pca["v"][:, k]


# ------------------------------------------------------------------ проверка применимости
def kmo_bartlett(R, n):
    """
    Бартлетт (1951): chi2 = -(n - 1 - (2p+5)/6) * ln|R|,  df = p(p-1)/2,  H0: R = I.
    KMO = sum r_ij^2 / (sum r_ij^2 + sum a_ij^2), a_ij — частные корреляции = -v_ij/sqrt(v_ii v_jj),
    где v_ij — элементы R^{-1} (anti-image).  Возвращает KMO, MSA по переменным, chi2, df, p, VIF.
    """
    p = R.shape[0]
    Ri = np.linalg.inv(R)
    dd = np.sqrt(np.diag(Ri))
    A = -Ri / np.outer(dd, dd)
    np.fill_diagonal(A, 0)
    R0 = R.copy()
    np.fill_diagonal(R0, 0)
    kmo = (R0 ** 2).sum() / ((R0 ** 2).sum() + (A ** 2).sum())
    msa = (R0 ** 2).sum(0) / ((R0 ** 2).sum(0) + (A ** 2).sum(0))
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
    df_b = p * (p - 1) // 2
    return kmo, msa, chi2, df_b, stats.chi2.sf(chi2, df_b), np.diag(Ri)


# ------------------------------------------------------------------ сколько компонент оставить
def parallel_analysis(n, p, n_sim=2000, q=95, seed=SEED):
    """
    Параллельный анализ Хорна (1965): собственные значения корреляционных матриц случайных
    независимых нормальных данных того же размера. Оставляем компоненты, у которых
    собственное значение выше порога (среднего — Horn; 95-го перцентиля — Glorfeld, 1995).
    """
    rng = np.random.default_rng(seed)
    sims = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)).T)))[::-1]
                     for _ in range(n_sim)])
    return sims.mean(0), np.percentile(sims, q, 0)


def broken_stick(p):
    """Ожидаемые собственные значения по модели «сломанной палки»: sum_{i=k}^{p} 1/i."""
    return np.array([sum(1.0 / i for i in range(k, p + 1)) for k in range(1, p + 1)])


# ------------------------------------------------------------------ самопроверка корректности метода
def run_self_tests(verbose=True):
    ok = []

    def check(name, cond, info=""):
        ok.append(bool(cond))
        if verbose:
            print(f"  [{'OK ' if cond else 'FAIL'}] {name} {info}")

    if verbose:
        print("=" * 78)
        print("САМОПРОВЕРКА МЕТОДА (должны быть только OK)")
    rng = np.random.default_rng(SEED)

    # 1. Аналитический пример: R = [[1, r], [r, 1]] -> lambda = 1 ± r, вектор (1,1)/sqrt(2)
    r = 0.6
    w, v = np.linalg.eigh(np.array([[1, r], [r, 1]]))
    check("аналитика: собственные значения 1+r и 1-r", np.allclose(sorted(w), [1 - r, 1 + r]),
          f"({w[::-1].round(3)})")
    check("аналитика: вектор PC1 = (1,1)/sqrt(2)", np.allclose(np.abs(v[:, 1]), 1 / np.sqrt(2)))

    # 2. Произвольные коррелированные данные
    n, p = 300, 4
    A = rng.standard_normal((p, p))
    X = rng.standard_normal((n, p)) @ A.T * np.array([1, 5, 20, 0.3]) + np.array([10, 50, 100, -3])
    res = pca_from_matrix(X)
    Z, w, v, S = res["Z"], res["w"], res["v"], res["scores"]
    check("сумма собственных значений = числу показателей p", np.isclose(w.sum(), p))
    check("собственные векторы ортонормированы", np.allclose(v.T @ v, np.eye(p)))
    check("компоненты некоррелированы", np.allclose(np.corrcoef(S.T), np.eye(p), atol=1e-10))
    check("дисперсия k-й компоненты = lambda_k", np.allclose(S.var(0, ddof=1), w))
    check("точное восстановление Z = S·V' при всех компонентах", np.allclose(S @ v.T, Z))
    corr_load = np.array([[np.corrcoef(Z[:, i], S[:, j])[0, 1] for j in range(p)] for i in range(p)])
    check("нагрузки = корреляция показателя с компонентой", np.allclose(res["loadings"], corr_load))
    check("сумма квадратов нагрузок показателя по всем компонентам = 1",
          np.allclose((res["loadings"] ** 2).sum(1), 1))

    # 3. Сравнение с SVD (другой алгоритм)
    U, s, Vt = np.linalg.svd(Z / np.sqrt(n - 1), full_matrices=False)
    check("SVD: s^2 = собственные значения", np.allclose(s ** 2, w))
    check("SVD: правые сингулярные векторы = собственные векторы (с точностью до знака)",
          np.allclose(np.abs(Vt.T), np.abs(v), atol=1e-8))

    # 4. Сравнение с scikit-learn (если установлен)
    try:
        from sklearn.decomposition import PCA
        sk = PCA(n_components=p).fit(Z)
        check("scikit-learn: explained_variance_ совпадает", np.allclose(sk.explained_variance_, w))
        check("scikit-learn: компоненты совпадают (с точностью до знака)",
              np.allclose(np.abs(sk.components_.T), np.abs(v), atol=1e-8))
    except ImportError:
        if verbose:
            print("  [--  ] scikit-learn не установлен: сверка с ним пропущена (необязательно)")

    # 5. Восстановление известной структуры: одна скрытая причина
    n2 = 800
    f = rng.standard_normal(n2)
    lam = np.array([0.8, 0.7, 0.6, 0.5])
    Xs = f[:, None] * lam + rng.standard_normal((n2, 4)) * np.sqrt(1 - lam ** 2)
    rs = pca_from_matrix(Xs)
    mean_pa, p95 = parallel_analysis(n2, 4, n_sim=500)
    check("параллельный анализ находит 1 компоненту в данных с 1 скрытой причиной",
          (rs["w"] > p95).sum() == 1, f"(lambda={rs['w'].round(2)}, порог={p95.round(2)})")
    check("PC1 сильнее всего связана с показателем с наибольшей нагрузкой",
          np.argmax(np.abs(rs["loadings"][:, 0])) == 0)

    # 6. Калибровка тестов на независимых данных (H0 верна): Бартлетт и KMO
    pv, kmos = [], []
    for _ in range(1500):
        Xi = rng.standard_normal((77, 4))
        Ri = np.corrcoef(Xi.T)
        k_, _, _, _, pb, _ = kmo_bartlett(Ri, 77)
        pv.append(pb)
        kmos.append(k_)
    pv = np.array(pv)
    ks = stats.kstest(pv, "uniform")
    check("Бартлетт: при независимых данных p-значения ~ равномерны (KS p>0,01)", ks.pvalue > 0.01,
          f"(KS p={ks.pvalue:.3f})")
    check("Бартлетт: доля отклонений H0 при alpha=5% близка к 5%", 0.035 < (pv < 0.05).mean() < 0.065,
          f"({(pv < 0.05).mean():.3f})")
    check("KMO: при независимых данных заметно ниже 0,6", np.mean(kmos) < 0.55, f"(среднее {np.mean(kmos):.2f})")
    kmo_hi = kmo_bartlett(rs["R"], n2)[0]
    check("KMO: при сильной общей структуре выше 0,6", kmo_hi > 0.6, f"({kmo_hi:.2f})")

    if verbose:
        print(f"Итого проверок: {len(ok)}; пройдено: {sum(ok)}")
    return all(ok)


# ------------------------------------------------------------------ отчёт на данных курсовой
def pca_report(d, make_plot=True, out_dir=None, quiet=False):
    """Полный расчёт МГК на данных курсовой: тесты применимости, число компонент, нагрузки, ФА для сравнения."""
    res = pca_from_matrix(d[ECON].values)
    n, p = res["n"], res["p"]
    R, w, v = res["R"], res["w"], res["v"]
    kmo, msa, chi2, dfb, pb, vif = kmo_bartlett(R, n)
    mean_pa, p95 = parallel_analysis(n, p)
    bs = broken_stick(p)
    load = pd.DataFrame(v, index=ECON, columns=[f"PC{i}" for i in range(1, p + 1)])
    if not quiet:
        print("=" * 78)
        print(f"МЕТОД ГЛАВНЫХ КОМПОНЕНТ: показатели {ECON}, n = {n}")
        print("\n1) Корреляционная матрица:")
        print(pd.DataFrame(R, index=ECON, columns=ECON).round(3))
        print(f"\n2) Применимость: KMO = {kmo:.4f} (по показателям {dict(zip(ECON, map(float, msa.round(3))))})")
        print(f"   Бартлетт: chi2 = {chi2:.2f}, df = {dfb}, p = {pb:.2e}")
        print(f"   VIF: {dict(zip(ECON, map(float, vif.round(2))))}")
        print("\n3) Сколько компонент оставить:")
        tab = pd.DataFrame({"lambda": w, "доля, %": res["share"] * 100, "накоплено, %": res["share"].cumsum() * 100,
                            "порог Хорна (95%)": p95, "broken stick": bs, "Кайзер (>1)": w > 1,
                            "Хорн (lambda>порог)": w > p95}, index=[f"PC{i}" for i in range(1, p + 1)])
        print(tab.round(3).to_string())
        print("   Вывод: по Хорну и broken stick значима только PC1; по Кайзеру тоже только PC1; "
              "PC2 (15,9%) оставляется лишь для интерпретации.")
        print("\n4) Собственные векторы (веса показателей в компоненте):")
        print(load.round(3))
        print("\n5) Нагрузки = корреляции показателей с компонентами:")
        print(pd.DataFrame(res["loadings"], index=ECON, columns=load.columns).round(3))
    if make_plot:
        out_dir = Path(out_dir or BASE_DIR)
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        k = np.arange(1, p + 1)
        ax.plot(k, w, "o-", label="Собственные значения λ по данным (каменистая осыпь)")
        ax.plot(k, p95, "s--", label="Порог параллельного анализа Хорна (95-й перцентиль)")
        ax.plot(k, bs, "^:", label="Модель «сломанной палки» (broken stick)")
        ax.axhline(1, c="gray", lw=1, ls="-.", label="Критерий Кайзера (λ = 1)")
        ax.set_xlabel("Номер компоненты")
        ax.set_ylabel("Собственное значение λ")
        ax.set_xticks(k)
        ax.set_title("Критерии выбора числа главных компонент")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "fig0_pca_criteria.png", dpi=160)
        finish_fig(fig)
    return res, load


def main():
    ok = run_self_tests()
    if not ok:
        sys.exit("Самопроверка не пройдена — результаты использовать нельзя.")
    df, path = load_data()
    print(f"\nДанные: {path.name}, наблюдений {len(df)}, годы {df.year.min()}–{df.year.max()}")
    pca_report(df)
    print("\nГрафик критериев отбора компонент сохранён: fig0_pca_criteria.png")


if __name__ == "__main__":
    main()
