"""Resúmenes estadísticos y comparaciones pareadas entre configuraciones."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def runs_to_frame(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        c = r["config"]
        x0 = r["channels"].index("x0_objetivo") if "x0_objetivo" in r["channels"] else None
        rows.append({
            "dataset": c["dataset"], "model": c["model"], "lr": c["lr"],
            "dropout": c["dropout"], "seed": c["seed"],
            "val_mse": r["val_mse"], "test_mse": r["test_mse"], "test_mae": r["test_mae"],
            "test_mse_x0": r["test_mse_per_channel"][x0] if x0 is not None else np.nan,
            "n_params": r["n_params"], "epochs": r["epochs_run"], "best_epoch": r["best_epoch"],
            "train_time_s": r["train_time_s"], "time_per_epoch_s": r["time_per_epoch_s"],
            "test_infer_time_s": r["test_infer_time_s"],
        })
    return pd.DataFrame(rows)


def ci95(x: np.ndarray) -> float:
    """Semiamplitud del IC 95 % de la media (t de Student, n-1 g.l.)."""
    x = np.asarray(x, dtype=float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summarize(df: pd.DataFrame, metrics: list[str], by=("dataset", "model")) -> pd.DataFrame:
    out = []
    for keys, g in df.groupby(list(by), sort=False):
        row = dict(zip(by, keys)) | {"n_seeds": len(g)}
        for m in metrics:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1)
            row[f"{m}_ci95"] = ci95(g[m])
        out.append(row)
    return pd.DataFrame(out)


def holm(pvals) -> np.ndarray:
    """Corrección de Holm-Bonferroni para comparaciones múltiples."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_comparison(df: pd.DataFrame, dataset: str, a: str, b: str, metric: str) -> dict:
    """Diferencia pareada por semilla (b - a): media, IC 95 %, t pareada y d_z de Cohen."""
    d = df[df.dataset == dataset]
    xa = d[d.model == a].set_index("seed")[metric]
    xb = d[d.model == b].set_index("seed")[metric]
    seeds = xa.index.intersection(xb.index)
    diff = (xb.loc[seeds] - xa.loc[seeds]).to_numpy()
    t_res = stats.ttest_rel(xb.loc[seeds], xa.loc[seeds])
    sd = diff.std(ddof=1)
    return {
        "dataset": dataset, "metric": metric, "comparison": f"{b} − {a}",
        "n": len(diff), "mean_diff": diff.mean(), "ci95": ci95(diff),
        "rel_change_%": 100 * diff.mean() / xa.loc[seeds].mean(),
        "t": float(t_res.statistic), "p_value": float(t_res.pvalue),
        "cohen_dz": float(diff.mean() / sd) if sd > 0 else np.inf,
        "seeds_b_better": int((diff < 0).sum()),
    }


def tost_paired(df: pd.DataFrame, dataset: str, a: str, b: str, metric: str,
                margin_rel: float) -> dict:
    """Prueba de equivalencia TOST pareada (Schuirmann, 1987).

    H0: |media(b - a)| >= delta   vs   H1: |media(b - a)| < delta,
    con delta = margin_rel * media(a). Se declara equivalencia (alfa = 0.05) si el
    IC 90 % de la diferencia cae completo dentro de (-delta, +delta); el p-valor es el
    mayor de las dos pruebas unilaterales.
    """
    d = df[df.dataset == dataset]
    xa = d[d.model == a].set_index("seed")[metric]
    xb = d[d.model == b].set_index("seed")[metric]
    seeds = xa.index.intersection(xb.index)
    diff = (xb.loc[seeds] - xa.loc[seeds]).to_numpy()
    n, m, se = len(diff), diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
    delta = margin_rel * xa.loc[seeds].mean()
    p_low = stats.t.sf((m + delta) / se, n - 1)       # H0: diff <= -delta
    p_up = stats.t.cdf((m - delta) / se, n - 1)       # H0: diff >= +delta
    q = stats.t.ppf(0.95, n - 1) * se
    ref = xa.loc[seeds].mean()
    return {"dataset": dataset, "metric": metric, "comparison": f"{b} − {a}", "n": n,
            "margin_%": 100 * margin_rel, "diff_%": 100 * m / ref,
            "ci90_low_%": 100 * (m - q) / ref, "ci90_high_%": 100 * (m + q) / ref,
            "p_tost": float(max(p_low, p_up)), "equivalent": bool(max(p_low, p_up) < 0.05)}
