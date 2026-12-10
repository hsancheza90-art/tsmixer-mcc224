"""Diagnóstico de información cruzada independiente de las redes: causalidad de Granger
predictiva, fuera de muestra, con regresión ridge.

Para cada variable objetivo c se ajustan dos predictores lineales anidados de los T pasos
futuros, con las mismas ventanas y la misma partición del experimento (L = 336, T = 96).
El predictor univariado es una regresión ridge sobre la ventana pasada de c, con L
rasgos. El multivariado añade al univariado una segunda regresión ridge que explica sus
residuos con la ventana pasada de las otras C - 1 variables, con L(C - 1) rasgos.

Como los predictores están anidados, una penalización infinita en la segunda etapa
reduce el multivariado exactamente al univariado. La penalización elegida en validación
decide así cuánta información cruzada conviene usar, y una ganancia negativa en test solo
puede deberse a diferencias entre validación y test. Las ventanas se normalizan restando
su media por variable, como hace RevIN; las penalizaciones se eligen en validación y la
evaluación se hace en test.

La ganancia cruzada se define como G_c = 1 - MSE_multi / MSE_uni. Un valor positivo
indica que el pasado de las otras variables mejora la predicción de c en el sentido de
Granger. Su significancia se evalúa con la prueba de Diebold y Mariano (1995) sobre la
serie de diferencias de pérdida por ventana, usando la varianza de Newey y West con
rezago T porque las ventanas de test se solapan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import Splits

ALPHAS = np.logspace(-2, 7, 19)
ALPHAS_CROSS = np.append(np.logspace(0, 8, 17), np.inf)   # inf equivale a no usar otras variables


def _windows(v: np.ndarray, L: int, T: int, start: int, end: int):
    idx = np.arange(max(start, L), end - T + 1)
    X = np.stack([v[i - L:i] for i in idx])                     # (n, L, C)
    Y = np.stack([v[i:i + T] for i in idx])                     # (n, T, C)
    mu = X.mean(axis=1, keepdims=True)                          # normalización por ventana
    return X - mu, Y - mu


class _Ridge:
    """Ridge con varias penalizaciones a partir de una sola descomposición espectral."""

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.xm, self.ym = X.mean(0), Y.mean(0)
        Xc, Yc = X - self.xm, Y - self.ym
        self.e, self.V = np.linalg.eigh(Xc.T @ Xc)
        self.VtXtY = self.V.T @ (Xc.T @ Yc)

    def predict(self, X: np.ndarray, alpha: float) -> np.ndarray:
        if np.isinf(alpha):
            return np.broadcast_to(self.ym, (len(X), len(self.ym)))
        W = self.V @ (self.VtXtY / (self.e + alpha)[:, None])
        return (X - self.xm) @ W + self.ym


def _newey_west_dm(d: np.ndarray, lag: int) -> tuple[float, float]:
    """Estadístico de Diebold-Mariano con varianza HAC (Newey-West)."""
    n, m = len(d), d.mean()
    u = d - m
    var = u @ u / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    dm = m / np.sqrt(var / n)
    return float(dm), float(2 * stats.norm.sf(abs(dm)))


def cross_information(splits: Splits, L: int = 336, T: int = 96) -> pd.DataFrame:
    v = splits.values.astype(np.float64)
    b0, b1, b2 = splits.borders
    parts = [_windows(v, L, T, a, b) for a, b in [(0, b0), (b0, b1), (b1, b2)]]
    n_c = v.shape[1]
    mse = lambda P, Y: float(np.mean((P - Y) ** 2))

    rows = []
    for c in range(n_c):
        own = [X[:, :, c] for X, _ in parts]
        oth = [np.delete(X, c, axis=2).reshape(len(X), -1) for X, _ in parts]
        Y = [Yp[:, :, c] for _, Yp in parts]
        # Etapa 1: univariado
        r1 = _Ridge(own[0], Y[0])
        a_u = min(ALPHAS, key=lambda a: mse(r1.predict(own[1], a), Y[1]))
        P_uni = [r1.predict(X, a_u) for X in own]
        # Etapa 2: residuos del univariado explicados por las otras variables
        R = [y - p for y, p in zip(Y, P_uni)]
        r2 = _Ridge(oth[0], R[0])
        a_x = min(ALPHAS_CROSS, key=lambda a: mse(P_uni[1] + r2.predict(oth[1], a), Y[1]))
        e_uni = ((P_uni[2] - Y[2]) ** 2).mean(1)
        e_multi = ((P_uni[2] + r2.predict(oth[2], a_x) - Y[2]) ** 2).mean(1)
        dm, p = _newey_west_dm(e_uni - e_multi, lag=T)
        rows.append({"variable": splits.columns[c], "mse_uni": e_uni.mean(),
                     "mse_multi": e_multi.mean(),
                     "gain_%": 100 * (1 - e_multi.mean() / e_uni.mean()),
                     "dm_stat": dm, "p_value": p, "alpha_uni": a_u, "alpha_cross": a_x})
    return pd.DataFrame(rows)
