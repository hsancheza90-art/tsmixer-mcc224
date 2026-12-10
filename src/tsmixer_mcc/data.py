"""Carga de datos, generación del conjunto sintético y ventanas deslizantes.

La partición es la misma para ambos conjuntos. ETTh1 sigue la convención de Informer,
Autoformer, PatchTST y TSMixer: 12 meses de entrenamiento, 4 de validación y 4 de test,
con meses de 30 días y datos horarios, lo que da 8640, 2880 y 2880 pasos. El conjunto
sintético se genera con la misma longitud (14 400 pasos) y con las mismas fronteras, de
modo que ambos escenarios comparten el tamaño de muestra y el protocolo. La normalización
z-score por variable se ajusta solo con el tramo de entrenamiento para evitar fugas de
información.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter
from torch.utils.data import Dataset

ETTH1_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"

# Fronteras 12/4/4 meses (horario): fin de train, fin de val, fin de test.
BORDERS = (12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24)  # 8640, 11520, 14400

# Parámetros del proceso sintético (véase la sección 3 del notebook).
SYNTH_PARAMS = dict(
    n=BORDERS[2],      # longitud total = 14 400
    rho=0.95,          # coeficiente AR(1) de la variable líder x1
    tau=96,            # retardo con que x1 se transmite a x0 (= horizonte T)
    period=24,         # periodo estacional de x0 (ciclo diario)
    amp=0.5,           # amplitud de la estacionalidad de x0
    sigma_eps=0.3,     # desviación del ruido de observación de x0
    seed=2026,
    beta=1.0,          # intensidad de la dependencia de x0 respecto de x1
)

# Variantes del conjunto sintético para las extensiones (sección 10 del notebook). Solo
# cambian beta o tau y comparten la semilla, de modo que x1, el ruido y las variables
# distractoras son idénticos entre variantes (números aleatorios comunes). La única
# diferencia entre escenarios es la intensidad o el retardo de la dependencia.
SYNTH_VARIANTS = {
    "synthetic": {},                       # beta = 1, tau = 96 (experimento principal)
    "syn_b0": {"beta": 0.0},               # sin dependencia cruzada (control negativo)
    "syn_b0.25": {"beta": 0.25},
    "syn_b0.5": {"beta": 0.5},
    "syn_b0.75": {"beta": 0.75},
    "syn_tau48": {"tau": 48},              # prueba de falsación: tau < T
}


def synth_params(name: str) -> dict:
    """Parámetros completos de una variante del sintético."""
    return SYNTH_PARAMS | SYNTH_VARIANTS[name]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def load_etth1(data_dir: str | Path) -> pd.DataFrame:
    """Descarga (si no existe) y carga ETTh1. Devuelve las 7 variables numéricas."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "ETTh1.csv"
    if not path.exists():
        urllib.request.urlretrieve(ETTH1_URL, path)
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return df.iloc[: BORDERS[2]]  # convención estándar: se usan 20 meses


def make_synthetic(n: int = 14400, rho: float = 0.95, tau: int = 96, period: int = 24,
                   amp: float = 0.5, sigma_eps: float = 0.3, seed: int = 2026,
                   beta: float = 1.0) -> pd.DataFrame:
    """Serie multivariada con una dependencia cruzada conocida entre una variable líder y una rezagada.

        x1(t) = rho * x1(t-1) + eta(t),          eta ~ N(0, 1 - rho^2)   (Var x1 = 1)
        x0(t) = beta * x1(t - tau) + amp * sin(2 pi t / P) + eps(t),  eps ~ N(0, sigma_eps^2)
        z_k(t): 5 variables "distractoras" independientes (AR(1) + estacionalidad).

    La variable x1 se adelanta a x0 en tau pasos. Cuando tau >= T, todos los valores de
    x1 necesarios para predecir x0 en el horizonte completo ya están en la ventana
    observada, y solo un modelo que mezcle variables puede aprovecharlos. Con beta = 0
    no hay dependencia, y con tau < T la información cruzada solo cubre h <= tau.
    """
    rng = np.random.default_rng(seed)
    burn = 2000
    N = n + burn
    t = np.arange(N)

    def ar1(phi: float) -> np.ndarray:
        noise = rng.normal(0.0, np.sqrt(1 - phi**2), N)
        return lfilter([1.0], [1.0, -phi], noise)  # x(t) = phi x(t-1) + noise(t)

    x1 = ar1(rho)
    x0 = np.empty(N)
    x0[:tau] = np.nan
    x0[tau:] = beta * x1[:-tau]
    x0 += amp * np.sin(2 * np.pi * t / period) + rng.normal(0.0, sigma_eps, N)

    cols = {"x0_objetivo": x0, "x1_lider": x1}
    for k, (phi, p) in enumerate(zip([0.5, 0.7, 0.8, 0.9, 0.6], [12, 24, 48, 168, 24]), 1):
        phase = rng.uniform(0, 2 * np.pi)
        cols[f"z{k}_distractor"] = ar1(phi) + 0.5 * np.sin(2 * np.pi * t / p + phase)

    df = pd.DataFrame(cols).iloc[burn:].reset_index(drop=True)
    return df.iloc[:n]


def load_dataset(name: str, data_dir: str | Path) -> pd.DataFrame:
    if name == "etth1":
        return load_etth1(data_dir)
    if name in SYNTH_VARIANTS:
        return make_synthetic(**synth_params(name))
    raise ValueError(f"Dataset desconocido: {name}")


# ---------------------------------------------------------------------------
# Normalización y ventanas
# ---------------------------------------------------------------------------
@dataclass
class Splits:
    values: np.ndarray        # serie completa estandarizada (N, C)
    mean: np.ndarray
    std: np.ndarray
    columns: list[str]
    borders: tuple[int, int, int]


def prepare_splits(df: pd.DataFrame, borders=BORDERS) -> Splits:
    raw = df.to_numpy(dtype=np.float64)
    mean = raw[: borders[0]].mean(axis=0)
    std = raw[: borders[0]].std(axis=0)
    values = ((raw - mean) / std).astype(np.float32)
    return Splits(values, mean, std, list(df.columns), borders)


class WindowDataset(Dataset):
    """Ventanas (X, Y) con X = x[i-L:i] y Y = x[i:i+T].

    El índice i recorre las posiciones cuyo objetivo cae completamente dentro del
    tramo [start, end). La entrada puede tomar contexto del tramo anterior, igual que
    en las implementaciones de referencia.
    """

    def __init__(self, values: np.ndarray, L: int, T: int, start: int, end: int):
        self.x = torch.from_numpy(values)
        self.L, self.T = L, T
        self.idx = np.arange(max(start, L), end - T + 1)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int):
        i = self.idx[k]
        return self.x[i - self.L: i], self.x[i: i + self.T]


def make_datasets(splits: Splits, L: int, T: int):
    b0, b1, b2 = splits.borders
    v = splits.values
    return (WindowDataset(v, L, T, 0, b0),
            WindowDataset(v, L, T, b0, b1),
            WindowDataset(v, L, T, b1, b2))
