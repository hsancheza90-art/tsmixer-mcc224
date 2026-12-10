"""Definición única del diseño experimental (la usan el notebook y el script CLI).

El experimento tiene dos fases. En la primera se ajustan los hiperparámetros con la
semilla 0, seleccionando por el MSE de validación; todos los modelos usan la misma grilla
pequeña, de modo que el presupuesto de ajuste es equitativo, y como Linear no tiene
dropout solo se ajusta su tasa de aprendizaje. En la segunda, la configuración elegida se
entrena con cinco semillas, y el conjunto de test se usa únicamente en esta fase para
reportar resultados. Se mantienen fijos L = 336, T = 96, dos bloques, ff_dim = 64, lotes
de 32, Adam, hasta 100 épocas con paciencia 5, RevIN y la misma partición.
"""
from __future__ import annotations

from itertools import product

import pandas as pd

from .models import MODEL_NAMES
from .train import RunConfig

DATASETS = ("synthetic", "etth1")
LR_GRID = (1e-3, 1e-4)
DROPOUT_GRID = (0.1, 0.5)
TUNING_SEED = 0
FINAL_SEEDS = (0, 1, 2, 3, 4)


def tuning_configs() -> list[RunConfig]:
    cfgs = []
    for ds, m in product(DATASETS, MODEL_NAMES):
        dropouts = (0.0,) if m == "Linear" else DROPOUT_GRID
        for lr, do in product(LR_GRID, dropouts):
            cfgs.append(RunConfig(ds, m, lr, do, TUNING_SEED))
    return cfgs


def select_best(tuning_df: pd.DataFrame) -> pd.DataFrame:
    """Para cada (dataset, modelo) elige la configuración con menor MSE de validación."""
    idx = tuning_df.groupby(["dataset", "model"], sort=False)["val_mse"].idxmin()
    return tuning_df.loc[idx, ["dataset", "model", "lr", "dropout", "val_mse"]].reset_index(drop=True)


def final_configs(best: pd.DataFrame) -> list[RunConfig]:
    return [RunConfig(r.dataset, r.model, float(r.lr), float(r.dropout), s)
            for r in best.itertuples() for s in FINAL_SEEDS]


# Extensiones (sección 10 del notebook), con el mismo protocolo de dos fases. Incluyen un
# barrido de la intensidad de la dependencia, con beta en {0, 0.25, 0.5, 0.75} (el caso
# beta = 1 es el escenario "synthetic"); una prueba de falsación con tau = 48 < T, en la
# que la ganancia solo debería existir para h <= 48; y el control Linear-MV en todos esos
# escenarios y en ETTh1. Cada combinación de escenario y modelo se ajusta con la misma
# grilla y la semilla 0, y la configuración elegida se evalúa con las semillas 0 a 4.
from .models import EXTRA_MODELS  # noqa: E402

SWEEP_DATASETS = {0.0: "syn_b0", 0.25: "syn_b0.25", 0.5: "syn_b0.5", 0.75: "syn_b0.75",
                  1.0: "synthetic"}
TAU_DATASET = "syn_tau48"
EXT_NEW_DATASETS = ("syn_b0", "syn_b0.25", "syn_b0.5", "syn_b0.75", TAU_DATASET)
ALL_MODELS = MODEL_NAMES + EXTRA_MODELS


def _grid(ds: str, m: str) -> list[RunConfig]:
    dropouts = (0.0,) if m.startswith("Linear") else DROPOUT_GRID
    return [RunConfig(ds, m, lr, do, TUNING_SEED) for lr, do in product(LR_GRID, dropouts)]


def extension_tuning_configs() -> list[RunConfig]:
    cfgs = [c for ds in EXT_NEW_DATASETS for m in ALL_MODELS for c in _grid(ds, m)]
    cfgs += [c for ds in DATASETS for m in EXTRA_MODELS for c in _grid(ds, m)]
    return cfgs
