"""Entrenamiento, evaluación y ejecución (paralela y con caché) de corridas.

Todas las corridas comparten el mismo protocolo. Se minimiza el MSE con Adam, como en el
artículo (Sec. 5), con lotes de 32 y hasta 100 épocas, aplicando parada temprana con
paciencia 5 sobre el MSE de validación y restaurando los mejores pesos (Ap. C.1). Las
métricas se calculan en la escala estandarizada, también como en el artículo, y una
semilla fija determina los pesos iniciales, las máscaras de dropout y el orden de los
minilotes.

Cada corrida se guarda como JSON en ``results/runs/`` y se reutiliza si ya existe, de
modo que el experimento puede reanudarse y el notebook puede volver a ejecutarse sin
reentrenar.
"""
from __future__ import annotations

import json
import os
import platform
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_dataset, make_datasets, prepare_splits
from .models import build_model, count_params


@dataclass(frozen=True)
class RunConfig:
    dataset: str            # "synthetic" | "etth1"
    model: str              # "Linear" | "TMix-Only" | "TSMixer"
    lr: float
    dropout: float
    seed: int
    L: int = 336
    T: int = 96
    n_block: int = 2
    ff_dim: int = 64
    batch_size: int = 32
    max_epochs: int = 100
    patience: int = 5

    @property
    def run_id(self) -> str:
        return (f"{self.dataset}__{self.model}__lr{self.lr:g}__do{self.dropout:g}"
                f"__L{self.L}_T{self.T}__s{self.seed}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate(model, loader) -> dict:
    """MSE/MAE globales y MSE por (horizonte, variable)."""
    model.eval()
    se_sum, ae_sum, n = None, None, 0
    for x, y in loader:
        err = model(x) - y                                   # (B, T, C)
        se = (err**2).sum(0)
        ae = err.abs().sum(0)
        se_sum = se if se_sum is None else se_sum + se
        ae_sum = ae if ae_sum is None else ae_sum + ae
        n += x.shape[0]
    mse_hc = (se_sum / n).numpy()                            # (T, C)
    mae_hc = (ae_sum / n).numpy()
    return {"mse": float(mse_hc.mean()), "mae": float(mae_hc.mean()),
            "mse_hc": mse_hc, "mae_hc": mae_hc}


def train_one(cfg: RunConfig, data_dir: str | Path) -> dict:
    set_seed(cfg.seed)
    splits = prepare_splits(load_dataset(cfg.dataset, data_dir))
    train_ds, val_ds, test_ds = make_datasets(splits, cfg.L, cfg.T)
    C = splits.values.shape[1]

    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          drop_last=True, generator=g)       # drop_last solo en entrenamiento, por BatchNorm
    val_dl = DataLoader(val_ds, batch_size=256)
    test_dl = DataLoader(test_ds, batch_size=256)             # se evalúan todas las ventanas

    model = build_model(cfg.model, cfg.L, cfg.T, C, cfg.dropout, cfg.n_block, cfg.ff_dim)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = torch.nn.MSELoss()

    best_val, best_state, best_epoch, wait = np.inf, None, 0, 0
    history = {"train_mse": [], "val_mse": []}
    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running, nb = 0.0, 0
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item()
            nb += 1
        val_mse = evaluate(model, val_dl)["mse"]
        history["train_mse"].append(running / nb)
        history["val_mse"].append(val_mse)
        if val_mse < best_val - 1e-7:
            best_val, best_epoch, wait = val_mse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    t1 = time.perf_counter()
    test = evaluate(model, test_dl)
    infer_time = time.perf_counter() - t1

    return {
        "config": asdict(cfg),
        "run_id": cfg.run_id,
        "n_params": count_params(model),
        "epochs_run": len(history["val_mse"]),
        "best_epoch": best_epoch,
        "train_time_s": train_time,
        "time_per_epoch_s": train_time / len(history["val_mse"]),
        "test_infer_time_s": infer_time,
        "n_test_windows": len(test_ds),
        "val_mse": float(best_val),
        "test_mse": test["mse"],
        "test_mae": test["mae"],
        "test_mse_per_channel": test["mse_hc"].mean(0).tolist(),
        "test_mae_per_channel": test["mae_hc"].mean(0).tolist(),
        "test_mse_per_horizon_channel": test["mse_hc"].tolist(),
        "channels": splits.columns,
        "history": history,
    }


def _worker(cfg: RunConfig, data_dir: str, out_dir: str, threads: int) -> dict:
    torch.set_num_threads(threads)
    out = Path(out_dir) / f"{cfg.run_id}.json"
    res = train_one(cfg, data_dir)
    out.write_text(json.dumps(res))
    return res


def run_many(cfgs: list[RunConfig], data_dir: str | Path, out_dir: str | Path,
             n_workers: int = 6, threads_per_worker: int = 2, verbose: bool = True) -> list[dict]:
    """Ejecuta las corridas que falten (en paralelo) y devuelve todas las solicitadas."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    load_dataset("etth1", data_dir)  # asegura la descarga antes de lanzar procesos
    pending = [c for c in cfgs if not (out_dir / f"{c.run_id}.json").exists()]
    if verbose:
        print(f"{len(cfgs)} corridas solicitadas | {len(cfgs) - len(pending)} en caché | "
              f"{len(pending)} por ejecutar")
    if pending:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_worker, c, str(data_dir), str(out_dir), threads_per_worker): c
                    for c in pending}
            for k, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if verbose:
                    print(f"  [{k:>2}/{len(pending)}] {r['run_id']:<55} "
                          f"val={r['val_mse']:.4f} test={r['test_mse']:.4f} "
                          f"({r['epochs_run']} ép., {r['train_time_s']:.0f}s)")
    return [json.loads((out_dir / f"{c.run_id}.json").read_text()) for c in cfgs]


def environment_info() -> dict:
    import matplotlib, pandas, scipy
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor(),
        "logical_cores": os.cpu_count(),
        "device": "CPU (sin GPU)",
    }
