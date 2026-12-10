"""Ejecuta el experimento completo desde la línea de comandos (alternativa al notebook).

Uso (desde la raíz del repositorio):
    python scripts/run_experiments.py --workers 6 --threads 2               # experimento principal
    python scripts/run_experiments.py --workers 6 --threads 2 --extensions  # añade la sección 10

Las corridas que ya existen en results/runs/ se reutilizan como caché.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsmixer_mcc.experiment import (extension_tuning_configs, final_configs,  # noqa: E402
                                    select_best, tuning_configs)
from tsmixer_mcc.stats import runs_to_frame  # noqa: E402
from tsmixer_mcc.train import run_many  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--extensions", action="store_true",
                    help="ejecuta también el barrido de beta, tau = 48 y Linear-MV")
    args = ap.parse_args()

    data_dir, runs_dir = ROOT / "data", ROOT / "results" / "runs"
    print("Fase 1: ajuste de hiperparámetros")
    tuning = runs_to_frame(run_many(tuning_configs(), data_dir, runs_dir, args.workers, args.threads))
    best = select_best(tuning)
    print(best.to_string(index=False))
    print("Fase 2: evaluación final con 5 semillas")
    run_many(final_configs(best), data_dir, runs_dir, args.workers, args.threads)
    if args.extensions:
        print("Extensiones, fase 1: ajuste de hiperparámetros")
        ext = runs_to_frame(run_many(extension_tuning_configs(), data_dir, runs_dir,
                                     args.workers, args.threads))
        best_ext = select_best(ext)
        print(best_ext.to_string(index=False))
        print("Extensiones, fase 2: evaluación con 5 semillas")
        run_many(final_configs(best_ext), data_dir, runs_dir, args.workers, args.threads)


if __name__ == "__main__":
    main()
