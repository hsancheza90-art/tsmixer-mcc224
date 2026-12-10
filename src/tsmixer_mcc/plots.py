"""Estilo gráfico común para las figuras del informe y de la presentación.

Paleta categórica validada para daltonismo (primeras posiciones de la paleta de
referencia, que superan el chequeo "todos los pares"). Cada modelo conserva el mismo
color en todas las figuras. Las cotas teóricas se dibujan en gris discontinuo.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

MODEL_COLORS = {"Linear": "#257de0", "TMix-Only": "#f47230", "TSMixer": "#00b894",
                "Linear-MV": "#f2a600"}
MODEL_ORDER = ["Linear", "TMix-Only", "TSMixer"]
EXT_ORDER = ["Linear", "Linear-MV", "TMix-Only", "TSMixer"]
# Linear-MV (4.ª posición de la paleta) lleva además línea discontinua y marcador
# cuadrado, para que no dependa solo del color.
MODEL_LS = {"Linear": "-", "TMix-Only": "-", "TSMixer": "-", "Linear-MV": "--"}
MODEL_MARKER = {"Linear": "o", "TMix-Only": "o", "TSMixer": "o", "Linear-MV": "s"}
NEUTRAL = "#666666"
TEXT = "#191919"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": NEUTRAL, "ytick.color": NEUTRAL,
        "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 2.0,
        "legend.frameon": False,
    })


def save(fig, name: str, fig_dir: str | Path) -> None:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png")
