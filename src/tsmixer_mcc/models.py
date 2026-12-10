"""Modelos comparados: Linear, TMix-Only y TSMixer (Chen et al., 2023).

Implementación propia en PyTorch, escrita a partir de las ecuaciones (4) a (8) y del
Apéndice B.3.2 del artículo y contrastada con el código oficial en TensorFlow
(google-research/google-research/tree/master/tsmixer). Para mantener la fidelidad se
tomaron tres decisiones. La normalización bidimensional reproduce la capa
``BatchNormalization(axis=[-2, -1])`` del código oficial, que estima una media y una
varianza por cada celda (tiempo, variable) sobre el lote; aquí se implementa con
``BatchNorm1d`` sobre la matriz aplanada de L*C valores. Cada bloque residual usa
prenormalización (Ap. B.3.2). Y los tres modelos aplican RevIN (Kim et al., 2022) a la
entrada y a la salida, como en el artículo (Sec. 5).

Los tres modelos están anidados y cada uno añade un componente al anterior. Linear
aplica RevIN y una proyección temporal de L a T; TMix-Only intercala K bloques de
time-mixing antes de la proyección; y TSMixer añade a cada bloque un feature-mixing.
Por eso la comparación entre TMix-Only y TSMixer aísla el efecto del feature-mixing.

Como control complementario (sección 10.3 del notebook) se incluye Linear-MV, que
aplica RevIN y una capa lineal densa desde los L*C valores de entrada hasta las T*C
salidas. Es el modelo lineal más sencillo que observa todas las variables y permite
distinguir si la ganancia de TSMixer se debe solo al acceso a las demás variables o
requiere la estructura factorizada del mixer.
"""
from __future__ import annotations

import torch
from torch import nn


class RevIN(nn.Module):
    """Normalización reversible por instancia y por variable (Kim et al., 2022)."""

    def __init__(self, n_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_channels))
        self.bias = nn.Parameter(torch.zeros(n_channels))

    def norm(self, x: torch.Tensor) -> torch.Tensor:          # x: (B, L, C)
        self._mean = x.mean(dim=1, keepdim=True).detach()
        self._std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        return (x - self._mean) / self._std * self.weight + self.bias

    def denorm(self, y: torch.Tensor) -> torch.Tensor:        # y: (B, T, C)
        y = (y - self.bias) / (self.weight + self.eps**2)
        return y * self._std + self._mean


class BatchNorm2D(nn.Module):
    """Normalización sobre la matriz completa de tiempo por variable (véase el docstring del módulo)."""

    def __init__(self, L: int, C: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(L * C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:       # (B, L, C)
        B, L, C = x.shape
        return self.bn(x.reshape(B, L * C)).reshape(B, L, C)


class TimeMixing(nn.Module):
    """Ec. (5): MLP de una capa sobre el eje temporal, compartido entre variables."""

    def __init__(self, L: int, C: int, dropout: float):
        super().__init__()
        self.norm = BatchNorm2D(L, C)
        self.fc = nn.Linear(L, L)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                      # (B, L, C)
        h = self.norm(x).transpose(1, 2)                       # (B, C, L)
        h = self.drop(torch.relu(self.fc(h))).transpose(1, 2)  # (B, L, C)
        return x + h                                           # conexión residual


class FeatureMixing(nn.Module):
    """Ap. B.3.1: MLP de dos capas sobre el eje de variables, compartido en el tiempo."""

    def __init__(self, L: int, C: int, ff_dim: int, dropout: float):
        super().__init__()
        self.norm = BatchNorm2D(L, C)
        self.fc1 = nn.Linear(C, ff_dim)
        self.fc2 = nn.Linear(ff_dim, C)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                      # (B, L, C)
        h = self.drop(torch.relu(self.fc1(self.norm(x))))
        h = self.drop(self.fc2(h))
        return x + h                                           # conexión residual


class TemporalProjection(nn.Module):
    """Ec. (4): capa lineal de L a T aplicada a cada variable con pesos compartidos."""

    def __init__(self, L: int, T: int):
        super().__init__()
        self.fc = nn.Linear(L, T)

    def forward(self, x):                                      # (B, L, C) -> (B, T, C)
        return self.fc(x.transpose(1, 2)).transpose(1, 2)


class Forecaster(nn.Module):
    """Estructura común: RevIN, bloques, proyección temporal y RevIN inverso."""

    def __init__(self, L: int, T: int, C: int, blocks: list[nn.Module]):
        super().__init__()
        self.revin = RevIN(C)
        self.blocks = nn.Sequential(*blocks)
        self.head = TemporalProjection(L, T)

    def forward(self, x):
        z = self.revin.norm(x)
        z = self.blocks(z)
        return self.revin.denorm(self.head(z))


class LinearMV(nn.Module):
    """Regresión lineal multivariada completa: cada salida (t, c) combina la ventana entera."""

    def __init__(self, L: int, T: int, C: int):
        super().__init__()
        self.T, self.C = T, C
        self.revin = RevIN(C)
        self.fc = nn.Linear(L * C, T * C)

    def forward(self, x):                                      # (B, L, C) -> (B, T, C)
        B = x.shape[0]
        z = self.revin.norm(x).reshape(B, -1)
        return self.revin.denorm(self.fc(z).reshape(B, self.T, self.C))


MODEL_NAMES = ("Linear", "TMix-Only", "TSMixer")      # comparación principal
EXTRA_MODELS = ("Linear-MV",)                          # control complementario


def build_model(name: str, L: int, T: int, C: int, dropout: float = 0.0,
                n_block: int = 2, ff_dim: int = 64) -> nn.Module:
    if name == "Linear-MV":
        return LinearMV(L, T, C)
    if name == "Linear":
        blocks: list[nn.Module] = []
    elif name == "TMix-Only":
        blocks = [TimeMixing(L, C, dropout) for _ in range(n_block)]
    elif name == "TSMixer":
        blocks = []
        for _ in range(n_block):
            blocks += [TimeMixing(L, C, dropout), FeatureMixing(L, C, ff_dim, dropout)]
    else:
        raise ValueError(f"Modelo desconocido: {name}")
    return Forecaster(L, T, C, blocks)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
