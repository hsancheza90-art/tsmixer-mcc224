"""Cotas teóricas del error para la variable objetivo x0 del dataset sintético.

Modelo generador (ver data.make_synthetic):
    x1(t) = rho x1(t-1) + eta(t),  Var(eta) = 1 - rho^2  =>  Var(x1) = 1
    x0(t) = beta x1(t - tau) + s(t) + eps(t),   s periódica conocida, Var(eps) = sigma^2

Para predecir x0(t+h) se necesita x1(t+h-tau).

El predictor multivariado ideal observa el pasado de x1 hasta t. Si h <= tau, el valor
x1(t+h-tau) ya fue observado y el error es MSE_multi(h) = sigma^2. Si h > tau, hay que
pronosticar x1 con h - tau pasos de anticipación, y el error pasa a ser
    MSE_multi(h) = beta^2 (1 - rho^(2(h-tau))) + sigma^2.

El predictor univariado solo observa el pasado de x0 y, por tanto, conoce x1 a lo sumo
hasta t-tau. Aun suponiendo que lo conociera sin ruido, el mejor predictor de un AR(1) a
h pasos es rho^h x1(t-tau), cuyo error es 1 - rho^(2h). De ahí la cota inferior
    MSE_uni(h) >= beta^2 (1 - rho^(2h)) + sigma^2.

La ganancia alcanzable al mezclar variables es la diferencia entre ambas expresiones.
Es nula cuando beta = 0 y, cuando tau < T, se reduce progresivamente para h > tau.

Ambas cotas se expresan en la escala estandarizada dividiendo por Var_train(x0).

En muestras finitas conviene una corrección. La cota poblacional usa Var(x1) = 1, pero en
un periodo de test finito de un AR(1) muy persistente (rho = 0.95) la varianza observada
de x1 puede diferir de 1. Por eso se admite reemplazar ese valor por la varianza muestral
de x1 en el periodo evaluado (var_x1).
"""
from __future__ import annotations

import numpy as np


def synthetic_bounds(T: int, rho: float, sigma_eps: float, var_x0_train: float,
                     var_x1: float = 1.0, beta: float = 1.0, tau: int | None = None) -> dict:
    h = np.arange(1, T + 1)
    b2 = beta**2 * var_x1
    uni = (b2 * (1 - rho ** (2 * h)) + sigma_eps**2) / var_x0_train
    lag = np.maximum(h - (tau if tau is not None else T), 0)       # pasos de x1 aún no observados
    multi = (b2 * (1 - rho ** (2 * lag)) + sigma_eps**2) / var_x0_train
    return {"h": h, "univariate_lower_bound": uni, "multivariate_optimum": multi,
            "achievable_gain": uni - multi}
