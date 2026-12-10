"""Genera notebooks/TSMixer_feature_mixing.ipynb a partir de este archivo fuente.

Uso:  python scripts/build_notebook.py notebooks/TSMixer_feature_mixing.ipynb
El notebook generado no está ejecutado; luego se ejecuta con jupyter nbconvert --execute.
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =============================================================================
md(r"""
# ¿Cuándo ayuda mezclar variables? Evaluación controlada del *feature-mixing* de TSMixer

Trabajo final del curso MCC224 Optimización y Aprendizaje Profundo
Maestría en Ciencia de la Computación, Unidad de Posgrado de la Facultad de Ciencias, Universidad Nacional de Ingeniería

| | |
|---|---|
| Autor | Henry Sánchez Alvarado (código 20256986G) |
| Docente | Dra. Rocío Milagros Zorrilla Coz |
| Artículo base | Chen, S.-A., Li, C.-L., Yoder, N. C., Arık, S. Ö. y Pfister, T. (2023). *TSMixer: An All-MLP Architecture for Time Series Forecasting*. Transactions on Machine Learning Research. |
| Fecha | Diciembre de 2026 |

### Resumen

TSMixer alterna perceptrones multicapa sobre el eje temporal (*time-mixing*) y sobre el eje de las variables (*feature-mixing*). Sus autores sostienen que el *feature-mixing* no mejora los resultados en los benchmarks de largo plazo porque esos datos carecen de información cruzada útil, y no porque el mecanismo sea ineficaz, pero no someten esa explicación a una prueba controlada. En este trabajo se aísla esa decisión de diseño comparando tres modelos anidados (Linear, TMix-Only y TSMixer) con el mismo presupuesto de ajuste y cinco semillas, en una serie sintética cuya dependencia entre variables es conocida y en el benchmark ETTh1.

En el escenario sintético, el *feature-mixing* reduce el MSE de la variable objetivo en un 71 % (de 0.83 a 0.24) y el resultado se repite en las cinco semillas. En ETTh1 las diferencias entre los tres modelos son menores al 1 % y no resultan significativas. Para comprobar que la conclusión no depende de un escenario construido a favor de TSMixer, se añadieron cinco pruebas planteadas antes de conocer sus resultados. La ganancia crece con la intensidad de la dependencia y desaparece cuando esta es nula; con un retardo de 48 pasos, la ganancia se extingue a partir del horizonte que predice la teoría; un modelo lineal con acceso a todas las variables capta la dependencia, pero sobreajusta; en ETTh1, TSMixer y TMix-Only son equivalentes dentro de un margen de ±1 %; y una prueba de causalidad de Granger predictiva, independiente de las redes, no encuentra información cruzada aprovechable en ninguna variable de ETTh1. En conjunto, la evidencia indica que el *feature-mixing* funciona solo cuando existe información cruzada y en proporción a ella.

### Contenido

1. Pregunta de investigación e hipótesis
2. Fundamentos matemáticos y verificación numérica del Teorema 3.1
3. Diseño del escenario sintético y cotas teóricas
4. Entorno y reproducibilidad
5. Datos
6. Modelos
7. Fase 1: ajuste de hiperparámetros
8. Fase 2: evaluación con cinco semillas
9. Resultados
10. Extensiones: dosis y respuesta, falsación, ablación, equivalencia e información cruzada
11. Discusión: resultados medidos, garantías e interpretaciones
12. Limitaciones
13. Conclusiones
14. Declaración de uso de IA y referencias
""")

# =============================================================================
md(r"""
## 1. Pregunta de investigación e hipótesis

Zeng et al. (2023) mostraron que un modelo lineal univariado supera a varios Transformers multivariados en los benchmarks de predicción de largo plazo. TSMixer (Chen et al., 2023) parte de un modelo temporal fuerte y le añade un mecanismo para combinar variables. En la Tabla 3 del artículo, sin embargo, TSMixer queda al mismo nivel que su variante sin mezcla de variables (TMix-Only), con una diferencia promedio de −0.66 %. Los autores atribuyen este resultado a un sesgo de los conjuntos de datos (§5.1) y presentan M5 como contraejemplo (Tabla 4).

El análisis crítico del artículo (documento `docs/analisis_critico.md`) identifica tres problemas en esa argumentación. La Tabla 3 reporta una sola ejecución por celda, sin medida de variabilidad. Los resultados de varios *baselines* se copiaron de otro trabajo, con un presupuesto de ajuste distinto al que recibió TSMixer (Tabla 8). Y en M5 los modelos multivariados reciben catorce variables históricas que los univariados no ven (Tabla 2), de modo que la ganancia observada combina el efecto de la arquitectura con el de la información disponible. La afirmación de que el *feature-mixing* ayuda cuando hay información cruzada no ha sido, por tanto, aislada experimentalmente.

> **Pregunta.** Con la misma arquitectura temporal, el mismo presupuesto de ajuste y varias semillas, ¿el *feature-mixing* reduce el error de predicción solo cuando existe una dependencia real entre variables?

| | Hipótesis | Escenario |
|---|---|---|
| H1 | TSMixer obtiene un MSE menor que TMix-Only y Linear en la variable objetivo y se acerca al óptimo multivariado. | Sintético, con dependencia conocida |
| H2 | No hay diferencia significativa entre TSMixer y TMix-Only. | ETTh1, con dependencia cruzada débil según el artículo |

La sección 10 complementa ambas hipótesis con cinco predicciones adicionales (P1 a P5) que pueden refutarse: una relación de dosis y respuesta, una prueba de falsación basada en el retardo, una ablación lineal, una prueba formal de equivalencia y un diagnóstico de información cruzada que no depende de las redes.

La variable independiente es el modelo. Entre TMix-Only y TSMixer la única diferencia es el *feature-mixing*. Las variables dependientes son el MSE y el MAE en test (globales y por variable), el MSE por horizonte, el número de parámetros y el tiempo por época. Se mantienen fijos la ventana L = 336, el horizonte T = 96, los dos bloques, la dimensión oculta `ff_dim` = 64, el optimizador Adam, el tamaño de lote 32, el máximo de 100 épocas con paciencia 5, RevIN, la partición de 12, 4 y 4 meses, la grilla de ajuste y las semillas 0 a 4.
""")

# =============================================================================
md(r"""
## 2. Fundamentos matemáticos

Dada una ventana histórica $X\in\mathbb{R}^{L\times C}$ con $L$ pasos y $C$ variables, el objetivo es predecir $Y\in\mathbb{R}^{T\times C}$. El entrenamiento minimiza el error cuadrático medio con Adam:
$$\min_\theta\;\frac{1}{N}\sum_{n=1}^{N}\frac{1}{TC}\big\lVert f_\theta(X^{(n)})-Y^{(n)}\big\rVert_F^2 .$$

El modelo lineal temporal de la Ec. (1) es $\hat Y = AX\oplus b$, con una matriz $A\in\mathbb{R}^{T\times L}$ compartida por todas las variables. Cada salida es una combinación de posiciones fijas del pasado, y sus pesos dependen del paso de tiempo y no de los datos (Fig. 2 del artículo). Por esa razón el modelo es univariado: nunca combina variables entre sí.

TSMixer (Ecs. 4 a 8 y Ap. B.3.2) apila $K$ bloques residuales con prenormalización, formados por los componentes de la tabla siguiente.

| Componente | Operación | Eje | Parámetros |
|---|---|---|---|
| Time-mixing (TM) | $X + \mathrm{Drop}(\mathrm{ReLU}(W_t\,\mathrm{Norm}(X)))$ | tiempo, compartido entre variables | $L^2+L$ |
| Feature-mixing (FM) | $X + \mathrm{Drop}(W_2\,\mathrm{ReLU}(W_1\,\mathrm{Norm}(X)))$ | variables, compartido en el tiempo | $2CH+C+H$ |
| Proyección temporal (TP) | $W_p X + b_p$, de $L$ a $T$ | tiempo | $LT+T$ |

Al alternar ambos ejes, el número de parámetros crece en $O(L+C)$ y no en $O(LC)$, como ocurriría con un MLP completo (§4). TMix-Only es el mismo modelo sin el componente FM.

El método se apoya en varios conceptos del curso: los MLP como aproximadores de funciones, las conexiones residuales (que permiten a un bloque aprender la identidad y quedar inactivo), la normalización por lotes, el *dropout* como regularización, el optimizador Adam, la parada temprana y la relación entre capacidad y generalización.

### 2.1 Componente central: el Teorema 3.1

> **Teorema 3.1.** Sea $x(t)=g(t)+f(t)$, con $g$ periódica de periodo $P$ y $f$ lipschitziana con constante $K$. Existe un modelo lineal con $L\ge P+1$ tal que $|y_i-\hat y_i|\le K\,(i+\min(i,P))$ para $i=1,\dots,T$.

La demostración del Apéndice A toma $L=P+1$ y define $\hat y_i = x_{(i \bmod P)+1}-x_1+x_{P+1}$. La resta $-x_1+x_{P+1}$ cancela la parte periódica y estima la tendencia, mientras que el término $x_{(i \bmod P)+1}$ aporta la fase correcta del ciclo. Como las partes periódicas se anulan de forma exacta, solo quedan dos diferencias de $f$, cada una acotada por $K$ veces la distancia temporal correspondiente.

El teorema tiene cuatro limitaciones que conviene señalar. En primer lugar, es un resultado de existencia: no garantiza que Adam encuentre esa solución y no contempla ruido. En segundo lugar, la cota crece linealmente con el horizonte $i$ y no mejora al aumentar $L$, por lo que no explica que el artículo obtenga mejores resultados con ventanas más largas (Fig. 5). En tercer lugar, es un resultado univariado y no dice nada sobre el *feature-mixing*, que es justamente lo que TSMixer añade. Por último, la definición de $A$ en el Apéndice A es ambigua cuando $i\equiv 0 \pmod P$, porque en ese caso $j=1$ satisface a la vez las condiciones "1 si $j=(i \bmod P)+1$" y "−1 si $j=1$". La demostración solo es válida si ambos coeficientes se suman y dan 0, que es la interpretación que se verifica numéricamente a continuación.
""")

code(r"""
# Configuración común: rutas, estilo gráfico y módulos del proyecto
import sys, json, shutil
from pathlib import Path

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from tsmixer_mcc import data as D, models as M, train as TR, stats as ST
from tsmixer_mcc import theory as TH, plots as PL, experiment as EX

DATA_DIR, RES_DIR, FIG_DIR = ROOT / "data", ROOT / "results", ROOT / "figures"
RUNS_DIR = RES_DIR / "runs"
N_WORKERS, THREADS_PER_WORKER = 6, 2          # 6 procesos con 2 hilos cada uno (CPU de 16 núcleos)

PL.set_style()
pd.set_option("display.precision", 4)
pd.set_option("display.width", 160)
C_ = PL.MODEL_COLORS
print("Raíz del proyecto:", ROOT)
""")

code(r"""
# Verificación numérica de la Ec. (2) y del Teorema 3.1
P, T = 24, 96
t = np.arange(400)
g = np.sin(2 * np.pi * t / P) + 0.4 * np.cos(6 * np.pi * t / P)     # señal periódica de periodo P

# (a) Ec. (2): con una señal periódica pura, el modelo lineal predice sin error.
L = 2 * P
A = np.zeros((T, L))
for i in range(1, T + 1):
    A[i - 1, (L - P + (i % P)) - 1] = 1.0                          # índice de base 1 a base 0
err_ec2 = np.abs(A @ g[:L] - g[L:L + T]).max()

# (b) Teorema 3.1: señal periódica más una tendencia lipschitziana (|f'| <= K).
K, w = 0.02, 0.05
f = 0.5 * K * t + 0.5 * K / w * np.sin(w * t)
x = g + f
L = P + 1
A = np.zeros((T, L))
for i in range(1, T + 1):           # construcción del Ap. A, sumando los coeficientes
    A[i - 1, L - 1] += 1            # j = P + 1
    A[i - 1, i % P] += 1            # j = (i mod P) + 1
    A[i - 1, 0] -= 1                # j = 1
i_ = np.arange(1, T + 1)
err = np.abs(A @ x[:L] - x[L:L + T])
bound = K * (i_ + np.minimum(i_, P))

print(f"Ec. (2): error máximo con señal periódica pura = {err_ec2:.2e}")
print(f"Teorema 3.1: ¿|y_i - ŷ_i| <= K(i + min(i, P)) para todo i? {bool((err <= bound + 1e-12).all())}")
print(f"Razón máxima entre error y cota = {np.max(err / bound):.3f}")

fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.plot(i_, bound, color=PL.NEUTRAL, ls="--", label="Cota  K(i + min(i, P))")
ax.plot(i_, err, color=C_["Linear"], label="Error del modelo lineal")
ax.set(xlabel="Horizonte de predicción i", ylabel="|y_i − ŷ_i|",
       title="Teorema 3.1: error del modelo lineal y cota teórica por horizonte")
ax.legend(loc="upper left")
PL.save(fig, "fig01_teorema_3_1", FIG_DIR); plt.show()
""")

md(r"""
Ambas afirmaciones se cumplen numéricamente. La Ec. (2) reproduce sin error una señal periódica, y el error del modelo del Teorema 3.1 queda siempre por debajo de la cota. La figura también ilustra la limitación señalada antes, ya que tanto la cota como el error crecen con el horizonte. El teorema justifica el uso de modelos lineales para la componente temporal, pero no aporta nada sobre el valor de mezclar variables, que es la pregunta que se aborda en lo que sigue.
""")

# =============================================================================
md(r"""
## 3. Diseño del escenario sintético y cotas teóricas

Para medir el aporte del *feature-mixing* se necesita un escenario en el que se conozca de antemano cuánto puede aportar la información cruzada. Con ese fin se generan $C=7$ variables con la misma longitud y la misma partición que ETTh1 (14 400 pasos):

$$x_1(t)=\rho\,x_1(t-1)+\eta_t,\quad \eta_t\sim\mathcal N(0,1-\rho^2)\qquad(\text{variable líder, }\operatorname{Var}x_1=1)$$
$$x_0(t)=x_1(t-\tau)+0.5\,\sin(2\pi t/24)+\varepsilon_t,\quad \varepsilon_t\sim\mathcal N(0,\sigma^2)\qquad(\text{variable objetivo})$$

A ellas se suman cinco variables distractoras independientes, formadas por procesos AR(1) con estacionalidad. Los parámetros son $\rho=0.95$, $\tau=96=T$ y $\sigma=0.3$.

La elección $\tau\ge T$ tiene una razón concreta. Para predecir $x_0(t+h)$ con $1\le h\le T$ se necesita $x_1(t+h-\tau)$, y como $t+h-\tau\le t$, ese valor ya se encuentra en la ventana observada. De ahí se obtienen dos cotas exactas.

| Predictor | Información | MSE de $x_0$ a horizonte $h$ |
|---|---|---|
| Multivariado ideal | pasado de $x_0$ y de $x_1$ | $\sigma^2$ (solo queda el ruido) |
| Univariado (cota inferior) | solo el pasado de $x_0$, que contiene a $x_1$ hasta $t-\tau$ | $\ge (1-\rho^{2h})+\sigma^2$ |

La segunda cota es el error del mejor predictor de un AR(1) a $h$ pasos, $\rho^h x_1(t-\tau)$, aun suponiendo que $x_1$ se observara sin ruido. Ambas cotas se expresan en la escala estandarizada dividiéndolas por $\operatorname{Var}_{\text{train}}(x_0)$.

La cota anterior es poblacional, pues supone $\operatorname{Var}x_1=1$. El periodo de test, en cambio, es una única realización finita de un AR(1) muy persistente, y en ella la varianza muestral de $x_1$ es de aproximadamente 0.91. Para comparar en igualdad de condiciones, la cota univariada se evalúa con esa varianza, es decir, como $s^2_{x_1,\text{test}}(1-\rho^{2h})+\sigma^2$. Con la cota poblacional, los modelos parecerían superarla en los horizontes largos, lo cual sería un artefacto del muestreo que se discute en la sección 9.

La hipótesis H1 se justifica de la siguiente manera. Linear y TMix-Only tratan cada variable por separado, pues aplican el mismo operador temporal a cada una, de modo que no pueden bajar de la cota univariada en $x_0$. TSMixer sí puede hacerlo si su *feature-mixing* aprende a trasladar la información de $x_1$ hacia la salida de $x_0$. Las variables distractoras, por su parte, penalizan a un modelo que mezcle variables sin discriminar.
""")

# =============================================================================
md(r"""
## 4. Entorno y reproducibilidad

Todas las corridas usan semillas fijas para los pesos, el *dropout* y el orden de los minilotes, y activan `torch.use_deterministic_algorithms(True)`. Cada corrida se guarda en `results/runs/<id>.json` con sus métricas, sus curvas de entrenamiento y el error por horizonte; si el archivo ya existe, se reutiliza. El experimento completo también puede ejecutarse sin el notebook mediante `python scripts/run_experiments.py --extensions`.
""")

code(r"""
env = pd.DataFrame(TR.environment_info().items(), columns=["Componente", "Versión o valor"])
env
""")

# =============================================================================
md(r"""
## 5. Datos
""")

code(r"""
df_syn = D.load_dataset("synthetic", DATA_DIR)
df_ett = D.load_dataset("etth1", DATA_DIR)
L_, T_ = 336, 96

rows = []
for name, df, freq in [("Sintético", df_syn, "1 paso (≈ 1 h)"), ("ETTh1", df_ett, "1 hora")]:
    sp = D.prepare_splits(df)
    tr, va, te = D.make_datasets(sp, L_, T_)
    rows.append({"Dataset": name, "Variables (C)": df.shape[1], "Pasos": len(df), "Frecuencia": freq,
                 "Pasos de entrenamiento, validación y test": "8640 / 2880 / 2880",
                 "Ventanas de entrenamiento, validación y test": f"{len(tr)} / {len(va)} / {len(te)}"})
pd.DataFrame(rows).set_index("Dataset")
""")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(10, 5.6))

# (a) Sintético: x1 se adelanta a x0 en tau = 96 pasos
seg = slice(3000, 3600)
ax = axes[0]
ax.plot(df_syn.index[seg], df_syn["x1_lider"].iloc[seg], color=C_["Linear"], lw=1.6, label="x1 (líder)")
ax.plot(df_syn.index[seg], df_syn["x0_objetivo"].iloc[seg], color=PL.TEXT, lw=1.1, alpha=.75,
        label="x0 (objetivo): x1 retrasada 96 pasos, más estacionalidad y ruido")
ax.set(title="(a) Sintético: la variable líder x1 reaparece en x0 con 96 pasos de retraso",
       xlabel="Paso de tiempo", ylabel="Valor")
ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True, facecolor="white", edgecolor="none", framealpha=.9)

# (b) ETTh1: variable OT y partición cronológica
ax = axes[1]
b0, b1, b2 = D.BORDERS
ax.plot(df_ett.index, df_ett["OT"], color=PL.TEXT, lw=.6)
for (a, b), lab, col in zip([(0, b0), (b0, b1), (b1, b2)], ["Entrenamiento", "Validación", "Test"],
                            ["#257de0", "#f47230", "#00b894"]):
    ax.axvspan(df_ett.index[a], df_ett.index[b - 1], color=col, alpha=.10)
    ax.text(df_ett.index[(a + b) // 2], ax.get_ylim()[1] * .93, lab, ha="center", fontsize=9)
ax.set(title="(b) ETTh1: temperatura del aceite (OT) y partición de 12, 4 y 4 meses",
       xlabel="Fecha", ylabel="OT (°C)")
fig.tight_layout()
PL.save(fig, "fig02_datos", FIG_DIR); plt.show()
""")

# =============================================================================
md(r"""
## 6. Modelos

Los modelos se implementaron en PyTorch (`src/tsmixer_mcc/models.py`) a partir de las ecuaciones del artículo, y la implementación se contrastó con el código oficial en TensorFlow. Las tres arquitecturas están anidadas, de modo que cada una añade exactamente un componente a la anterior: Linear consiste en RevIN seguido de la proyección temporal; TMix-Only añade el *time-mixing*; y TSMixer añade además el *feature-mixing*.
""")

code(r"""
# Comprobación de las dimensiones de salida y conteo de parámetros (C = 7 en ambos datasets)
x_test = torch.randn(32, L_, 7)
rows = []
for name in M.MODEL_NAMES:
    m = M.build_model(name, L_, T_, 7, dropout=0.1)
    m.eval()
    assert m(x_test).shape == (32, T_, 7)
    rows.append({"Modelo": name, "Parámetros": M.count_params(m),
                 "Mezcla temporal": name != "Linear", "Mezcla de variables": name == "TSMixer"})
tabla_modelos = pd.DataFrame(rows).set_index("Modelo")
tabla_modelos["Diferencia con el anterior"] = tabla_modelos["Parámetros"].diff()
print("Salida de dimensión (32, 96, 7) verificada para los tres modelos.")
tabla_modelos
""")

md(r"""
El *feature-mixing* añade solo unos 11 mil parámetros, alrededor del 4 % del total, porque opera sobre $C=7$ variables. La mayor parte del tamaño del modelo proviene del *time-mixing*, que tiene $L^2$ pesos por bloque. En consecuencia, una diferencia de desempeño entre TMix-Only y TSMixer no puede atribuirse a una mayor capacidad, sino al tipo de interacción que el componente permite modelar.
""")

# =============================================================================
md(r"""
## 7. Fase 1: ajuste de hiperparámetros con presupuesto equitativo

Para responder a la amenaza A1 del análisis crítico, según la cual el artículo compara modelos con presupuestos de ajuste desiguales, los tres modelos se ajustan con la misma grilla.

| Hiperparámetro | Valores |
|---|---|
| Tasa de aprendizaje de Adam | $10^{-3}$ y $10^{-4}$ |
| *Dropout* | 0.1 y 0.5 (Linear no tiene *dropout*, por lo que solo se ajusta su tasa de aprendizaje) |

La selección se hace con la semilla 0 y según el MSE de validación, sin que el conjunto de test intervenga. La arquitectura, con dos bloques y `ff_dim` = 64, se mantiene fija para todos los modelos. El artículo la ajusta por separado en cada dataset y horizonte (Tabla 8); aquí se fija para que el efecto del *feature-mixing* no se confunda con diferencias de tamaño.
""")

code(r"""
tuning_runs = TR.run_many(EX.tuning_configs(), DATA_DIR, RUNS_DIR, N_WORKERS, THREADS_PER_WORKER)
tuning = ST.runs_to_frame(tuning_runs)
tuning.to_csv(RES_DIR / "tuning.csv", index=False)

best = EX.select_best(tuning)
tabla_ajuste = tuning.pivot_table(index=["dataset", "model"], columns=["lr", "dropout"],
                                  values="val_mse", sort=False)
print("MSE de validación con la semilla 0, por configuración:")
display(tabla_ajuste.style.format("{:.4f}", na_rep="").highlight_min(axis=1, color="#d9f2ec"))
print("Configuración seleccionada para cada combinación de dataset y modelo:")
best
""")

# =============================================================================
md(r"""
## 8. Fase 2: evaluación con cinco semillas

Cada configuración seleccionada se entrena con las semillas 0 a 4. La semilla determina la inicialización, las máscaras de *dropout* y el orden de los minilotes; los datos y la partición no cambian.
""")

code(r"""
final_runs = TR.run_many(EX.final_configs(best), DATA_DIR, RUNS_DIR, N_WORKERS, THREADS_PER_WORKER)
res = ST.runs_to_frame(final_runs)
res.to_csv(RES_DIR / "final_runs.csv", index=False)
res[["dataset", "model", "lr", "dropout", "seed", "epochs", "val_mse", "test_mse", "test_mae", "test_mse_x0"]]
""")

# =============================================================================
md(r"""
## 9. Resultados

### 9.1 Tabla principal (media ± desviación estándar sobre cinco semillas)
""")

code(r"""
summ = ST.summarize(res, ["test_mse", "test_mae", "test_mse_x0", "n_params", "time_per_epoch_s", "epochs"])
summ.to_csv(RES_DIR / "summary.csv", index=False)

pm = lambda m, s, d=4: f"{m:.{d}f} ± {s:.{d}f}"
tabla = pd.DataFrame({
    "Dataset": summ["dataset"].map({"synthetic": "Sintético", "etth1": "ETTh1"}),
    "Modelo": summ["model"],
    "MSE test": [pm(a, b) for a, b in zip(summ.test_mse_mean, summ.test_mse_std)],
    "MAE test": [pm(a, b) for a, b in zip(summ.test_mae_mean, summ.test_mae_std)],
    "MSE de x0 (objetivo)": [pm(a, b) if not np.isnan(a) else "" for a, b in zip(summ.test_mse_x0_mean, summ.test_mse_x0_std)],
    "Parámetros": summ["n_params_mean"].astype(int).map("{:,}".format),
    "Segundos por época": [pm(a, b, 1) for a, b in zip(summ.time_per_epoch_s_mean, summ.time_per_epoch_s_std)],
    "Épocas": [pm(a, b, 1) for a, b in zip(summ.epochs_mean, summ.epochs_std)],
}).set_index(["Dataset", "Modelo"])
tabla
""")

code(r"""
# Cotas teóricas del escenario sintético en la escala estandarizada
sp_syn = D.prepare_splits(df_syn)
var_x0 = float(sp_syn.std[0] ** 2)
b0, b1, b2 = D.BORDERS
var_x1_test = float(df_syn["x1_lider"].iloc[b1:b2].var(ddof=0))      # varianza observada en test
bd_pob = TH.synthetic_bounds(T_, D.SYNTH_PARAMS["rho"], D.SYNTH_PARAMS["sigma_eps"], var_x0)
bd = TH.synthetic_bounds(T_, D.SYNTH_PARAMS["rho"], D.SYNTH_PARAMS["sigma_eps"], var_x0, var_x1_test)
cota_uni, cota_multi = bd["univariate_lower_bound"].mean(), bd["multivariate_optimum"].mean()
print(f"Varianza muestral de x1 en test: {var_x1_test:.3f} (la poblacional es 1)")
print(f"Cota univariada poblacional, promedio en h = 1..96: {bd_pob['univariate_lower_bound'].mean():.3f}")

s = summ.set_index(["dataset", "model"])
mse_ts = s.loc[("synthetic", "TSMixer"), "test_mse_x0_mean"]
mse_tm = s.loc[("synthetic", "TMix-Only"), "test_mse_x0_mean"]
captura = (mse_tm - mse_ts) / (mse_tm - cota_multi)

print(f"Cota univariada muestral, promedio en h = 1..96: MSE_x0 >= {cota_uni:.3f}")
print(f"Óptimo multivariado: MSE_x0 = {cota_multi:.3f}")
print(f"Linear {s.loc[('synthetic','Linear'),'test_mse_x0_mean']:.3f}, TMix-Only {mse_tm:.3f}, TSMixer {mse_ts:.3f}")
print(f"Fracción de la mejora alcanzable que obtiene TSMixer: {100*captura:.1f} %")
""")

md(r"""
### 9.2 Variabilidad entre semillas
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
paneles = [("synthetic", "test_mse_x0", "(a) Sintético: MSE de x0 (objetivo)"),
           ("synthetic", "test_mse", "(b) Sintético: MSE global (7 variables)"),
           ("etth1", "test_mse", "(c) ETTh1: MSE global (7 variables)")]
for ax, (ds, met, title) in zip(axes, paneles):
    d = res[res.dataset == ds]
    for k, m in enumerate(PL.MODEL_ORDER):
        v = d[d.model == m][met].to_numpy()
        jitter = np.linspace(-.12, .12, len(v))
        ax.scatter(k + jitter, v, s=36, color=C_[m], edgecolor="white", linewidth=.8, zorder=3)
        ax.hlines(v.mean(), k - .25, k + .25, color=PL.TEXT, lw=1.6, zorder=4)
        ax.annotate(f"{v.mean():.3f}", (k, v.mean()), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
    ax.margins(y=.14)
    if met == "test_mse_x0":
        ax.axhline(cota_uni, color=PL.NEUTRAL, ls="--", lw=1.2)
        ax.text(2.55, cota_uni + .01, "cota univariada", va="bottom", ha="right", fontsize=8.5, color=PL.NEUTRAL)
        ax.axhline(cota_multi, color=PL.NEUTRAL, ls=":", lw=1.2)
        ax.text(2.55, cota_multi + .01, "óptimo multivariado", va="bottom", ha="right", fontsize=8.5, color=PL.NEUTRAL)
    ax.set_xticks(range(3), PL.MODEL_ORDER)
    ax.set_xlim(-.5, 2.6)
    ax.set_title(title, fontsize=10.5)
    ax.set_ylabel("MSE en test" if ax is axes[0] else "")
fig.suptitle("Cada punto es una semilla y la barra negra indica la media", fontsize=10, color=PL.NEUTRAL, y=1.02)
fig.tight_layout()
PL.save(fig, "fig03_semillas", FIG_DIR); plt.show()
""")

md(r"""
### 9.3 Error por horizonte en la variable objetivo del escenario sintético
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 4))
h = bd["h"]
for m in PL.MODEL_ORDER:
    curves = np.array([np.array(r["test_mse_per_horizon_channel"])[:, 0] for r in final_runs
                       if r["config"]["dataset"] == "synthetic" and r["config"]["model"] == m])
    mu, sd = curves.mean(0), curves.std(0, ddof=1)
    ax.plot(h, mu, color=C_[m], label=m)
    ax.fill_between(h, mu - sd, mu + sd, color=C_[m], alpha=.18, lw=0)
ax.plot(h, bd["univariate_lower_bound"], color=PL.NEUTRAL, ls="--", lw=1.4,
        label="Cota univariada  (s²ₓ₁(1−ρ²ʰ) + σ²)/Var(x0)")
ax.plot(h, bd["multivariate_optimum"], color=PL.NEUTRAL, ls=":", lw=1.4, label="Óptimo multivariado  σ²/Var(x0)")
ax.set(xlabel="Horizonte h (pasos)", ylabel="MSE de x0 en test",
       title="Sintético: MSE de la variable objetivo por horizonte (media ± 1 d.e., 5 semillas)")
ax.legend(loc="center right", fontsize=9)
PL.save(fig, "fig04_horizonte", FIG_DIR); plt.show()
""")

md(r"""
Los modelos univariados nunca cruzan la cota y reproducen su forma $1-\rho^{2h}$: a medida que crece el horizonte pierden la memoria del AR(1) y su error se estabiliza cerca de la varianza de $x_0$. Quedan algo por encima de la cota porque solo observan $x_1$ a través de $x_0$, que añade ruido y estacionalidad, mientras que la cota supone que $x_1$ se observa sin ruido.

TSMixer, en cambio, queda por debajo de la cota univariada en todos los horizontes salvo los dos primeros ($h\le 2$), donde la memoria propia del AR(1) todavía es suficiente. Su error es casi constante, como corresponde a un modelo que siempre dispone de la información necesaria en la ventana, aunque se mantiene por encima del óptimo $\sigma^2$, lo que indica que el aprendizaje no es perfecto. El error de TSMixer aumenta en los últimos seis horizontes, aproximadamente para $h\gtrsim 90$, que son los que dependen de los valores más recientes de $x_1$. La sección 10.2 muestra que este fenómeno está ligado al retardo $\tau$ y no al horizonte absoluto.
""")

md(r"""
### 9.4 Error por variable
""")

code(r"""
def per_channel(ds):
    out = {}
    for m in PL.MODEL_ORDER:
        out[m] = np.mean([r["test_mse_per_channel"] for r in final_runs
                          if r["config"]["dataset"] == ds and r["config"]["model"] == m], axis=0)
    cols = next(r["channels"] for r in final_runs if r["config"]["dataset"] == ds)
    return pd.DataFrame(out, index=cols).rename_axis("Variable")

pc_syn, pc_ett = per_channel("synthetic"), per_channel("etth1")
print("Sintético: MSE de test por variable (media de 5 semillas)")
display(pc_syn.style.format("{:.3f}").highlight_min(axis=1, color="#d9f2ec"))
print("ETTh1: MSE de test por variable (media de 5 semillas)")
display(pc_ett.style.format("{:.3f}").highlight_min(axis=1, color="#d9f2ec"))
""")

md(r"""
En el escenario sintético, la ganancia de TSMixer se concentra exclusivamente en $x_0$, que es la única variable con información cruzada. En la variable líder $x_1$, un AR(1) que no depende de ninguna otra variable, TSMixer es incluso algo peor que Linear, lo que sugiere que mezclar variables tiene un pequeño costo cuando no hay nada que aprovechar. Por la misma razón, el MSE global, que promedia las siete variables, diluye el efecto: la reducción es del 9 % en el promedio frente al 71 % en $x_0$. En ETTh1, los tres modelos son prácticamente indistinguibles en todas las variables.
""")

md(r"""
### 9.5 Pruebas estadísticas pareadas

Para cada semilla se calcula la diferencia de MSE entre dos modelos. La comparación es pareada porque ambos modelos comparten la semilla. Se reportan la media de la diferencia con su intervalo de confianza del 95 %, la prueba *t* pareada con la corrección de Holm dentro de cada dataset (seis comparaciones por dataset), el tamaño del efecto $d_z$ y el número de semillas en las que gana el segundo modelo.
""")

code(r"""
comparaciones = [("TMix-Only", "TSMixer"), ("Linear", "TMix-Only"), ("Linear", "TSMixer")]
metricas = {"synthetic": ["test_mse_x0", "test_mse"], "etth1": ["test_mse", "test_mae"]}
tests = pd.DataFrame([ST.paired_comparison(res, ds, a, b, met)
                      for ds, mets in metricas.items() for met in mets for a, b in comparaciones])
tests["p_holm"] = tests.groupby("dataset")["p_value"].transform(ST.holm)
tests["¿Significativo (α = 0.05)?"] = np.where(tests.p_holm < .05, "Sí", "No")
tests.to_csv(RES_DIR / "paired_tests.csv", index=False)

vista = tests.assign(**{
    "Dataset": tests.dataset.map({"synthetic": "Sintético", "etth1": "ETTh1"}),
    "Métrica": tests.metric.map({"test_mse_x0": "MSE x0", "test_mse": "MSE", "test_mae": "MAE"}),
    "Diferencia media [IC 95 %]": [f"{m:+.4f} [{m-c:+.4f}, {m+c:+.4f}]" for m, c in zip(tests.mean_diff, tests.ci95)],
    "Diferencia relativa": tests["rel_change_%"].map("{:+.2f} %".format),
    "p (Holm)": tests.p_holm.map("{:.2g}".format),
    "d_z": tests.cohen_dz.map("{:+.1f}".format),
    "Semillas a favor": tests.seeds_b_better.astype(str) + " de 5",
})[["Dataset", "Métrica", "comparison", "Diferencia media [IC 95 %]", "Diferencia relativa", "p (Holm)", "d_z",
    "Semillas a favor", "¿Significativo (α = 0.05)?"]].rename(columns={"comparison": "Comparación (B − A)"})
vista.set_index(["Dataset", "Métrica", "Comparación (B − A)"])
""")

md(r"""
### 9.6 Dinámica de entrenamiento y costo computacional
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, ds, title in zip(axes, ["synthetic", "etth1"], ["(a) Sintético", "(b) ETTh1"]):
    for m in PL.MODEL_ORDER:
        r = next(r for r in final_runs if r["config"]["dataset"] == ds
                 and r["config"]["model"] == m and r["config"]["seed"] == 0)
        ep = np.arange(1, len(r["history"]["val_mse"]) + 1)
        ax.plot(ep, r["history"]["train_mse"], color=C_[m], ls="--", lw=1.3)
        ax.plot(ep, r["history"]["val_mse"], color=C_[m], lw=2, label=m)
        ax.scatter([r["best_epoch"]], [r["val_mse"]], color=C_[m], s=40, edgecolor="white", zorder=4)
    ax.set(title=f"{title}: MSE por época (semilla 0)", xlabel="Época", ylabel="MSE")
    ax.set_yscale("log")
axes[1].legend(title="Continua: validación; discontinua: entrenamiento", fontsize=9, title_fontsize=8.5,
               loc="center right")
fig.tight_layout()
PL.save(fig, "fig05_curvas_entrenamiento", FIG_DIR); plt.show()

costo = summ.assign(Dataset=summ.dataset.map({"synthetic": "Sintético", "etth1": "ETTh1"}))
costo = costo.rename(columns={"model": "Modelo", "n_params_mean": "Parámetros",
                              "time_per_epoch_s_mean": "Segundos por época", "epochs_mean": "Épocas (media)"})
costo["Tiempo total (s)"] = costo["Segundos por época"] * costo["Épocas (media)"]
costo.set_index(["Dataset", "Modelo"])[["Parámetros", "Segundos por época", "Épocas (media)", "Tiempo total (s)"]].round(1)
""")

md(r"""
En todos los casos, el MSE de entrenamiento sigue bajando mientras el de validación se estanca o aumenta después de pocas épocas, lo que es característico del sobreajuste. La parada temprana, cuyo punto se marca en la figura, detiene el entrenamiento en el mínimo de validación. Esto concuerda con el artículo, que en ETTh1 elige un *dropout* de 0.9 en todos los horizontes (Tabla 8) y muestra así que la regularización es decisiva en estos conjuntos de datos.

En cuanto al costo, TSMixer tiene unas 8.6 veces más parámetros que Linear y cada época le toma entre 8 y 10 veces más tiempo en CPU. El *feature-mixing* multiplica el tiempo por época por un factor de 2.8 a 3.5 respecto de TMix-Only, aunque solo añade un 4 % de parámetros. El costo, por tanto, no es proporcional al número de parámetros sino al número de operaciones, ya que el MLP de variables se aplica en cada uno de los 336 pasos de tiempo.
""")

# =============================================================================
md(r"""
## 10. Extensiones: ¿resiste la conclusión pruebas más exigentes?

Los resultados de la sección 9 tienen dos debilidades. Por un lado, descansan en un único escenario sintético, diseñado para que la mezcla de variables sea útil. Por otro, en ETTh1 se obtiene un resultado nulo, y un resultado no significativo no equivale a demostrar que dos modelos sean equivalentes. Para que la conclusión pueda someterse a refutación, se formularon cinco predicciones adicionales antes de conocer sus resultados.

| | Predicción | Qué implicaría su fracaso | Sección |
|---|---|---|---|
| P1 | La ganancia de TSMixer crece con la intensidad de la dependencia $\beta$ y es nula cuando $\beta=0$. | El efecto no se debería a la información cruzada. | 10.1 |
| P2 | Con un retardo $\tau=48<T$, la ganancia existe para $h\le 48$ y se desvanece para $h>48$ siguiendo la curva teórica. | TSMixer estaría aprovechando algo distinto de la relación entre $x_1$ y $x_0$. | 10.2 |
| P3 | Un modelo lineal que observa todas las variables (Linear-MV) también capta la dependencia del escenario sintético. | La ganancia requeriría la estructura del *mixer* y no solo el acceso a las variables. | 10.3 |
| P4 | En ETTh1, TSMixer y TMix-Only son equivalentes dentro de un margen pequeño según la prueba TOST. | El resultado nulo de la sección 9 se debería solo a la falta de potencia. | 10.4 |
| P5 | Un diagnóstico independiente de las redes, basado en la causalidad de Granger predictiva, no encuentra información cruzada aprovechable en ETTh1, y la ganancia de TSMixer en cada escenario sigue a ese diagnóstico. | La explicación de que los benchmarks carecen de información cruzada quedaría sin respaldo directo. | 10.5 |

Los escenarios nuevos modifican un solo parámetro del proceso generador,

$$x_0(t)=\beta\,x_1(t-\tau)+0.5\sin(2\pi t/24)+\varepsilon_t .$$

El barrido de dependencia usa $\beta\in\{0,\,0.25,\,0.5,\,0.75\}$, y el caso $\beta=1$ corresponde al escenario de la sección 9. La prueba de falsación usa $\tau = 48$. Todos los escenarios comparten la semilla del generador, de modo que $x_1$, el ruido y las variables distractoras son idénticos entre ellos (números aleatorios comunes). Cada combinación de escenario y modelo pasa por el mismo protocolo de dos fases de las secciones 7 y 8: ajuste en la grilla con la semilla 0 y evaluación con cinco semillas. Como control complementario se incluye Linear-MV, formado por RevIN y una capa lineal densa que lleva la ventana completa de $L\cdot C$ valores a las $T\cdot C$ salidas, con 1.58 millones de parámetros. Este modelo no forma parte de la comparación principal entre tres configuraciones; su función es separar el efecto de la arquitectura del efecto de tener acceso a las variables.

Las cotas teóricas se generalizan de manera directa.

| Predictor | MSE de $x_0$ a horizonte $h$ |
|---|---|
| Univariado (cota inferior) | $\beta^2 s^2_{x_1}(1-\rho^{2h})+\sigma^2$ |
| Multivariado ideal | $\beta^2 s^2_{x_1}\big(1-\rho^{2\max(0,\,h-\tau)}\big)+\sigma^2$ |

La ganancia alcanzable es la diferencia entre ambas expresiones. Como la varianza de $x_0$ cambia de un escenario a otro, en esta sección el MSE de $x_0$ se expresa en la escala original, es decir, como el MSE estandarizado multiplicado por $\operatorname{Var}_{\text{train}}(x_0)$. En esa escala el óptimo multivariado es siempre $\sigma^2=0.09$ cuando $h\le\tau$.
""")

code(r"""
# Fases 1 y 2 para los escenarios nuevos y para Linear-MV (con caché en results/runs/)
ext_tuning = ST.runs_to_frame(TR.run_many(EX.extension_tuning_configs(), DATA_DIR, RUNS_DIR,
                                          N_WORKERS, THREADS_PER_WORKER))
ext_tuning.to_csv(RES_DIR / "ext_tuning.csv", index=False)
best_ext = EX.select_best(ext_tuning)
ext_runs = TR.run_many(EX.final_configs(best_ext), DATA_DIR, RUNS_DIR, N_WORKERS, THREADS_PER_WORKER)

all_runs = final_runs + ext_runs
allres = pd.concat([res, ST.runs_to_frame(ext_runs)], ignore_index=True)
allres.to_csv(RES_DIR / "all_final_runs.csv", index=False)

print("Configuración elegida (tasa de aprendizaje / dropout) por escenario y modelo:")
(best_ext.assign(cfg=best_ext.lr.map("{:g}".format) + " / " + best_ext.dropout.map("{:g}".format))
         .pivot(index="dataset", columns="model", values="cfg"))
""")

code(r"""
# Funciones auxiliares: cotas teóricas de cada escenario y curvas de error de x0 por horizonte
def escenario(ds):
    p = D.synth_params(ds)
    df = D.load_dataset(ds, DATA_DIR)
    vx0 = float(D.prepare_splits(df).std[0] ** 2)                     # Var_train(x0)
    vx1 = float(df["x1_lider"].iloc[b1:b2].var(ddof=0))               # varianza observada en test
    bd_ = TH.synthetic_bounds(T_, p["rho"], p["sigma_eps"], 1.0, vx1, p["beta"], p["tau"])
    return bd_, vx0                                                   # cotas en la escala original

def curvas_x0(ds, m):
    # MSE de x0 por horizonte en la escala original, con una fila por semilla
    _, vx0 = escenario(ds)
    return vx0 * np.array([np.array(r["test_mse_per_horizon_channel"])[:, 0] for r in all_runs
                           if r["config"]["dataset"] == ds and r["config"]["model"] == m])
""")

md(r"""
### 10.1 Dosis y respuesta: ¿sigue la ganancia a la intensidad de la dependencia? (P1)
""")

code(r"""
filas, pruebas = [], []
for beta, ds in EX.SWEEP_DATASETS.items():
    bd_, vx0 = escenario(ds)
    uni, multi = bd_["univariate_lower_bound"].mean(), bd_["multivariate_optimum"].mean()
    d = allres[allres.dataset == ds]
    mu = {m: vx0 * d[d.model == m].test_mse_x0.mean() for m in PL.EXT_ORDER}
    sd = {m: vx0 * d[d.model == m].test_mse_x0.std(ddof=1) for m in PL.EXT_ORDER}
    fila = {"β": beta, "Cota univariada": uni, "Óptimo multivariado": multi, "Ganancia alcanzable": uni - multi}
    fila |= {m: mu[m] for m in PL.EXT_ORDER} | {f"{m} d.e.": sd[m] for m in PL.EXT_ORDER}
    fila["Ganancia de TSMixer sobre TMix-Only"] = mu["TMix-Only"] - mu["TSMixer"]
    fila["Ganancia de Linear-MV sobre Linear"] = mu["Linear"] - mu["Linear-MV"]
    filas.append(fila)
    for a, b in [("TMix-Only", "TSMixer"), ("Linear", "Linear-MV")]:
        pruebas.append(ST.paired_comparison(allres, ds, a, b, "test_mse_x0") | {"β": beta})
dosis = pd.DataFrame(filas).set_index("β")
pr_dosis = pd.DataFrame(pruebas)
pr_dosis["p_holm"] = pr_dosis.groupby("comparison")["p_value"].transform(ST.holm)
dosis.to_csv(RES_DIR / "dose_response.csv"); pr_dosis.to_csv(RES_DIR / "dose_response_tests.csv", index=False)

print("MSE de x0 en test (escala original, media de 5 semillas, promedio en h = 1..96)")
display(dosis[["Cota univariada", "Óptimo multivariado", "Ganancia alcanzable"] + PL.EXT_ORDER
              + ["Ganancia de TSMixer sobre TMix-Only", "Ganancia de Linear-MV sobre Linear"]].round(3))
print("Pruebas pareadas en el MSE de x0 (corrección de Holm dentro de cada comparación, 5 valores de β)")
pr_dosis.assign(**{"Diferencia relativa": pr_dosis["rel_change_%"].map("{:+.1f} %".format),
                   "p (Holm)": pr_dosis.p_holm.map("{:.2g}".format),
                   "Semillas a favor": pr_dosis.seeds_b_better.astype(str) + " de 5"}
               )[["β", "comparison", "Diferencia relativa", "p (Holm)", "Semillas a favor"]].set_index(["comparison", "β"])
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
betas = dosis.index.to_numpy()

ax = axes[0]
ax.fill_between(betas, dosis["Óptimo multivariado"], dosis["Cota univariada"], color=PL.NEUTRAL, alpha=.10, lw=0)
ax.plot(betas, dosis["Cota univariada"], color=PL.NEUTRAL, ls="--", lw=1.3, label="Cota univariada")
ax.plot(betas, dosis["Óptimo multivariado"], color=PL.NEUTRAL, ls=":", lw=1.3, label="Óptimo multivariado")
for m in PL.EXT_ORDER:
    ax.errorbar(betas, dosis[m], yerr=dosis[f"{m} d.e."], color=C_[m], ls=PL.MODEL_LS[m],
                marker=PL.MODEL_MARKER[m], ms=6, mec="white", capsize=2.5, label=m)
ax.set(xlabel="Intensidad de la dependencia β", ylabel="MSE de x0 en test (escala original)",
       title="(a) Error de la variable objetivo según β")
ax.set_xticks(betas)
ax.legend(loc="upper left", fontsize=8.5)

ax = axes[1]
g = dosis["Ganancia alcanzable"].to_numpy()
lim = g.max() * 1.1
ax.plot([0, lim], [0, lim], color=PL.NEUTRAL, ls="--", lw=1.1, label="Observada igual a alcanzable")
for m, col in [("TSMixer", "Ganancia de TSMixer sobre TMix-Only"), ("Linear-MV", "Ganancia de Linear-MV sobre Linear")]:
    ax.plot(g, dosis[col], color=C_[m], ls=PL.MODEL_LS[m], marker=PL.MODEL_MARKER[m], ms=7, mec="white",
            label=f"{m} (frente a {'TMix-Only' if m == 'TSMixer' else 'Linear'})")
for b_, x_, y_ in zip(betas, g, dosis["Ganancia de TSMixer sobre TMix-Only"]):
    off, ha = ((8, -14), "left") if b_ == 0 else ((-6, 6), "right")
    ax.annotate(f"β={b_:g}", (x_, y_), xytext=off, textcoords="offset points", ha=ha, fontsize=8.5)
ax.axhline(0, color="#bbbbbb", lw=.8)
ax.set(xlabel="Ganancia alcanzable según la teoría", ylabel="Ganancia observada en el MSE de x0",
       title="(b) Ganancia observada frente a la teórica")
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
PL.save(fig, "fig06_dosis_respuesta", FIG_DIR); plt.show()
""")

md(r"""
La predicción P1 se cumple. En el control negativo ($\beta=0$), TSMixer y TMix-Only son indistinguibles en $x_0$ (diferencia de −0.2 %, $p_{\text{Holm}}=0.087$), de modo que, sin información cruzada, el *feature-mixing* no aporta nada. A partir de $\beta=0.25$ la ganancia es significativa en las cinco semillas y crece de forma monótona con $\beta$, con reducciones del 17 %, 51 %, 65 % y 71 %.

El panel (b) muestra que la ganancia observada sigue casi en línea recta a la ganancia alcanzable y equivale al 48 %, 78 %, 83 % y 85 % de esta para $\beta=0.25,\,0.5,\,0.75$ y $1$. Cuando la señal es débil, el modelo aprovecha una fracción menor. Linear y TMix-Only quedan por encima de la cota univariada en todos los escenarios, como exige la teoría. Linear-MV también mejora a medida que crece $\beta$, pero con $\beta=0$ es un 19 % peor que Linear, ya que con 1.58 millones de parámetros y sin señal cruzada solo consigue sobreajustar (véase la sección 10.3).
""")

md(r"""
### 10.2 Prueba de falsación con retardo $\tau=48$ (P2)

Con $\tau=48$, la información de $x_1$ cubre exactamente los primeros 48 horizontes. Para $h>48$ es necesario pronosticar $x_1$, de modo que la ventaja del predictor multivariado se reduce a $\beta^2 s^2_{x_1}\big(\rho^{2(h-48)}-\rho^{2h}\big)$ y se desvanece rápidamente. Se trata de una predicción arriesgada, porque establece tanto el horizonte en que la ganancia debe empezar a desaparecer como la forma en que lo hace. Si TSMixer aprovechara otra regularidad, por ejemplo un artefacto de las variables distractoras o de la normalización, no tendría por qué seguir esa curva.
""")

code(r"""
from scipy import stats as _st

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
bd48, _ = escenario(EX.TAU_DATASET)
h = bd48["h"]

ax = axes[0]
for m in PL.EXT_ORDER:
    cv = curvas_x0(EX.TAU_DATASET, m)
    ax.plot(h, cv.mean(0), color=C_[m], ls=PL.MODEL_LS[m], lw=1.8, label=m)
    ax.fill_between(h, cv.mean(0) - cv.std(0, ddof=1), cv.mean(0) + cv.std(0, ddof=1), color=C_[m], alpha=.15, lw=0)
ax.plot(h, bd48["univariate_lower_bound"], color=PL.NEUTRAL, ls="--", lw=1.3, label="Cota univariada")
ax.plot(h, bd48["multivariate_optimum"], color=PL.NEUTRAL, ls=":", lw=1.3, label="Óptimo multivariado")
ax.axvline(48, color="#bbbbbb", lw=1)
ax.text(49.5, 1.58, "h = τ = 48", fontsize=8.5, color=PL.NEUTRAL, va="top")
ax.set(xlabel="Horizonte h", ylabel="MSE de x0 (escala original)", title="(a) τ = 48: error por horizonte")
ax.legend(loc="lower right", fontsize=8.5)

ax = axes[1]
for ds, lab in [(EX.TAU_DATASET, "τ = 48"), ("synthetic", "τ = 96")]:
    bd_, _ = escenario(ds)
    gain = curvas_x0(ds, "TMix-Only") - curvas_x0(ds, "TSMixer")             # pareado por semilla
    alpha_ = 1 if ds == EX.TAU_DATASET else .45
    ax.plot(h, bd_["achievable_gain"], color=PL.NEUTRAL, ls="--" if ds == EX.TAU_DATASET else ":", lw=1.3,
            label=f"Alcanzable según la teoría, {lab}")
    ax.plot(h, gain.mean(0), color=C_["TSMixer"], alpha=alpha_, lw=1.8, label=f"TMix-Only menos TSMixer, {lab}")
    ax.fill_between(h, gain.mean(0) - gain.std(0, ddof=1), gain.mean(0) + gain.std(0, ddof=1),
                    color=C_["TSMixer"], alpha=.15 * alpha_, lw=0)
ax.axvline(48, color="#bbbbbb", lw=1); ax.axhline(0, color="#bbbbbb", lw=.8)
ax.set(xlabel="Horizonte h", ylabel="Reducción del MSE de x0", title="(b) Ganancia por horizonte, observada y teórica")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, fontsize=8.5)
fig.tight_layout()
PL.save(fig, "fig07_falsacion_tau", FIG_DIR); plt.show()

# Ganancia por tramo de horizontes (por semilla) con prueba t pareada
filas = []
for tramo, sl in [("h ≤ 48", slice(0, 48)), ("h > 48", slice(48, 96))]:
    tm = curvas_x0(EX.TAU_DATASET, "TMix-Only")[:, sl].mean(1)
    ts = curvas_x0(EX.TAU_DATASET, "TSMixer")[:, sl].mean(1)
    t_ = _st.ttest_rel(ts, tm)
    filas.append({"Tramo": tramo, "Ganancia alcanzable (teoría)": bd48["achievable_gain"][sl].mean(),
                  "Ganancia observada": (tm - ts).mean(), "Reducción relativa": f"{100*(tm-ts).mean()/tm.mean():.1f} %",
                  "p (t pareada)": f"{t_.pvalue:.2g}", "Semillas a favor": f"{int((ts < tm).sum())} de 5"})
pd.DataFrame(filas).set_index("Tramo").round(3)
""")

md(r"""
La predicción P2 se cumple. En el tramo $h\le 48$, TSMixer reduce el MSE de $x_0$ en un 55 %, lo que equivale a 0.52 de los 0.74 alcanzables. En el tramo $h>48$, la ganancia cae al 4 % (0.045), y lo hace justo donde la teoría lo predice y con la forma que esta anticipa (panel b). TSMixer no explota, por tanto, ningún atajo: aprovecha precisamente la relación entre $x_1$ y $x_0$, y solo mientras esa relación contiene información.

Hay un matiz. A partir de $h\approx 65$, TSMixer queda ligeramente por encima de los modelos univariados, lo que indica que, una vez agotada la información cruzada, mezclar variables tiene un pequeño costo, igual que se observó en $x_1$ en la sección 9.4. Linear-MV muestra la versión extrema de ese costo, pues más allá de $\tau$ su error llega a cerca de 1.5, frente a aproximadamente 1.07 en los modelos univariados.

Este experimento también explica en parte la anomalía observada en la sección 9.3. En ambos escenarios, la ganancia empieza a disminuir entre cuatro y cinco horizontes antes de $\tau$ ($h\approx 91$ con $\tau=96$ y $h\approx 43$ con $\tau=48$). El fenómeno depende de $\tau$ y no del horizonte absoluto, y afecta a los horizontes que requieren los cinco valores más recientes de $x_1$. Por lo tanto, TSMixer aprovecha peor las últimas posiciones de la ventana de la variable líder. La causa mecánica, que podría estar en la normalización por posición o en la proyección temporal compartida, no se investigó.
""")

md(r"""
### 10.3 Ablación: ¿basta con observar todas las variables? (P3)

Linear-MV es el modelo lineal más sencillo con acceso a todas las variables, ya que cada salida $(t,c)$ es una combinación de la ventana completa de $L\times C$ valores. Si este modelo alcanzara la ganancia de TSMixer, el mérito correspondería al acceso a la información y no a la arquitectura de mezcla.
""")

code(r"""
filas = []
for ds, met in [("synthetic", "test_mse_x0"), ("synthetic", "test_mse"), ("etth1", "test_mse"), ("etth1", "test_mae")]:
    d = allres[allres.dataset == ds]
    fila = {"Dataset": {"synthetic": "Sintético (β = 1)", "etth1": "ETTh1"}[ds],
            "Métrica": {"test_mse_x0": "MSE x0", "test_mse": "MSE", "test_mae": "MAE"}[met]}
    for m in PL.EXT_ORDER:
        v = d[d.model == m][met]
        fila[m] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
    filas.append(fila)
print("Test en la escala estandarizada (media ± d.e., 5 semillas)")
display(pd.DataFrame(filas).set_index(["Dataset", "Métrica"]))

pr_mv = pd.DataFrame([ST.paired_comparison(allres, ds, a, "Linear-MV", met)
                      for ds, met in [("synthetic", "test_mse_x0"), ("etth1", "test_mse")]
                      for a in ["Linear", "TSMixer"]])
pr_mv["p_holm"] = ST.holm(pr_mv.p_value)
pr_mv.to_csv(RES_DIR / "linear_mv_tests.csv", index=False)
n_par = {m: M.count_params(M.build_model(m, L_, T_, 7, 0.1)) for m in PL.EXT_ORDER}
print("Parámetros:", {k: f"{v:,}" for k, v in n_par.items()})
pr_mv.assign(**{"Dataset": pr_mv.dataset, "Diferencia relativa": pr_mv["rel_change_%"].map("{:+.1f} %".format),
                "p (Holm)": pr_mv.p_holm.map("{:.2g}".format), "Semillas a favor de Linear-MV":
                pr_mv.seeds_b_better.astype(str) + " de 5"})[["Dataset", "metric", "comparison", "Diferencia relativa",
                "p (Holm)", "Semillas a favor de Linear-MV"]].set_index(["Dataset", "metric", "comparison"])
""")

md(r"""
La predicción P3 se cumple, aunque con un matiz importante. El acceso a las variables basta para captar la dependencia: Linear-MV reduce el MSE de $x_0$ en un 66 % respecto de Linear en las cinco semillas, de modo que la ganancia no es exclusiva de la arquitectura *mixer* y cualquier modelo que observe $x_1$ puede aprovecharla. Sin embargo, Linear-MV lo hace de forma mucho menos eficiente. En $x_0$, TSMixer es un 18 % mejor que Linear-MV (cinco de cinco semillas, $p_{\text{Holm}}=0.028$). En el MSE global del escenario sintético, Linear-MV es incluso peor que Linear (1.036 frente a 0.936), porque sobreajusta las seis variables que no tienen señal cruzada, y en ETTh1 es un 23 % peor que los demás modelos.

La estructura factorizada de TSMixer, que combina un *time-mixing* compartido entre variables con un *feature-mixing* pequeño y suma 280 mil parámetros frente a los 1.58 millones de Linear-MV, actúa como sesgo inductivo y como regularizador. Gracias a ella, el modelo explota la información cruzada sin pagar un costo en las variables que no la tienen. Este resultado respalda de forma directa el argumento de la §4 del artículo sobre las ventajas de crecer en $O(L+C)$ y no en $O(L\cdot C)$.
""")

md(r"""
### 10.4 ETTh1: de un resultado no significativo a una equivalencia (P4)

Una prueba *t* no significativa no demuestra que dos modelos sean iguales, porque puede deberse a una potencia insuficiente. La prueba de equivalencia TOST (*two one-sided tests*; Schuirmann, 1987; Lakens, 2017) invierte la carga de la prueba:

$$H_0:\ |\mu_{B-A}|\ge\delta \qquad\text{frente a}\qquad H_1:\ |\mu_{B-A}|<\delta .$$

Se concluye que hay equivalencia, con $\alpha=0.05$, cuando el intervalo de confianza del 90 % de la diferencia pareada queda completamente dentro de $(-\delta,+\delta)$. Se usaron márgenes relativos $\delta$ del 1 % y del 2 % del MSE del modelo de referencia, que son menores que las diferencias con las que la Tabla 3 del artículo ordena a los modelos.
""")

code(r"""
tost = pd.DataFrame([ST.tost_paired(allres, "etth1", a, b, met, mg)
                     for met in ["test_mse", "test_mae"]
                     for a, b in [("TMix-Only", "TSMixer"), ("Linear", "TSMixer"), ("Linear", "TMix-Only")]
                     for mg in [0.01, 0.02]])
tost.to_csv(RES_DIR / "etth1_equivalence.csv", index=False)
tost.assign(**{"Métrica": tost.metric.map({"test_mse": "MSE", "test_mae": "MAE"}),
               "Margen": tost["margin_%"].map("±{:.0f} %".format),
               "Diferencia relativa": tost["diff_%"].map("{:+.2f} %".format),
               "IC 90 %": [f"[{a:+.2f} %, {b:+.2f} %]" for a, b in zip(tost["ci90_low_%"], tost["ci90_high_%"])],
               "p TOST": tost.p_tost.map("{:.3f}".format),
               "¿Equivalentes?": np.where(tost.equivalent, "Sí", "No")}
           )[["Métrica", "comparison", "Margen", "Diferencia relativa", "IC 90 %", "p TOST", "¿Equivalentes?"]
           ].set_index(["Métrica", "comparison", "Margen"])
""")

md(r"""
La predicción P4 se cumple. TSMixer y TMix-Only son equivalentes en ETTh1 dentro de un margen de ±1 %, tanto en el MSE (IC 90 % de −0.28 % a +0.51 %) como en el MAE (IC 90 % de +0.15 % a +0.67 %), con $p_{\text{TOST}}=0.004$. El resultado nulo de la sección 9 no se debe, por tanto, a la falta de potencia, puesto que cualquier diferencia real entre ambos modelos es inferior a 0.7 %. En el MAE, el intervalo excluye el cero, lo que sugiere que TSMixer es efectivamente algo peor, aunque en una magnitud sin relevancia práctica y coherente con el pequeño costo de mezclar variables sin señal descrito en la sección 10.2. Las comparaciones con Linear resultan equivalentes con un margen de ±2 %, pero no de ±1 %, porque Linear varía más entre semillas.
""")

md(r"""
### 10.5 ¿Hay información cruzada en ETTh1? Un diagnóstico independiente de las redes (P5)

Las secciones anteriores deducen la presencia de información cruzada a partir del desempeño de las redes. Para evitar un razonamiento circular, la información cruzada se mide aquí de forma directa mediante una prueba de causalidad de Granger predictiva fuera de muestra, sin redes neuronales (`src/tsmixer_mcc/crossinfo.py`). Para cada variable $c$ se usan las mismas ventanas ($L=336$, $T=96$) y la misma partición que en el resto del trabajo.

El primer modelo es univariado: una regresión *ridge* que predice los 96 valores futuros de $c$ a partir de su propia ventana. El segundo es un modelo multivariado anidado, que añade una segunda regresión *ridge* para explicar los residuos del univariado con las ventanas de las otras $C-1$ variables. Cuando la penalización de esta segunda etapa tiende a infinito se recupera exactamente el modelo univariado, y como la penalización se elige en validación, el modelo solo usa la información cruzada si le resulta útil fuera de la muestra de entrenamiento. La ganancia cruzada se define como $G_c = 1-\mathrm{MSE}_{\text{multi}}/\mathrm{MSE}_{\text{uni}}$ en test, y su significancia se evalúa con la prueba de Diebold y Mariano (1995), usando la varianza de Newey y West porque las ventanas de test se solapan.
""")

code(r"""
ci_path = RES_DIR / "cross_information.csv"
ESCENARIOS = list(EX.SWEEP_DATASETS.values()) + [EX.TAU_DATASET, "etth1"]
if ci_path.exists():
    cross = pd.read_csv(ci_path)
else:
    from tsmixer_mcc import crossinfo as CI
    cross = pd.concat([CI.cross_information(D.prepare_splits(D.load_dataset(ds, DATA_DIR))).assign(dataset=ds)
                       for ds in ESCENARIOS], ignore_index=True)
    cross.to_csv(ci_path, index=False)

fmt = lambda d: d.assign(**{"G (%)": d["gain_%"].map("{:+.1f}".format), "p (DM)": d.p_value.map("{:.2g}".format)}
                         )[["variable", "mse_uni", "mse_multi", "G (%)", "p (DM)"]].set_index("variable").round(4)
print("ETTh1: ganancia cruzada por variable")
display(fmt(cross[cross.dataset == "etth1"]))
print("Variable objetivo x0 en los escenarios sintéticos")
fmt(cross[cross.variable == "x0_objetivo"].assign(variable=lambda d: d.dataset))
""")

code(r"""
# Ganancia de TSMixer sobre TMix-Only en cada par (escenario, variable) frente a la ganancia cruzada G
def mse_canal(ds, m):
    return np.mean([r["test_mse_per_channel"] for r in all_runs
                    if r["config"]["dataset"] == ds and r["config"]["model"] == m], axis=0)

pts = []
for ds in ESCENARIOS:
    gain_ts = 100 * (1 - mse_canal(ds, "TSMixer") / mse_canal(ds, "TMix-Only"))
    for (_, rr), gt in zip(cross[cross.dataset == ds].iterrows(), gain_ts):
        pts.append({"dataset": ds, "variable": rr.variable, "G": rr["gain_%"], "gain_tsmixer": gt})
pts = pd.DataFrame(pts)
pts.to_csv(RES_DIR / "cross_info_vs_gain.csv", index=False)

x0p = pts[pts.variable == "x0_objetivo"]
rho_x0 = _st.spearmanr(x0p.G, x0p.gain_tsmixer).statistic
sin_info = pts.merge(cross[["dataset", "variable", "p_value"]], on=["dataset", "variable"]).query("p_value > 0.05")
print(f"x0 en los 6 escenarios: ρ de Spearman = {rho_x0:.2f}")
print(f"{len(sin_info)} pares sin ganancia cruzada significativa (p_DM > 0.05): la ganancia de TSMixer va de "
      f"{sin_info.gain_tsmixer.min():+.1f} % a {sin_info.gain_tsmixer.max():+.1f} %")

fig, ax = plt.subplots(figsize=(8, 4.6))
syn_o = pts[(pts.dataset != "etth1") & (pts.variable != "x0_objetivo")]
ett = pts[pts.dataset == "etth1"]
ax.axhline(0, color="#bbbbbb", lw=.8); ax.axvline(0, color="#bbbbbb", lw=.8)
ax.scatter(syn_o.G, syn_o.gain_tsmixer, s=22, color="#c4c4c4", label="Sintético: x1 y distractores", zorder=2)
ax.scatter(ett.G, ett.gain_tsmixer, s=60, marker="D", facecolor="white", edgecolor=PL.TEXT, lw=1.3,
           label="ETTh1 (7 variables)", zorder=3)
ax.scatter(x0p.G, x0p.gain_tsmixer, s=60, color=PL.TEXT, label="Sintético: x0 (objetivo)", zorder=4)
etiqueta = {"synthetic": "β=1", "syn_b0": "β=0", "syn_b0.25": "β=0.25", "syn_b0.5": "β=0.5",
            "syn_b0.75": "β=0.75", "syn_tau48": "τ=48"}
for _, r in x0p.iterrows():
    off = (8, 10) if r.dataset == "syn_b0" else (6, -3)
    ax.annotate(etiqueta[r.dataset], (r.G, r.gain_tsmixer), xytext=off, textcoords="offset points", fontsize=8.5)
ax.set(xlabel="Ganancia cruzada G (%) medida con ridge anidada, sin redes",
       ylabel="Reducción del MSE de TSMixer frente a TMix-Only (%)",
       title="Ganancia de TSMixer frente a la información cruzada medida")
ax.text(.99, .16, f"x0 (6 escenarios): ρ de Spearman = {rho_x0:.2f}\n"
        f"{len(sin_info)} pares sin G significativa: ganancia entre {sin_info.gain_tsmixer.min():+.1f} % y "
        f"{sin_info.gain_tsmixer.max():+.1f} %", transform=ax.transAxes, ha="right", fontsize=9, color=PL.NEUTRAL)
ax.legend(loc="upper left", fontsize=9)
PL.save(fig, "fig08_informacion_cruzada", FIG_DIR); plt.show()
""")

md(r"""
La predicción P5 se cumple. En primer lugar, el diagnóstico recupera la estructura conocida del escenario sintético: $G_{x_0}$ crece con $\beta$ (0.1 %, 29 %, 62 %, 77 % y 84 %) y es prácticamente nula en $x_1$ y en las variables distractoras, lo que indica que el instrumento mide lo que pretende medir. En segundo lugar, ETTh1 no tiene información cruzada aprovechable con este horizonte y esta ventana. Su ganancia cruzada se sitúa entre −2.2 % y +0.6 % y no es significativa en ninguna variable ($p_{\text{DM}}\ge 0.12$); en cuatro de las siete variables, incluida OT, la validación opta directamente por no usar las demás variables, eligiendo una penalización infinita.

En tercer lugar, la ganancia de TSMixer sigue al diagnóstico. En los seis escenarios sintéticos, la reducción del error en $x_0$ ordena los escenarios igual que $G$ (ρ de Spearman igual a 1), y en los 38 pares de escenario y variable sin información cruzada significativa la ganancia de TSMixer se mantiene entre −5 % y +2.5 %. Las siete variables de ETTh1 caen dentro de esa nube. El resultado nulo de ETTh1 se explica, por lo tanto, por las características de los datos, medidas con un diagnóstico independiente de las redes, y no por el mecanismo. Cabe una salvedad: el diagnóstico es lineal y no descarta la existencia de información cruzada no lineal, aunque TSMixer, que sí es un modelo no lineal, tampoco la encuentra.
""")

# =============================================================================
md(r"""
## 11. Discusión: resultados medidos, garantías e interpretaciones

Siguiendo las pautas del trabajo, esta sección separa tres tipos de afirmación.

### Resultados medidos

En el escenario sintético, TSMixer reduce el MSE de $x_0$ de aproximadamente 0.83, el valor de Linear y TMix-Only, a 0.24, lo que supone una reducción del 71 %. La diferencia es significativa tras la corrección de Holm y se repite en las cinco semillas, mientras que Linear y TMix-Only resultan estadísticamente indistinguibles en $x_0$. La hipótesis H1 queda confirmada.

En ETTh1, las diferencias de MSE entre los tres modelos son menores al 1 % y no son significativas, lo que confirma la hipótesis H2. En el MAE, TSMixer es levemente peor que Linear y TMix-Only (entre 0.4 % y 0.6 %); el patrón se repite en las cinco semillas, pero no es significativo tras la corrección de Holm. Los valores obtenidos, cercanos a 0.378, son algo peores que los de la Tabla 3 del artículo para T = 96 (entre 0.361 y 0.368), lo cual es esperable porque aquí se usa una grilla de ajuste mucho más pequeña y una arquitectura fija.

Las extensiones de la sección 10 refuerzan estos resultados. La ganancia de TSMixer crece con $\beta$, desde una diferencia nula en $\beta=0$ hasta una reducción del 71 % en $\beta=1$. Con $\tau=48$, la reducción pasa del 55 % al 4 % una vez superado el horizonte $h=48$. Linear-MV capta la dependencia, con una reducción del 66 % en $x_0$, pero es un 18 % peor que TSMixer en esa variable y un 23 % peor en ETTh1. En ETTh1, TSMixer y TMix-Only son equivalentes dentro de ±1 % según la prueba TOST ($p=0.004$), y la ganancia cruzada de Granger se mantiene entre −2.2 % y +0.6 % sin ser significativa en ninguna variable.

### Garantías teóricas

La cota univariada $(s^2_{x_1}(1-\rho^{2h})+\sigma^2)/\operatorname{Var}(x_0)$ se deduce del proceso generador. Los modelos univariados nunca la cruzan y reproducen su forma, lo que valida la implementación y el protocolo. Con la varianza poblacional ($s^2_{x_1}=1$) la cota sí se cruzaba en los horizontes largos, lo que recuerda que una garantía poblacional no se traslada directamente a un único periodo de test finito.

Las cotas generalizadas a $(\beta,\tau)$ predicen dónde y cuánto puede ganar un modelo multivariado. La ganancia observada sigue esa predicción en los seis escenarios, incluido el corte en $h=\tau$ que muestra la figura 7, y las predicciones se fijaron antes del entrenamiento.

El Teorema 3.1 garantiza la existencia de un buen predictor lineal para señales periódicas con tendencia suave. No garantiza que la optimización lo encuentre ni dice nada sobre el caso multivariado.

### Interpretaciones propuestas

La ausencia de mejora de TSMixer en ETTh1 no se debe a que el *feature-mixing* sea ineficaz. El mismo código, con el mismo protocolo, aprovecha la información cruzada cuando existe y en la medida en que existe, como muestra la relación de dosis y respuesta. Además, un diagnóstico independiente de las redes confirma que ETTh1 no contiene información cruzada aprovechable. Estos resultados respaldan la explicación del artículo, que atribuye el fenómeno a un sesgo de los benchmarks (§5.1), con evidencia controlada y medida que el propio artículo no aporta, ya que su contraejemplo (M5) también modifica la información disponible.

TSMixer obtiene cerca del 78 % de la mejora alcanzable y no el 100 %. Una explicación plausible tiene que ver con su sesgo inductivo. La proyección temporal final es compartida entre variables, de modo que, para trasladar $x_1$ con 96 pasos de retraso hacia $x_0$, la red debe combinar el *feature-mixing* y el *time-mixing* de manera indirecta. Esta hipótesis no se puso a prueba en este trabajo.

El leve empeoramiento en $x_1$, en el MAE de ETTh1 y en los horizontes $h>65$ con $\tau=48$ sugiere que mezclar variables tiene un costo de varianza cuando no hay señal cruzada, lo que concuerda con el sobreajuste de los modelos multivariados descrito por Zeng et al. (2023). En TSMixer este costo es pequeño, mientras que en Linear-MV es considerable (entre 19 % y 23 %); lo que mantiene acotado el costo en TSMixer es la estructura factorizada del *mixer*. Por último, la anomalía de los últimos horizontes aparece unos cinco pasos antes de $\tau$ en ambos escenarios, lo que indica que TSMixer aprovecha peor los valores más recientes de la variable líder. Su causa mecánica queda abierta.
""")

md(r"""
## 12. Limitaciones

El estudio usa un solo horizonte y una sola ventana (T = 96 y L = 336), por lo que el efecto podría cambiar con horizontes largos, como 720, o con ventanas cortas. La variabilidad medida corresponde únicamente a la optimización: las cinco semillas cambian la inicialización y el orden de los datos, pero el periodo de test es único, de modo que los intervalos de confianza no reflejan la incertidumbre asociada a elegir otro periodo, por ejemplo otro año de datos.

El escenario sintético sigue siendo sencillo, pues contiene una sola dependencia lineal con un retraso fijo. El barrido de $\beta$ y $\tau$ de la sección 10 atenúa la crítica de que el escenario está hecho a la medida de TSMixer, pero las dependencias reales pueden ser no lineales o variar con el tiempo. Además, el ajuste de hiperparámetros es reducido, con cuatro configuraciones por modelo y una arquitectura fija. Un ajuste más amplio podría alterar las pequeñas diferencias observadas en ETTh1, aunque difícilmente la reducción del 71 % del escenario sintético.

Solo se analizó un conjunto de datos real, con cinco semillas. La prueba TOST permite afirmar que TSMixer y TMix-Only son equivalentes dentro de ±1 %, pero solo respecto de la variabilidad de la optimización y para este periodo de test. La implementación es propia y, aunque la normalización bidimensional se reprodujo siguiendo el código oficial, puede haber diferencias de detalle con la versión en TensorFlow. El diagnóstico de información cruzada es lineal y no descarta dependencias no lineales, aunque TSMixer, que es no lineal, tampoco las aprovecha.

Por último, la selección de hiperparámetros usa la semilla 0, que también forma parte de las cinco semillas finales. El sesgo es pequeño, porque la selección se basa en el conjunto de validación y no en el de test, pero un diseño más estricto emplearía semillas distintas para ambas fases.
""")

md(r"""
## 13. Conclusiones

El *feature-mixing* de TSMixer aprovecha la información cruzada cuando existe, y solo en ese caso. Su ganancia crece con la intensidad de la dependencia, desde una diferencia nula hasta una reducción del 71 % del error, y desaparece donde la teoría indica que no hay nada que ganar, ya sea porque no existe dependencia o porque el horizonte supera el retardo $\tau$. En los escenarios con dependencia, el modelo supera la cota que limita a cualquier predictor univariado.

En ETTh1, el *feature-mixing* no aporta, y los resultados permiten explicar por qué. TSMixer y TMix-Only son equivalentes dentro de un margen de ±1 % según la prueba TOST, y una prueba de causalidad de Granger predictiva, independiente de las redes, no encuentra información cruzada aprovechable en ninguna variable. Así se reproduce el patrón de la Tabla 3 del artículo, esta vez con variabilidad entre semillas, un presupuesto de ajuste equitativo y una explicación respaldada por una medición.

La arquitectura también importa. Observar todas las variables basta para captar la dependencia, pero un modelo lineal denso lo hace peor y sobreajusta; es la factorización de TSMixer en los ejes del tiempo y de las variables la que permite mezclar variables con un costo bajo.

De estos resultados se desprende una implicación metodológica: un resultado nulo en benchmarks como ETT no permite concluir que un mecanismo multivariado sea inútil. Se necesitan conjuntos de datos en los que la dependencia cruzada esté presente o pueda verificarse, como sostiene el artículo, y este trabajo aporta la evidencia controlada que el artículo no presenta.

Finalmente, el beneficio tiene un costo. TSMixer requiere entre 8 y 10 veces más tiempo por época que el modelo lineal y empeora ligeramente las variables sin señal cruzada, por lo que la decisión de usarlo debería depender de si el problema contiene información cruzada.
""")

md(r"""
## 14. Declaración de uso de inteligencia artificial y referencias

Se utilizó un asistente de inteligencia artificial (Claude, de Anthropic) como apoyo para estructurar el código, generar las figuras y revisar la redacción, tal como lo permite la sección 5 de las bases del trabajo. El autor revisó y verificó la formulación matemática, el diseño experimental, el código y los resultados, y es responsable de su contenido.

**Referencias**

Chen, S.-A., Li, C.-L., Yoder, N. C., Arık, S. Ö. y Pfister, T. (2023). TSMixer: An all-MLP architecture for time series forecasting. *Transactions on Machine Learning Research*. arXiv:2303.06053.

Diebold, F. X. y Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.

Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica*, 37(3), 424-438.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.

Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H. y Choo, J. (2022). Reversible instance normalization for accurate time-series forecasting against distribution shift. *ICLR*.

Kingma, D. P. y Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.

Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8(4), 355-362.

Newey, W. K. y West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703-708.

Nie, Y., Nguyen, N. H., Sinthong, P. y Kalagnanam, J. (2023). A time series is worth 64 words: Long-term forecasting with transformers. *ICLR*.

Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15(6), 657-680.

Tolstikhin, I. et al. (2021). MLP-Mixer: An all-MLP architecture for vision. *NeurIPS*.

Zeng, A., Chen, M., Zhang, L. y Xu, Q. (2023). Are transformers effective for time series forecasting? *AAAI*.

Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H. y Zhang, W. (2021). Informer: Beyond efficient transformer for long sequence time-series forecasting. *AAAI*.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("Notebook escrito en", OUT)
