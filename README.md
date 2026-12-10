# ¿Cuándo ayuda mezclar variables? Evaluación controlada del *feature-mixing* de TSMixer

Trabajo final del curso MCC224 Optimización y Aprendizaje Profundo, Maestría en Ciencia de la Computación, Universidad Nacional de Ingeniería (UNI), diciembre de 2026.

Autor: Henry Sánchez Alvarado (código 20256986G). Docente: Dra. Rocío Milagros Zorrilla Coz.

Artículo base: Chen, S.-A., Li, C.-L., Yoder, N. C., Arık, S. Ö. y Pfister, T. (2023). [*TSMixer: An All-MLP Architecture for Time Series Forecasting*](https://arxiv.org/abs/2303.06053). Transactions on Machine Learning Research.

## Pregunta de investigación

TSMixer alterna perceptrones multicapa sobre el eje temporal (*time-mixing*) y sobre el eje de las variables (*feature-mixing*). En los benchmarks de largo plazo rinde igual que su versión sin *feature-mixing* (Tabla 3 del artículo). Los autores atribuyen este resultado a que esos conjuntos de datos no contienen información cruzada útil, pero no lo comprueban de forma controlada, porque su contraejemplo, el conjunto M5, también cambia la información que reciben los modelos.

> Con la misma arquitectura temporal, el mismo presupuesto de ajuste y cinco semillas, ¿el *feature-mixing* reduce el error solo cuando existe una dependencia real entre variables?

## Diseño experimental

| | |
|---|---|
| Modelos anidados | Linear; TMix-Only, que añade el *time-mixing*; y TSMixer, que añade además el *feature-mixing* |
| Escenarios | Una serie sintética con una dependencia conocida entre una variable líder y una rezagada, para la cual se derivan cotas teóricas exactas, y el benchmark ETTh1 |
| Variables controladas | L = 336, T = 96, 2 bloques, Adam, lote de 32, parada temprana con paciencia 5, RevIN y partición de 12, 4 y 4 meses |
| Ajuste | La misma grilla para todos los modelos: tasa de aprendizaje en {1e-3, 1e-4} y *dropout* en {0.1, 0.5}, con selección por el MSE de validación |
| Evaluación | Cinco semillas, media y desviación estándar, IC del 95 % y prueba *t* pareada con corrección de Holm |
| Extensiones | Barrido de la intensidad de la dependencia β en {0, 0.25, 0.5, 0.75, 1}, prueba de falsación con τ = 48, control con un modelo lineal multivariado (Linear-MV), prueba de equivalencia TOST y prueba de causalidad de Granger predictiva |

## Resultados principales

| Dataset | Modelo | MSE en test | MSE de x0 (objetivo) | Parámetros | Segundos por época (CPU) |
|---|---|---|---|---|---|
| Sintético | Linear | 0.936 ± 0.000 | 0.829 ± 0.001 | 32 366 | 0.9 |
| Sintético | TMix-Only | 0.941 ± 0.001 | 0.828 ± 0.003 | 268 238 | 2.6 |
| Sintético | TSMixer | **0.851 ± 0.002** | **0.240 ± 0.006** | 279 580 | 9.1 |
| ETTh1 | Linear | 0.380 ± 0.002 | | 32 366 | 1.1 |
| ETTh1 | TMix-Only | 0.378 ± 0.003 | | 268 238 | 2.9 |
| ETTh1 | TSMixer | 0.378 ± 0.002 | | 279 580 | 8.1 |

Para la variable x0 del escenario sintético, la cota univariada promedio en los horizontes 1 a 96 es de 0.764 cuando se calcula con la varianza muestral de x1 en el periodo de test (0.831 con la varianza poblacional), y el óptimo multivariado es de 0.075.

Con dependencia cruzada, el *feature-mixing* reduce el MSE de la variable objetivo en un 71 %. El resultado se repite en las cinco semillas, es significativo tras la corrección de Holm y equivale a cerca del 78 % de la mejora teóricamente alcanzable, mientras que los modelos univariados nunca bajan de su cota teórica (hipótesis H1). En ETTh1 las diferencias son menores al 1 % y no son significativas, igual que en la Tabla 3 del artículo (hipótesis H2). El mecanismo funciona solo cuando hay información cruzada y en proporción a ella, y son los benchmarks habituales los que no permiten detectarlo. El beneficio tiene un costo, ya que TSMixer requiere entre 8 y 10 veces más tiempo por época que el modelo lineal.

<p align="center">
  <img src="figures/fig04_horizonte.png" width="680" alt="MSE de la variable objetivo por horizonte frente a las cotas teóricas">
</p>

### Extensiones

La sección 10 del notebook somete la conclusión a cinco pruebas adicionales, formuladas antes de conocer sus resultados.

| Prueba | Predicción | Resultado |
|---|---|---|
| P1. Dosis y respuesta | La ganancia crece con β y es nula cuando β = 0 | Se cumple. La diferencia entre TSMixer y TMix-Only en x0 es de −0.2 % (no significativa), −17 %, −51 %, −65 % y −71 % para β entre 0 y 1, y sigue casi linealmente a la ganancia teórica. |
| P2. Falsación con τ = 48 | La ganancia desaparece para h > 48 | Se cumple. La reducción es del 55 % para h ≤ 48 y del 4 % para h > 48, con la forma de la curva teórica. Además, la ganancia empieza a caer unos cinco pasos antes de τ en ambos escenarios, lo que explica en parte la anomalía de los últimos horizontes. |
| P3. Control Linear-MV | Observar todas las variables basta para captar la dependencia | Se cumple con un matiz. Linear-MV reduce el error de x0 en un 66 % respecto de Linear, pero es un 18 % peor que TSMixer en x0, peor que Linear en el MSE global y un 23 % peor en ETTh1, porque sobreajusta con 1.58 millones de parámetros. |
| P4. Equivalencia en ETTh1 | TSMixer y TMix-Only son equivalentes | Se cumple. Son equivalentes dentro de ±1 % en MSE y en MAE (TOST, p = 0.004). |
| P5. Información cruzada en ETTh1 | No hay información cruzada aprovechable | Se cumple. La ganancia de Granger predictiva está entre −2.2 % y +0.6 % y no es significativa en ninguna variable (Diebold y Mariano). La ganancia de TSMixer sigue a este diagnóstico en todos los escenarios. |

<p align="center">
  <img src="figures/fig06_dosis_respuesta.png" width="780" alt="MSE de x0 según β y ganancia observada frente a la teórica">
</p>

## Estructura del repositorio

```
tsmixer-mcc224/
├── notebooks/
│   └── TSMixer_feature_mixing.ipynb   documento principal, ejecutado y con resultados
├── src/tsmixer_mcc/
│   ├── data.py         ETTh1, generador sintético y sus variantes, partición y ventanas
│   ├── models.py       RevIN, time-mixing, feature-mixing, Linear, TMix-Only, TSMixer y Linear-MV
│   ├── train.py        entrenamiento, evaluación y ejecución paralela con caché
│   ├── experiment.py   diseño experimental: grilla, semillas y selección
│   ├── theory.py       cotas teóricas del escenario sintético
│   ├── stats.py        resúmenes, IC 95 %, t pareada, Holm y TOST
│   ├── crossinfo.py    causalidad de Granger predictiva con ridge anidada y Diebold y Mariano
│   └── plots.py        estilo y paleta de las figuras
├── scripts/
│   ├── run_experiments.py   ejecución completa sin notebook
│   └── build_notebook.py    genera el notebook a partir de su fuente
├── results/            tablas CSV agregadas y la carpeta runs/ con un JSON por corrida
├── figures/            figuras PNG para el informe y la presentación
├── informe/
│   ├── Informe_TSMixer_MCC224_Sanchez.pdf   informe final (7 páginas, más referencias y anexos)
│   └── build_report.py      genera el PDF del informe con Chrome
├── docs/
│   ├── analisis_critico.md      amenazas a la validez del artículo (Parte II)
│   └── guion_sustentacion.md    guion de la sustentación y preguntas probables
└── data/README.md      origen de los datos (ETTh1 se descarga automáticamente)
```

## Reproducción

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux y macOS: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

# Opción A: ejecutar el notebook completo (cerca de 1 h desde cero en una CPU de 16 núcleos, 196 entrenamientos)
jupyter nbconvert --to notebook --execute --inplace notebooks/TSMixer_feature_mixing.ipynb

# Opción B: ejecutar solo los experimentos (unos 10 min el principal y unos 50 min más las extensiones)
python scripts/run_experiments.py --workers 6 --threads 2 --extensions
```

Las corridas se guardan en `results/runs/` y se reutilizan si ya existen; para reentrenar desde cero basta con borrar esa carpeta. No se necesita GPU. El entorno utilizado fue Python 3.11.9 y PyTorch 2.15.0 (CPU) sobre Windows 11, con 16 núcleos lógicos.

## Uso de inteligencia artificial

Se utilizó un asistente de inteligencia artificial (Claude, de Anthropic) como apoyo para estructurar el código, generar las figuras y revisar la redacción, tal como lo permite la sección 5 de las bases del trabajo. El autor verificó la formulación matemática, el diseño experimental, el código y los resultados, y es responsable de su contenido.

## Licencia

El código se distribuye bajo la licencia MIT. El conjunto de datos ETTh1 pertenece a sus autores (Zhou et al., 2021) y no se redistribuye en este repositorio.
