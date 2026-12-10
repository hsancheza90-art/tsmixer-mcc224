# Datos

| Dataset | Origen | Obtención |
|---|---|---|
| ETTh1 | Zhou et al. (2021), [ETDataset](https://github.com/zhouhaoyi/ETDataset). Contiene la temperatura del aceite y seis cargas de un transformador eléctrico, con frecuencia horaria. | Se descarga automáticamente en `data/ETTh1.csv` la primera vez que se ejecuta el código (`src/tsmixer_mcc/data.py`) y no se incluye en el repositorio. |
| Sintético | Generado por `make_synthetic()` con una semilla fija (2026). Sus variantes, con otra intensidad de dependencia β o con otro retardo τ, comparten esa semilla. | Se genera en memoria de forma determinista, sin necesidad de archivos. |

Ambos conjuntos se dividen cronológicamente y sin barajar en 12, 4 y 4 meses, que corresponden a 8 640, 2 880 y 2 880 pasos para entrenamiento, validación y test. La normalización z-score se ajusta solo con el tramo de entrenamiento.
