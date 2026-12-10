# Análisis crítico de la metodología experimental de TSMixer

Artículo analizado: Chen, S.-A., Li, C.-L., Yoder, N. C., Arık, S. Ö. y Pfister, T. (2023). *TSMixer: An All-MLP Architecture for Time Series Forecasting*. Transactions on Machine Learning Research. arXiv:2303.06053v5. Las referencias a secciones, ecuaciones, tablas y figuras corresponden a esa versión.

## 1. Protocolo experimental del artículo

| Aspecto | Lo que reporta el artículo | Observación |
|---|---|---|
| Datos | Siete benchmarks de largo plazo (ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity y Traffic) y M5 (Tabla 2). | Cada benchmark de largo plazo es una única serie multivariada. |
| Partición | 12, 4 y 4 meses en ETT; proporción 7:2:1 en el resto; 1886, 28 y 28 días en M5 (Tabla 2). | Es cronológica y estándar, pero cada conjunto tiene un único periodo de test. |
| Métricas | MSE y MAE sobre datos estandarizados (§5 y Ap. C.1); WRMSSE en M5. | Es la convención de la literatura, aunque estas métricas no se interpretan en unidades físicas. |
| Baselines | FEDformer, Autoformer, Informer y PatchTST se copiaron de Nie et al. (marcados con * en la Tabla 3); Linear, TMix-Only y TFT fueron ejecutados por los autores. | Las condiciones de comparación son heterogéneas (véase A1). |
| Ajuste | Grilla sobre la tasa de aprendizaje, el número de bloques, el *dropout* y el tamaño oculto (Tabla 8). En M5 se reentrenan cinco veces las ocho mejores configuraciones (Ap. C.2). | No se informa el presupuesto de ajuste de los baselines copiados. |
| Presupuesto computacional | Solo se reporta para M5 (Tabla 6, una GPU V100). | No se informa el costo de la búsqueda de hiperparámetros. |
| Variabilidad | Las Tablas 4 y 5 (M5) presentan media y desviación estándar con cinco semillas; la Tabla 3 no presenta variabilidad. | Hay una inconsistencia entre experimentos (véase A2). |

## 2. Amenazas a la validez

### A1. Comparaciones no equitativas (validez interna)

Según la Tabla 8, TSMixer se ajustó sobre 2 tasas de aprendizaje, 5 números de bloques, 5 valores de *dropout* y 4 tamaños ocultos, es decir, sobre 200 configuraciones por conjunto de datos y horizonte, lo que suma unas 5 600 configuraciones. Los resultados de FEDformer, Autoformer, Informer y PatchTST, en cambio, se copiaron de Nie et al. (2023), con un protocolo de ajuste que el artículo no describe. Además, TSMixer usa una ventana L = 512 (§5), mientras que el artículo no especifica con qué ventana se obtuvieron los resultados copiados. En Nie et al., los Transformers multivariados se reportan con su configuración por defecto, que es más corta, pero ese dato debe verificarse en la fuente y no puede darse por supuesto. Por consiguiente, una parte de las mejoras que muestra la fila "TSMixer MSE Imp.", como el 24.5 % frente a FEDformer, podría deberse a diferencias en el presupuesto de ajuste y en la información de entrada, y no solo a la arquitectura.

### A2. Ausencia de variabilidad en la Tabla 3 (validez de la conclusión estadística)

La Tabla 3 reporta una sola ejecución por celda, sin desviación estándar ni pruebas estadísticas. Aun así, el texto concluye que TSMixer está a la par de PatchTST y de TMix-Only, con diferencias promedio de −1.53 % y −0.66 % (última fila de la Tabla 3). En M5 (Tablas 4 y 5), los propios autores reportan desviaciones estándar de entre 0.013 y 0.046 en WRMSSE, del mismo orden que muchas de las diferencias de la Tabla 3. Sin una medida de variabilidad no es posible saber si esas diferencias superan el ruido propio de la optimización.

### A3. Variable de confusión en el argumento de M5 (validez de constructo)

El argumento central del artículo es que la información cruzada importa en los datos reales, y M5 es el contraejemplo que lo sostiene (Tabla 4). Sin embargo, la Tabla 2 indica que M5 tiene una sola variable objetivo (C = 1) y catorce variables históricas adicionales (C_x = 14), que incluyen precios, eventos, el programa SNAP y el calendario. En la Tabla 4, correspondiente al escenario sin información auxiliar, los modelos univariados (Linear, PatchTST y TMix-Only) predicen solo a partir de las ventas, mientras que los multivariados también observan esas covariables. La mejora de aproximadamente 0.96 a 0.74 en WRMSSE combina, por tanto, dos factores: la arquitectura, es decir, la capacidad de mezclar variables, y la información disponible, ya que los modelos univariados nunca ven los precios. El artículo no separa ambos factores, y esa es la motivación directa del experimento de este repositorio, que aísla el primero manteniendo constante la información.

### A4. Inconsistencias de reporte (reproducibilidad)

En la Tabla 5, las filas de las ablaciones de TSMixer-Ext reportan un "Val WRMSSE" de 0.000 ± 0.000, valor imposible que apunta a un error de edición. En la Tabla 8, los tamaños ocultos seleccionados para ETTh1 y ETTm2 (512 y 256) no pertenecen al espacio de búsqueda declarado, {8, 16, 32, 64}, y la columna "Heads" de TSMixer contiene el valor "relu". El Apéndice C.1 describe el protocolo solo para ETTm2, Weather, Electricity y Traffic, y no documenta ETTh1, ETTh2 ni ETTm1, aunque estos aparecen en la Tabla 3. Por último, las Figuras 5 y 7, que estudian el efecto de la ventana L, no indican cuántas semillas se usaron.

### A5. Hiperparámetros seleccionados en el borde de la grilla

En la Tabla 8 se elige un *dropout* de 0.9, el valor máximo de la grilla, en todos los horizontes de ETTh1, ETTh2 y ETTm1. Cuando el óptimo queda en el borde, es probable que el espacio de búsqueda haya sido insuficiente. Este hecho revela además que el modelo necesita una regularización extrema en estos conjuntos de datos, lo que es coherente con un modelo que tiende a sobreajustar relaciones cruzadas inexistentes.

### A6. Alcance del Teorema 3.1 (validez de la justificación teórica)

El Teorema 3.1 es un resultado de existencia, de modo que no garantiza que la optimización con Adam encuentre la solución y tampoco considera ruido. Su cota, K(i + min(i, P)), crece con el horizonte y no depende de L más allá de P + 1, por lo que no explica la mejora empírica al aumentar la ventana (§5.1, Fig. 5). Es, además, estrictamente univariado, de manera que no justifica el componente que distingue a TSMixer, el *feature-mixing*. Por último, la matriz A del Apéndice A es ambigua cuando i ≡ 0 (mod P), porque j = 1 satisface a la vez las condiciones que asignan los coeficientes 1 y −1. La demostración solo es correcta si ambos coeficientes se suman, con resultado 0, y así se verifica numéricamente en la sección 2 del notebook.

## 3. De la crítica al experimento

| Amenaza | Respuesta en el experimento |
|---|---|
| A1 | Los tres modelos usan la misma grilla de ajuste y la misma arquitectura base, y todos se ejecutan con el mismo código. |
| A2 | Cada configuración se entrena con cinco semillas. Se reportan intervalos de confianza del 95 %, pruebas *t* pareadas con corrección de Holm y una prueba de equivalencia TOST, que permite distinguir una diferencia no detectada de una equivalencia demostrada. |
| A3 | El escenario sintético tiene una dependencia cruzada conocida, de modo que la información de entrada es idéntica para todos los modelos y solo cambia la arquitectura. A ello se suman un barrido de la intensidad de la dependencia (β), una prueba de falsación (τ = 48), un control que separa el acceso a la información de la arquitectura (Linear-MV) y una prueba de causalidad de Granger predictiva que mide, sin redes neuronales, la información cruzada de ETTh1. |
| A6 | El teorema se verifica numéricamente y se deriva una cota teórica nueva, que compara el caso univariado con el multivariado y se generaliza a (β, τ), contra la cual se contrastan los resultados. |
