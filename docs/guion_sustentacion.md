# Guion de la sustentación

Las bases del trabajo fijan una presentación de hasta siete minutos (sección 4), aunque el cronograma menciona quince. El guion está pensado para siete minutos, con ocho diapositivas de menos de un minuto cada una; si se dispone de quince, conviene detenerse más en las diapositivas 3, 6 y 7. Las figuras se encuentran en `figures/` y las cifras provienen de los archivos de `results/` (`summary.csv`, `paired_tests.csv`, `dose_response.csv`, `etth1_equivalence.csv` y `cross_information.csv`).

| N.º | Diapositiva | Contenido | Apoyo visual | Tiempo |
|---|---|---|---|---|
| 1 | Problema y artículo | La predicción multivariada de series de tiempo. Zeng et al. (2023) mostraron que un modelo lineal univariado supera a varios Transformers. TSMixer es un MLP que alterna la mezcla temporal y la mezcla de variables. | Figura 1 del artículo (arquitectura) | 0:40 |
| 2 | Fundamento matemático | El modelo lineal $\hat Y = AX$, cuyos pesos dependen del paso de tiempo. El Teorema 3.1 acota el error para una señal periódica con tendencia lipschitziana. Sus limitaciones: es un resultado de existencia, la cota crece con $h$ y es solo univariado. | `fig01_teorema_3_1.png` | 0:50 |
| 3 | Análisis crítico | A1, ajuste desigual (200 configuraciones frente a baselines copiados). A2, la Tabla 3 no informa variabilidad. A3, en M5 la ganancia combina arquitectura e información, porque los modelos univariados no ven 14 covariables. | Tabla de amenazas | 1:00 |
| 4 | Pregunta y diseño | ¿El *feature-mixing* ayuda solo cuando hay dependencia cruzada? Tres modelos anidados, la misma grilla y cinco semillas, en un escenario sintético con cota teórica y en ETTh1. | `fig02_datos.png` | 0:50 |
| 5 | Primer resultado: escenario sintético | El MSE de x0 baja de 0.83 a 0.24 (71 %, en las cinco semillas, con p ajustado menor que 10⁻⁶). Los modelos univariados siguen la curva teórica $1-\rho^{2h}$ y TSMixer obtiene cerca del 78 % de la mejora posible. | `fig04_horizonte.png` | 0:50 |
| 6 | Segundo resultado: ¿solo cuando hay dependencia? | La ganancia es nula con β = 0 y llega al 71 % con β = 1, siguiendo la teoría. Con τ = 48, la reducción cae del 55 % al 4 % justo después de h = 48. Linear-MV capta la dependencia, pero sobreajusta, lo que muestra que la arquitectura importa. | `fig06_dosis_respuesta.png` y `fig07_falsacion_tau.png` | 1:00 |
| 7 | Tercer resultado: ETTh1 | TSMixer y TMix-Only son equivalentes dentro de ±1 % (TOST). La prueba de Granger predictiva, sin redes, no encuentra información cruzada en ninguna variable, de modo que el resultado nulo se explica por los datos. | `fig08_informacion_cruzada.png` | 0:50 |
| 8 | Conclusiones | El mecanismo funciona solo cuando hay información cruzada y en proporción a ella, y los benchmarks habituales no permiten detectarlo. Un resultado nulo en ETT no implica que el mecanismo sea inútil. Limitaciones: un solo horizonte, variabilidad solo de optimización y un diagnóstico lineal. | Sin figura | 0:30 |

## Preguntas probables

**¿Por qué usar un conjunto de datos sintético?**
Porque es la única manera de conocer el beneficio máximo que puede aportar la información cruzada. A partir del proceso generador se derivan dos cotas exactas, una univariada y otra multivariada, que permiten verificar tanto la implementación, ya que los modelos univariados alcanzan su cota, como el efecto, ya que TSMixer la supera.

**¿Por qué τ = 96?**
Con τ ≥ T, todos los valores de x1 necesarios para predecir x0 en el horizonte completo ya están en la ventana, por lo que la cota multivariada se reduce a σ².

**¿Por qué TSMixer no alcanza el óptimo?**
Se propone una hipótesis que no se probó: como la proyección temporal final es compartida entre variables, el retraso de 96 pasos debe implementarse de manera indirecta combinando el *time-mixing* y el *feature-mixing*. Además, la parada temprana detiene el entrenamiento hacia la novena época.

**¿Qué significa que el resultado no sea significativo en ETTh1?**
Por sí solo, únicamente que no se detectó una diferencia. Por eso se añadió la prueba de equivalencia TOST: el intervalo de confianza del 90 % de la diferencia entre TSMixer y TMix-Only va de −0.28 % a +0.51 %, dentro del margen de ±1 %, de modo que ambos modelos son equivalentes a efectos prácticos.

**¿No está el escenario sintético construido para que TSMixer gane?**
Para responder a esa objeción se varió la intensidad de la dependencia. Con β = 0, TSMixer no gana nada, y a medida que β crece la ganancia aumenta en proporción a la que permite la teoría. Además, con τ = 48 la ganancia desaparece exactamente donde la teoría lo predice. Un modelo que aprovechara un artefacto no seguiría esas dos curvas.

**¿Cómo se sabe que ETTh1 no tiene información cruzada?**
Se midió sin redes neuronales, mediante una regresión ridge anidada en la que un modelo univariado se complementa con otro que explica sus residuos a partir de las demás variables, con una penalización elegida en validación. La ganancia en test está entre −2.2 % y +0.6 % y no es significativa en ninguna variable según la prueba de Diebold y Mariano con varianza de Newey y West. En el caso de OT, la validación decide no usar las demás variables.

**¿No bastaría con una regresión lineal que use todas las variables?**
Ese modelo capta la dependencia, pues reduce el error de x0 en un 66 %, pero es un 18 % peor que TSMixer en esa variable y sobreajusta en todo lo demás, con un error un 23 % mayor en ETTh1. Es la factorización de TSMixer en los ejes del tiempo y de las variables la que permite mezclar variables con un costo bajo.

**¿Qué ocurre en los últimos horizontes?**
La ganancia de TSMixer empieza a disminuir unos cinco horizontes antes de τ, tanto con τ = 96 como con τ = 48, lo que indica que el modelo aprovecha peor los valores más recientes de la variable líder. La causa mecánica no se investigó.

**¿Qué cambia de una semilla a otra?**
La inicialización de los pesos, las máscaras de *dropout* y el orden de los minilotes. Los datos y la partición son fijos, por lo que los intervalos de confianza no recogen la incertidumbre asociada a elegir otro periodo de test.

**¿Por qué se usó la corrección de Holm?**
Porque se realizan seis comparaciones por conjunto de datos. La corrección de Holm controla la probabilidad de cometer al menos un falso positivo y es uniformemente más potente que la de Bonferroni.

**¿Por qué Linear-MV si las bases permiten comparar como máximo tres configuraciones?**
La comparación principal se limita a tres configuraciones anidadas (Linear, TMix-Only y TSMixer). Linear-MV se usa solo como control complementario en las extensiones, para separar el efecto del acceso a la información del efecto de la arquitectura.
