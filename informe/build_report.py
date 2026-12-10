"""Genera el informe del trabajo final en PDF.

El texto se escribe en HTML con fórmulas en notación LaTeX ($...$ y $$...$$), que se
convierten a MathML con latex2mathml. Luego Chrome (o Edge) imprime el HTML a PDF A4.

Uso, desde la raíz del repositorio:
    python informe/build_report.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from latex2mathml.converter import convert

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HTML = HERE / "informe.html"
PDF = HERE / "Informe_TSMixer_MCC224_Sanchez.pdf"


def math(html: str) -> str:
    # Evita que un paréntesis quede separado de la fórmula que encierra al final de línea
    html = re.sub(r"\((\$[^$]+\$)\)", r'<span class="nw">(\1)</span>', html)
    html = re.sub(r"\$\$(.+?)\$\$", lambda m: convert(m.group(1).strip(), display="block"), html, flags=re.S)
    return re.sub(r"\$(.+?)\$", lambda m: convert(m.group(1).strip()), html, flags=re.S)


def fig(name: str, n: int, caption: str, width: str = "100%") -> str:
    src = (ROOT / "figures" / f"{name}.png").as_uri()
    return (f'<figure><img src="{src}" style="width:{width}">'
            f'<figcaption><b>Figura {n}.</b> {caption}</figcaption></figure>')


CSS = r"""
@page { size: A4; margin: 2.1cm 2.2cm 2.2cm 2.2cm;
        @bottom-center { content: counter(page); font: 9.5pt 'Cambria', serif; color: #444; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Cambria', 'Times New Roman', serif; font-size: 10.8pt; line-height: 1.38;
       color: #111; text-align: justify; hyphens: auto; }
math { font-family: 'Cambria Math', 'STIX Two Math', serif; font-size: 1.02em; }
math[display="block"] { margin: .45em 0; }
h1 { font-size: 15.5pt; text-align: center; margin: .2em 0 .35em; line-height: 1.25; }
h2 { font-size: 12pt; margin: 1.0em 0 .3em; }
h3 { font-size: 11pt; margin: .75em 0 .2em; font-style: italic; font-weight: normal; }
p { margin: .35em 0; }
.cab { text-align: center; font-size: 10pt; line-height: 1.35; }
.autor { text-align: center; font-size: 10.5pt; margin: .5em 0 .8em; line-height: 1.4; }
.resumen { margin: .4em 1.2cm .8em; font-size: 10pt; }
table { border-collapse: collapse; margin: .5em auto; font-size: 9.3pt; line-height: 1.25; }
th, td { padding: 2.5px 7px; text-align: center; }
thead th { border-top: 1.2px solid #000; border-bottom: .8px solid #000; }
tbody tr:last-child td { border-bottom: 1.2px solid #000; }
td.l, th.l { text-align: left; }
.caption { font-size: 9.3pt; text-align: center; margin: .6em 0 .1em; }
figure { margin: .5em 0 .6em; text-align: center; break-inside: avoid; }
figure img { display: block; margin: 0 auto; }
figcaption { font-size: 9.3pt; text-align: justify; margin-top: .25em; line-height: 1.3; }
.salto { break-before: page; }
.refs p { padding-left: 1.4em; text-indent: -1.4em; font-size: 10pt; margin: .25em 0; text-align: left; }
ol, ul { margin: .3em 0 .3em 1.2em; padding-left: .6em; }
li { margin: .15em 0; }
.nw { white-space: nowrap; }
"""

FIGS = [
    lambda: fig("fig04_horizonte", 1, "MSE de la variable objetivo $x_0$ por horizonte en el escenario sintético (media ± 1 desviación estándar, cinco semillas), junto con la cota univariada y el óptimo multivariado de la sección 2.3.", "76%"),
    lambda: fig("fig06_dosis_respuesta", 2, "(a) MSE de $x_0$ en escala original según la intensidad de la dependencia $\\beta$ (media ± d. e.); la banda gris es la ganancia alcanzable entre la cota univariada y el óptimo multivariado. (b) Ganancia observada frente a la teórica; la diagonal indica una captura completa."),
    lambda: fig("fig08_informacion_cruzada", 3, "Reducción del MSE de TSMixer frente a TMix-Only en cada par de escenario y variable, frente a la ganancia cruzada $G$ medida con regresión ridge anidada, sin redes. Las variables de ETTh1 (rombos) quedan en la nube sin información cruzada.", "68%"),
    lambda: fig("fig01_teorema_3_1", 4, "Verificación numérica del Teorema 3.1 con la construcción del Apéndice A, sumando los coeficientes cuando $i\\equiv 0 \\pmod P$. El error del modelo lineal queda siempre bajo la cota, que crece con el horizonte.", "62%"),
    lambda: fig("fig03_semillas", 5, "Resultado de cada semilla (puntos) y su media (barra) para el MSE de $x_0$ y el MSE global del escenario sintético y de ETTh1.", "92%"),
    lambda: fig("fig07_falsacion_tau", 6, "Prueba de falsación con $\\tau=48$. (a) Error de $x_0$ por horizonte. (b) Ganancia de TSMixer sobre TMix-Only por horizonte, observada y teórica, para $\\tau=48$ y $\\tau=96$; la ganancia cae unos cinco horizontes antes de $\\tau$ en ambos casos."),
]


BODY = r"""
<div class="cab">UNIVERSIDAD NACIONAL DE INGENIERÍA<br>Facultad de Ciencias, Unidad de Posgrado<br>
Maestría en Ciencia de la Computación<br>MCC224 Optimización y Aprendizaje Profundo, trabajo final</div>

<h1>¿Cuándo ayuda mezclar variables?<br>Evaluación controlada del <i>feature-mixing</i> de TSMixer</h1>

<div class="autor">Henry Sánchez Alvarado (código 20256986G)<br>
Docente: Dra. Rocío Milagros Zorrilla Coz<br>Lima, 18 de diciembre de 2026</div>

<div class="resumen"><b>Resumen.</b> TSMixer (Chen et al., 2023) combina perceptrones multicapa que mezclan el eje temporal y el eje de las variables. Sus autores sostienen que la mezcla de variables no mejora los resultados en los benchmarks de largo plazo porque esos datos carecen de información cruzada, pero no lo prueban de forma controlada. Este trabajo aísla esa decisión de diseño comparando tres modelos anidados con el mismo presupuesto de ajuste y cinco semillas, en una serie sintética cuya dependencia entre variables tiene cotas teóricas exactas y en ETTh1. En el escenario sintético, la mezcla de variables reduce el error de la variable objetivo en un 71 %; en ETTh1, TSMixer y su variante sin mezcla son equivalentes dentro de ±1 %. Cinco pruebas adicionales muestran que la ganancia crece con la intensidad de la dependencia, desaparece donde la teoría lo predice y sigue a un diagnóstico de causalidad de Granger independiente de las redes, que no encuentra información cruzada aprovechable en ETTh1.</div>

<h2>1. Introducción y formulación del problema</h2>

<p>La predicción multivariada de series de tiempo a largo plazo consiste en estimar los próximos $T$ valores de $C$ variables a partir de una ventana de $L$ observaciones pasadas. Es un problema central en la planificación energética, el transporte y la gestión de la demanda. Zeng et al. (2023) mostraron que un modelo lineal que trata cada variable por separado supera a varios Transformers multivariados en los benchmarks habituales, lo que puso en duda el valor de modelar las relaciones entre variables. TSMixer responde a esa observación con tres contribuciones: un análisis de la capacidad de los modelos lineales para series periódicas (Teorema 3.1), una arquitectura formada solo por MLP que alterna la mezcla en el tiempo (<i>time-mixing</i>) y entre variables (<i>feature-mixing</i>), y una extensión que incorpora información auxiliar, evaluada en el conjunto de ventas minoristas M5.</p>

<p>Los resultados del artículo dejan una pregunta abierta. En la Tabla 3, TSMixer obtiene prácticamente el mismo error que TMix-Only, su variante sin <i>feature-mixing</i>, con una diferencia promedio de −0.66 %. Los autores lo atribuyen a que los benchmarks no contienen información cruzada útil (§5.1) y presentan M5 como contraejemplo, pero en M5 los modelos multivariados también reciben covariables que los univariados no ven. Este trabajo plantea, por tanto, la siguiente pregunta de investigación: <i>con la misma arquitectura temporal, el mismo presupuesto de ajuste y varias semillas, ¿el feature-mixing reduce el error de predicción solo cuando existe una dependencia real entre variables?</i></p>

<h2>2. Fundamentos matemáticos y metodológicos</h2>

<h3>2.1 Problema de aprendizaje y arquitectura</h3>

<p>Dada una ventana $X\in\mathbb{R}^{L\times C}$ y su continuación $Y\in\mathbb{R}^{T\times C}$, se busca $f_\theta$ que minimice el error cuadrático medio sobre $N$ ventanas de entrenamiento,
$$\underset{\theta}{\min}\ \frac{1}{N}\sum_{n=1}^{N} \frac{1}{TC}\|f_\theta(X^{(n)})-Y^{(n)}\|_F^2 ,$$
problema que se resuelve con Adam y parada temprana sobre un conjunto de validación. El modelo lineal temporal (Ec. 1) es $\hat Y = AX \oplus b$ con $A\in\mathbb{R}^{T\times L}$ compartida por todas las variables, de modo que nunca combina variables entre sí. TSMixer (Ecs. 4 a 8) apila $K$ bloques residuales con prenormalización. El <i>time-mixing</i> aplica a cada variable el mismo MLP sobre el eje temporal, $X\mapsto X+\mathrm{Drop}(\mathrm{ReLU}(W_t\,\mathrm{Norm}(X)))$, con $L^2+L$ parámetros; el <i>feature-mixing</i> aplica en cada instante un MLP de dos capas sobre el eje de las variables, $X\mapsto X+\mathrm{Drop}(W_2\,\mathrm{ReLU}(W_1\,\mathrm{Norm}(X)))$, con $2CH+C+H$ parámetros; y una proyección lineal final lleva la longitud de $L$ a $T$. Al alternar los ejes, el número de parámetros crece en $O(L+C)$ y no en $O(LC)$. El modelo usa además RevIN (Kim et al., 2022), que normaliza cada ventana por instancia y revierte la normalización en la salida.</p>

<h3>2.2 Componente central: el Teorema 3.1</h3>

<p>El teorema afirma que, si $x(t)=g(t)+f(t)$ con $g$ periódica de periodo $P$ y $f$ lipschitziana de constante $K$, existe un modelo lineal con $L\ge P+1$ tal que
$$|y_i-\hat y_i|\le K\,(i+\min(i,P)),\qquad i=1,\dots,T.$$
La demostración (Ap. A) toma $L=P+1$ y $\hat y_i=x_{(i \bmod P)+1}-x_1+x_{P+1}$. La diferencia $x_{P+1}-x_1$ cancela la componente periódica y estima la tendencia, y el primer término aporta la fase del ciclo; solo quedan dos incrementos de $f$, cada uno acotado por $K$ veces su distancia temporal. El resultado tiene cuatro límites. Es de existencia, por lo que no garantiza que Adam encuentre esa solución ni considera ruido. La cota crece linealmente con el horizonte y no mejora al aumentar $L$, de modo que no explica la ganancia empírica con ventanas más largas (Fig. 5 del artículo). Es univariado y no dice nada del <i>feature-mixing</i>. Y la matriz $A$ del Apéndice A es ambigua cuando $i\equiv 0 \pmod P$, porque $j=1$ recibe a la vez los coeficientes $1$ y $-1$; la demostración solo es válida si ambos se suman. Se verificó numéricamente esta interpretación con una señal periódica más una tendencia lipschitziana: el error queda siempre bajo la cota, con una razón máxima de 0.30 (Anexo B).</p>

<h3>2.3 Cotas para un escenario con dependencia conocida</h3>

<p>Como el teorema no cubre el caso multivariado, se construyó un escenario en el que el aporte de la información cruzada puede calcularse. Una variable líder sigue un AR(1), $x_1(t)=\rho\,x_1(t-1)+\eta_t$ con $\mathrm{Var}(x_1)=1$, y la variable objetivo la repite con retardo,
$$x_0(t)=\beta\,x_1(t-\tau)+0.5\sin(2\pi t/24)+\varepsilon_t,\qquad \varepsilon_t\sim\mathcal{N}(0,\sigma^2),$$
junto con cinco variables distractoras independientes ($\rho=0.95$, $\sigma=0.3$; en el escenario base $\beta=1$ y $\tau=96=T$). Para predecir $x_0(t+h)$ se necesita $x_1(t+h-\tau)$. Un predictor univariado solo conoce $x_1$ hasta $t-\tau$, y aun observándolo sin ruido su mejor predicción es $\rho^h x_1(t-\tau)$, de donde
$$\mathrm{MSE}_{\mathrm{uni}}(h)\ \ge\ \beta^2 s^2_{x_1}(1-\rho^{2h})+\sigma^2,\qquad \mathrm{MSE}_{\mathrm{multi}}(h)=\beta^2 s^2_{x_1}\big(1-\rho^{2\max(0,h-\tau)}\big)+\sigma^2 .$$
La diferencia entre ambas es la ganancia que puede obtener un modelo que mezcle variables: es nula si $\beta=0$ y se extingue para $h>\tau$. Se usa la varianza muestral $s^2_{x_1}$ del periodo de test (0.91), porque con la poblacional los modelos parecerían cruzar la cota en los horizontes largos por un efecto del muestreo. Linear y TMix-Only aplican el mismo operador a cada variable, de modo que no pueden bajar de la cota univariada; TSMixer sí puede hacerlo si aprende a trasladar $x_1$ hacia la salida de $x_0$.</p>

<p>El estudio involucra varios contenidos de MCC224: los MLP como aproximadores, las conexiones residuales (un bloque puede aprender la identidad y quedar inactivo), la normalización por lotes, el <i>dropout</i>, la optimización con Adam, la parada temprana y la relación entre capacidad, sesgo inductivo y generalización.</p>

<h2>3. Análisis crítico de la metodología del artículo</h2>

<p>El artículo evalúa siete benchmarks de largo plazo (ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity y Traffic) y M5 (Tabla 2), con particiones cronológicas estándar (12, 4 y 4 meses en ETT; 7:2:1 en el resto) y un único periodo de test por conjunto. Las métricas, MSE y MAE sobre datos estandarizados y WRMSSE en M5, son las convencionales, aunque no se interpretan en unidades físicas. El análisis identifica seis amenazas a la validez.</p>

<p><b>A1. Comparaciones no equitativas.</b> Según la Tabla 8, TSMixer se ajustó sobre 200 configuraciones por conjunto y horizonte (tasa de aprendizaje, bloques, <i>dropout</i> y tamaño oculto), mientras que FEDformer, Autoformer, Informer y PatchTST se copiaron de Nie et al. (2023), marcados con * en la Tabla 3, con un protocolo de ajuste que el artículo no describe. Tampoco se documenta la ventana con que se obtuvieron esos resultados, mientras que TSMixer usa $L=512$ (§5). Una parte de las mejoras reportadas, como el 24.5 % frente a FEDformer, puede deberse al presupuesto de ajuste y a la información de entrada, y no solo a la arquitectura.</p>

<p><b>A2. Ausencia de variabilidad en la Tabla 3.</b> Cada celda corresponde a una sola ejecución, sin desviación estándar ni pruebas estadísticas, y aun así el texto concluye que TSMixer está a la par de PatchTST y de TMix-Only (diferencias de −1.53 % y −0.66 %). En M5 los propios autores reportan desviaciones de 0.013 a 0.046 en WRMSSE (Tablas 4 y 5), del mismo orden que muchas diferencias de la Tabla 3, de modo que no es posible saber si estas superan el ruido de la optimización.</p>

<p><b>A3. Variable de confusión en el argumento de M5.</b> M5 tiene una variable objetivo y catorce variables históricas auxiliares (Tabla 2). En la Tabla 4, los modelos univariados predicen solo con las ventas, mientras que los multivariados también observan precios, eventos y calendario. La mejora de WRMSSE de 0.96 a 0.74 combina el efecto de la arquitectura con el de la información disponible, y el artículo no los separa. Esta amenaza motiva directamente el experimento de este trabajo, que aísla la arquitectura manteniendo constante la información.</p>

<p><b>A4 a A6. Reporte, ajuste y teoría.</b> La Tabla 5 reporta un WRMSSE de validación de 0.000 ± 0.000 en las ablaciones, valor imposible; en la Tabla 8 los tamaños ocultos elegidos para ETTh1 y ETTm2 (512 y 256) no pertenecen al espacio de búsqueda declarado, {8, 16, 32, 64}, y el Apéndice C.1 no documenta el protocolo de ETTh1, ETTh2 ni ETTm1. El <i>dropout</i> de 0.9, máximo de la grilla, se selecciona en todos los horizontes de ETTh1, ETTh2 y ETTm1, lo que sugiere un espacio de búsqueda insuficiente y una fuerte tendencia al sobreajuste. Por último, como se discutió en la sección 2.2, el Teorema 3.1 no justifica el componente que distingue a TSMixer.</p>

<h2>4. Diseño experimental</h2>

<p><b>Hipótesis.</b> H1: en el escenario sintético, TSMixer obtiene un MSE de $x_0$ menor que TMix-Only y Linear y se acerca al óptimo multivariado. H2: en ETTh1 no hay diferencia significativa entre TSMixer y TMix-Only. Para que la conclusión pueda refutarse se fijaron, antes de entrenar, cinco predicciones adicionales: la ganancia crece con $\beta$ y es nula con $\beta=0$ (P1); con $\tau=48$ la ganancia desaparece para $h>48$ siguiendo la cota (P2); un modelo lineal que observa todas las variables también capta la dependencia (P3); TSMixer y TMix-Only son equivalentes en ETTh1 (P4); y un diagnóstico independiente de las redes no encuentra información cruzada en ETTh1 (P5). La justificación matemática de H1, P1 y P2 son las cotas de la sección 2.3.</p>

<p><b>Variables y baselines.</b> La variable independiente es el modelo, con tres configuraciones anidadas: Linear (RevIN y proyección temporal), TMix-Only (más <i>time-mixing</i>) y TSMixer (más <i>feature-mixing</i>). TMix-Only es el baseline principal, porque difiere de TSMixer solo en el componente estudiado y agrega apenas un 4 % de parámetros; Linear es el baseline de referencia de Zeng et al. (2023). Las variables dependientes son el MSE y el MAE en test, global, por variable y por horizonte, el número de parámetros y el tiempo por época. Se mantienen constantes $L=336$, $T=96$, dos bloques, dimensión oculta 64, Adam, lotes de 32, un máximo de 100 épocas con paciencia 5, RevIN y la partición de 12, 4 y 4 meses (8640, 2880 y 2880 pasos), con normalización ajustada solo en entrenamiento. Linear-MV, una capa lineal densa de $L\cdot C$ entradas a $T\cdot C$ salidas, se usa únicamente como control en las extensiones, por lo que la comparación principal respeta el límite de tres configuraciones.</p>

<p><b>Protocolo y ajuste.</b> Para responder a A1, todos los modelos usan la misma grilla: tasa de aprendizaje en $\{10^{-3},10^{-4}\}$ y <i>dropout</i> en $\{0.1,0.5\}$ (Linear solo ajusta la tasa). La configuración se elige con la semilla 0 según el MSE de validación, sin usar el test, y se entrena después con las semillas 0 a 4, que cambian la inicialización, las máscaras de <i>dropout</i> y el orden de los minilotes. Los escenarios de las extensiones ($\beta\in\{0,0.25,0.5,0.75\}$ y $\tau=48$) comparten la semilla del generador y siguen el mismo protocolo.</p>

<p><b>Evaluación y presupuesto.</b> Se reportan media, desviación estándar e intervalos de confianza del 95 % sobre las semillas, pruebas <i>t</i> pareadas con corrección de Holm, el tamaño de efecto $d_z$ y, para P4, la prueba de equivalencia TOST con márgenes de ±1 % y ±2 %. P5 se evalúa con una prueba de Granger predictiva: una regresión ridge univariada se complementa con otra que explica sus residuos con las demás variables, ambas con penalización elegida en validación, y la ganancia $G=1-\mathrm{MSE}_{\mathrm{multi}}/\mathrm{MSE}_{\mathrm{uni}}$ en test se contrasta con la prueba de Diebold y Mariano (1995) con varianza de Newey y West. El experimento completo requirió 196 entrenamientos en CPU (16 núcleos, sin GPU), con 3.7 horas acumuladas de entrenamiento y cerca de una hora de tiempo real al ejecutar seis procesos en paralelo.</p>

<h2>5. Resultados y discusión</h2>

<p class="caption"><b>Tabla 1.</b> Resultados en test (media ± desviación estándar, cinco semillas; escala estandarizada).</p>
<table>
<thead><tr><th class="l">Conjunto</th><th class="l">Modelo</th><th>MSE</th><th>MAE</th><th>MSE de $x_0$</th><th>Parámetros</th><th>s/época</th></tr></thead>
<tbody>
<tr><td class="l">Sintético</td><td class="l">Linear</td><td>0.936 ± 0.000</td><td>0.773 ± 0.000</td><td>0.829 ± 0.001</td><td>32 366</td><td>0.9</td></tr>
<tr><td class="l"></td><td class="l">TMix-Only</td><td>0.941 ± 0.001</td><td>0.774 ± 0.000</td><td>0.828 ± 0.003</td><td>268 238</td><td>2.6</td></tr>
<tr><td class="l"></td><td class="l">TSMixer</td><td><b>0.851 ± 0.002</b></td><td><b>0.724 ± 0.001</b></td><td><b>0.240 ± 0.006</b></td><td>279 580</td><td>9.1</td></tr>
<tr><td class="l">ETTh1</td><td class="l">Linear</td><td>0.380 ± 0.002</td><td>0.400 ± 0.001</td><td></td><td>32 366</td><td>1.1</td></tr>
<tr><td class="l"></td><td class="l">TMix-Only</td><td>0.378 ± 0.003</td><td>0.401 ± 0.002</td><td></td><td>268 238</td><td>2.9</td></tr>
<tr><td class="l"></td><td class="l">TSMixer</td><td>0.378 ± 0.002</td><td>0.403 ± 0.001</td><td></td><td>279 580</td><td>8.1</td></tr>
</tbody></table>

<p><b>Resultados medidos.</b> En el escenario sintético, TSMixer reduce el MSE de $x_0$ de 0.828 a 0.240, es decir, un 71 % respecto de TMix-Only (IC 95 % de la diferencia: −0.587 ± 0.010; $p_{\mathrm{Holm}}<10^{-6}$; $d_z=-75$; cinco de cinco semillas), mientras que Linear y TMix-Only son indistinguibles ($p_{\mathrm{Holm}}=0.36$). La cota univariada promedio es 0.764 y el óptimo multivariado 0.075, de modo que TSMixer obtiene el 78 % de la mejora alcanzable desde TMix-Only. La Figura 1 muestra que los modelos univariados nunca cruzan la cota y reproducen su forma $1-\rho^{2h}$, lo que valida la implementación, y que TSMixer queda bajo ella desde $h=3$. En el MSE global la reducción es solo del 9 %, porque la ganancia se concentra en $x_0$; en la variable líder TSMixer es incluso algo peor que Linear. En ETTh1, las diferencias de MSE son menores al 1 % y no significativas ($p_{\mathrm{Holm}}\ge 0.71$), de acuerdo con la Tabla 3 del artículo; nuestros valores (0.378) son algo peores que los publicados (0.361 a 0.368) por la grilla reducida y la arquitectura fija. H1 y H2 se confirman. El beneficio tiene un costo: TSMixer requiere entre 8 y 10 veces más tiempo por época que Linear, y el <i>feature-mixing</i> multiplica ese tiempo por 2.8 a 3.5 con solo un 4 % más de parámetros, porque el MLP de variables se aplica en cada uno de los 336 pasos.</p>

[[FIG1]]

<p class="caption"><b>Tabla 2.</b> Pruebas adicionales planteadas antes de conocer sus resultados.</p>
<table>
<thead><tr><th class="l">Prueba</th><th class="l">Resultado</th></tr></thead>
<tbody>
<tr><td class="l">P1. Dosis y respuesta</td><td class="l">Reducción del MSE de $x_0$ de TSMixer frente a TMix-Only: 0.2 % (n. s.), 17 %, 51 %, 65 % y 71 % para $\beta$ = 0, 0.25, 0.5, 0.75 y 1.</td></tr>
<tr><td class="l">P2. Falsación, $\tau=48$</td><td class="l">Reducción del 55 % para $h\le 48$ y del 4 % para $h>48$, con la forma de la cota.</td></tr>
<tr><td class="l">P3. Control Linear-MV</td><td class="l">−66 % en $x_0$ frente a Linear, pero 18 % peor que TSMixer en $x_0$ y 23 % peor en ETTh1.</td></tr>
<tr><td class="l">P4. Equivalencia (TOST)</td><td class="l">TSMixer y TMix-Only equivalentes dentro de ±1 % en MSE (IC 90 %: −0.28 % a +0.51 %) y MAE; $p=0.004$.</td></tr>
<tr><td class="l">P5. Granger predictiva</td><td class="l">ETTh1: $G$ entre −2.2 % y +0.6 %, ninguna significativa ($p\ge 0.12$). Sintético, $x_0$: $G$ = 84 % con $\beta=1$.</td></tr>
</tbody></table>

<p>Las cinco predicciones se cumplen (Tabla 2). Con $\beta=0$, el <i>feature-mixing</i> no aporta nada ($p_{\mathrm{Holm}}=0.087$), y a partir de $\beta=0.25$ la ganancia es significativa en todas las semillas y sigue casi linealmente a la ganancia teórica, de la que obtiene entre el 48 % y el 85 % (Figura 2). Con $\tau=48$, la ganancia se extingue precisamente después de $h=48$; el mismo experimento muestra que, tanto con $\tau=96$ como con $\tau=48$, la ganancia empieza a caer unos cinco horizontes antes de $\tau$, lo que explica el leve repunte del error de TSMixer en los últimos horizontes de la Figura 1 (Anexo B). Linear-MV demuestra que observar todas las variables basta para captar la dependencia, pero con 1.58 millones de parámetros sobreajusta: es un 19 % peor que Linear con $\beta=0$ y un 23 % peor en ETTh1. La prueba TOST convierte el resultado nulo de ETTh1 en una equivalencia, y el diagnóstico de Granger confirma que ETTh1 no tiene información cruzada aprovechable con este horizonte: en cuatro de sus siete variables, incluida OT, la validación elige no usar las demás. En todos los escenarios, la ganancia de TSMixer ordena los casos igual que $G$ (Figura 3).</p>

[[FIG2]]

[[FIG3]]

<p><b>Garantías teóricas.</b> Las cotas de la sección 2.3 se derivan del proceso generador y predicen dónde y cuánto puede ganar un modelo multivariado; la evidencia empírica sigue esa predicción en los seis escenarios, incluido el corte en $h=\tau$. El Teorema 3.1, en cambio, solo garantiza la existencia de un buen predictor lineal univariado: no asegura que la optimización lo encuentre ni se pronuncia sobre la mezcla de variables. También se comprobó que una garantía poblacional no se traslada sin más a un único periodo de test finito, ya que la cota con $\mathrm{Var}(x_1)=1$ era cruzada en los horizontes largos.</p>

<p><b>Interpretaciones.</b> La ausencia de mejora en ETTh1 no se debe a que el <i>feature-mixing</i> sea ineficaz: el mismo código y protocolo aprovechan la información cruzada cuando existe y en proporción a ella, y un diagnóstico independiente confirma que ETTh1 no la contiene. Esto respalda la explicación del artículo (§5.1) con evidencia controlada que el propio artículo no aporta. La estructura factorizada de TSMixer actúa como sesgo inductivo y regularizador: permite aprovechar la dependencia con 280 mil parámetros y un costo pequeño en las variables sin señal, mientras que el modelo lineal denso paga un costo alto, lo que concuerda con el argumento de eficiencia de la §4 del artículo y con el sobreajuste multivariado descrito por Zeng et al. (2023). Que TSMixer no alcance el óptimo podría deberse a que la proyección temporal compartida obliga a trasladar el retardo de forma indirecta; esta hipótesis no se probó.</p>

<h2>6. Conclusiones y limitaciones</h2>

<p>El <i>feature-mixing</i> de TSMixer aprovecha la información cruzada cuando existe y solo en ese caso: su ganancia crece con la intensidad de la dependencia, desaparece cuando no hay dependencia o cuando el horizonte supera el retardo, y en los escenarios con dependencia supera la cota que limita a cualquier predictor univariado. En ETTh1 no aporta porque los datos no contienen información cruzada aprovechable, lo que se midió de forma independiente de las redes; así se reproduce el patrón de la Tabla 3 del artículo con variabilidad entre semillas, un presupuesto de ajuste equitativo y una explicación respaldada por datos. Un resultado nulo en benchmarks como ETT no permite, por tanto, concluir que un mecanismo multivariado sea inútil. La arquitectura también importa, pues un modelo lineal con acceso a todas las variables capta la dependencia pero sobreajusta, y el beneficio de TSMixer tiene un costo computacional de 8 a 10 veces el del modelo lineal.</p>

<p>El estudio tiene limitaciones. Usa un solo horizonte y una sola ventana ($T=96$, $L=336$) y un único conjunto real. La variabilidad medida es solo de optimización, porque el periodo de test es único. El escenario sintético contiene una dependencia lineal con retardo fijo, y el diagnóstico de Granger es lineal, aunque TSMixer, que no lo es, tampoco encuentra información cruzada en ETTh1. La grilla de ajuste es reducida y la arquitectura está fija. Por último, la semilla 0 se usa tanto para seleccionar hiperparámetros como en la evaluación final; el sesgo es pequeño porque la selección se hace en validación, pero un diseño más estricto usaría semillas distintas.</p>

<p><b>Declaración de uso de inteligencia artificial.</b> Se utilizó un asistente de inteligencia artificial (Claude, de Anthropic) como apoyo para estructurar el código, generar las figuras y revisar la redacción, como permite la sección 5 de las bases. El autor verificó la formulación matemática, el diseño experimental, el código y los resultados, y es responsable de su contenido.</p>

<div class="salto refs">
<h2>Referencias</h2>
<p>Chen, S.-A., Li, C.-L., Yoder, N. C., Arık, S. Ö. y Pfister, T. (2023). TSMixer: An all-MLP architecture for time series forecasting. <i>Transactions on Machine Learning Research</i>. arXiv:2303.06053.</p>
<p>Diebold, F. X. y Mariano, R. S. (1995). Comparing predictive accuracy. <i>Journal of Business &amp; Economic Statistics</i>, 13(3), 253-263.</p>
<p>Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. <i>Econometrica</i>, 37(3), 424-438.</p>
<p>Holm, S. (1979). A simple sequentially rejective multiple test procedure. <i>Scandinavian Journal of Statistics</i>, 6(2), 65-70.</p>
<p>Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H. y Choo, J. (2022). Reversible instance normalization for accurate time-series forecasting against distribution shift. <i>International Conference on Learning Representations</i>.</p>
<p>Kingma, D. P. y Ba, J. (2015). Adam: A method for stochastic optimization. <i>International Conference on Learning Representations</i>.</p>
<p>Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. <i>Social Psychological and Personality Science</i>, 8(4), 355-362.</p>
<p>Newey, W. K. y West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. <i>Econometrica</i>, 55(3), 703-708.</p>
<p>Nie, Y., Nguyen, N. H., Sinthong, P. y Kalagnanam, J. (2023). A time series is worth 64 words: Long-term forecasting with transformers. <i>International Conference on Learning Representations</i>.</p>
<p>Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. <i>Journal of Pharmacokinetics and Biopharmaceutics</i>, 15(6), 657-680.</p>
<p>Zeng, A., Chen, M., Zhang, L. y Xu, Q. (2023). Are transformers effective for time series forecasting? <i>AAAI Conference on Artificial Intelligence</i>.</p>
<p>Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H. y Zhang, W. (2021). Informer: Beyond efficient transformer for long sequence time-series forecasting. <i>AAAI Conference on Artificial Intelligence</i>.</p>
</div>

<div class="salto">
<h2>Anexo A. Reproducibilidad</h2>
<p>El código fuente está disponible en el repositorio <i>https://github.com/hsancheza90-art/tsmixer-mcc224</i>, cuyo documento principal es el notebook <code>notebooks/TSMixer_feature_mixing.ipynb</code>. El archivo <code>README.md</code> describe la instalación y la ejecución; el experimento completo también puede lanzarse con <code>python scripts/run_experiments.py --extensions</code>. Todas las corridas usan semillas fijas y algoritmos deterministas de PyTorch, y una reejecución desde cero reprodujo exactamente las métricas de las 44 corridas principales. Cada corrida se guarda en <code>results/runs/</code> con su configuración, métricas, curvas de entrenamiento y error por horizonte.</p>

<p class="caption"><b>Tabla A1.</b> Entorno computacional e hiperparámetros seleccionados en validación (semilla 0).</p>
<table>
<thead><tr><th class="l">Elemento</th><th class="l">Valor</th></tr></thead>
<tbody>
<tr><td class="l">Entorno</td><td class="l">Python 3.11.9, PyTorch 2.15.0 (CPU), NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1; Windows 11, 16 núcleos lógicos, sin GPU</td></tr>
<tr><td class="l">Fijos</td><td class="l">$L=336$, $T=96$, 2 bloques, dimensión oculta 64, Adam, lote 32, hasta 100 épocas, paciencia 5, RevIN</td></tr>
<tr><td class="l">Semillas</td><td class="l">Generador sintético: 2026. Entrenamiento: 0 (ajuste) y 0 a 4 (evaluación)</td></tr>
<tr><td class="l">Sintético, $\beta=1$</td><td class="l">Linear: tasa $10^{-4}$. TMix-Only: $10^{-4}$, <i>dropout</i> 0.5. TSMixer: $10^{-3}$, <i>dropout</i> 0.5</td></tr>
<tr><td class="l">ETTh1</td><td class="l">Linear: tasa $10^{-3}$. TMix-Only y TSMixer: $10^{-4}$, <i>dropout</i> 0.5. Linear-MV: $10^{-4}$</td></tr>
<tr><td class="l">Extensiones</td><td class="l">Tasa $10^{-4}$ y <i>dropout</i> 0.5 en todos los casos, salvo TSMixer con $\beta\ge 0.5$ y con $\tau=48$ (tasa $10^{-3}$)</td></tr>
</tbody></table>

<h2>Anexo B. Figuras complementarias</h2>
[[FIG4]]
[[FIG5]]
[[FIG6]]
</div>
"""


def render_body() -> str:
    out = BODY
    for i, f in enumerate(FIGS, 1):
        out = out.replace(f"[[FIG{i}]]", f())
    return out


def find_browser() -> str:
    for c in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              shutil.which("chrome"), shutil.which("chromium"), shutil.which("google-chrome")]:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No se encontró Chrome ni Edge para imprimir el PDF.")


def main() -> None:
    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Informe final MCC224: feature-mixing de TSMixer</title><style>{CSS}</style></head>
<body>{math(render_body())}</body></html>"""
    HTML.write_text(html, encoding="utf-8")
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={PDF}", HTML.as_uri()],
                   check=True, capture_output=True)
    print("PDF generado en", PDF)


if __name__ == "__main__":
    main()
