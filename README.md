# Verificación numérica del Sistema Oldani–Möbius

Este repositorio contiene el código que acompaña al paper *"Curvatura gaussiana y la distribución de los gaps de primos: identidades exactas, escalado adaptativo y análisis espectral"* (Pedro Luca Oldani, UCEL, Rosario). Su función es doble. Por un lado, reproduce todos los datos numéricos que aparecen en las Tablas 1 y 2 del paper. Por otro, verifica computacionalmente los resultados centrales del trabajo a precisión de máquina, hasta el nivel que el cómputo en doble precisión permite.

La idea de fondo es que los teoremas del paper no son afirmaciones que el lector deba aceptar por confianza, sino predicciones empíricas verificables. Cuando uno enuncia que cierta identidad algebraica es exacta, eso significa que un programa que la chequee debe devolver un error relativo del orden de la precisión de máquina, es decir, alrededor de $10^{-14}$ o menor. Cuando uno enuncia que cierta función es monótona en un intervalo, eso significa que un cálculo en una grilla suficientemente fina debe confirmarlo sin excepciones. Este código convierte cada enunciado del paper en un test concreto y reproducible.

## Estructura del repositorio

El paquete está organizado en siete archivos Python, cada uno aislando un objeto matemático específico del paper. Los primeros seis archivos son módulos que pueden ejecutarse de forma independiente, cada uno verificando una parte del trabajo; el séptimo es un integrador que los ejecuta todos en secuencia.

El archivo `phi_curvatura.py` implementa los objetos analíticos básicos: el núcleo gaussiano $\varphi_\sigma$ con su segunda derivada $\varphi_\sigma''$, y la curvatura canónica truncada $C_\sigma^X(t)$ que es el ladrillo fundamental del sistema. Una sutileza importante, que llevó tiempo identificar correctamente en versiones tempranas del proyecto, es que $C_\sigma^X$ se construye sumando $-\varphi_\sigma''(t-p)$ sobre todos los primos hasta $X$, no simplemente evaluando $-\varphi_\sigma''$ en una distancia entre dos primos. Esa distinción importa porque las dos cantidades difieren en órdenes de magnitud y producen matrices distintas.

El archivo `matriz_oldani_mobius.py` construye la matriz $M_X(\sigma)$ propiamente dicha y verifica la identidad algebraica exacta del Teorema 3.2:
$$\|M_X(\sigma)\|_F^2 = \sum_{d \ge 0} N_d(X) \cdot C_\sigma^X(d)^2.$$
Esta identidad relaciona dos cantidades que a primera vista parecen no tener nada que ver: la norma de Frobenius de la matriz (suma de cuadrados de entradas) y una suma pesada sobre los gaps entre primos. El test compara ambos lados numéricamente y debe devolver error relativo a nivel de precisión de máquina.

El archivo `energia_bulk.py` calcula la energía bulk $\sigma_{\mathrm{bulk}}^2(X, c) = \|M_X(\sigma)\|_F^2 / N$ para diversos valores de $X$ y reproduce la Tabla 2. El interés está en confirmar que esta cantidad permanece acotada cuando $X$ crece, como predice el Teorema 4.13.

El archivo `monotonia_F.py` es el más sustantivo del paquete. Implementa el argumento asistido por computadora del Teorema 4.11, que demuestra que $F(\sigma) = \sigma^3 |H(\sigma)|$ es estrictamente creciente en el intervalo $[4, 50]$. Para ello calcula $L(\sigma) = 3 + \sigma H'(\sigma)/H(\sigma)$ sobre una grilla uniforme de paso $0.01$ usando primos hasta $300$, verifica que sea positivo en toda la grilla, y confirma la cota de Lipschitz $|L'| \le 0.44$ necesaria para extender la verificación entre puntos de la grilla. Este script reproduce la Tabla 1 del paper.

El archivo `convergencia_HS.py` verifica que la sucesión de matrices $T_X$ converge al operador límite $\widetilde{M}_\infty$ en norma de Hilbert–Schmidt, con la tasa $O(\log\log X / \log^5 X)$ predicha por el Teorema 6.4. La comparación se hace contra el operador continuo cuya norma se obtiene por cuadratura de la integral doble del núcleo.

El archivo `verificacion_gap_analitico.py` confirma numéricamente la identidad elemental $G(v) = -v\,e^{-v^2/2}$ que es la fuente de la cancelación aritmética del sistema, calcula por cuadratura adaptativa los valores de $I_H$, $I_{Q,\sigma}$ y $K$, y verifica la desigualdad de cierre $|I_{Q,\sigma}| < 3|I_H|$ del Teorema 7.1. Este script es importante porque el Teorema 7.1 está formulado en el paper como una verificación numérica explícita (igual que el Teorema 4.11), así que su demostración depende directamente de que este código corra correctamente.

Finalmente, `verify_oldani_mobius.py` es el script integrador que ejecuta toda la batería en un solo paso. Es la forma recomendada de auditar el trabajo: una sola invocación reproduce las dos tablas del paper y confirma todos los teoremas centrales.

## Requisitos

El código se apoya en bibliotecas Python estándar de cómputo científico. Los requisitos mínimos son `numpy` y `scipy`. La biblioteca `matplotlib` es opcional y se usa solamente para generar las figuras; si no está instalada, los scripts ejecutan todas las verificaciones numéricas y simplemente omiten la salida gráfica. La biblioteca `primesieve` también es opcional: si está disponible, se usa para acelerar la generación de primos hasta $X$ grande; en su ausencia se utiliza una criba de Eratóstenes interna que funciona perfectamente para los valores de $X$ que el paper considera.

Para instalar las dependencias en cualquier entorno Python moderno basta con

```
pip install -r requirements.txt
```

## Ejecución

La forma más rápida de auditar el trabajo es ejecutar el script integrador con un valor moderado de `X_max`:

```
python verify_oldani_mobius.py 5000
```

Este comando reproduce las verificaciones de los seis bloques en aproximadamente dos minutos en hardware estándar. El argumento `X_max` controla el tamaño máximo de los primos considerados en los tests más pesados (construcción de matriz, energía bulk, convergencia HS); para verificaciones a mayor profundidad puede pasarse `X_max=100000`, lo cual extiende el tiempo de ejecución a unos veinte o treinta minutos.

Alternativamente, cada script puede ejecutarse de forma independiente para auditar un teorema específico. Por ejemplo, para verificar exclusivamente la identidad algebraica del Teorema 3.2:

```
python matriz_oldani_mobius.py
```

## Precisión y limitaciones

Todos los cálculos se efectúan en aritmética de doble precisión IEEE 754, que en este problema produce errores relativos del orden de $10^{-14}$ a $10^{-16}$. Las cotas de truncación que se usan en la demostración asistida por computadora del Teorema 4.11 (del orden de $5 \times 10^{-10}$) son confortablemente mayores que la precisión de máquina, así que la verificación de la monotonía es estable.

Para los lectores que quieran sensibilidad mayor a la doble precisión, los scripts pueden adaptarse a la biblioteca `mpmath` (precisión arbitraria) con cambios menores en las funciones de bajo nivel. Esto no es necesario para verificar los teoremas del paper.

## Cómo citar

Este código se publica como complemento del paper *Curvatura gaussiana y la distribución de los gaps de primos: identidades exactas, escalado adaptativo y análisis espectral*, de Pedro Luca Oldani (UCEL, Rosario, Argentina). El repositorio está registrado en Zenodo bajo el DOI `10.5281/zenodo.19319085`.

Si este código resulta útil para investigación, se agradece la cita correspondiente al paper junto con el DOI del repositorio.

## Licencia

El código se publica bajo licencia MIT (ver el archivo `LICENSE`). El paper que acompaña este código tiene sus propios términos de uso académico estándar.
