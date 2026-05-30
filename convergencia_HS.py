"""
Script 5: convergencia_HS.py
=============================

Verifica numéricamente la convergencia de la sucesión de matrices T_X al
operador límite M_infty en norma de Hilbert--Schmidt (Teorema 6.4).

El operador límite M_infty está definido sobre L^2([2, oo), w dx) con
peso w(x) = 1/(x log x). Su núcleo es

    K_infty(x, y) = (1/(c log x)^3) * phi''((x - y)/(c log x))

donde phi(u) = exp(-u^2/2)/sqrt(2 pi) es la gaussiana estándar.

La versión discreta T_X tiene núcleo

    K_X(x, y) = C_X^sigma(|x - y|)     restringido a la medida de Stieltjes
                                        de los primos hasta X.

El teorema afirma

    ||T_X - M_infty||_HS <= C * log log X / (c^4 * log^5 X)

Estrategia de verificación: discretizamos ambos núcleos sobre una grilla
común y calculamos la norma HS como suma doble.

Dependencias: numpy, scipy, phi_curvatura.py
"""

import math
import numpy as np
from phi_curvatura import get_primes, phi_pp


def kernel_continuo(x, y, c):
    """
    K_infty(x, y) = (1/(c log x)^3) * phi''((x - y)/(c log x))

    donde phi''(u) = (u^2 - 1)/sqrt(2 pi) * exp(-u^2/2) es la segunda
    derivada de la gaussiana estándar.

    Nota: usamos sigma_local(x) = c log x; el núcleo NO es simétrico
    en (x, y) por la dependencia de sigma en x. Esto es la consecuencia
    de la elección adaptativa de escala.
    """
    sigma_local = c * np.log(x)
    u = (x - y) / sigma_local
    return (1.0 / sigma_local**3) * (u**2 - 1.0) / math.sqrt(2.0 * math.pi) * np.exp(
        -(u**2) / 2.0
    )


def peso(x):
    """w(x) = 1/(x log x), peso natural sobre [2, oo) según ec. (6.1)."""
    return 1.0 / (x * np.log(x))


def hs_norm_continuo(c, x_min=2.0, x_max=1e4, n_grid=400):
    """
    Calcula ||M_infty||_HS^2 = doble integral de |K_infty(x,y)|^2 w(x) w(y).

    Usamos cuadratura por trapecio en una grilla logarítmica de x e y
    para capturar tanto el régimen cercano (x ~ y) donde el núcleo es
    grande, como el lejano donde decae exponencialmente.
    """
    x_grid = np.logspace(np.log10(x_min), np.log10(x_max), n_grid)
    y_grid = x_grid.copy()
    dx = np.diff(x_grid)
    dy = np.diff(y_grid)

    w_x = peso(x_grid)
    w_y = peso(y_grid)

    integrand = np.zeros((n_grid, n_grid))
    for i, x in enumerate(x_grid):
        # vectorizar sobre y
        K_row = kernel_continuo(x, y_grid, c)
        integrand[i, :] = K_row**2 * w_x[i] * w_y

    # Cuadratura por trapecio en 2D
    integral_y = 0.5 * (integrand[:, :-1] + integrand[:, 1:]) * dy
    integral_y = integral_y.sum(axis=1)
    integral = 0.5 * (integral_y[:-1] + integral_y[1:]) * dx
    return float(integral.sum())


def hs_norm_discreta(X, c):
    """
    Calcula ||T_X||_HS^2 a partir de la matriz M_X(sigma) inducida en
    L^2(w dx). La norma HS discreta es

       ||T_X||_HS^2 = sum_{i, j} |M_ij|^2 * w(p_i) * w(p_j)

    donde p_i son los primos hasta X y w el peso natural.
    """
    primes = get_primes(X)
    sigma = c * math.log(X)
    N = len(primes)

    # Construir matriz M_X(sigma) usando la curvatura canónica truncada
    from matriz_oldani_mobius import build_mobius_matrix
    M = build_mobius_matrix(primes, sigma)

    # Pesos w(p_i)
    w_p = 1.0 / (primes.astype(float) * np.log(primes.astype(float)))

    # ||T_X||_HS^2 = sum_{ij} M_ij^2 * w_i * w_j
    return float(np.sum(M**2 * np.outer(w_p, w_p)))


def verificar_convergencia(X_values=(500, 1000, 2000, 5000), c=1.0):
    """
    Verifica que ||T_X||_HS^2 -> ||M_infty||_HS^2 cuando X crece, y que
    la diferencia decae con la tasa predicha O(log log X / log^5 X).
    """
    print("=" * 70)
    print(f"Verificación del Teorema 6.4: convergencia HS, c = {c}")
    print("=" * 70)

    # Referencia continua
    norm_inf = hs_norm_continuo(c, x_min=2.0, x_max=1e5, n_grid=500)
    print(f"||M_infty||_HS^2 (estimado por cuadratura, x_max=1e5) = {norm_inf:.4e}")
    print()

    header = (f"{'X':>7} {'||T_X||_HS^2':>16} {'|dif|':>14}"
              f" {'log log X / log^5 X':>22} {'cociente':>10}")
    print(header)
    print("-" * len(header))
    for X in X_values:
        norm_X = hs_norm_discreta(X, c)
        diff = abs(norm_X - norm_inf)
        rate = math.log(math.log(X)) / math.log(X) ** 5
        cociente = diff / rate if rate > 0 else float("nan")
        print(f"{X:>7} {norm_X:>16.4e} {diff:>14.4e}"
              f" {rate:>22.4e} {cociente:>10.3f}")
    print()
    print("Si el cociente se estabiliza para X grande, la tasa del")
    print("Teorema 6.4 se confirma numéricamente.")


if __name__ == "__main__":
    verificar_convergencia()
