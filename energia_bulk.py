"""
Script 3: energia_bulk.py
==========================

Calcula la energía bulk sigma^2_bulk(X, c) y reproduce la tabla del
Teorema 4.13 (cota incondicional). La energía bulk es el promedio del
cuadrado de los autovalores de M_X(sigma):

    sigma^2_bulk(X, c) = ||M_X(sigma)||_F^2 / N     con sigma = c * log(X)

El teorema principal afirma que sigma^2_bulk(X, c) = O(1) cuando X -> oo.
La verificación numérica para X en {100, 500, 1000, 2000, 5000}
confirma que los valores observados permanecen acotados (e incluso
decrecen suavemente).

Dependencias: numpy, phi_curvatura.py, matriz_oldani_mobius.py
"""

import math
import numpy as np
from phi_curvatura import get_primes
from matriz_oldani_mobius import frobenius_via_gaps


def sigma_bulk_sq(X, c=1.0):
    """
    Calcula sigma^2_bulk(X, c) = ||M_X(c log X)||_F^2 / N usando la
    identidad eficiente del Teorema 3.2 (suma por gaps).

    Parámetros
    ----------
    X : int
        Cota superior para los primos.
    c : float
        Constante de escalado adaptativo. sigma = c * log(X).

    Devuelve
    --------
    sigma : float
        Valor del parámetro de escala c * log(X).
    bulk : float
        Valor de sigma^2_bulk(X, c).
    """
    primes = get_primes(X)
    N = len(primes)
    sigma = c * math.log(X)
    frob_sq = frobenius_via_gaps(primes, sigma)
    return sigma, frob_sq / N


def tabla_energia_bulk(X_values=(100, 500, 1000, 2000, 5000), c=1.0):
    """
    Reproduce la tabla 2 del trabajo: sigma^2_bulk como función de X,
    junto con el cociente respecto a la cota teórica log log X / log^5 X.
    """
    print("=" * 75)
    print(f"Tabla de energía bulk (Teorema 4.13), c = {c}")
    print("=" * 75)
    header = (f"{'X':>7} {'N':>6} {'sigma':>9} {'sigma2_bulk':>14}"
              f" {'log log X/log^5 X':>20} {'cociente':>10}")
    print(header)
    print("-" * len(header))
    for X in X_values:
        sigma, bulk = sigma_bulk_sq(X, c)
        log_log_X = math.log(math.log(X))
        log5_X = math.log(X) ** 5
        ref = log_log_X / log5_X
        cociente = bulk / ref if ref > 0 else float("nan")
        N = len(get_primes(X))
        print(f"{X:>7} {N:>6} {sigma:>9.4f} {bulk:>14.6e}"
              f" {ref:>20.6e} {cociente:>10.3f}")


def plot_bulk_vs_X(c_values=(0.5, 1.0, 1.5)):
    """
    Genera la figura 7 del trabajo: log-log de sigma^2_bulk vs. X para
    varios valores de c, confirmando la acotación.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no disponible; omitiendo figura.")
        return

    X_values = [100, 200, 500, 1000, 2000, 5000]
    plt.figure(figsize=(8, 5))
    for c in c_values:
        bulks = []
        for X in X_values:
            _, b = sigma_bulk_sq(X, c)
            bulks.append(b)
        plt.semilogx(X_values, bulks, marker="o", label=f"c = {c}")
    plt.xlabel("X")
    plt.ylabel(r"$\sigma^2_{\mathrm{bulk}}(X, c)$")
    plt.title("Energía bulk como función de X (escala semilog)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("fig_energia_bulk.pdf")
    plt.close()
    print("Figura guardada: fig_energia_bulk.pdf")


if __name__ == "__main__":
    tabla_energia_bulk()
    print()
    plot_bulk_vs_X()
