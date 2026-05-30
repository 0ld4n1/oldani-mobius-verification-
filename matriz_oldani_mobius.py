"""
Script 2: matriz_oldani_mobius.py
==================================

Construye la matriz de Oldani--Möbius M_X(sigma) y verifica numéricamente
la identidad algebraica del Teorema 3.2:

    ||M_X(sigma)||_F^2 = sum_d N_d(X) * C_X^sigma(d)^2

El test compara ambos lados de la identidad. La diferencia relativa debe
estar al nivel de la precisión de máquina (~1e-14) para todos los X
probados.

También verifica la indefinición de M_X(sigma) calculando los autovalores
extremos para X en {50, 100, 500, 1000} con sigma = log(X), reproduciendo
la tabla de la Proposición 3.4.

Dependencias: numpy, phi_curvatura.py
"""

import math
import numpy as np
from phi_curvatura import get_primes, phi_pp, C_X_sigma


# ─────────────────────────────────────────────────────────────────────────────
# Construcción eficiente de la matriz M_X(sigma)
# ─────────────────────────────────────────────────────────────────────────────


def build_mobius_matrix(primes, sigma):
    """
    Construye la matriz N x N con entradas M_ij = C_X^sigma(|p_i - p_j|).

    Esta es la definición CORRECTA: cada entrada se obtiene evaluando la
    curvatura canónica truncada (que ya suma sobre todos los primos) en
    la distancia |p_i - p_j|. NO confundir con la implementación incorrecta
    que sólo evalúa -phi''_sigma(|p_i - p_j|), que mide un objeto distinto.

    Parámetros
    ----------
    primes : array de enteros
        Lista de primos hasta X.
    sigma : float
        Ancho del núcleo gaussiano.

    Devuelve
    --------
    M : ndarray (N, N)
        La matriz de Oldani--Möbius.
    """
    N = len(primes)
    M = np.zeros((N, N), dtype=float)

    # Pre-cómputo: el valor de C_X^sigma sólo depende de la distancia |p_i - p_j|.
    # Calculamos C_X^sigma para todas las distancias únicas que aparezcan.
    diffs = np.abs(primes[:, None] - primes[None, :])
    unique_d = np.unique(diffs)
    c_cache = {}
    for d in unique_d:
        c_cache[int(d)] = float(C_X_sigma(float(d), primes, sigma)[0])

    # Llenar la matriz
    for i in range(N):
        for j in range(N):
            M[i, j] = c_cache[int(diffs[i, j])]
    return M


def gap_multiplicities(primes, X):
    """
    Calcula N_d(X) = #{(i, j) : |p_i - p_j| = d}, contando pares ordenados
    con i, j en {1,...,N}. Por convención N_0(X) = N (los pares (i, i)).

    Devuelve
    --------
    N_d : dict
        Diccionario d -> N_d(X) para todos los d que aparezcan.
    """
    diffs = np.abs(primes[:, None] - primes[None, :])
    unique_d, counts = np.unique(diffs, return_counts=True)
    return dict(zip(map(int, unique_d), map(int, counts)))


def frobenius_via_gaps(primes, sigma):
    """
    Calcula ||M_X(sigma)||_F^2 usando la identidad del Teorema 3.2:

        ||M_X(sigma)||_F^2 = sum_d N_d(X) * C_X^sigma(d)^2

    Esta versión es MUCHO más eficiente que construir la matriz completa
    cuando se quiere sólo la norma.
    """
    X = int(primes[-1])
    N_d = gap_multiplicities(primes, X)
    total = 0.0
    for d, count in N_d.items():
        c_val = float(C_X_sigma(float(d), primes, sigma)[0])
        total += count * c_val**2
    return total


# ─────────────────────────────────────────────────────────────────────────────
# Verificación del Teorema 3.2 (identidad algebraica exacta)
# ─────────────────────────────────────────────────────────────────────────────


def verify_theorem_32(X_values=(100, 200, 500, 1000)):
    """
    Verifica la identidad ||M_X(sigma)||_F^2 = sum_d N_d(X) C_X^sigma(d)^2
    para una lista de X usando sigma = log(X).
    """
    print("=" * 65)
    print("Verificación del Teorema 3.2 (identidad algebraica exacta)")
    print("=" * 65)
    print(f"{'X':>6} {'N':>5} {'sigma':>8} {'||M||_F^2 (directo)':>22}"
          f" {'sum_d N_d C^2':>18} {'err rel':>10}")
    for X in X_values:
        primes = get_primes(X)
        sigma = math.log(X)
        # Lado izquierdo: norma directa
        M = build_mobius_matrix(primes, sigma)
        lhs = float(np.sum(M**2))
        # Lado derecho: suma por gaps
        rhs = frobenius_via_gaps(primes, sigma)
        rel = abs(lhs - rhs) / abs(lhs)
        print(f"{X:>6} {len(primes):>5} {sigma:>8.4f}"
              f" {lhs:>22.10e} {rhs:>18.10e} {rel:>10.2e}")
        assert rel < 1e-12, (
            f"Identidad del Teorema 3.2 falla para X={X}: rel = {rel:.2e}"
        )
    print("Verificación del Teorema 3.2: OK (error relativo < 1e-12 en todos los X)")


# ─────────────────────────────────────────────────────────────────────────────
# Verificación de la Proposición 3.4 (indefinición)
# ─────────────────────────────────────────────────────────────────────────────


def verify_proposition_34(X_values=(50, 100, 500, 1000)):
    """
    Calcula los autovalores extremos de M_X(sigma) para sigma = log(X).
    Reproduce la tabla de la Proposición 3.4: en cada X aparecen
    autovalores de ambos signos.
    """
    print("=" * 65)
    print("Verificación de la Proposición 3.4 (indefinición)")
    print("=" * 65)
    print(f"{'X':>6} {'sigma':>8} {'min lambda':>20} {'max lambda':>20} {'veredicto':>14}")
    for X in X_values:
        primes = get_primes(X)
        sigma = math.log(X)
        M = build_mobius_matrix(primes, sigma)
        # Para matrices simétricas usar eigvalsh
        eigvals = np.linalg.eigvalsh(M)
        verdict = "indefinida" if (eigvals.min() < 0 and eigvals.max() > 0) else "?"
        print(f"{X:>6} {sigma:>8.4f} {eigvals.min():>+20.4e}"
              f" {eigvals.max():>+20.4e} {verdict:>14}")


if __name__ == "__main__":
    verify_theorem_32()
    print()
    verify_proposition_34()
