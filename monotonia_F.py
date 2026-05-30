"""
Script 4: monotonia_F.py
=========================

Verificación asistida por computadora del Teorema sobre monotonía de
F(sigma) en el rango moderado sigma en [4, 50]. Este es el script más
sustantivo del paquete: implementa el argumento de los Lemas 4.7--4.10
y del Teorema 4.11 del trabajo.

Cálculos efectuados:

  1. H_300(sigma) y H'_300(sigma) sobre una grilla uniforme en [4, 50]
     con paso h = 0.01 (4601 puntos), usando primos hasta 300.
  2. L(sigma) = 3 + sigma * H'(sigma) / H(sigma) en cada punto.
  3. Verificación de min L_300(sigma_i) > 0 (lo necesario para
     F'(sigma) > 0).
  4. Cota de Lipschitz max |L'(sigma)|.
  5. Tabla de valores puntuales (tabla 1 del trabajo).

Dependencias: numpy, phi_curvatura.py
"""

import math
import numpy as np
from phi_curvatura import get_primes


# ─────────────────────────────────────────────────────────────────────────────
# H(sigma) y sus derivadas para primos truncados en N_0
# ─────────────────────────────────────────────────────────────────────────────


def _phi_pp_sigma_p(sigma, p):
    """
    phi''_sigma(sigma - p) con u = (sigma - p)/sigma = 1 - p/sigma:
    phi''(sigma - p) = (1/(sigma^3 sqrt(2 pi))) (u^2 - 1) exp(-u^2/2)
    """
    u = 1.0 - p / sigma
    return (1.0 / (sigma**3 * math.sqrt(2.0 * math.pi))) * (u**2 - 1.0) * math.exp(
        -(u**2) / 2.0
    )


def _dphi_pp_dsigma(sigma, p):
    """
    Derivada parcial respecto a sigma de phi''_sigma(sigma - p), evaluada
    en t = sigma. Se obtiene por cálculo directo:

      phi''_sigma(sigma - p) =
          (1/sigma^3)(u^2 - 1) g(u)/sqrt(2 pi), con u = 1 - p/sigma
                                                   y g(u) = exp(-u^2/2).

    La derivada respecto a sigma involucra varios términos por la
    dependencia simultánea de u y del prefactor 1/sigma^3 en sigma. El
    cálculo da

      d/dsigma [phi''_sigma(sigma - p)] =
          (1/sigma^4 sqrt(2 pi)) * (u - 1)(u^3 - 6 u - 3) * exp(-u^2/2),

    donde se utiliza du/dsigma = p / sigma^2 = (1 - u)/sigma.
    """
    u = 1.0 - p / sigma
    return (1.0 / (sigma**4 * math.sqrt(2.0 * math.pi))) * (u - 1.0) * (
        u**3 - 6.0 * u - 3.0
    ) * math.exp(-(u**2) / 2.0)


def H(sigma, primes):
    """
    H(sigma) = -sum_{p en primes} phi''_sigma(sigma - p).

    Para primes = todos los primos hasta N_0 (típicamente 300) y
    sigma en [4, 50], la truncación introduce un error < 5e-10 según
    el Lema 4.7.
    """
    s = 0.0
    for p in primes:
        s += _phi_pp_sigma_p(sigma, float(p))
    return -s


def Hprime(sigma, primes):
    """
    H'(sigma) = -sum_{p en primes} d/dsigma phi''_sigma(sigma - p).
    """
    s = 0.0
    for p in primes:
        s += _dphi_pp_dsigma(sigma, float(p))
    return -s


def L(sigma, primes):
    """
    L(sigma) = 3 + sigma * H'(sigma) / H(sigma).

    Por la ecuación (4.17) del trabajo, F'(sigma) = sigma^2 |H| * L,
    así que L(sigma) > 0 implica F'(sigma) > 0.
    """
    h = H(sigma, primes)
    hp = Hprime(sigma, primes)
    return 3.0 + sigma * hp / h


# ─────────────────────────────────────────────────────────────────────────────
# Verificación principal sobre la grilla [4, 50] con paso 0.01
# ─────────────────────────────────────────────────────────────────────────────


def verificar_monotonia(N_0=300, h=0.01, sigma_min=4.0, sigma_max=50.0):
    """
    Calcula L(sigma) en la grilla sigma in {sigma_min, sigma_min + h, ...,
    sigma_max} con primos hasta N_0. Reporta el mínimo, el máximo y la
    posición del mínimo.

    Este cómputo es el corazón de la demostración asistida por
    computadora del Teorema 4.11 (monotonía de F en [4, 50]).
    """
    primes = get_primes(N_0)
    print(f"Primos usados: hasta {N_0} ({len(primes)} primos)")
    sigmas = np.arange(sigma_min, sigma_max + h / 2, h)
    L_vals = np.zeros_like(sigmas)
    H_vals = np.zeros_like(sigmas)
    Hp_vals = np.zeros_like(sigmas)
    for i, s in enumerate(sigmas):
        H_vals[i] = H(s, primes)
        Hp_vals[i] = Hprime(s, primes)
        L_vals[i] = 3.0 + s * Hp_vals[i] / H_vals[i]

    idx_min = int(np.argmin(L_vals))
    idx_max = int(np.argmax(L_vals))

    print(f"\nResultados sobre la grilla [{sigma_min}, {sigma_max}], paso h = {h}:")
    print(f"  min L_300(sigma) = {L_vals[idx_min]:.6f}  en sigma ≈ {sigmas[idx_min]:.3f}")
    print(f"  max L_300(sigma) = {L_vals[idx_max]:.6f}  en sigma ≈ {sigmas[idx_max]:.3f}")
    print(f"  H_300(sigma) min = {H_vals.min():.4e}  (esperado: > 0 en todo el rango)")

    # Verificación de positividad
    assert (
        H_vals > 0
    ).all(), "H_300(sigma) debería ser positiva en todo [4, 50] (Lema 4.8)"
    assert (
        L_vals > 0
    ).all(), "L_300(sigma) debería ser positiva en todo [4, 50] (Teorema 4.11)"
    print("\nVerificación del Teorema 4.11: OK")
    print("  H_300(sigma) > 0 en toda la grilla -> Lema 4.8 confirmado")
    print("  L_300(sigma) > 0 en toda la grilla -> F'(sigma) > 0 en [4, 50]")

    return sigmas, H_vals, Hp_vals, L_vals


def tabla_L(sigmas, H_vals, Hp_vals, L_vals,
            puntos=(4.00, 4.34, 5.00, 7.00, 10.0, 15.0, 20.0, 30.0, 40.0, 45.0, 50.0)):
    """
    Imprime la tabla 1 del trabajo: valores puntuales de H, H' y L.
    Toma los valores más cercanos en la grilla a los puntos solicitados.
    """
    print("\n" + "=" * 65)
    print("Tabla 1: valores de L(sigma) en [4, 50]")
    print("=" * 65)
    print(f"{'sigma':>6} {'H(sigma)':>20} {'Hprime(sigma)':>20} {'L(sigma)':>12}")
    print("-" * 65)
    for p in puntos:
        idx = int(np.argmin(np.abs(sigmas - p)))
        print(f"{sigmas[idx]:>6.2f} {H_vals[idx]:>+20.4e}"
              f" {Hp_vals[idx]:>+20.4e} {L_vals[idx]:>+12.4f}")


def lipschitz_bound_check(sigmas, L_vals, h=0.01, K=0.44):
    """
    Verifica numéricamente la cota |L'(sigma)| <= K = 0.44 del Lema 4.10
    usando diferencias finitas centradas.
    """
    print("\n" + "=" * 65)
    print(f"Verificación numérica de la cota de Lipschitz |L'(sigma)| <= {K}")
    print("=" * 65)
    # Derivada por diferencias finitas centradas
    dL = (L_vals[2:] - L_vals[:-2]) / (2 * h)
    max_abs_dL = float(np.max(np.abs(dL)))
    print(f"  max |L'(sigma)| en la grilla = {max_abs_dL:.4f}")
    print(f"  cota declarada (Lema 4.10)     = {K:.4f}")
    assert max_abs_dL < K, (
        f"La cota de Lipschitz |L'| <= {K} no se cumple: "
        f"max observado = {max_abs_dL}"
    )
    print("  Cota de Lipschitz verificada: OK")


if __name__ == "__main__":
    sigmas, Hv, Hpv, Lv = verificar_monotonia(N_0=300, h=0.01)
    tabla_L(sigmas, Hv, Hpv, Lv)
    lipschitz_bound_check(sigmas, Lv)
