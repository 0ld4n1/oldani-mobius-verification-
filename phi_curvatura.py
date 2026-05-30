"""
Script 1: phi_curvatura.py
===========================

Implementación del núcleo gaussiano phi_sigma, su segunda derivada y la
curvatura canónica truncada C_X^sigma(t).

Verifica numéricamente el cambio de signo de phi''_sigma en |t| = sigma
(Ejemplo 2.3 del trabajo) y reproduce la figura del comportamiento de
C_X^sigma para distintos valores de sigma.

Objetos matemáticos:
    phi_sigma(t)    = (1/(sigma*sqrt(2*pi))) * exp(-t^2/(2*sigma^2))      (Ec. 2)
    phi''_sigma(t)  = (1/(sigma^3*sqrt(2*pi))) * (t^2/sigma^2 - 1) *
                       exp(-t^2/(2*sigma^2))                              (Ec. 3)
    C_X^sigma(t)    = -sum_{p<=X} phi''_sigma(|t| - p)                    (Def. 2.4)

Dependencias: numpy, matplotlib (opcional para figuras)
"""

import math
import numpy as np


def sieve_primes(X):
    """
    Devuelve un array de numpy con todos los primos hasta X (inclusive)
    usando la criba de Eratóstenes. Para X muy grande conviene usar
    primesieve si está instalado.
    """
    if X < 2:
        return np.array([], dtype=np.int64)
    X = int(X)
    sieve = np.ones(X + 1, dtype=bool)
    sieve[0] = sieve[1] = False
    for i in range(2, int(X**0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = False
    return np.where(sieve)[0].astype(np.int64)


def get_primes(X):
    """Wrapper que prefiere primesieve si está disponible (más rápido para X grande)."""
    try:
        import primesieve

        return np.array(primesieve.primes(X), dtype=np.int64)
    except ImportError:
        return sieve_primes(X)


def phi_sigma(t, sigma):
    """
    Núcleo gaussiano de ancho sigma evaluado en t.
    phi_sigma(t) = (1/(sigma*sqrt(2*pi))) * exp(-t^2/(2*sigma^2))
    """
    t = np.asarray(t, dtype=float)
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(
        -(t**2) / (2.0 * sigma**2)
    )


def phi_pp(t, sigma):
    """
    Segunda derivada del núcleo gaussiano.
    phi''_sigma(t) = (1/(sigma^3*sqrt(2*pi))) * (t^2/sigma^2 - 1) *
                     exp(-t^2/(2*sigma^2))

    Cambia de signo en |t| = sigma:
    - negativa para |t| < sigma (cóncava en el origen)
    - positiva para |t| > sigma (convexa en las colas)
    - cero en |t| = sigma
    """
    t = np.asarray(t, dtype=float)
    return (
        (1.0 / (sigma**3 * math.sqrt(2.0 * math.pi)))
        * (t**2 / sigma**2 - 1.0)
        * np.exp(-(t**2) / (2.0 * sigma**2))
    )


def C_X_sigma(t, primes, sigma):
    """
    Curvatura canónica truncada evaluada en t.

    C_X^sigma(t) = -sum_{p<=X} phi''_sigma(|t| - p)

    Parámetros
    ----------
    t : escalar o array
        Punto(s) donde se evalúa la curvatura.
    primes : array de enteros
        Lista de primos hasta X (típicamente generada con get_primes(X)).
    sigma : float
        Ancho del núcleo gaussiano.

    Devuelve
    --------
    Valor de la curvatura en cada punto t. La suma corre sobre TODOS los
    primos en la lista; este es el cómputo correcto (la matriz de
    Oldani--Möbius se construye con C_X^sigma evaluada en las distancias,
    NO con phi''_sigma de la distancia directamente).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    abs_t = np.abs(t)
    # Sumación vectorial sobre primos
    out = np.zeros_like(abs_t)
    for p in primes:
        out += phi_pp(abs_t - float(p), sigma)
    return -out  # signo menos delante de la suma, según definición


# ─────────────────────────────────────────────────────────────────────────────
# Verificación 1: cambio de signo de phi''_sigma en |t| = sigma
# ─────────────────────────────────────────────────────────────────────────────


def verificar_cambio_signo(sigma_values=(2.0, 4.0, 6.0)):
    """
    Verifica que phi''_sigma(t) cambia de signo en |t| = sigma.

    Para cada sigma evalúa phi''_sigma en tres puntos: justo antes de sigma,
    en sigma exactamente, y justo después. Imprime los signos esperados.
    """
    print("=" * 60)
    print("Verificación 1: cambio de signo de phi''_sigma en |t| = sigma")
    print("=" * 60)
    for sigma in sigma_values:
        before = phi_pp(sigma * 0.9, sigma).item()
        at = phi_pp(sigma, sigma).item()
        after = phi_pp(sigma * 1.1, sigma).item()
        print(f"sigma = {sigma}")
        print(f"  phi''({0.9*sigma:.2f}) = {before:+.6e}  (esperado: <0)")
        print(f"  phi''({sigma:.2f}) = {at:+.6e}  (esperado: ~0)")
        print(f"  phi''({1.1*sigma:.2f}) = {after:+.6e}  (esperado: >0)")
        assert before < 0, f"phi'' debería ser negativa en t < sigma para sigma={sigma}"
        assert (
            abs(at) < 1e-10
        ), f"phi'' debería anularse en t = sigma para sigma={sigma}"
        assert after > 0, f"phi'' debería ser positiva en t > sigma para sigma={sigma}"
    print("Verificación 1: OK")


# ─────────────────────────────────────────────────────────────────────────────
# Verificación 2: estructura de C_X^sigma para X = 100
# ─────────────────────────────────────────────────────────────────────────────


def verificar_curvatura(X=100, sigma_values=(2.0, 4.0, None)):
    """
    Evalúa C_X^sigma(t) sobre una grilla t en [0, 50] para varios sigma.
    El valor None en sigma_values se interpreta como log(X).
    """
    print("=" * 60)
    print(f"Verificación 2: curvatura C_X^sigma(t) para X = {X}")
    print("=" * 60)
    primes = get_primes(X)
    t_grid = np.linspace(0.0, 50.0, 501)
    for sigma in sigma_values:
        if sigma is None:
            sigma = math.log(X)
            label = f"sigma = log({X}) ≈ {sigma:.3f}"
        else:
            label = f"sigma = {sigma}"
        c_vals = C_X_sigma(t_grid, primes, sigma)
        print(
            f"{label}:  min C_X = {c_vals.min():+.4e},  max C_X = {c_vals.max():+.4e}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Generación de figuras (opcional, requiere matplotlib)
# ─────────────────────────────────────────────────────────────────────────────


def figura_phi_pp(sigma_values=(2.0, 4.0, 6.0)):
    """Reproduce la figura 1 del trabajo: phi''_sigma para distintos sigma."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no disponible; omitiendo figura.")
        return
    t = np.linspace(-15, 15, 1000)
    for sigma in sigma_values:
        plt.plot(t, phi_pp(t, sigma), label=f"sigma = {sigma}")
    plt.axhline(0, color="black", lw=0.4)
    plt.xlabel("t")
    plt.ylabel(r"$\varphi_\sigma''(t)$")
    plt.title("Segunda derivada del núcleo gaussiano")
    plt.legend()
    plt.savefig("fig_phi_pp.pdf")
    plt.close()
    print("Figura guardada: fig_phi_pp.pdf")


def figura_curvatura(X=100, sigma_values=(2.0, 4.0, None)):
    """Reproduce la figura 2 del trabajo: C_X^sigma(t) para X fijo y varios sigma."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no disponible; omitiendo figura.")
        return
    primes = get_primes(X)
    t = np.linspace(0, 50, 501)
    for sigma in sigma_values:
        if sigma is None:
            sigma_val = math.log(X)
            label = f"sigma = log(X) ≈ {sigma_val:.3f}"
        else:
            sigma_val = sigma
            label = f"sigma = {sigma}"
        plt.plot(t, C_X_sigma(t, primes, sigma_val), label=label)
    plt.axhline(0, color="black", lw=0.4)
    plt.xlabel("t")
    plt.ylabel(r"$C_\sigma^X(t)$")
    plt.title(f"Curvatura canónica truncada (X = {X})")
    plt.legend()
    plt.savefig("fig_curvatura.pdf")
    plt.close()
    print("Figura guardada: fig_curvatura.pdf")


if __name__ == "__main__":
    verificar_cambio_signo()
    print()
    verificar_curvatura()
    print()
    figura_phi_pp()
    figura_curvatura()
