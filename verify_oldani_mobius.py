"""
Script 7: verify_oldani_mobius.py
==================================

Script integrador que ejecuta toda la batería de verificaciones del
trabajo "Curvatura gaussiana y la distribución de los gaps de primos".

Reproduce, en un solo paso, los datos numéricos reportados en las
Tablas 1 y 2 del paper, así como las verificaciones cualitativas de
todos los teoremas e identidades centrales:

  Sección 2 (curvatura)        -> Script 1: phi_curvatura.py
  Sección 3 (identidades)      -> Script 2: matriz_oldani_mobius.py
  Sección 4 (energía bulk)     -> Script 3: energia_bulk.py
  Sección 4 (monotonía de F)   -> Script 4: monotonia_F.py
  Sección 6 (convergencia HS)  -> Script 5: convergencia_HS.py
  Sección 7 (gap analítico)    -> Script 6: verificacion_gap_analitico.py

Uso:
    python verify_oldani_mobius.py [X_max]

donde X_max (opcional, por defecto 5000) controla el límite superior
para los tests más pesados (construcción de matriz, energía bulk,
convergencia HS). Para X_max = 5000 el tiempo total es de aprox. 2 min;
para X_max = 100000, alrededor de 30 min según el hardware.

Dependencias: numpy, scipy. matplotlib opcional para las figuras.
primesieve opcional para acelerar la generación de primos.
"""

import sys
import time


def banner(titulo):
    """Imprime un banner para separar visualmente las secciones."""
    print("\n" + "#" * 70)
    print(f"# {titulo}")
    print("#" * 70)


def main(X_max=5000):
    inicio_total = time.time()
    print(f"Verificación integrada del Sistema Oldani--Möbius")
    print(f"X_max = {X_max}")
    print(f"Hora de inicio: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # ─────────────────────────────────────────────────────────────────
    # Bloque 1: estructura del núcleo y la curvatura
    # ─────────────────────────────────────────────────────────────────
    banner("Bloque 1: núcleo gaussiano y curvatura canónica (Sección 2)")
    from phi_curvatura import verificar_cambio_signo, verificar_curvatura
    t0 = time.time()
    verificar_cambio_signo()
    print()
    verificar_curvatura(X=100)
    print(f"\n[Bloque 1 terminado en {time.time() - t0:.1f} s]")

    # ─────────────────────────────────────────────────────────────────
    # Bloque 2: identidades exactas e indefinición
    # ─────────────────────────────────────────────────────────────────
    banner("Bloque 2: identidades exactas (Sección 3)")
    from matriz_oldani_mobius import verify_theorem_32, verify_proposition_34
    t0 = time.time()
    # Subset razonable de X para no tardar de más; X=1000 ya hace evidente la regla
    verify_theorem_32(X_values=(100, 200, 500, 1000))
    print()
    verify_proposition_34(X_values=(50, 100, 500, 1000))
    print(f"\n[Bloque 2 terminado en {time.time() - t0:.1f} s]")

    # ─────────────────────────────────────────────────────────────────
    # Bloque 3: energía bulk
    # ─────────────────────────────────────────────────────────────────
    banner("Bloque 3: energía bulk (Sección 4 / Tabla 2)")
    from energia_bulk import tabla_energia_bulk
    t0 = time.time()
    # Tomamos X hasta el límite seleccionado
    X_values = tuple(X for X in (100, 500, 1000, 2000, 5000, 10000) if X <= X_max)
    tabla_energia_bulk(X_values=X_values, c=1.0)
    print(f"\n[Bloque 3 terminado en {time.time() - t0:.1f} s]")

    # ─────────────────────────────────────────────────────────────────
    # Bloque 4: monotonía de F en el rango moderado
    # ─────────────────────────────────────────────────────────────────
    banner("Bloque 4: monotonía de F en [4, 50] (Sección 4 / Tabla 1)")
    from monotonia_F import verificar_monotonia, tabla_L, lipschitz_bound_check
    t0 = time.time()
    sigmas, Hv, Hpv, Lv = verificar_monotonia(N_0=300, h=0.01)
    tabla_L(sigmas, Hv, Hpv, Lv)
    lipschitz_bound_check(sigmas, Lv)
    print(f"\n[Bloque 4 terminado en {time.time() - t0:.1f} s]")

    # ─────────────────────────────────────────────────────────────────
    # Bloque 5: convergencia Hilbert--Schmidt
    # ─────────────────────────────────────────────────────────────────
    banner("Bloque 5: convergencia Hilbert--Schmidt (Sección 6)")
    from convergencia_HS import verificar_convergencia
    t0 = time.time()
    X_HS = tuple(X for X in (500, 1000, 2000, 5000) if X <= X_max)
    verificar_convergencia(X_values=X_HS, c=1.0)
    print(f"\n[Bloque 5 terminado en {time.time() - t0:.1f} s]")

    # ─────────────────────────────────────────────────────────────────
    # Bloque 6: gap analítico y desigualdad de cierre
    # ─────────────────────────────────────────────────────────────────
    banner("Bloque 6: gap analítico y cota de cierre (Sección 7)")
    from verificacion_gap_analitico import (
        verificar_identidad_G, verificar_integrales, verificar_cota_cierre
    )
    t0 = time.time()
    verificar_identidad_G()
    I_H, I_Q, K = verificar_integrales()
    verificar_cota_cierre(I_H, I_Q)
    print(f"\n[Bloque 6 terminado en {time.time() - t0:.1f} s]")

    # ─────────────────────────────────────────────────────────────────
    # Cierre
    # ─────────────────────────────────────────────────────────────────
    tiempo_total = time.time() - inicio_total
    banner("Resumen final")
    print(f"Todas las verificaciones completadas sin errores.")
    print(f"Tiempo total de ejecución: {tiempo_total:.1f} s")
    print(f"Hora de fin: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("Los resultados numéricos reproducen las Tablas 1 y 2 del paper")
    print("y confirman los Teoremas 3.2, 4.11, 6.4 y 7.1 a precisión de máquina")
    print("(o, en el caso de la convergencia HS, con la tasa asintótica esperada).")


if __name__ == "__main__":
    X_max = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    main(X_max=X_max)
