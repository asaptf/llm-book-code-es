# Capítulo 14. Las leyes de escalado y la regla de Chinchilla — en Python puro.
#
# 1) Ley de potencias: la pérdida media decrece de forma predecible al crecer el cálculo.
# 2) Regla de Chinchilla: con un presupuesto fijo, lo óptimo es ≈20 tokens por parámetro.
#
# Ejecución:
#     python3 ch14_scaling.py

import math


def loss(compute):
    """Ley de potencias de la forma L(C) = E + a·C^(−b). E es el mínimo irreductible (entropía del lenguaje).
    Los coeficientes son de juguete, elegidos para una forma realista de la curva."""
    E, a, b = 1.6, 60.0, 0.0907
    return E + a * math.pow(compute, -b)


print("1) Ley de escalado: más cálculo → menor pérdida (de forma predecible):")
for e in [18, 19, 20, 21, 22, 23, 24]:
    C = math.pow(10.0, e)
    print(f"  cómputo 10^{e} FLOPs → pérdida ≈ {loss(C):.2f}")

# Regla de Chinchilla: presupuesto C ≈ 6·N·D, óptimo D ≈ 20·N → C ≈ 120·N².
print("\n2) Regla de Chinchilla (≈20 tokens por parámetro) — cómo repartir el presupuesto:")
for flops in [1e19, 1e21, 1e23, 5.7e23, 1e25]:
    N = math.sqrt(flops / 120.0)   # número óptimo de parámetros
    D = 20.0 * N                   # número óptimo de tokens
    print(f"  presupuesto {flops:.1e} FLOPs → parámetros ≈ {N:.1e}, tokens ≈ {D:.1e}")
print("\n(5.7e23 ≈ presupuesto de Chinchilla: ~70 mil millones de parámetros, ~1,4 billones de tokens — ¡coincide!)")
