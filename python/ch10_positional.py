# Capítulo 10. Codificación posicional (sinusoidal) — en Python puro.
#
# A cada posición del texto le damos un vector-«firma» único de senos y cosenos de
# distinta frecuencia. Se suma al embedding de la palabra, y el modelo empieza a «notar»
# el orden de las palabras. Mostramos que los códigos son únicos y que la similitud
# decrece con la distancia.
#
# Ejecución:
#     python3 ch10_positional.py

import math


def positional_encoding(pos, d):
    """PE(pos, 2i)   = sin(pos / 10000^(2i/d))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d))"""
    pe = [0.0] * d
    for i in range(d // 2):
        freq = 1.0 / math.pow(10000.0, (2 * i) / d)
        pe[2 * i] = math.sin(pos * freq)       # dimensiones pares — seno
        pe[2 * i + 1] = math.cos(pos * freq)   # impares — coseno
    return pe


def cos_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb)


# 1. Unicidad: imprimimos los códigos de las primeras posiciones con una d = 8 pequeña (para que quepan).
print("El código de cada posición es único (d = 8):")
for pos in range(6):
    pe = [f"{v:+.2f}" for v in positional_encoding(pos, 8)]
    print(f"  pos {pos}: [{', '.join(pe)}]")

# 2. Cercanía: con una dimensión realista d = 64, la similitud decrece de forma gradual con la distancia.
d = 64
print(f"\nSimilitud de la posición 0 con las demás (d = {d}) — decrece con la distancia:")
p0 = positional_encoding(0, d)
for pos in range(1, 6):
    sim = cos_sim(p0, positional_encoding(pos, d))
    print(f"  pos 0 ↔ pos {pos}: {sim:.3f}")
