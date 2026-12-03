# Capítulo 17. Generación autorregresiva — de juguete, en Python puro.
#
# La generate() real de Training.swift hace funcionar un modelo entrenado. Para mostrar
# el BUCLE de generación en sí de forma ejecutable, sustituimos el modelo por una
# estadística de bigramas simplísima: por el último carácter tomamos la distribución del
# siguiente a partir de las frecuencias en el texto, muestreamos con temperatura, añadimos
# y repetimos. El bucle es exactamente como en generate().
#
# Ejecución:
#     python3 ch17_generate.py

import math

MASK64 = (1 << 64) - 1


class SplitMix64:
    """Generador con semilla (SplitMix64), para que la salida sea reproducible entre ejecuciones.
    Es el mismo generador que en la versión Swift, así que el texto también sale igual."""

    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def random(self):
        """Un número en [0, 1): los 53 bits bajos × 2^-53, igual que Double.random(in:) en Swift."""
        return (self.next() & ((1 << 53) - 1)) * 2.0 ** -53


rng = SplitMix64(seed=7)

text = "ser o no ser esa es la cuestion si es mas noble para el alma sufrir"

# Bigramas: para cada carácter, los conteos de qué carácter venía después.
counts = {}
for a, b in zip(text, text[1:]):
    counts.setdefault(a, {})
    counts[a][b] = counts[a].get(b, 0) + 1


def sample_next(after, temperature):
    """Muestreamos el siguiente carácter: logits = log(conteo), dividimos por la temperatura,
    softmax, sacamos de una distribución categórica. (Lo mismo que sampleNextCharacter.)"""
    nxt = counts.get(after)
    if not nxt:
        return None
    items = sorted(nxt.items())   # ordenamos por carácter: el orden no depende del diccionario
    scores = [math.log(n) / temperature for _, n in items]
    m = max(scores)
    probs = [math.exp(s - m) for s in scores]
    total = sum(probs)
    probs = [p / total for p in probs]
    r = rng.random()
    cumulative = 0.0
    for (ch, _), p in zip(items, probs):
        cumulative += p
        if r < cumulative:
            return ch
    return items[-1][0]


def generate(start, length, temperature):
    """Bucle de autorregresión: añadimos un carácter cada vez."""
    out, cur = [start], start
    for _ in range(length):
        nxt = sample_next(cur, temperature)
        if nxt is None:
            break
        out.append(nxt)
        cur = nxt
    return "".join(out)


print("El mismo bucle que en generate(): muestrear → añadir → repetir.")
print(f"temp 0.5 (prudente): {generate('s', 50, 0.5)}")
print(f"temp 1.0 (tal cual): {generate('s', 50, 1.0)}")
print("\n(Los bigramas solo ven 1 carácter atrás — de ahí la incoherencia. El Transformer ve todo el contexto.)")
