# Capítulo 18. Estrategias de muestreo: temperatura, top-k, top-p — en Python puro.
#
# Tomamos una distribución de logits fija y miramos cómo distintas «perillas» cambian
# las probabilidades de elegir el siguiente token. Es la matemática que hay dentro de
# sampleNextCharacter de Training.swift (repositorio companion).
#
# Ejecución:
#     python3 ch18_sampling.py

import math

vocab = ["el", "un", "gato", "perro", "cuántico"]
logits = [2.0, 1.5, 1.0, 0.5, -1.0]   # «valores en bruto» del modelo


def softmax(xs, temperature=1.0):
    """softmax con temperatura: los logits se dividen por t antes de la exponencial."""
    scaled = [x / temperature for x in xs]
    m = max(scaled)
    e = [math.exp(x - m) for x in scaled]
    s = sum(e)
    return [v / s for v in e]


def rounded(x):
    """Redondeo «la mitad, lejos del cero», como .rounded() en Swift."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def show(title, probs):
    print(title)
    for w, p in zip(vocab, probs):
        bar = "█" * rounded(p * 40)
        print(f"  {w:<9} {p:.3f} {bar}")
    print("")


# 1. Temperatura: <1 afila (más segura), >1 suaviza (más arriesgada).
show("temperature = 1.0 (tal cual):", softmax(logits))
show("temperature = 0.5 (prudente):", softmax(logits, temperature=0.5))
show("temperature = 1.5 (atrevido):", softmax(logits, temperature=1.5))


def top_k(probs, k):
    """top-k: dejar los k más probables, el resto a cero, y renormalizar."""
    threshold = sorted(probs, reverse=True)[k - 1]   # la k-ésima probabilidad mayor
    kept = [p if p >= threshold else 0.0 for p in probs]
    s = sum(kept)
    return [p / s for p in kept]


show("top-k = 2 (solo los 2 mejores):", top_k(softmax(logits), 2))


def top_p(probs, p):
    """top-p (nucleus): dejar el conjunto más pequeño con probabilidad sumada >= p."""
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)   # índices por orden decreciente
    cumulative = 0.0
    keep = set()
    for i in order:
        keep.add(i)
        cumulative += probs[i]
        if cumulative >= p:   # en cuanto acumulamos p — parar
            break
    kept = [probs[i] if i in keep else 0.0 for i in range(len(probs))]
    s = sum(kept)
    return [v / s for v in kept]


show("top-p = 0.9 (núcleo del 90%):", top_p(softmax(logits), 0.9))
