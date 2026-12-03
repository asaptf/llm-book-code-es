# Capítulo 8. Autoatención (self-attention) con máscara causal — en Python puro.
#
# Mostramos el corazón del Transformer en tres tokens de juguete: cómo cada palabra
# reúne contexto comparando su consulta (Q) con las claves (K) de las demás palabras y
# sumando sus valores (V) con los pesos de atención. La máscara causal prohíbe
# «espiar el futuro», justo como en la generación de GPT.
#
# Ejecución:
#     python3 ch08_attention.py
#
# La implementación completa de la atención multicabeza está en el repositorio companion:
#   mini-gpt/Sources/MiniGPT/GPT.swift

import math

# 3 tokens, embeddings de dimensión d = 4 (de juguete).
X = [
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
]
n = len(X)
d = len(X[0])
scale = 1.0 / math.sqrt(d)   # el divisor 1/√d para estabilidad

# Proyecciones Q, K, V. Para centrarnos en la idea misma de la atención, tomamos
# matrices identidad → Q = K = V = X. En un modelo real, son las matrices
# entrenables Wq, Wk, Wv (ver el recuadro de ingeniería del capítulo).
Q = K = V = X


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


# Para cada token i calculamos la atención sobre los tokens j (máscara causal: j <= i).
for i in range(n):
    # 1. score(i, j) = (Q_i · K_j) / √d — pero solo para j <= i (no miramos hacia delante).
    scores = [dot(Q[i], K[j]) * scale for j in range(i + 1)]

    # 2. softmax sobre las posiciones disponibles → pesos de atención (suman 1).
    weights = softmax(scores)

    # 3. salida = suma ponderada de los valores V_j.
    out = [0.0] * d
    for j in range(i + 1):
        for k in range(d):
            out[k] += weights[j] * V[j][k]

    w = ", ".join(f"{x:.2f}" for x in weights)
    o = ", ".join(f"{x:.2f}" for x in out)
    print(f"token {i + 1}: pesos=[{w}]  →  salida=[{o}]")
