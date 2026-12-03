# Capítulo 11. El bloque completo del Transformer (pre-LN, con conexiones residuales) — en Python puro.
#
# Reunimos todo lo de la Parte III en un bloque:
#   h   = x + Attention(LayerNorm(x))      # subnivel 1: «comunicación» entre palabras
#   out = h + FFN(LayerNorm(h))            # subnivel 2: «reflexión» dentro de la palabra
# Las conexiones residuales (x + ...) dejan que el gradiente fluya por decenas de bloques así.
#
# Ejecución:
#     python3 ch11_block.py
#
# La versión de combate está en el repositorio companion: mini-gpt/Sources/MiniGPT/GPT.swift

import math

d = 4
eps = 1e-5


# --- suma de vectores (hará falta para las conexiones residuales) ---
def vadd(a, b):
    return [x + y for x, y in zip(a, b)]


# --- LayerNorm: llevamos el vector a media cero y varianza unitaria ---
def layer_norm(v):
    mean = sum(v) / len(v)
    var = sum((x - mean) * (x - mean) for x in v) / len(v)
    denom = math.sqrt(var + eps)
    return [(x - mean) / denom for x in v]   # gamma = 1, beta = 0 por simplicidad


# --- autoatención causal (del capítulo 8), proyecciones = identidad ---
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def causal_self_attention(X):
    scale = 1.0 / math.sqrt(d)
    result = []
    for i in range(len(X)):
        w = softmax([dot(X[i], X[j]) * scale for j in range(i + 1)])
        o = [0.0] * d
        for j in range(i + 1):
            for k in range(d):
                o[k] += w[j] * X[j][k]
        result.append(o)
    return result


# --- feed-forward (del capítulo 9) ---
def gelu(x):
    return 0.5 * x * (1 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def linear(x, W, b):
    return [bias + sum(xi * wi for xi, wi in zip(x, row)) for row, bias in zip(W, b)]


d_ff = 16


def wv(i, j):
    return math.sin(i * 7 + j * 3) * 0.3


W1 = [[wv(i, j) for j in range(d)] for i in range(d_ff)]
W2 = [[wv(i, j) for j in range(d_ff)] for i in range(d)]
b1, b2 = [0.0] * d_ff, [0.0] * d


def ffn(x):
    return linear([gelu(v) for v in linear(x, W1, b1)], W2, b2)


# --- UN BLOQUE DEL TRANSFORMER ---
def transformer_block(X):
    attn = causal_self_attention([layer_norm(v) for v in X])   # Attention(LN(x))
    h = [vadd(x, a) for x, a in zip(X, attn)]                  # x + ...  (conexión residual)
    ff = [ffn(layer_norm(v)) for v in h]                       # FFN(LN(h))
    return [vadd(a, b) for a, b in zip(h, ff)]                 # h + ...  (conexión residual)


def rounded(x):
    """Redondeo «la mitad, lejos del cero», como .rounded() en Swift."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


X = [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]]
print("Entrada (3 tokens, d=4):")
for i, v in enumerate(X):
    print(f"  token {i + 1}: {v}")
print("Salida del bloque (misma forma 3×4, pero con contexto):")
for i, v in enumerate(transformer_block(X)):
    print(f"  token {i + 1}: {[rounded(x * 1000) / 1000 for x in v]}")
