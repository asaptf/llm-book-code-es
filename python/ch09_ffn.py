# Capítulo 9. La red feed-forward (FFN) del Transformer — en Python puro.
#
# La FFN procesa CADA token por separado: expande su vector (normalmente ×4), lo
# pasa por la no linealidad GELU y lo comprime de vuelta. Es justo aquí, según se
# cree, donde se guarda la mayor parte de los «conocimientos» del modelo.
#
# Ejecución:
#     python3 ch09_ffn.py
#
# La versión de combate está en el repositorio companion: mini-gpt/Sources/MiniGPT/GPT.swift

import math


def gelu(x):
    """GELU — activación suave (aproximación vía tanh), como en GPT.
    Parecida a ReLU, pero sin codo: los valores negativos se atenúan de forma gradual."""
    return 0.5 * x * (1.0 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def linear(x, W, b):
    """Capa lineal: y_i = (fila W_i · x) + b_i. El tamaño de la salida = el número de filas de W."""
    return [bias + sum(xi * wi for xi, wi in zip(x, row)) for row, bias in zip(W, b)]


d_model = 4   # dimensión del vector de token
d_ff = 16     # dimensión interna «expandida» (×4)


def w(i, j):
    """Rellenamos los pesos con una fórmula determinista (en vez de aleatorios), para que sea reproducible."""
    return math.sin(i * 7 + j * 3) * 0.3


W1 = [[w(i, j) for j in range(d_model)] for i in range(d_ff)]   # d_ff × d_model
b1 = [0.0] * d_ff
W2 = [[w(i, j) for j in range(d_ff)] for i in range(d_model)]   # d_model × d_ff
b2 = [0.0] * d_model


def ffn(x):
    """FFN(x) = W2 · GELU(W1·x + b1) + b2"""
    hidden = [gelu(v) for v in linear(x, W1, b1)]   # expandido a d_ff y aplicado GELU
    return linear(hidden, W2, b2)                   # comprimido de vuelta a d_model


def rounded(x):
    """Redondeo «la mitad, lejos del cero», como .rounded() en Swift."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


# Mostramos la forma de la activación GELU.
print("GELU atenúa los negativos de forma suave:")
for x in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
    print(f"  gelu({x:+.1f}) = {gelu(x):+.3f}")

x = [1.0, 0.5, -0.5, 2.0]
print(f"\nEntrada FFN: {x}")
print(f"Salida FFN:  {[rounded(v * 1000) / 1000 for v in ffn(x)]}")
