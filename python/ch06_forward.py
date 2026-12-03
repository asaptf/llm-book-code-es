# Capítulo 6. Forward pass de una red neuronal minúscula — en Python puro.
#
# Una red de dos capas: 3 entradas -> capa oculta de 4 neuronas (ReLU) -> 1 salida.
# Sin bibliotecas de ML: se ve cada multiplicación.
#
# Ejecución:
#     python3 ch06_forward.py

import math


def relu(x):
    """Activación ReLU: lo negativo a cero, lo positivo lo dejamos pasar."""
    return max(0.0, x)


def identity(x):
    """Activación identidad — «dejar tal cual» (para la capa de salida)."""
    return x


def neuron(x, w, b):
    """Una neurona: suma ponderada de las entradas + sesgo (sin activación)."""
    return sum(xi * wi for xi, wi in zip(x, w)) + b


def layer(x, W, b, activation):
    """Capa: aplicamos cada neurona (fila de W) a la entrada x, luego la activación."""
    return [activation(neuron(x, row, bias)) for row, bias in zip(W, b)]


# --- Pesos de la red (en la realidad se aprenden; aquí están puestos a mano) ---
W1 = [
    [0.5, -0.2, 0.1],
    [0.3, 0.8, -0.5],
    [-0.4, 0.2, 0.9],
    [0.1, 0.1, 0.1],
]
b1 = [0.0, 0.1, -0.2, 0.05]

W2 = [[0.7, -0.6, 0.2, 1.0]]   # una neurona de salida, 4 pesos
b2 = [0.0]


def forward(x):
    """Pasada hacia delante: entrada -> capa oculta (ReLU) -> salida (sin activación)."""
    h = layer(x, W1, b1, relu)
    y = layer(h, W2, b2, identity)
    return h, y


def rounded(x):
    """Redondeo «la mitad, lejos del cero», como .rounded() en Swift."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def r(v):
    return [rounded(x * 1000) / 1000 for x in v]


x = [1.0, 2.0, -1.0]
h, y = forward(x)
print(f"Entrada:      {x}")
print(f"Capa oculta:  {r(h)}")
print(f"Salida de la red: {r(y)}")
