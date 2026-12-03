# Capítulo 5. Softmax, entropía cruzada y perplejidad — en Python puro.
#
# Mostramos todo el mecanismo «de salida» de un modelo de lenguaje en un único paso de
# predicción: logits -> softmax -> probabilidades -> pérdida -> perplejidad.
#
# Ejecución:
#     python3 ch05_softmax_loss.py

import math

# Los logits son los «valores en bruto» que daría la red para cuatro candidatos.
# Una lista de pares (y no un diccionario), para conservar el orden al imprimir.
logits = [("felpudo", 2.1), ("sofá", 0.8), ("mesa", -0.5), ("ventana", 0.1)]


def softmax(scores):
    """Convierte los logits en probabilidades. Restamos el máximo por estabilidad."""
    m = max(s for _, s in scores)
    exps = [(w, math.exp(s - m)) for w, s in scores]   # paso 1: exponencial
    Z = sum(e for _, e in exps)                        # suma de normalización
    return [(w, e / Z) for w, e in exps]               # paso 2: división por la suma


def rounded(x):
    """Redondeo «la mitad, lejos del cero», como .rounded() en Swift (round() de Python es bancario)."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def f(x, d=3):
    return f"{x:.{d}f}"


probs = softmax(logits)

print("Probabilidades tras softmax (suman 1):")
for w, p in sorted(probs, key=lambda pair: pair[1], reverse=True):
    bar = "█" * rounded(p * 30)
    print(f"  {w}\t{f(p)}  {bar}")
total = sum(p for _, p in probs)
print(f"  (comprobación de la suma: {f(total)})")

# En el texto de entrenamiento estaba en realidad la palabra "felpudo": es la respuesta correcta.
true_token = "felpudo"
p_true = dict(probs)[true_token]
loss = -math.log(p_true)   # entropía cruzada de un paso
ppl = math.exp(loss)       # perplejidad de un paso

print(f"\nToken correcto: {true_token}")
print(f"Pérdida -log(p): {f(loss)}")
print(f"Perplejidad e^loss: {f(ppl, 2)}  (≈ entre cuántas opciones duda el modelo)")

p_mesa = dict(probs)["mesa"]
print(f"\nSi el correcto fuera 'mesa': pérdida {f(-math.log(p_mesa))} — el castigo es mucho mayor.")
