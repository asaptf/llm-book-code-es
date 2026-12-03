# Capítulo 22. Modelos de razonamiento: la votación por mayoría
# y los límites del aprendizaje por recompensas.
#
# 1) Votación por mayoría (self-consistency). Hacemos la misma
#    pregunta N veces y elegimos la respuesta más frecuente. Ayuda
#    si la correcta es la más común. Si el mismo error se repite
#    más que cualquier otra respuesta, votar empeora el resultado.
# 2) pass@k mide si al menos uno de k intentos resuelve el problema.
#    Comparamos el modelo antes y después de entrenarlo con
#    recompensas. Acierta más a la primera, pero pierde soluciones
#    que antes encontraba de vez en cuando.
#
# Las probabilidades se han elegido para ilustrar el ejemplo. Las
# fórmulas dan el resultado exacto, sin azar ni un modelo real.
#
# Ejecución:
#     python3 ch22_voting.py


def choose(n, k):
    # Combinaciones C(n, k) en float, como en la versión en Swift.
    if k < 0 or k > n:
        return 0.0
    r = 1.0
    for i in range(min(k, n - k)):
        r = r * float(n - i) / float(i + 1)
    return r


def majority_accuracy(right, wrong, n):
    # Probabilidad de que gane la respuesta correcta tras n votos.
    # right es la proporción de aciertos y wrong la del error típico.
    # Las demás respuestas aparecen como máximo una vez cada una.
    other = 1 - right - wrong
    total = 0.0
    for c in range(n + 1):
        for w in range(n - c + 1):
            o = n - c - w
            p = (choose(n, c) * choose(n - c, w)
                 * right ** float(c) * wrong ** float(w)
                 * other ** float(o))
            top = max(c, w, 1 if o > 0 else 0)  # Votos del ganador.
            tied = 0  # Respuestas empatadas en cabeza.
            if c == top:
                tied += 1
            if w == top:
                tied += 1
            if top == 1:
                tied += o
            if c == top:
                total += p / float(tied)  # Desempate al azar.
    return total


questions = [
    ("17×24: da 408, error frecuente 418", 0.60, 0.20),
    ("Problema difícil, errores variados", 0.35, 0.15),
    ("Boli y cuaderno: da 5, la trampa es 10", 0.30, 0.55),
]
votes = [1, 5, 25, 64]

print("1) Probabilidad de que gane la respuesta correcta al votar")
print("   " + "Respuestas:".ljust(38)
      + "".join(f"{v:6d}" for v in votes))
for name, right, wrong in questions:
    row = "".join(f"{majority_accuracy(right, wrong, n):6.2f}"
                  for n in votes)
    print("   " + name.ljust(38) + row)


def pass_at_k(p, k):
    # Al menos uno de los k intentos independientes acierta.
    return 1 - (1 - p) ** float(k)


# Cuatro problemas. Antes del entrenamiento, el modelo resuelve
# hasta los más difíciles de vez en cuando. Tras entrenarlo con
# recompensas, acierta más en los conocidos. Las soluciones que
# antes encontraba de vez en cuando casi desaparecen.
base = [0.60, 0.20, 0.05, 0.02]
tuned = [0.97, 0.80, 0.01, 0.00]
ks = [1, 4, 16, 64, 256]


def average(ps, k):
    s = 0.0
    for p in ps:
        s += pass_at_k(p, k)
    return s / float(len(ps))


print("\n2) pass@k: proporción de problemas resueltos al menos"
      " una vez en k intentos")
print("   Intentos k:         " + "".join(f"{k:6d}" for k in ks))
print("   Antes de entrenar:  "
      + "".join(f"{average(base, k):6.2f}" for k in ks))
print("   Después de entrenar:"
      + "".join(f"{average(tuned, k):6.2f}" for k in ks))
