# Capítulo 4. Similitud del coseno de embeddings — en Python puro.
#
# Sin bibliotecas de ML: fijamos vectores de juguete a mano y miramos quién se parece
# a quién. El objetivo es ver que «cercanía de significado» = «cercanía de las
# direcciones de los vectores».
#
# Ejecución:
#     python3 ch04_similarity.py

import math

# Embeddings de juguete de 3 dimensiones. En la realidad son cientos/miles y se aprenden.
# Aquí hemos hecho nosotros «el papel del entrenamiento»: en los animales es grande la 1.ª
# coordenada; en lo de construcción, la 3.ª.
emb = {
    "gato":     [0.9, 0.1, 0.0],
    "gata":     [0.8, 0.2, 0.0],
    "perro":    [0.7, 0.1, 0.1],
    "cachorro": [0.6, 0.2, 0.1],
    "hormigón": [0.0, 0.1, 0.9],
    "ladrillo": [0.1, 0.0, 0.8],
}


def cos_sim(a, b):
    """Coseno del ángulo entre vectores: a·b / (|a|·|b|). Rango [-1, 1]."""
    dot = sum(x * y for x, y in zip(a, b))    # producto escalar
    na = math.sqrt(sum(x * x for x in a))     # longitud (norma) del vector a
    nb = math.sqrt(sum(x * x for x in b))     # longitud (norma) del vector b
    return dot / (na * nb)


def nearest(word):
    """Encuentra la palabra más parecida (salvo ella misma)."""
    others = [(w, cos_sim(emb[word], v)) for w, v in emb.items() if w != word]
    return max(others, key=lambda pair: pair[1])


def f(x):
    return f"{x:.3f}"


print("Similitud por pares (1.0 = misma dirección, 0 = sin relación):")
print(f"  gato ↔ gata        : {f(cos_sim(emb['gato'], emb['gata']))}")
print(f"  gato ↔ perro       : {f(cos_sim(emb['gato'], emb['perro']))}")
print(f"  gato ↔ hormigón    : {f(cos_sim(emb['gato'], emb['hormigón']))}")
print(f"  hormigón ↔ ladrillo: {f(cos_sim(emb['hormigón'], emb['ladrillo']))}")
print("\nEl vecino más cercano de cada palabra:")
for w in sorted(emb):
    best, score = nearest(w)
    print(f"  {w} → {best} ({f(score)})")
