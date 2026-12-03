# Capítulo 19. El montaje de un prompt few-shot — en Python puro.
#
# «Aprendizaje en contexto» (few-shot): NO ajustamos el modelo, solo metemos en el
# prompt unos cuantos ejemplos «entrada → respuesta». El modelo continúa el patrón sobre
# una entrada nueva. Mostramos cómo se arma un prompt así a partir de sus partes.
#
# Ejecución:
#     python3 ch19_fewshot.py

task = "Determina el sentimiento de la reseña: positivo o negativo."
shots = [   # pares (entrada, respuesta)
    ("Película excelente, la recomiendo a todos.", "positivo"),
    ("Aburrida, me fui a la mitad.", "negativo"),
    ("La mejor compra del año.", "positivo"),
]
query = "Dinero tirado, no la compréis."


def build_few_shot(task, shots, query):
    p = task + "\n\n"
    for inp, out in shots:
        p += f"Reseña: {inp}\nSentimiento: {out}\n\n"   # ejemplos-muestra
    p += f"Reseña: {query}\nSentimiento:"               # el modelo continuará JUSTO aquí
    return p


print("El prompt que de verdad va al modelo:")
print("-" * 52)
print(build_few_shot(task, shots, query))
print(" ⟵ aquí el modelo añadirá «negativo», siguiendo el patrón")
print("-" * 52)
print("Sin ajuste alguno: los ejemplos del prompt fijan el patrón, y la predicción")
print("del siguiente token lo continúa de forma natural con la respuesta correcta.")
