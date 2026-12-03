# Capítulo 12. Por qué el preentrenamiento es «sin maestro»: el texto es su propia anotación.
#
# De un texto normal, sin ninguna anotación manual, sale un mar de ejemplos de
# entrenamiento «contexto → siguiente token». Lo mostramos con caracteres (como en el cap. 3).
#
# Ejecución:
#     python3 ch12_training_pairs.py

text = "gatito"
chars = list(text)

print(f'Del texto "{text}" obtenemos pares de entrenamiento (contexto → respuesta correcta):')
count = 0
for i in range(1, len(chars)):
    context = "".join(chars[:i])   # todo lo que hay a la izquierda
    target = chars[i]              # el siguiente carácter — esa es la «respuesta»
    print(f'  "{context}"\t→  \'{target}\'')
    count += 1
print(f"\nUna palabra de {len(chars)} caracteres dio {count} ejemplos de entrenamiento.")
print("Nadie anotó los datos a mano: la «respuesta correcta» ya estaba en el texto.")

# Escala: el número de ejemplos ≈ el número de tokens del corpus.
corpus_tokens = 1_000_000_000_000   # ~un billón de tokens (el orden de un modelo grande)
print(f"\nUn corpus de {corpus_tokens} tokens → aproximadamente otros tantos ejemplos de entrenamiento.")
print("Por eso basta con «simple texto»: en internet hay billones de tokens.")
