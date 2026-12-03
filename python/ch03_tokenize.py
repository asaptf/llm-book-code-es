# Capítulo 3. Tokenización desde cero — en Python puro.
#
# El tokenizador más simple: por caracteres. Construimos un vocabulario con los
# caracteres únicos del texto y aprendemos a codificar el texto en números y a la
# inversa. Los modelos reales añaden encima las fusiones BPE (ver el repositorio
# companion, mini-gpt/Sources/MiniGPT/Corpus.swift), pero la idea «texto ↔ lista de
# números» es exactamente esta.
#
# Ejecución:
#     python3 ch03_tokenize.py

text = "La tokenización es sencilla."

# 1. Vocabulario: caracteres únicos del texto, ordenados para que sea reproducible.
chars = sorted(set(text))

# 2. Dos tablas de correspondencias: carácter -> número y número -> carácter.
stoi = {c: i for i, c in enumerate(chars)}   # string-to-index
itos = {i: c for i, c in enumerate(chars)}   # index-to-string


# 3. encode: texto -> lista de token id. decode: a la inversa.
def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


ids = encode(text)

print(f"Texto original: {text}")
print(f"Tamaño del vocabulario: {len(chars)} caracteres")
print(f"Caracteres en el texto: {len(text)}, tokens: {len(ids)}")
print(f"Tokens (id): {ids}")
print("-" * 40)

# Mostramos la correspondencia de los primeros caracteres con sus números.
for c in chars[:8]:
    print(f"  '{c}' → {stoi[c]}")

print("-" * 40)
# Comprobamos la reversibilidad: lista de id -> texto original sin pérdidas.
restored = decode(ids)
print(f"Reconstruido: {restored}")
assert restored == text, "¡La tokenización debe ser reversible!"
print("Reversibilidad confirmada ✓")
