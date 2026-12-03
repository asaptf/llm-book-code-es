# Capítulo 15. La lógica de datos y tokenizador de mini-gpt — en Python puro.
#
# Es una versión simplificada y autosuficiente del Corpus.swift del repositorio companion:
# vocabulario → codificación → train/val split → batch (x, y), donde y es x desplazado
# una posición (para cada posición, y guarda el «siguiente carácter»).
# La versión de combate (con tensores MLX) está en mini-gpt/Sources/MiniGPT/Corpus.swift.
#
# Ejecución:
#     python3 ch15_corpus_demo.py

text = "hola, mundo! hola, GPT!"

# 1. Vocabulario = caracteres únicos, ordenados (determinismo entre ejecuciones).
itos = sorted(set(text))
stoi = {c: i for i, c in enumerate(itos)}


def encode(s):
    return [stoi[c] for c in s if c in stoi]


def decode(ids):
    return "".join(itos[i] for i in ids)


data = encode(text)
print(f"Texto: {text}")
print(f"Tamaño del vocabulario: {len(itos)} caracteres")
print(f"Codificado en {len(data)} tokens")

# 2. train/val split — el primer 90% para entrenar, la cola para validación.
split_point = int(len(data) * 0.9)
train_data = data[:split_point]
val_data = data[split_point:]
print(f"train/val: {len(train_data)} / {len(val_data)}")

# 3. Un ejemplo de entrenamiento: x = la ventana, y = la misma ventana, desplazada 1 carácter.
block_size = 8
i = 0   # fijamos el inicio para una salida reproducible (en el entrenamiento es aleatorio)
x = train_data[i:i + block_size]
y = train_data[i + 1:i + 1 + block_size]
print(f'\nx (contexto): {x}  → "{decode(x)}"')
print(f'y (objetivo): {y}  → "{decode(y)}"')

# Una ventana de block_size caracteres = block_size ejemplos «contexto → siguiente carácter»:
print("\nQué aprendemos en esta ventana:")
for t in range(block_size):
    ctx = decode(x[:t + 1])
    nxt = decode([y[t]])
    print(f"  \"{ctx}\" → '{nxt}'")
