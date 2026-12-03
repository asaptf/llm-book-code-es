# Capítulo 26. El coste del contexto largo y los modelos híbridos.
#
# Por cada token que lee, la atención convencional guarda una clave
# y un valor en cada capa (caché KV, capítulos 18 a 20). Cuanto más
# largo es el contexto, más crece la caché. Las capas lineales
# (familia Mamba, atención lineal) mantienen un estado de tamaño
# fijo. Cada token actualiza el estado y luego se descarta.
#
# Comparamos tres modelos de 48 capas. El primero usa atención en
# todas las capas. El híbrido la usa en una de cada cuatro y las
# demás son lineales. El tercero solo tiene capas lineales. Las
# dimensiones son orientativas, del orden de las de los modelos
# abiertos de 2025. Solo hace falta aritmética.
#
# Ejecución:
#     python3 ch26_hybrid.py

layers = 48
# 8 cabezas KV × 128 valores × (K y V) × 2 bytes.
kv_bytes_per_layer_per_token = 8 * 128 * 2 * 2
# 16 cabezas × matriz de 128×128 × 2 bytes.
state_bytes_per_layer = 16 * 128 * 128 * 2


def gib(b):
    return f"{b / 1_073_741_824:10.2f}"


def memory(n, attention_layers):
    """Memoria de la caché y el estado para n tokens."""
    linear_layers = layers - attention_layers
    cache = n * attention_layers * kv_bytes_per_layer_per_token
    state = linear_layers * state_bytes_per_layer
    return float(cache + state)


print(f"Modelo de {layers} capas. Caché de atención: "
      f"{kv_bytes_per_layer_per_token // 1024} KiB por capa y token.")
print(f"Estado por capa lineal: {state_bytes_per_layer // 1024} KiB,"
      " sea cual sea el número de tokens.\n")
print("Memoria de la caché y el estado en GiB para una secuencia:")
print("       tokens   solo atención  híbrido 3:1    solo lineales")
for n in [1_000, 32_000, 128_000, 1_000_000]:
    print(f"{n:13d}" + "      " + gib(memory(n, layers))
          + "   " + gib(memory(n, layers // 4))
          + "       " + gib(memory(n, 0)))

# En cada paso, una capa de atención lee todas las claves y valores
# hasta la posición actual. Omitimos los pesos y las escrituras
# del estado. Una capa lineal solo lee su propio estado.
n = 1_000_000
# Cada valor ocupa 2 bytes.
attention_reads = n * kv_bytes_per_layer_per_token // 2
linear_reads = state_bytes_per_layer // 2
print(f"\nCon {n} tokens de contexto, en cada paso de generación"
      " una capa lee de la memoria:")
print(f"  capa de atención: {attention_reads} valores")
print(f"  capa lineal:      {linear_reads} valores")
