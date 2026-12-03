# Capítulo 16. Cuántos parámetros tiene nuestro mini-GPT — en Python puro.
#
# Contamos el número de pesos entrenables a partir de los hiperparámetros, repitiendo la
# estructura de GPT.swift del repositorio. Ayuda a sentir de qué se compone el tamaño del
# modelo (y a comprobar la fórmula ~12·d²·N del capítulo 11).
#
# Ejecución:
#     python3 ch16_paramcount.py

# Hiperparámetros por defecto de Config.swift.
n_embd = 128
n_head = 4
n_layer = 4
block_size = 64
vocab_size = 65            # aproximadamente tantos caracteres únicos en la muestra de Shakespeare
mlp_hidden = 4 * n_embd    # la expansión clásica ×4 de la FFN


def linear(in_dim, out_dim, bias):
    """Capa lineal: in_dim*out_dim pesos + (opcionalmente) out_dim sesgos."""
    return in_dim * out_dim + (out_dim if bias else 0)


layer_norm = 2 * n_embd   # escala (γ) y desplazamiento (β) entrenables

# Un bloque del Transformer (como en GPT.swift):
attn = 4 * linear(n_embd, n_embd, bias=False)   # Q, K, V y la proyección de salida — sin bias
mlp = linear(n_embd, mlp_hidden, bias=True) + linear(mlp_hidden, n_embd, bias=True)
block = layer_norm + attn + layer_norm + mlp    # ln1 + atención + ln2 + FFN

# Todo el modelo:
token_emb = vocab_size * n_embd                  # la tabla de embeddings de tokens
pos_emb = block_size * n_embd                    # la tabla de embeddings de posiciones
head = linear(n_embd, vocab_size, bias=False)    # la proyección a logits
total = token_emb + pos_emb + n_layer * block + layer_norm + head   # + LayerNorm final

print(f"Parámetros del mini-GPT (nEmbd={n_embd}, nLayer={n_layer}, nHead={n_head}, vocab={vocab_size}):")
print(f"  embeddings de tokens   : {token_emb}")
print(f"  embeddings de posición : {pos_emb}")
print(f"  un bloque              : {block}  × {n_layer} capas = {n_layer * block}")
print(f"  LayerNorm final        : {layer_norm}")
print(f"  cabeza (logits)        : {head}")
print("  ─────────────")
print(f"  TOTAL: {total}  (≈ {total / 1e6:.2f} millones de parámetros)")
print("\nCompara: GPT-2 (small) — 124 millones, GPT-3 — 175 mil millones. El nuestro es de juguete, y eso es bueno para aprender.")
