# Capítulo 19. Los parámetros de DeepSeek-V3 según su configuración.
#
# Aplicamos las cuentas de ch16_paramcount.py a un modelo de
# 671 mil millones de parámetros. Los datos proceden del config.json
# y del informe técnico de DeepSeek-V3. Basta con las dimensiones
# de las matrices para hacer las cuentas sin descargar los pesos.
#
# 1) Parámetros totales y activos por token en la mezcla de expertos.
# 2) Memoria que ocupan los pesos con distintas precisiones.
# 3) Tamaño de la caché KV con atención convencional y con MLA,
#    que comprime las claves y los valores.
#
# Ejecución:
#     python3 ch19_deepseek.py

# --- Configuración de DeepSeek-V3 (config.json) ---
vocab = 129_280  # tamaño del vocabulario
d = 7168  # dimensión del vector (hidden_size)
layers = 61  # capas del Transformer
dense_layers = 3  # tres capas con FFN convencional, el resto con MoE
dense_hidden = 18_432  # anchura de la FFN convencional
expert_hidden = 2048  # anchura de la FFN de un experto
routed_experts = 256  # expertos entre los que elige el enrutador
shared_experts = 1  # experto compartido, activo en cada token
active_experts = 8  # expertos seleccionados por token
heads = 128  # cabezas de atención
q_rank = 1536  # dimensión de la consulta comprimida (MLA)
kv_rank = 512  # dimensión de K y V comprimidos (MLA)
head_dim = 128  # dimensión de K, Q y V por cabeza
rope_dim = 64  # parte de la cabeza que usa RoPE

# El mini-GPT del capítulo 16, como referencia.
mini_gpt = 814_848


def linear(in_dim, out_dim):  # sin sesgos
    return in_dim * out_dim


def ffn(hidden):  # SwiGLU usa tres matrices en vez de dos
    return 3 * linear(d, hidden)


# MLA proyecta la consulta y el par clave-valor a menos dimensiones.
attention = (
    linear(d, q_rank) + q_rank  # Comprime Q y normaliza.
    # Expande Q por cabeza.
    + linear(q_rank, heads * (head_dim + rope_dim))
    # Comprime K y V y normaliza.
    + linear(d, kv_rank + rope_dim) + kv_rank
    + linear(kv_rank, heads * (head_dim + head_dim))  # Expande K y V.
    + linear(heads * head_dim, d)  # Proyección de salida.
)
norms = 2 * d  # dos normalizaciones por capa

expert = ffn(expert_hidden)
# puntuación y ajuste de carga por experto
router = linear(d, routed_experts) + routed_experts
moe_all = (routed_experts + shared_experts) * expert + router
moe_active = (active_experts + shared_experts) * expert + router
moe_layers = layers - dense_layers

# tabla de tokens de entrada y proyección de logits de salida
embeddings = 2 * vocab * d
common = (embeddings + layers * (attention + norms)
          + dense_layers * ffn(dense_hidden) + d)
total = common + moe_layers * moe_all
active = common + moe_layers * moe_active
# cada token usa una fila de la tabla de entrada
per_token = active - vocab * d + d


def billions(n):
    return f"{n / 1e9:.1f}"


print("1) Parámetros de DeepSeek-V3:")
print(f"  Atención (MLA), una capa: {attention}")
print(f"  Un experto:               {expert}")
print(f"  Una capa MoE:             {moe_all}"
      f" (los {routed_experts + shared_experts} expertos)")
print(f"  Total:                    {billions(total)} mil millones")
print(f"  Activos por token:        {billions(active)} mil millones"
      f" ({100 * active / total:.1f} %)")
print(f"  Tiene {total // mini_gpt} veces los parámetros"
      " del mini-GPT del capítulo 16.")

print(f"\n2) Memoria para los pesos: los {billions(total)} mil"
      " millones de parámetros deben caber en memoria.")
for name, nbytes in [("bf16", 2.0), ("fp8 ", 1.0), ("int4", 0.5)]:
    all_gb = total * nbytes / 1e9
    read = per_token * nbytes / 1e9
    print(f"  {name}: {all_gb:5.0f} GB de pesos,"
          f" ≈ {read:4.1f} GB de lectura por paso para una consulta.")

# La caché KV guarda datos de cada token para evitar recalcularlos.
# atención convencional: K y V de todas las cabezas
mha_per_token = layers * 2 * heads * head_dim
# MLA: vector comprimido y parte con RoPE
mla_per_token = layers * (kv_rank + rope_dim)
context = 128 * 1024  # contexto de 128 mil tokens


def gib(numbers):
    return f"{numbers * 2 / 1_073_741_824:.1f}"


print("\n3) Valores de la caché KV por token (2 bytes en bf16):")
print(f"  Atención convencional (K y V de 128 por cabeza): "
      f"{mha_per_token}")
print(f"  MLA: {mla_per_token}"
      f" ({mha_per_token / mla_per_token:.0f} veces menos)")
print(f"  Con {context} tokens: {gib(mha_per_token * context)} GiB"
      f" frente a {gib(mla_per_token * context)} GiB")
