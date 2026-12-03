# Capítulo 22. Cuantización: cuánta memoria ocupan los pesos según la precisión.
#
# Una de las claves del futuro es ejecutar los LLM «en el dispositivo». La técnica
# principal es la cuantización: guardar los pesos no en 32/16 bits, sino en 8 o 4.
# Calculemos el ahorro. Pura aritmética.
#
# Ejecución:
#     python3 ch22_quantization.py

params = 7_000_000_000   # 7 mil millones de parámetros — un modelo abierto «pequeño» típico

formats = [
    ("fp32 (precisión completa)", 32),
    ("fp16 (la habitual en GPU)", 16),
    ("int8 (cuantización)      ", 8),
    ("int4 (agresiva)          ", 4),
]

gib = 1_073_741_824.0   # bytes en un gigabyte (2^30)
print(f"Memoria para los pesos de un modelo de {params // 1_000_000_000} mil millones de parámetros:")
for name, bits in formats:
    size = params * bits / 8.0   # bits → bytes
    print(f"  {name}: {size / gib:5.1f} GB")

print("""
int4 comprime el modelo 8 veces frente a fp32 — y un modelo de 7B cabe en la memoria de un portátil.
La calidad baja un poco, pero normalmente es tolerable. Este es el camino de los LLM «al dispositivo»
(Apple Silicon + MLX, llama.cpp y otros — ver «Por qué Swift» en la Introducción).""")
