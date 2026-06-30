// Capítulo 22. Cuantización: cuánta memoria ocupan los pesos según la precisión.
//
// Una de las claves del futuro es ejecutar los LLM «en el dispositivo». La técnica
// principal es la cuantización: guardar los pesos no en 32/16 bits, sino en 8 o 4.
// Calculemos el ahorro. Pura aritmética, sin MLX.
//
// Ejecución:
//     swift ch22_quantization.swift

import Foundation

let params = 7_000_000_000   // 7 mil millones de parámetros — un modelo abierto «pequeño» típico

let formats: [(name: String, bits: Int)] = [
    ("fp32 (precisión completa)", 32),
    ("fp16 (la habitual en GPU)", 16),
    ("int8 (cuantización)      ", 8),
    ("int4 (agresiva)          ", 4),
]

let gib = 1_073_741_824.0   // bytes en un gigabyte (2^30)
print("Memoria para los pesos de un modelo de \(params / 1_000_000_000) mil millones de parámetros:")
for f in formats {
    let bytes = Double(params) * Double(f.bits) / 8.0   // bits → bytes
    print("  \(f.name): \(String(format: "%5.1f", bytes / gib)) GB")
}

print("""

int4 comprime el modelo 8 veces frente a fp32 — y un modelo de 7B cabe en la memoria de un portátil.
La calidad baja un poco, pero normalmente es tolerable. Este es el camino de los LLM «al dispositivo»
(Apple Silicon + MLX, llama.cpp y otros — ver «Por qué Swift» en la Introducción).
""")
