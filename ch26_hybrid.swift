// Capítulo 26. El coste del contexto largo y los modelos híbridos.
//
// Por cada token que lee, la atención convencional guarda una clave
// y un valor en cada capa (caché KV, capítulos 18 a 20). Cuanto más
// largo es el contexto, más crece la caché. Las capas lineales
// (familia Mamba, atención lineal) mantienen un estado de tamaño
// fijo. Cada token actualiza el estado y luego se descarta.
//
// Comparamos tres modelos de 48 capas. El primero usa atención en
// todas las capas. El híbrido la usa en una de cada cuatro y las
// demás son lineales. El tercero solo tiene capas lineales. Las
// dimensiones son orientativas, del orden de las de los modelos
// abiertos de 2025. Solo hace falta aritmética, sin MLX.
//
// Ejecución:
//     swift ch26_hybrid.swift

import Foundation

let layers = 48
// 8 cabezas KV × 128 valores × (K y V) × 2 bytes.
let kvBytesPerLayerPerToken = 8 * 128 * 2 * 2
// 16 cabezas × matriz de 128×128 × 2 bytes.
let stateBytesPerLayer = 16 * 128 * 128 * 2

func gib(_ bytes: Double) -> String {
    String(format: "%10.2f", bytes / 1_073_741_824)
}

// Memoria para la caché y el estado de una secuencia de n tokens.
func memory(tokens n: Int, attentionLayers: Int) -> Double {
    let linearLayers = layers - attentionLayers
    let cache = Double(n) * Double(attentionLayers)
        * Double(kvBytesPerLayerPerToken)
    let state = Double(linearLayers) * Double(stateBytesPerLayer)
    return cache + state
}

print("Modelo de \(layers) capas. Caché de atención:",
      "\(kvBytesPerLayerPerToken / 1024) KiB por capa y token.")
print("Estado por capa lineal: \(stateBytesPerLayer / 1024) KiB,",
      "sea cual sea el número de tokens.\n")
print("Memoria de la caché y el estado en GiB para una secuencia:")
print("       tokens   solo atención  híbrido 3:1    solo lineales")
for n in [1_000, 32_000, 128_000, 1_000_000] {
    let label = String(format: "%13d", n)
    print(label + "      "
          + gib(memory(tokens: n, attentionLayers: layers))
          + "   "
          + gib(memory(tokens: n, attentionLayers: layers / 4))
          + "       " + gib(memory(tokens: n, attentionLayers: 0)))
}

// En cada paso, una capa de atención lee todas las claves y valores
// hasta la posición actual. Omitimos los pesos y las escrituras
// del estado. Una capa lineal solo lee su propio estado.
let n = 1_000_000
// Cada valor ocupa 2 bytes.
let attentionReads = n * kvBytesPerLayerPerToken / 2
let linearReads = stateBytesPerLayer / 2
print("\nCon \(n) tokens de contexto, en cada paso de generación",
      "una capa lee de la memoria:")
print("  capa de atención: \(attentionReads) valores")
print("  capa lineal:      \(linearReads) valores")
