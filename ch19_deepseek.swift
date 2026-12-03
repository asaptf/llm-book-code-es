// Capítulo 19. Los parámetros de DeepSeek-V3 según su configuración.
//
// Aplicamos las cuentas de ch16_paramcount.swift a un modelo de
// 671 mil millones de parámetros. Los datos proceden del config.json
// y del informe técnico de DeepSeek-V3. Basta con las dimensiones
// de las matrices para hacer las cuentas sin descargar los pesos.
//
// 1) Parámetros totales y activos por token en la mezcla de expertos.
// 2) Memoria que ocupan los pesos con distintas precisiones.
// 3) Tamaño de la caché KV con atención convencional y con MLA,
//    que comprime las claves y los valores.
//
// Ejecución:
//     swift ch19_deepseek.swift

import Foundation

// --- Configuración de DeepSeek-V3 (config.json) ---
let vocab = 129_280  // tamaño del vocabulario
let d = 7168  // dimensión del vector (hidden_size)
let layers = 61  // capas del Transformer
// tres capas con FFN convencional, el resto con MoE
let denseLayers = 3
let denseHidden = 18_432  // anchura de la FFN convencional
let expertHidden = 2048  // anchura de la FFN de un experto
let routedExperts = 256  // expertos entre los que elige el enrutador
let sharedExperts = 1  // experto compartido, activo en cada token
let activeExperts = 8  // expertos seleccionados por token
let heads = 128  // cabezas de atención
let qRank = 1536  // dimensión de la consulta comprimida (MLA)
let kvRank = 512  // dimensión de K y V comprimidos (MLA)
let headDim = 128  // dimensión de K, Q y V por cabeza
let ropeDim = 64  // parte de la cabeza que usa RoPE

// El mini-GPT del capítulo 16, como referencia.
let miniGPT = 814_848

// sin sesgos
func linear(_ inDim: Int, _ outDim: Int) -> Int { inDim * outDim }
// SwiGLU usa tres matrices en vez de dos
func ffn(_ hidden: Int) -> Int { 3 * linear(d, hidden) }

// MLA proyecta la consulta y el par clave-valor a menos dimensiones.
let attention =
    linear(d, qRank) + qRank +  // Comprime Q y normaliza.
    // Expande Q por cabeza.
    linear(qRank, heads * (headDim + ropeDim)) +
    // Comprime K y V y normaliza.
    linear(d, kvRank + ropeDim) + kvRank +
    linear(kvRank, heads * (headDim + headDim)) +  // Expande K y V.
    linear(heads * headDim, d)  // Proyección de salida.
let norms = 2 * d  // dos normalizaciones por capa

let expert = ffn(expertHidden)
// puntuación y ajuste de carga por experto
let router = linear(d, routedExperts) + routedExperts
let moeAll = (routedExperts + sharedExperts) * expert + router
let moeActive = (activeExperts + sharedExperts) * expert + router
let moeLayers = layers - denseLayers

// tabla de tokens de entrada y proyección de logits de salida
let embeddings = 2 * vocab * d
let common = embeddings + layers * (attention + norms)
    + denseLayers * ffn(denseHidden) + d
let total = common + moeLayers * moeAll
let active = common + moeLayers * moeActive
// cada token usa una fila de la tabla de entrada
let perToken = active - vocab * d + d

func billions(_ n: Int) -> String {
    String(format: "%.1f", Double(n) / 1e9)
}

print("1) Parámetros de DeepSeek-V3:")
print("  Atención (MLA), una capa: \(attention)")
print("  Un experto:               \(expert)")
print("  Una capa MoE:             \(moeAll)",
      "(los \(routedExperts + sharedExperts) expertos)")
print("  Total:                    \(billions(total)) mil millones")
print("  Activos por token:        \(billions(active)) mil millones",
      String(format: "(%.1f %%)",
             100 * Double(active) / Double(total)))
print("  Tiene \(total / miniGPT) veces los parámetros",
      "del mini-GPT del capítulo 16.")

print("\n2) Memoria para los pesos: los \(billions(total)) mil",
      "millones de parámetros deben caber en memoria.")
for (name, bytes) in [("bf16", 2.0), ("fp8 ", 1.0), ("int4", 0.5)] {
    let all = Double(total) * bytes / 1e9
    let read = Double(perToken) * bytes / 1e9
    print("  \(name): \(String(format: "%5.0f", all)) GB de pesos,",
          "≈ \(String(format: "%4.1f", read)) GB de lectura por paso",
          "para una consulta.")
}

// La caché KV guarda datos de cada token para evitar recalcularlos.
// atención convencional: K y V de todas las cabezas
let mhaPerToken = layers * 2 * heads * headDim
// MLA: vector comprimido y parte con RoPE
let mlaPerToken = layers * (kvRank + ropeDim)
let context = 128 * 1024  // contexto de 128 mil tokens
func gib(_ numbers: Int) -> String {
    String(format: "%.1f", Double(numbers * 2) / 1_073_741_824)
}

print("\n3) Valores de la caché KV por token (2 bytes en bf16):")
print("  Atención convencional (K y V de 128 por cabeza):",
      mhaPerToken)
print("  MLA: \(mlaPerToken)",
      String(format: "(%.0f veces menos)",
             Double(mhaPerToken) / Double(mlaPerToken)))
print("  Con \(context) tokens: \(gib(mhaPerToken * context)) GiB",
      "frente a \(gib(mlaPerToken * context)) GiB")
