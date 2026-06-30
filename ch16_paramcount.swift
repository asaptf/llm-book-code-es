// Capítulo 16. Cuántos parámetros tiene nuestro mini-GPT — en Swift puro (sin MLX).
//
// Contamos el número de pesos entrenables a partir de los hiperparámetros, repitiendo la
// estructura de GPT.swift del repositorio. Ayuda a sentir de qué se compone el tamaño del
// modelo (y a comprobar la fórmula ~12·d²·N del capítulo 11).
//
// Ejecución:
//     swift ch16_paramcount.swift

import Foundation

// Hiperparámetros por defecto de Config.swift.
let nEmbd = 128
let nHead = 4
let nLayer = 4
let blockSize = 64
let vocabSize = 65          // aproximadamente tantos caracteres únicos en la muestra de Shakespeare
let mlpHidden = 4 * nEmbd   // la expansión clásica ×4 de la FFN

// Capa lineal: inDim*outDim pesos + (opcionalmente) outDim sesgos.
func linear(_ inDim: Int, _ outDim: Int, bias: Bool) -> Int {
    inDim * outDim + (bias ? outDim : 0)
}
let layerNorm = 2 * nEmbd   // escala (γ) y desplazamiento (β) entrenables

// Un bloque del Transformer (como en GPT.swift):
let attn = 4 * linear(nEmbd, nEmbd, bias: false)   // Q, K, V y la proyección de salida — sin bias
let mlp = linear(nEmbd, mlpHidden, bias: true) + linear(mlpHidden, nEmbd, bias: true)
let block = layerNorm /*ln1*/ + attn + layerNorm /*ln2*/ + mlp

// Todo el modelo:
let tokenEmb = vocabSize * nEmbd     // la tabla de embeddings de tokens
let posEmb = blockSize * nEmbd       // la tabla de embeddings de posiciones
let head = linear(nEmbd, vocabSize, bias: false)   // la proyección a logits
let total = tokenEmb + posEmb + nLayer * block + layerNorm /*lnFinal*/ + head

print("Parámetros del mini-GPT (nEmbd=\(nEmbd), nLayer=\(nLayer), nHead=\(nHead), vocab=\(vocabSize)):")
print("  embeddings de tokens   : \(tokenEmb)")
print("  embeddings de posición : \(posEmb)")
print("  un bloque              : \(block)  × \(nLayer) capas = \(nLayer * block)")
print("  LayerNorm final        : \(layerNorm)")
print("  cabeza (logits)        : \(head)")
print("  ─────────────")
print("  TOTAL: \(total)  (≈ \(String(format: "%.2f", Double(total) / 1e6)) millones de parámetros)")
print("\nCompara: GPT-2 (small) — 124 millones, GPT-3 — 175 mil millones. El nuestro es de juguete, y eso es bueno para aprender.")
