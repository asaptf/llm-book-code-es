// Capítulo 8. Autoatención (self-attention) con máscara causal — en Swift puro.
//
// Mostramos el corazón del Transformer en tres tokens de juguete: cómo cada palabra
// reúne contexto comparando su consulta (Q) con las claves (K) de las demás palabras y
// sumando sus valores (V) con los pesos de atención. La máscara causal prohíbe
// «espiar el futuro», justo como en la generación de GPT.
//
// Ejecución:
//     swift ch08_attention.swift
//
// La implementación completa de la atención multicabeza está en el repositorio companion:
//   mini-gpt/Sources/MiniGPT/GPT.swift

import Foundation

// 3 tokens, embeddings de dimensión d = 4 (de juguete).
let X: [[Double]] = [
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
]
let n = X.count
let d = X[0].count
let scale = 1.0 / Double(d).squareRoot()   // el divisor 1/√d para estabilidad

// Proyecciones Q, K, V. Para centrarnos en la idea misma de la atención, tomamos
// matrices identidad → Q = K = V = X. En un modelo real, son las matrices
// entrenables Wq, Wk, Wv (ver el recuadro de ingeniería del capítulo).
let Q = X, K = X, V = X

func dot(_ a: [Double], _ b: [Double]) -> Double {
    zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }
}

func softmax(_ xs: [Double]) -> [Double] {
    let m = xs.max()!
    let e = xs.map { exp($0 - m) }
    let s = e.reduce(0.0, +)
    return e.map { $0 / s }
}

// Para cada token i calculamos la atención sobre los tokens j (máscara causal: j <= i).
for i in 0..<n {
    // 1. score(i, j) = (Q_i · K_j) / √d — pero solo para j <= i (no miramos hacia delante).
    var scores: [Double] = []
    for j in 0...i { scores.append(dot(Q[i], K[j]) * scale) }

    // 2. softmax sobre las posiciones disponibles → pesos de atención (suman 1).
    let weights = softmax(scores)

    // 3. salida = suma ponderada de los valores V_j.
    var out = [Double](repeating: 0.0, count: d)
    for j in 0...i {
        for k in 0..<d { out[k] += weights[j] * V[j][k] }
    }

    let w = weights.map { String(format: "%.2f", $0) }.joined(separator: ", ")
    let o = out.map { String(format: "%.2f", $0) }.joined(separator: ", ")
    print("token \(i + 1): pesos=[\(w)]  →  salida=[\(o)]")
}
