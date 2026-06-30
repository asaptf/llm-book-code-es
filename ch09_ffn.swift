// Capítulo 9. La red feed-forward (FFN) del Transformer — en Swift puro.
//
// La FFN procesa CADA token por separado: expande su vector (normalmente ×4), lo
// pasa por la no linealidad GELU y lo comprime de vuelta. Es justo aquí, según se
// cree, donde se guarda la mayor parte de los «conocimientos» del modelo.
//
// Ejecución:
//     swift ch09_ffn.swift
//
// La versión de combate está en el repositorio companion: mini-gpt/Sources/MiniGPT/GPT.swift

import Foundation

// GELU — activación suave (aproximación vía tanh), como en GPT.
// Parecida a ReLU, pero sin codo: los valores negativos se atenúan de forma gradual.
func gelu(_ x: Double) -> Double {
    0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
}

// Capa lineal: y_i = (fila W_i · x) + b_i. El tamaño de la salida = el número de filas de W.
func linear(_ x: [Double], _ W: [[Double]], _ b: [Double]) -> [Double] {
    zip(W, b).map { row, bias in zip(x, row).reduce(bias) { $0 + $1.0 * $1.1 } }
}

let dModel = 4      // dimensión del vector de token
let dFF = 16        // dimensión interna «expandida» (×4)

// Rellenamos los pesos con una fórmula determinista (en vez de aleatorios), para que sea reproducible.
func w(_ i: Int, _ j: Int) -> Double { sin(Double(i * 7 + j * 3)) * 0.3 }
let W1 = (0..<dFF).map    { i in (0..<dModel).map { j in w(i, j) } }   // dFF × dModel
let b1 = [Double](repeating: 0.0, count: dFF)
let W2 = (0..<dModel).map { i in (0..<dFF).map    { j in w(i, j) } }   // dModel × dFF
let b2 = [Double](repeating: 0.0, count: dModel)

// FFN(x) = W2 · GELU(W1·x + b1) + b2
func ffn(_ x: [Double]) -> [Double] {
    let hidden = linear(x, W1, b1).map(gelu)   // expandido a dFF y aplicado GELU
    return linear(hidden, W2, b2)              // comprimido de vuelta a dModel
}

// Mostramos la forma de la activación GELU.
print("GELU atenúa los negativos de forma suave:")
for x in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
    print("  gelu(\(String(format: "%+.1f", x))) = \(String(format: "%+.3f", gelu(x)))")
}

let x = [1.0, 0.5, -0.5, 2.0]
print("\nEntrada FFN: \(x)")
print("Salida FFN:  \(ffn(x).map { ($0 * 1000).rounded() / 1000 })")
