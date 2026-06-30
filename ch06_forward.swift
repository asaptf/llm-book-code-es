// Capítulo 6. Forward pass de una red neuronal minúscula — en Swift puro.
//
// Una red de dos capas: 3 entradas -> capa oculta de 4 neuronas (ReLU) -> 1 salida.
// Sin bibliotecas de ML: se ve cada multiplicación.
//
// Ejecución:
//     swift ch06_forward.swift

import Foundation

/// Activación ReLU: lo negativo a cero, lo positivo lo dejamos pasar.
func relu(_ x: Double) -> Double { max(0.0, x) }

/// Activación identidad — «dejar tal cual» (para la capa de salida).
func identity(_ x: Double) -> Double { x }

/// Una neurona: suma ponderada de las entradas + sesgo (sin activación).
func neuron(_ x: [Double], _ w: [Double], _ b: Double) -> Double {
    zip(x, w).reduce(0.0) { $0 + $1.0 * $1.1 } + b
}

/// Capa: aplicamos cada neurona (fila de W) a la entrada x, luego la activación.
func layer(_ x: [Double], _ W: [[Double]], _ b: [Double],
           _ activation: (Double) -> Double) -> [Double] {
    zip(W, b).map { activation(neuron(x, $0.0, $0.1)) }
}

// --- Pesos de la red (en la realidad se aprenden; aquí están puestos a mano) ---
let W1: [[Double]] = [
    [0.5, -0.2, 0.1],
    [0.3, 0.8, -0.5],
    [-0.4, 0.2, 0.9],
    [0.1, 0.1, 0.1],
]
let b1 = [0.0, 0.1, -0.2, 0.05]

let W2: [[Double]] = [[0.7, -0.6, 0.2, 1.0]]   // una neurona de salida, 4 pesos
let b2 = [0.0]

/// Pasada hacia delante: entrada -> capa oculta (ReLU) -> salida (sin activación).
func forward(_ x: [Double]) -> (h: [Double], y: [Double]) {
    let h = layer(x, W1, b1, relu)
    let y = layer(h, W2, b2, identity)
    return (h, y)
}

let x = [1.0, 2.0, -1.0]
let (h, y) = forward(x)
func r(_ v: [Double]) -> [Double] { v.map { ($0 * 1000).rounded() / 1000 } }
print("Entrada:      \(x)")
print("Capa oculta:  \(r(h))")
print("Salida de la red: \(r(y))")
