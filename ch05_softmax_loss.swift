// Capítulo 5. Softmax, entropía cruzada y perplejidad — en Swift puro.
//
// Mostramos todo el mecanismo «de salida» de un modelo de lenguaje en un único paso de
// predicción: logits -> softmax -> probabilidades -> pérdida -> perplejidad.
//
// Ejecución:
//     swift ch05_softmax_loss.swift

import Foundation

// Los logits son los «valores en bruto» que daría la red para cuatro candidatos.
// Un array de pares (y no un diccionario), para conservar el orden al imprimir.
let logits: [(String, Double)] = [
    ("felpudo", 2.1), ("sofá", 0.8), ("mesa", -0.5), ("ventana", 0.1),
]

/// Convierte los logits en probabilidades. Restamos el máximo por estabilidad.
func softmax(_ scores: [(String, Double)]) -> [(String, Double)] {
    let m = scores.map { $0.1 }.max()!
    let exps = scores.map { ($0.0, exp($0.1 - m)) }   // paso 1: exponencial
    let Z = exps.reduce(0.0) { $0 + $1.1 }            // suma de normalización
    return exps.map { ($0.0, $0.1 / Z) }              // paso 2: división por la suma
}

func f(_ x: Double, _ d: Int = 3) -> String { String(format: "%.\(d)f", x) }

let probs = softmax(logits)

print("Probabilidades tras softmax (suman 1):")
for (w, p) in probs.sorted(by: { $0.1 > $1.1 }) {
    let bar = String(repeating: "█", count: Int((p * 30).rounded()))
    print("  \(w)\t\(f(p))  \(bar)")
}
let total = probs.reduce(0.0) { $0 + $1.1 }
print("  (comprobación de la suma: \(f(total)))")

// En el texto de entrenamiento estaba en realidad la palabra "felpudo": es la respuesta correcta.
let trueToken = "felpudo"
let pTrue = probs.first { $0.0 == trueToken }!.1
let loss = -log(pTrue)          // entropía cruzada de un paso
let ppl = exp(loss)             // perplejidad de un paso

print("\nToken correcto: \(trueToken)")
print("Pérdida -log(p): \(f(loss))")
print("Perplejidad e^loss: \(f(ppl, 2))  (≈ entre cuántas opciones duda el modelo)")

let pMesa = probs.first { $0.0 == "mesa" }!.1
print("\nSi el correcto fuera 'mesa': pérdida \(f(-log(pMesa))) — el castigo es mucho mayor.")
