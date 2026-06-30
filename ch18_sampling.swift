// Capítulo 18. Estrategias de muestreo: temperatura, top-k, top-p — en Swift puro.
//
// Tomamos una distribución de logits fija y miramos cómo distintas «perillas» cambian
// las probabilidades de elegir el siguiente token. Es la matemática que hay dentro de
// sampleNextCharacter de Training.swift (repositorio companion).
//
// Ejecución:
//     swift ch18_sampling.swift

import Foundation

let vocab = ["el", "un", "gato", "perro", "cuántico"]
let logits: [Double] = [2.0, 1.5, 1.0, 0.5, -1.0]   // «valores en bruto» del modelo

// softmax con temperatura: los logits se dividen por t antes de la exponencial.
func softmax(_ xs: [Double], temperature t: Double = 1.0) -> [Double] {
    let scaled = xs.map { $0 / t }
    let m = scaled.max()!
    let e = scaled.map { exp($0 - m) }
    let s = e.reduce(0, +)
    return e.map { $0 / s }
}

func show(_ title: String, _ probs: [Double]) {
    print(title)
    for (w, p) in zip(vocab, probs) {
        let name = w.padding(toLength: 9, withPad: " ", startingAt: 0)
        let bar = String(repeating: "█", count: Int((p * 40).rounded()))
        print("  \(name) \(String(format: "%.3f", p)) \(bar)")
    }
    print("")
}

// 1. Temperatura: <1 afila (más segura), >1 suaviza (más arriesgada).
show("temperature = 1.0 (tal cual):", softmax(logits))
show("temperature = 0.5 (prudente):", softmax(logits, temperature: 0.5))
show("temperature = 1.5 (atrevido):", softmax(logits, temperature: 1.5))

// 2. top-k: dejar los k más probables, el resto a cero, y renormalizar.
func topK(_ probs: [Double], _ k: Int) -> [Double] {
    let threshold = probs.sorted(by: >)[k - 1]   // la k-ésima probabilidad mayor
    let kept = probs.map { $0 >= threshold ? $0 : 0.0 }
    let s = kept.reduce(0, +)
    return kept.map { $0 / s }
}
show("top-k = 2 (solo los 2 mejores):", topK(softmax(logits), 2))

// 3. top-p (nucleus): dejar el conjunto más pequeño con probabilidad sumada >= p.
func topP(_ probs: [Double], _ p: Double) -> [Double] {
    let order = probs.indices.sorted { probs[$0] > probs[$1] }   // índices por orden decreciente
    var cumulative = 0.0
    var keep = Set<Int>()
    for i in order {
        keep.insert(i)
        cumulative += probs[i]
        if cumulative >= p { break }   // en cuanto acumulamos p — parar
    }
    let kept = probs.indices.map { keep.contains($0) ? probs[$0] : 0.0 }
    let s = kept.reduce(0, +)
    return kept.map { $0 / s }
}
show("top-p = 0.9 (núcleo del 90%):", topP(softmax(logits), 0.9))
