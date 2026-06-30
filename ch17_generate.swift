// Capítulo 17. Generación autorregresiva — de juguete, en Swift puro (sin MLX).
//
// La generate() real de Training.swift hace funcionar un modelo entrenado. Para mostrar
// el BUCLE de generación en sí de forma ejecutable, sustituimos el modelo por una
// estadística de bigramas simplísima: por el último carácter tomamos la distribución del
// siguiente a partir de las frecuencias en el texto, muestreamos con temperatura, añadimos
// y repetimos. El bucle es exactamente como en generate().
//
// Ejecución:
//     swift ch17_generate.swift

import Foundation

// Generador con semilla (SplitMix64), para que la salida sea reproducible entre ejecuciones.
struct SplitMix64: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
var rng = SplitMix64(seed: 7)

let text = "ser o no ser esa es la cuestion si es mas noble para el alma sufrir"

// Bigramas: para cada carácter, los conteos de qué carácter venía después.
var counts: [Character: [Character: Int]] = [:]
let chars = Array(text)
for i in 0 ..< (chars.count - 1) {
    counts[chars[i], default: [:]][chars[i + 1], default: 0] += 1
}

// Muestreamos el siguiente carácter: logits = log(conteo), dividimos por la temperatura,
// softmax, sacamos de una distribución categórica. (Lo mismo que sampleNextCharacter.)
func sampleNext(after c: Character, temperature: Double) -> Character? {
    guard let next = counts[c], !next.isEmpty else { return nil }
    // Ordenamos por carácter: si no, el orden de recorrido del diccionario es aleatorio entre
    // ejecuciones (Swift aleatoriza el hash) y la salida no sería reproducible.
    let items = next.sorted { $0.key < $1.key }
    let scores = items.map { log(Double($0.value)) / temperature }
    let m = scores.max()!
    var probs = scores.map { exp($0 - m) }
    let sum = probs.reduce(0, +)
    probs = probs.map { $0 / sum }
    let r = Double.random(in: 0 ..< 1, using: &rng)
    var cumulative = 0.0
    for (idx, p) in probs.enumerated() {
        cumulative += p
        if r < cumulative { return items[idx].key }
    }
    return items.last?.key
}

// Bucle de autorregresión: añadimos un carácter cada vez.
func generate(start: Character, length: Int, temperature: Double) -> String {
    var out = [start], cur = start
    for _ in 0 ..< length {
        guard let nxt = sampleNext(after: cur, temperature: temperature) else { break }
        out.append(nxt)
        cur = nxt
    }
    return String(out)
}

print("El mismo bucle que en generate(): muestrear → añadir → repetir.")
print("temp 0.5 (prudente): \(generate(start: "s", length: 50, temperature: 0.5))")
print("temp 1.0 (tal cual): \(generate(start: "s", length: 50, temperature: 1.0))")
print("\n(Los bigramas solo ven 1 carácter atrás — de ahí la incoherencia. El Transformer ve todo el contexto.)")
