// Capítulo 10. Codificación posicional (sinusoidal) — en Swift puro.
//
// A cada posición del texto le damos un vector-«firma» único de senos y cosenos de
// distinta frecuencia. Se suma al embedding de la palabra, y el modelo empieza a «notar»
// el orden de las palabras. Mostramos que los códigos son únicos y que la similitud
// decrece con la distancia.
//
// Ejecución:
//     swift ch10_positional.swift

import Foundation

// PE(pos, 2i)   = sin(pos / 10000^(2i/d))
// PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
func positionalEncoding(_ pos: Int, _ d: Int) -> [Double] {
    var pe = [Double](repeating: 0.0, count: d)
    for i in 0..<(d / 2) {
        let freq = 1.0 / pow(10000.0, Double(2 * i) / Double(d))
        pe[2 * i]     = sin(Double(pos) * freq)   // dimensiones pares — seno
        pe[2 * i + 1] = cos(Double(pos) * freq)   // impares — coseno
    }
    return pe
}

func cosSim(_ a: [Double], _ b: [Double]) -> Double {
    let dot = zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }
    let na = sqrt(a.reduce(0.0) { $0 + $1 * $1 })
    let nb = sqrt(b.reduce(0.0) { $0 + $1 * $1 })
    return dot / (na * nb)
}

// 1. Unicidad: imprimimos los códigos de las primeras posiciones con una d = 8 pequeña (para que quepan).
print("El código de cada posición es único (d = 8):")
for pos in 0..<6 {
    let pe = positionalEncoding(pos, 8).map { String(format: "%+.2f", $0) }
    print("  pos \(pos): [\(pe.joined(separator: ", "))]")
}

// 2. Cercanía: con una dimensión realista d = 64, la similitud decrece de forma gradual con la distancia.
let d = 64
print("\nSimilitud de la posición 0 con las demás (d = \(d)) — decrece con la distancia:")
let p0 = positionalEncoding(0, d)
for pos in 1..<6 {
    let sim = cosSim(p0, positionalEncoding(pos, d))
    print("  pos 0 ↔ pos \(pos): \(String(format: "%.3f", sim))")
}
