// Capítulo 20. Cómo marcar el texto al elegir tokens y cómo
// detectar la marca de agua.
//
// En el método de Kirchenbauer et al. (2023), una clave secreta y
// el token anterior dividen el vocabulario en tokens verdes y rojos.
// Antes de aplicar softmax, se suma δ a los logits de los verdes
// para que salgan más a menudo. El detector usa la misma clave
// para contarlos. En un texto sin marca, cerca de la mitad son
// verdes. En uno con marca, la proporción es bastante mayor.
//
// Simulamos el modelo con un generador determinista de logits para
// cada par de tokens consecutivos. Solo importan sus identificadores.
// En el artículo, la división es en dos mitades exactas. Aquí la
// clave simula un lanzamiento de moneda por token, así que cerca
// de la mitad son verdes. Puedes reproducir el ejemplo sin conexión
// y sin MLX.
//
// Ejecución:
//     swift ch20_watermark.swift

import Foundation

// El finalizador de SplitMix64 mezcla los bits de entrada.
func mix(_ x: UInt64) -> UInt64 {
    var z = x &+ 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
    return z ^ (z >> 31)
}
func unit(_ x: UInt64) -> Double {
    Double(mix(x) >> 11) / 9_007_199_254_740_992.0  // [0, 1)
}
func pair(_ a: Int, _ b: Int, _ salt: UInt64) -> UInt64 {
    (UInt64(a) &* 1_000_003) ^ (UInt64(b) &* 0x9E3779B1) ^ salt
}

let vocab = 1000  // tamaño del vocabulario
let delta = 2.0  // aumento del logit de cada token verde
let key: UInt64 = 2023  // clave secreta de la marca

// La clave decide el color con una «moneda» por par de tokens.
func isGreen(prev: Int, token: Int) -> Bool {
    (mix(pair(prev, token, key)) & 1) == 1
}

// Si el modelo está seguro, un token tiene un logit muy alto.
// Tras «El gato se sentó en la…», prefiere «alfombra».
func logits(prev: Int, confident: Bool) -> [Double] {
    let favorite = Int(mix(UInt64(prev) &+ 777) % UInt64(vocab))
    return (0 ..< vocab).map { i in
        var z = 4.0 * unit(pair(prev, i, 0xABCDEF))
        if confident && i == favorite { z += 12.0 }
        return z
    }
}

struct Rng {
    var state: UInt64
    mutating func next() -> Double { state &+= 1; return unit(state) }
}

func generate(
    length: Int, watermark: Bool, confident: Bool, seed: UInt64
) -> [Int] {
    var rng = Rng(state: seed)
    var tokens = [0]  // token de inicio del texto
    for _ in 0 ..< length {
        let prev = tokens.last!
        var z = logits(prev: prev, confident: confident)
        if watermark {
            for i in 0 ..< vocab where isGreen(prev: prev, token: i) {
                z[i] += delta
            }
        }
        let m = z.max()!
        let e = z.map { exp($0 - m) }
        let s = e.reduce(0, +)
        let r = rng.next() * s  // punto en un segmento de longitud s
        var cumulative = 0.0
        var pick = vocab - 1
        for i in 0 ..< vocab {
            cumulative += e[i]
            if r < cumulative { pick = i; break }
        }
        tokens.append(pick)
    }
    return tokens
}

// Con probabilidad share, sustituye el token por otro al azar.
func paraphrase(
    _ tokens: [Int], share: Double, seed: UInt64
) -> [Int] {
    var rng = Rng(state: seed)
    return tokens.enumerated().map { (t, tok) in
        if t > 0 && rng.next() < share {
            return Int(rng.next() * Double(vocab))
        }
        return tok
    }
}

// Mide cuánto se desvía el recuento de verdes de la mitad.
func detect(_ tokens: [Int]) -> (scored: Int, green: Int, z: Double) {
    var green = 0
    for t in 1 ..< tokens.count
        where isGreen(prev: tokens[t - 1], token: tokens[t]) {
        green += 1
    }
    let n = Double(tokens.count - 1)
    let z = (Double(green) - 0.5 * n) / (0.5 * n.squareRoot())
    return (tokens.count - 1, green, z)
}

let samples: [(tokens: [Int], answer: String)] = [
    (generate(length: 200, watermark: true,
              confident: false, seed: 1), "con marca"),
    (generate(length: 25, watermark: false,
              confident: false, seed: 2), "sin marca"),
    (generate(length: 25, watermark: true,
              confident: false, seed: 3), "con marca, muestra corta"),
    (paraphrase(generate(length: 200, watermark: true,
                         confident: false, seed: 4),
                share: 0.3, seed: 40),
     "con marca, se ha sustituido el 30 % de los tokens"),
    (generate(length: 200, watermark: false,
              confident: false, seed: 5), "sin marca"),
    (generate(length: 200, watermark: true,
              confident: true, seed: 6),
     "con marca, el modelo casi siempre está seguro"),
]

print("Seis muestras. ¿Cuáles llevan marca?",
      "Umbral del detector: z > 4.\n")
print("muestra    tokens   verdes",
      " esperados sin marca            z   dictamen")
for (k, s) in samples.enumerated() {
    let d = detect(s.tokens)
    let verdict = d.z > 4 ? "con marca" : "sin indicios"
    print(String(format: "  %5d  %8d  %7d  %15.1f  %13.1f   ",
                 k + 1, d.scored, d.green,
                 0.5 * Double(d.scored), d.z) + verdict)
}
print("\nRespuestas:")
for (k, s) in samples.enumerated() {
    print("  \(k + 1) — \(s.answer)")
}
