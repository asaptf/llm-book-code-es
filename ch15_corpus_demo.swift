// Capítulo 15. La lógica de datos y tokenizador de mini-gpt — sin MLX, para ejecutarla.
//
// Es una versión simplificada y autosuficiente del Corpus.swift del repositorio companion:
// vocabulario → codificación → train/val split → batch (x, y), donde y es x desplazado
// una posición (para cada posición, y guarda el «siguiente carácter»).
// La versión de combate (con tensores MLX) está en mini-gpt/Sources/MiniGPT/Corpus.swift.
//
// Ejecución:
//     swift ch15_corpus_demo.swift

import Foundation

let text = "hola, mundo! hola, GPT!"

// 1. Vocabulario = caracteres únicos, ordenados (determinismo entre ejecuciones).
let itos = Array(Set(text)).sorted()
var stoi = [Character: Int]()
for (i, c) in itos.enumerated() { stoi[c] = i }

func encode(_ s: String) -> [Int] { s.compactMap { stoi[$0] } }
func decode(_ ids: [Int]) -> String { String(ids.map { itos[$0] }) }

let data = encode(text)
print("Texto: \(text)")
print("Tamaño del vocabulario: \(itos.count) caracteres")
print("Codificado en \(data.count) tokens")

// 2. train/val split — el primer 90% para entrenar, la cola para validación.
let splitPoint = Int(Double(data.count) * 0.9)
let trainData = Array(data[..<splitPoint])
let valData = Array(data[splitPoint...])
print("train/val: \(trainData.count) / \(valData.count)")

// 3. Un ejemplo de entrenamiento: x = la ventana, y = la misma ventana, desplazada 1 carácter.
let blockSize = 8
let i = 0   // fijamos el inicio para una salida reproducible (en el entrenamiento es aleatorio)
let x = Array(trainData[i ..< i + blockSize])
let y = Array(trainData[(i + 1) ..< (i + 1 + blockSize)])
print("\nx (contexto): \(x)  → \"\(decode(x))\"")
print("y (objetivo): \(y)  → \"\(decode(y))\"")

// Una ventana de blockSize caracteres = blockSize ejemplos «contexto → siguiente carácter»:
print("\nQué aprendemos en esta ventana:")
for t in 0 ..< blockSize {
    let ctx = decode(Array(x[0 ... t]))
    let next = decode([y[t]])
    print("  \"\(ctx)\" → '\(next)'")
}
