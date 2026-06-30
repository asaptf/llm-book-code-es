// Capítulo 3. Tokenización desde cero — en Swift puro.
//
// El tokenizador más simple: por caracteres. Construimos un vocabulario con los
// caracteres únicos del texto y aprendemos a codificar el texto en números y a la
// inversa. Los modelos reales añaden encima las fusiones BPE (ver el repositorio
// companion, mini-gpt/Sources/MiniGPT/Corpus.swift), pero la idea «texto ↔ lista de
// números» es exactamente esta.
//
// Ejecución:
//     swift ch03_tokenize.swift

import Foundation

let text = "La tokenización es sencilla."

// 1. Vocabulario: caracteres únicos del texto, ordenados para que sea reproducible.
let chars = Array(Set(text)).sorted()

// 2. Dos tablas de correspondencias: carácter -> número y número -> carácter.
var stoi: [Character: Int] = [:]   // string-to-index
var itos: [Int: Character] = [:]   // index-to-string
for (i, c) in chars.enumerated() {
    stoi[c] = i
    itos[i] = c
}

// 3. encode: texto -> lista de token id. decode: a la inversa.
func encode(_ s: String) -> [Int] { s.map { stoi[$0]! } }
func decode(_ ids: [Int]) -> String { String(ids.map { itos[$0]! }) }

let ids = encode(text)

print("Texto original: \(text)")
print("Tamaño del vocabulario: \(chars.count) caracteres")
print("Caracteres en el texto: \(text.count), tokens: \(ids.count)")
print("Tokens (id): \(ids)")
print(String(repeating: "-", count: 40))

// Mostramos la correspondencia de los primeros caracteres con sus números.
for c in chars.prefix(8) {
    print("  '\(c)' → \(stoi[c]!)")
}

print(String(repeating: "-", count: 40))
// Comprobamos la reversibilidad: lista de id -> texto original sin pérdidas.
let restored = decode(ids)
print("Reconstruido: \(restored)")
assert(restored == text, "¡La tokenización debe ser reversible!")
print("Reversibilidad confirmada ✓")
