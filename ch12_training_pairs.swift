// Capítulo 12. Por qué el preentrenamiento es «sin maestro»: el texto es su propia anotación.
//
// De un texto normal, sin ninguna anotación manual, sale un mar de ejemplos de
// entrenamiento «contexto → siguiente token». Lo mostramos con caracteres (como en el cap. 3).
//
// Ejecución:
//     swift ch12_training_pairs.swift

import Foundation

let text = "gatito"
let chars = Array(text)

print("Del texto \"\(text)\" obtenemos pares de entrenamiento (contexto → respuesta correcta):")
var count = 0
for i in 1..<chars.count {
    let context = String(chars[0..<i])   // todo lo que hay a la izquierda
    let target = chars[i]                // el siguiente carácter — esa es la «respuesta»
    print("  \"\(context)\"\t→  '\(target)'")
    count += 1
}
print("\nUna palabra de \(chars.count) caracteres dio \(count) ejemplos de entrenamiento.")
print("Nadie anotó los datos a mano: la «respuesta correcta» ya estaba en el texto.")

// Escala: el número de ejemplos ≈ el número de tokens del corpus.
let corpusTokens = 1_000_000_000_000   // ~un billón de tokens (el orden de un modelo grande)
print("\nUn corpus de \(corpusTokens) tokens → aproximadamente otros tantos ejemplos de entrenamiento.")
print("Por eso basta con «simple texto»: en internet hay billones de tokens.")
