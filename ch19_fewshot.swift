// Capítulo 19. El montaje de un prompt few-shot — en Swift puro.
//
// «Aprendizaje en contexto» (few-shot): NO ajustamos el modelo, solo metemos en el
// prompt unos cuantos ejemplos «entrada → respuesta». El modelo continúa el patrón sobre
// una entrada nueva. Mostramos cómo se arma un prompt así a partir de sus partes.
//
// Ejecución:
//     swift ch19_fewshot.swift

import Foundation

struct Example {
    let input: String
    let output: String
}

let task = "Determina el sentimiento de la reseña: positivo o negativo."
let shots = [
    Example(input: "Película excelente, la recomiendo a todos.", output: "positivo"),
    Example(input: "Aburrida, me fui a la mitad.", output: "negativo"),
    Example(input: "La mejor compra del año.", output: "positivo"),
]
let query = "Dinero tirado, no la compréis."

func buildFewShot(task: String, shots: [Example], query: String) -> String {
    var p = task + "\n\n"
    for s in shots {
        p += "Reseña: \(s.input)\nSentimiento: \(s.output)\n\n"   // ejemplos-muestra
    }
    p += "Reseña: \(query)\nSentimiento:"   // el modelo continuará JUSTO aquí
    return p
}

print("El prompt que de verdad va al modelo:")
print(String(repeating: "-", count: 52))
print(buildFewShot(task: task, shots: shots, query: query))
print(" ⟵ aquí el modelo añadirá «negativo», siguiendo el patrón")
print(String(repeating: "-", count: 52))
print("Sin ajuste alguno: los ejemplos del prompt fijan el patrón, y la predicción")
print("del siguiente token lo continúa de forma natural con la respuesta correcta.")
