// Capítulo 23. Búsqueda BM25, la primera mitad del RAG.
// Swift puro, sin MLX ni LLM.
//
// Simplificamos BM25.swift, de swift-rag. Creamos un índice
// invertido con cinco entradas de una guía de la tienda y las
// ordenamos con la fórmula clásica de BM25 para cada consulta.
// La primera encuentra el fragmento que buscamos. Las otras dos
// se quedan sin resultados aunque la guía contiene la respuesta.
// BM25 busca coincidencias exactas y trata «cuaderno» y «libreta»
// como palabras distintas. El resultado es determinista.
//
// Ejecución:
//     swift ch23_bm25.swift

import Foundation

// Corpus de fragmentos breves (chunks) sobre distintos temas.
let chunks = [
    "Cuaderno de cuadros, 48 hojas: 5 ₽.",
    "Cuaderno de música, 24 hojas: 60 ₽.",
    "Bolígrafo azul: 105 ₽.",
    "Abrimos de nueve a ocho de la tarde. Cerramos los domingos.",
    "Devoluciones en un plazo de 14 días con el tique de compra.",
]

let stopwords: Set<String> = [
    "el", "la", "los", "las", "un", "una", "de", "del", "en",
    "a", "y", "con", "por", "para", "al", "se", "mi", "es",
]

// Pasa a minúsculas, separa palabras y omite las cortas y vacías.
func analyze(_ text: String) -> [String] {
    var terms: [String] = [], cur = ""
    func emit() {
        defer { cur = "" }
        if cur.count >= 2 && !stopwords.contains(cur) {
            terms.append(cur)
        }
    }
    for ch in text.lowercased() {
        if ch.isLetter || ch.isNumber {
            cur.append(ch)
        } else {
            emit()
        }
    }
    emit()
    return terms
}

// Índice invertido: término → [(fragmento, frecuencia)].
var postings: [String: [(doc: Int, tf: Int)]] = [:]
var docLen = [Int]()
for (i, c) in chunks.enumerated() {
    let terms = analyze(c)
    docLen.append(terms.count)
    var tf = [String: Int]()
    for t in terms { tf[t, default: 0] += 1 }
    for (t, n) in tf { postings[t, default: []].append((i, n)) }
}
let avgLen = Double(docLen.reduce(0, +)) / Double(chunks.count)

// Búsqueda BM25.
func search(
    _ query: String, k1: Double = 1.5, b: Double = 0.75
) -> [(doc: Int, score: Double)] {
    let N = Double(chunks.count)
    var scores = [Double](repeating: 0, count: chunks.count)
    for term in Set(analyze(query)) {
        guard let list = postings[term] else { continue }
        let df = Double(list.count)
        // Las palabras raras pesan más.
        let idf = log(1.0 + (N - df + 0.5) / (df + 0.5))
        for p in list {
            let tf = Double(p.tf), dl = Double(docLen[p.doc])
            // Ajuste por longitud.
            let denom = tf + k1 * (1 - b + b * dl / avgLen)
            scores[p.doc] += idf * (tf * (k1 + 1)) / denom
        }
    }
    return scores.enumerated().filter { $0.element > 0 }
        .map { (doc: $0.offset, score: $0.element) }
        .sorted { $0.score > $1.score }
}

for query in [
    "¿Cuánto cuesta un cuaderno de cuadros?",
    "¿Cuánto vale una libreta?",
    "¿Puedo devolver el boli?",
] {
    print("Consulta: \"\(query)\"")
    print("  términos:",
          Set(analyze(query)).sorted().joined(separator: ", "))
    let hits = search(query)
    if hits.isEmpty { print("  sin resultados") }
    for hit in hits {
        print("  [\(String(format: "%.3f", hit.score))] ",
              chunks[hit.doc])
    }
    print()
}
