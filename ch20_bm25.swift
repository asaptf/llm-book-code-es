// Capítulo 20. Búsqueda BM25 — el corazón del RAG, en Swift puro (sin MLX/LLM).
//
// Versión simplificada del BM25.swift de swift-rag: construimos un índice invertido sobre
// los trozos de texto y los ordenamos para una consulta con la fórmula clásica de BM25. Es
// la «recuperación» (retrieval), la primera mitad del RAG. Totalmente determinista.
//
// Ejecución:
//     swift ch20_bm25.swift

import Foundation

// «Corpus» de trozos cortos (chunks) sobre distintos temas.
let chunks = [
    "La bicicleta es un vehículo de dos ruedas impulsado por pedales.",
    "Las abejas recogen néctar de las flores y producen miel en sus colmenas.",
    "Un volcán expulsa lava ardiente y ceniza de la corteza terrestre.",
    "La bicicleta de montaña tiene neumáticos anchos y amortiguadores para terreno difícil.",
]

let stopwords: Set<String> = ["la", "el", "los", "las", "un", "una", "unos", "unas", "de",
                              "del", "en", "y", "a", "con", "por", "para", "que", "como",
                              "cómo", "es", "su", "sus", "lo", "se", "dos"]

// Analizador: a minúsculas, partir en palabras, descartar las cortas y las vacías.
func analyze(_ text: String) -> [String] {
    var terms: [String] = [], cur = ""
    func emit() {
        defer { cur = "" }
        if cur.count >= 2 && !stopwords.contains(cur) { terms.append(cur) }
    }
    for ch in text.lowercased() {
        if ch.isLetter || ch.isNumber { cur.append(ch) } else { emit() }
    }
    emit()
    return terms
}

// Construimos el índice invertido: term -> [(número de trozo, cuántas veces aparece)].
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
func search(_ query: String, k1: Double = 1.5, b: Double = 0.75) -> [(doc: Int, score: Double)] {
    let N = Double(chunks.count)
    var scores = [Double](repeating: 0, count: chunks.count)
    for term in Set(analyze(query)) {
        guard let list = postings[term] else { continue }
        let df = Double(list.count)
        let idf = log(1.0 + (N - df + 0.5) / (df + 0.5))            // palabra rara, más peso
        for p in list {
            let tf = Double(p.tf), dl = Double(docLen[p.doc])
            let denom = tf + k1 * (1 - b + b * dl / avgLen)         // normalización por longitud
            scores[p.doc] += idf * (tf * (k1 + 1)) / denom
        }
    }
    return scores.enumerated().filter { $0.element > 0 }
        .map { (doc: $0.offset, score: $0.element) }
        .sorted { $0.score > $1.score }
}

let query = "cómo hacen miel las abejas"
print("Consulta: \"\(query)\"")
print("Palabras relevantes de la consulta: \(Set(analyze(query)).sorted())")
print("\nRanking de fragmentos por BM25:")
for hit in search(query) {
    print("  [\(String(format: "%.3f", hit.score))]  \(chunks[hit.doc])")
}
