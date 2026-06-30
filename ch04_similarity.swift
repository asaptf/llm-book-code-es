// Capítulo 4. Similitud del coseno de embeddings — en Swift puro.
//
// Sin bibliotecas de ML: fijamos vectores de juguete a mano y miramos quién se parece
// a quién. El objetivo es ver que «cercanía de significado» = «cercanía de las
// direcciones de los vectores».
//
// Ejecución:
//     swift ch04_similarity.swift

import Foundation

// Embeddings de juguete de 3 dimensiones. En la realidad son cientos/miles y se aprenden.
// Aquí hemos hecho nosotros «el papel del entrenamiento»: en los animales es grande la 1.ª
// coordenada; en lo de construcción, la 3.ª.
let emb: [String: [Double]] = [
    "gato":     [0.9, 0.1, 0.0],
    "gata":     [0.8, 0.2, 0.0],
    "perro":    [0.7, 0.1, 0.1],
    "cachorro": [0.6, 0.2, 0.1],
    "hormigón": [0.0, 0.1, 0.9],
    "ladrillo": [0.1, 0.0, 0.8],
]

/// Coseno del ángulo entre vectores: a·b / (|a|·|b|). Rango [-1, 1].
func cosSim(_ a: [Double], _ b: [Double]) -> Double {
    let dot = zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }   // producto escalar
    let na = sqrt(a.reduce(0.0) { $0 + $1 * $1 })          // longitud (norma) del vector a
    let nb = sqrt(b.reduce(0.0) { $0 + $1 * $1 })          // longitud (norma) del vector b
    return dot / (na * nb)
}

/// Encuentra la palabra más parecida (salvo ella misma).
func nearest(_ word: String) -> (String, Double) {
    emb.filter { $0.key != word }
       .map { ($0.key, cosSim(emb[word]!, $0.value)) }
       .max { $0.1 < $1.1 }!
}

func f(_ x: Double) -> String { String(format: "%.3f", x) }

print("Similitud por pares (1.0 = misma dirección, 0 = sin relación):")
print("  gato ↔ gata        : \(f(cosSim(emb["gato"]!, emb["gata"]!)))")
print("  gato ↔ perro       : \(f(cosSim(emb["gato"]!, emb["perro"]!)))")
print("  gato ↔ hormigón    : \(f(cosSim(emb["gato"]!, emb["hormigón"]!)))")
print("  hormigón ↔ ladrillo: \(f(cosSim(emb["hormigón"]!, emb["ladrillo"]!)))")
print("\nEl vecino más cercano de cada palabra:")
for w in emb.keys.sorted() {
    let (best, score) = nearest(w)
    print("  \(w) → \(best) (\(f(score)))")
}
