// Capítulo 22. Modelos de razonamiento: la votación por mayoría
// y los límites del aprendizaje por recompensas.
//
// 1) Votación por mayoría (self-consistency). Hacemos la misma
//    pregunta N veces y elegimos la respuesta más frecuente. Ayuda
//    si la correcta es la más común. Si el mismo error se repite
//    más que cualquier otra respuesta, votar empeora el resultado.
// 2) pass@k mide si al menos uno de k intentos resuelve el problema.
//    Comparamos el modelo antes y después de entrenarlo con
//    recompensas. Acierta más a la primera, pero pierde soluciones
//    que antes encontraba de vez en cuando.
//
// Las probabilidades se han elegido para ilustrar el ejemplo. Las
// fórmulas dan el resultado exacto, sin azar ni un modelo real.
//
// Ejecución:
//     swift ch22_voting.swift

import Foundation

// Combinaciones C(n, k) en Double.
func choose(_ n: Int, _ k: Int) -> Double {
    if k < 0 || k > n { return 0 }
    var r = 1.0
    for i in 0 ..< min(k, n - k) {
        r = r * Double(n - i) / Double(i + 1)
    }
    return r
}

// Probabilidad de que gane la respuesta correcta tras n votos.
// right es la proporción de aciertos y wrong la del error típico.
// Las demás respuestas aparecen como máximo una vez cada una.
func majorityAccuracy(
    right: Double, wrong: Double, n: Int
) -> Double {
    let other = 1 - right - wrong
    var total = 0.0
    for c in 0 ... n {
        for w in 0 ... (n - c) {
            let o = n - c - w
            let p = choose(n, c) * choose(n - c, w)
                * pow(right, Double(c)) * pow(wrong, Double(w))
                * pow(other, Double(o))
            let top = max(c, w, o > 0 ? 1 : 0)  // Votos del ganador.
            var tied = 0  // Respuestas empatadas en cabeza.
            if c == top { tied += 1 }
            if w == top { tied += 1 }
            if top == 1 { tied += o }
            // Desempate al azar.
            if c == top { total += p / Double(tied) }
        }
    }
    return total
}

let questions: [(name: String, right: Double, wrong: Double)] = [
    ("17×24: da 408, error frecuente 418", 0.60, 0.20),
    ("Problema difícil, errores variados", 0.35, 0.15),
    ("Boli y cuaderno: da 5, la trampa es 10", 0.30, 0.55),
]
let votes = [1, 5, 25, 64]

print("1) Probabilidad de que gane la respuesta correcta al votar")
print("   " + "Respuestas:".padding(
    toLength: 38, withPad: " ", startingAt: 0
) + votes.map { String(format: "%6d", $0) }.joined())
for q in questions {
    let row = votes.map {
        String(format: "%6.2f", majorityAccuracy(
            right: q.right, wrong: q.wrong, n: $0
        ))
    }
    print("   " + q.name.padding(
        toLength: 38, withPad: " ", startingAt: 0
    ) + row.joined())
}

// Al menos uno de los k intentos independientes acierta.
func passAtK(_ p: Double, _ k: Int) -> Double {
    1 - pow(1 - p, Double(k))
}

// Cuatro problemas. Antes del entrenamiento, el modelo resuelve
// hasta los más difíciles de vez en cuando. Tras entrenarlo con
// recompensas, acierta más en los conocidos. Las soluciones que
// antes encontraba de vez en cuando casi desaparecen.
let base:  [Double] = [0.60, 0.20, 0.05, 0.02]
let tuned: [Double] = [0.97, 0.80, 0.01, 0.00]
let ks = [1, 4, 16, 64, 256]

func average(_ ps: [Double], _ k: Int) -> Double {
    ps.map { passAtK($0, k) }.reduce(0, +) / Double(ps.count)
}

print("\n2) pass@k: proporción de problemas resueltos al menos",
      "una vez en k intentos")
print("   Intentos k:         "
      + ks.map { String(format: "%6d", $0) }.joined())
print("   Antes de entrenar:  "
      + ks.map { String(format: "%6.2f", average(base, $0)) }
          .joined())
print("   Después de entrenar:"
      + ks.map { String(format: "%6.2f", average(tuned, $0)) }
          .joined())
