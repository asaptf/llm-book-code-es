// Capítulo 7. El descenso de gradiente en vivo — en Swift puro.
//
// Entrenamos el modelo más simple, y = w*x + b, para que ajuste unos puntos generados
// por la regla y = 2x + 1. El modelo no conoce esa regla: encuentra w y b por sí mismo,
// bajando por la ladera del error. Se ve todo el ciclo: forward -> loss -> backward -> update.
//
// Ejecución:
//     swift ch07_gradient_descent.swift

import Foundation

// Datos generados por la regla y = 2x + 1 (el modelo NO la conoce).
let data: [(Double, Double)] = [(1, 3), (2, 5), (3, 7), (4, 9)]

var w = 0.0   // parámetros «aleatorios» iniciales (aquí, cero)
var b = 0.0
let lr = 0.01 // tasa de aprendizaje — el tamaño del paso cuesta abajo por la ladera
let n = Double(data.count)

func f(_ x: Double, _ d: Int) -> String { String(format: "%.\(d)f", x) }

for epoch in 1...1000 {
    var gradW = 0.0, gradB = 0.0, loss = 0.0
    for (x, y) in data {
        let pred = w * x + b      // FORWARD: la predicción
        let err = pred - y        // error en el ejemplo
        loss += err * err         // LOSS: error al cuadrado (MSE)
        gradW += 2 * err * x      // BACKWARD: d(err^2)/dw
        gradB += 2 * err          //           d(err^2)/db
    }
    // UPDATE: paso contra el gradiente promediado
    w -= lr * gradW / n
    b -= lr * gradB / n
    if epoch % 200 == 0 {
        print("época \(epoch): pérdida=\(f(loss / n, 4))  w=\(f(w, 3))  b=\(f(b, 3))")
    }
}

print("\nResultado: el modelo aprendió y = \(f(w, 3))*x + \(f(b, 3))  (verdad: 2*x + 1)")
