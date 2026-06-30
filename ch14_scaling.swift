// Capítulo 14. Las leyes de escalado y la regla de Chinchilla — en Swift puro.
//
// 1) Ley de potencias: la pérdida media decrece de forma predecible al crecer el cálculo.
// 2) Regla de Chinchilla: con un presupuesto fijo, lo óptimo es ≈20 tokens por parámetro.
//
// Ejecución:
//     swift ch14_scaling.swift

import Foundation

// Ley de potencias de la forma L(C) = E + a·C^(−b). E es el mínimo irreductible (entropía del lenguaje).
// Los coeficientes son de juguete, elegidos para una forma realista de la curva.
func loss(_ compute: Double) -> Double {
    let E = 1.6, a = 60.0, b = 0.0907
    return E + a * pow(compute, -b)
}

print("1) Ley de escalado: más cálculo → menor pérdida (de forma predecible):")
for e in [18, 19, 20, 21, 22, 23, 24] {
    let C = pow(10.0, Double(e))
    print("  cómputo 10^\(e) FLOPs → pérdida ≈ \(String(format: "%.2f", loss(C)))")
}

// Regla de Chinchilla: presupuesto C ≈ 6·N·D, óptimo D ≈ 20·N → C ≈ 120·N².
print("\n2) Regla de Chinchilla (≈20 tokens por parámetro) — cómo repartir el presupuesto:")
for flops in [1e19, 1e21, 1e23, 5.7e23, 1e25] {
    let N = (flops / 120.0).squareRoot()   // número óptimo de parámetros
    let D = 20.0 * N                         // número óptimo de tokens
    print("  presupuesto \(String(format: "%.1e", flops)) FLOPs → "
          + "parámetros ≈ \(String(format: "%.1e", N)), tokens ≈ \(String(format: "%.1e", D))")
}
print("\n(5.7e23 ≈ presupuesto de Chinchilla: ~70 mil millones de parámetros, ~1,4 billones de tokens — ¡coincide!)")
