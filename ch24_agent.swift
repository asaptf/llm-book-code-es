// Capítulo 24. Un agente con dos herramientas y límites de seguridad.
//
// Queremos saber cuánto cuestan un bolígrafo y un cuaderno en una
// tienda. price(artículo) consulta el catálogo y calc(a+b) suma.
// Unas reglas sencillas simulan el LLM. Puedes ejecutar el ejemplo
// sin claves ni conexión. El bucle del agente es real: el modelo
// pide una herramienta por escrito, el programa interpreta la
// llamada, la ejecuta y añade el resultado al historial.
//
// Probamos tres catálogos: uno correcto, otro con un precio que
// despierta sospechas y otro con un precio erróneo que parece normal.
//
// Ejecución:
//     swift ch24_agent.swift

import Foundation

// --- Simulador del modelo ---
// Lee el historial y decide si usa una herramienta o responde.
// Como un modelo real, solo ve el texto del historial.
func model(_ history: [String]) -> String {
    func price(_ item: String) -> Int? {
        // Último precio que dio la herramienta para este artículo.
        for line in history.reversed()
            where line.hasPrefix("RESULTADO price(\(item)) = ") {
            return Int(line.split(separator: "=").last!
                .trimmingCharacters(in: .whitespaces))
        }
        return nil
    }
    guard let pen = price("bolígrafo") else {
        return "LLAMADA price(bolígrafo)"
    }
    guard let book = price("cuaderno") else {
        return "LLAMADA price(cuaderno)"
    }
    // Si el cuaderno cuesta más de cien rublos, vuelve a preguntar.
    if book > 100 { return "LLAMADA price(cuaderno)" }
    if let sum = history.last, sum.hasPrefix("RESULTADO calc(") {
        return "RESPUESTA: el bolígrafo y el cuaderno cuestan "
            + sum.split(separator: "=").last!
                .trimmingCharacters(in: .whitespaces) + " ₽"
    }
    return "LLAMADA calc(\(pen)+\(book))"
}

// --- Herramientas ---
func calc(_ expr: String) -> String {
    let parts = expr.split(separator: "+").compactMap { Int($0) }
    return String(parts.reduce(0, +))
}

// --- Bucle del agente ---
func runAgent(title: String, catalog: [String: Int]) {
    print("\n\(title)")
    var history = [
        "TAREA: ¿cuánto cuestan un bolígrafo y un cuaderno?"
    ]
    var lastCall = ""
    for step in 1 ... 6 {  // Máximo de 6 pasos.
        let reply = model(history)
        print("  paso \(step). \(reply)")
        history.append(reply)
        if reply.hasPrefix("RESPUESTA") { return }
        guard reply.hasPrefix("LLAMADA ") else {
            print("  ALTO: no se entiende la respuesta del modelo")
            return
        }
        let call = String(reply.dropFirst("LLAMADA ".count))
        if call == lastCall {  // Detecta llamadas repetidas.
            print("  ALTO: el modelo repite \(call). Pedimos ayuda.")
            return
        }
        lastCall = call
        let name = String(call.prefix { $0 != "(" })
        let arg = String(call.dropFirst(name.count + 1).dropLast())
        let result: String
        switch name {
        case "price":
            result = catalog[arg].map(String.init)
                ?? "artículo desconocido"
        case "calc":  result = calc(arg)
        default:      result = "herramienta desconocida"
        }
        let line = "RESULTADO \(call) = \(result)"
        print("         \(line)")
        history.append(line)
    }
    print("  ALTO: se ha alcanzado el límite de pasos")
}

runAgent(title: "1) Catálogo correcto",
         catalog: ["bolígrafo": 105, "cuaderno": 5])
runAgent(title: "2) Precio en copecas en vez de rublos",
         catalog: ["bolígrafo": 105, "cuaderno": 500])
runAgent(title: "3) Precio desactualizado",
         catalog: ["bolígrafo": 105, "cuaderno": 50])
