// Capítulo 13. La plantilla de diálogo (chat template) — en Swift puro.
//
// Tras el ajuste, el modelo espera la entrada en un formato especial: los mensajes van
// envueltos en tokens de servicio (del cap. 3), por los que el modelo entiende de quién es
// el turno y dónde termina la respuesta. Mostramos el popular formato ChatML.
//
// Ejecución:
//     swift ch13_chat_template.swift

import Foundation

struct Message {
    let role: String       // "system" | "user" | "assistant"
    let content: String
}

let chat = [
    Message(role: "system", content: "Eres un asistente amable."),
    Message(role: "user", content: "¿Cuál es la capital de Francia?"),
    Message(role: "assistant", content: "París."),
    Message(role: "user", content: "¿Y la de Italia?"),
]

// Pegamos los mensajes en una única cadena con los tokens de servicio.
func applyChatTemplate(_ messages: [Message]) -> String {
    var s = ""
    for m in messages {
        s += "<|im_start|>\(m.role)\n\(m.content)<|im_end|>\n"
    }
    s += "<|im_start|>assistant\n"   // invitación: «ahora te toca a ti, asistente»
    return s
}

print("Lo que de verdad recibe el modelo (y no solo «¿Y la de Italia?»):")
print(String(repeating: "-", count: 50))
print(applyChatTemplate(chat), terminator: "")
print(String(repeating: "-", count: 50))
print("Después, el modelo continúa el texto tras el último <|im_start|>assistant,")
print("y esa continuación se la mostramos al usuario como «la respuesta».")
