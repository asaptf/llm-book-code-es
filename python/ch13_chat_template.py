# Capítulo 13. La plantilla de diálogo (chat template) — en Python puro.
#
# Tras el ajuste, el modelo espera la entrada en un formato especial: los mensajes van
# envueltos en tokens de servicio (del cap. 3), por los que el modelo entiende de quién es
# el turno y dónde termina la respuesta. Mostramos el popular formato ChatML.
#
# Ejecución:
#     python3 ch13_chat_template.py

chat = [
    {"role": "system", "content": "Eres un asistente amable."},   # role: system | user | assistant
    {"role": "user", "content": "¿Cuál es la capital de Francia?"},
    {"role": "assistant", "content": "París."},
    {"role": "user", "content": "¿Y la de Italia?"},
]


def apply_chat_template(messages):
    """Pegamos los mensajes en una única cadena con los tokens de servicio."""
    s = ""
    for m in messages:
        s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    s += "<|im_start|>assistant\n"   # invitación: «ahora te toca a ti, asistente»
    return s


print("Lo que de verdad recibe el modelo (y no solo «¿Y la de Italia?»):")
print("-" * 50)
print(apply_chat_template(chat), end="")
print("-" * 50)
print("Después, el modelo continúa el texto tras el último <|im_start|>assistant,")
print("y esa continuación se la mostramos al usuario como «la respuesta».")
