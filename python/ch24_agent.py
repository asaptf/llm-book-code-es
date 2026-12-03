# Capítulo 24. Un agente con dos herramientas y límites de seguridad.
#
# Queremos saber cuánto cuestan un bolígrafo y un cuaderno en una
# tienda. price(artículo) consulta el catálogo y calc(a+b) suma.
# Unas reglas sencillas simulan el LLM. Puedes ejecutar el ejemplo
# sin claves ni conexión. El bucle del agente es real: el modelo
# pide una herramienta por escrito, el programa interpreta la
# llamada, la ejecuta y añade el resultado al historial.
#
# Probamos tres catálogos: uno correcto, otro con un precio que
# despierta sospechas y otro con un precio erróneo que parece normal.
#
# Ejecución:
#     python3 ch24_agent.py


# --- Simulador del modelo ---
# Lee el historial y decide si usa una herramienta o responde.
# Como un modelo real, solo ve el texto del historial.
def model(history):
    def price(item):
        # Último precio que dio la herramienta para este artículo.
        for line in reversed(history):
            if line.startswith(f"RESULTADO price({item}) = "):
                value = line.split("=")[-1].strip()
                # Como Int(...) en Swift.
                return int(value) if value.isdigit() else None
        return None

    pen = price("bolígrafo")
    if pen is None:
        return "LLAMADA price(bolígrafo)"
    book = price("cuaderno")
    if book is None:
        return "LLAMADA price(cuaderno)"
    # Si el cuaderno cuesta más de cien rublos, vuelve a preguntar.
    if book > 100:
        return "LLAMADA price(cuaderno)"
    if history and history[-1].startswith("RESULTADO calc("):
        return ("RESPUESTA: el bolígrafo y el cuaderno cuestan "
                f"{history[-1].split('=')[-1].strip()} ₽")
    return f"LLAMADA calc({pen}+{book})"


# --- Herramientas ---
def calc(expr):
    return str(sum(int(p) for p in expr.split("+")))


# --- Bucle del agente ---
def run_agent(title, catalog):
    print(f"\n{title}")
    history = ["TAREA: ¿cuánto cuestan un bolígrafo y un cuaderno?"]
    last_call = ""
    for step in range(1, 7):  # Máximo de 6 pasos.
        reply = model(history)
        print(f"  paso {step}. {reply}")
        history.append(reply)
        if reply.startswith("RESPUESTA"):
            return
        if not reply.startswith("LLAMADA "):
            print("  ALTO: no se entiende la respuesta del modelo")
            return
        call = reply[len("LLAMADA "):]
        if call == last_call:  # Detecta llamadas repetidas.
            print(f"  ALTO: el modelo repite {call}. Pedimos ayuda.")
            return
        last_call = call
        name = call.split("(")[0]
        arg = call[len(name) + 1:-1]
        if name == "price":
            result = (str(catalog[arg]) if arg in catalog
                      else "artículo desconocido")
        elif name == "calc":
            result = calc(arg)
        else:
            result = "herramienta desconocida"
        line = f"RESULTADO {call} = {result}"
        print(f"         {line}")
        history.append(line)
    print("  ALTO: se ha alcanzado el límite de pasos")


run_agent("1) Catálogo correcto",
          {"bolígrafo": 105, "cuaderno": 5})
run_agent("2) Precio en copecas en vez de rublos",
          {"bolígrafo": 105, "cuaderno": 500})
run_agent("3) Precio desactualizado",
          {"bolígrafo": 105, "cuaderno": 50})
