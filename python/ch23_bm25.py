# Capítulo 23. Búsqueda BM25, la primera mitad del RAG.
# Python puro, sin LLM.
#
# Simplificamos BM25.swift, de swift-rag. Creamos un índice
# invertido con cinco entradas de una guía de la tienda y las
# ordenamos con la fórmula clásica de BM25 para cada consulta.
# La primera encuentra el fragmento que buscamos. Las otras dos
# se quedan sin resultados aunque la guía contiene la respuesta.
# BM25 busca coincidencias exactas y trata «cuaderno» y «libreta»
# como palabras distintas. El resultado es determinista.
#
# Ejecución:
#     python3 ch23_bm25.py

import math

# Corpus de fragmentos breves (chunks) sobre distintos temas.
chunks = [
    "Cuaderno de cuadros, 48 hojas: 5 ₽.",
    "Cuaderno de música, 24 hojas: 60 ₽.",
    "Bolígrafo azul: 105 ₽.",
    "Abrimos de nueve a ocho de la tarde. Cerramos los domingos.",
    "Devoluciones en un plazo de 14 días con el tique de compra.",
]

stopwords = {
    "el", "la", "los", "las", "un", "una", "de", "del", "en",
    "a", "y", "con", "por", "para", "al", "se", "mi", "es",
}


def analyze(text):
    """Separa en minúsculas y omite palabras cortas y vacías."""
    terms, cur = [], ""

    def emit():
        if len(cur) >= 2 and cur not in stopwords:
            terms.append(cur)

    for ch in text.lower():
        if ch.isalpha() or ch.isnumeric():
            cur += ch
        else:
            emit()
            cur = ""
    emit()
    return terms


# Índice invertido: término → [(fragmento, frecuencia)].
postings = {}
doc_len = []
for i, c in enumerate(chunks):
    terms = analyze(c)
    doc_len.append(len(terms))
    tf = {}
    for t in terms:
        tf[t] = tf.get(t, 0) + 1
    for t, n in tf.items():
        postings.setdefault(t, []).append((i, n))
avg_len = sum(doc_len) / len(chunks)


def search(query, k1=1.5, b=0.75):
    """Búsqueda BM25."""
    N = len(chunks)
    scores = [0.0] * len(chunks)
    for term in set(analyze(query)):
        if term not in postings:
            continue
        lst = postings[term]
        df = len(lst)
        # Las palabras raras pesan más.
        idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
        for doc, tf in lst:
            dl = doc_len[doc]
            # Ajuste por longitud.
            denom = tf + k1 * (1 - b + b * dl / avg_len)
            scores[doc] += idf * (tf * (k1 + 1)) / denom
    hits = [(doc, s) for doc, s in enumerate(scores) if s > 0]
    return sorted(hits, key=lambda hit: hit[1], reverse=True)


for query in [
    "¿Cuánto cuesta un cuaderno de cuadros?",
    "¿Cuánto vale una libreta?",
    "¿Puedo devolver el boli?",
]:
    print(f'Consulta: "{query}"')
    print("  términos: " + ", ".join(sorted(set(analyze(query)))))
    hits = search(query)
    if not hits:
        print("  sin resultados")
    for doc, score in hits:
        print(f"  [{score:.3f}]  {chunks[doc]}")
    print()
