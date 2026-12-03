# Capítulo 20. Búsqueda BM25 — el corazón del RAG, en Python puro (sin LLM).
#
# Versión simplificada del BM25.swift de swift-rag: construimos un índice invertido sobre
# los trozos de texto y los ordenamos para una consulta con la fórmula clásica de BM25. Es
# la «recuperación» (retrieval), la primera mitad del RAG. Totalmente determinista.
#
# Ejecución:
#     python3 ch20_bm25.py

import math

# «Corpus» de trozos cortos (chunks) sobre distintos temas.
chunks = [
    "La bicicleta es un vehículo de dos ruedas impulsado por pedales.",
    "Las abejas recogen néctar de las flores y producen miel en sus colmenas.",
    "Un volcán expulsa lava ardiente y ceniza de la corteza terrestre.",
    "La bicicleta de montaña tiene neumáticos anchos y amortiguadores para terreno difícil.",
]

stopwords = {"la", "el", "los", "las", "un", "una", "unos", "unas", "de",
             "del", "en", "y", "a", "con", "por", "para", "que", "como",
             "cómo", "es", "su", "sus", "lo", "se", "dos"}


def analyze(text):
    """Analizador: a minúsculas, partir en palabras, descartar las cortas y las vacías."""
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


# Construimos el índice invertido: term -> [(número de trozo, cuántas veces aparece)].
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
        idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))   # palabra rara, más peso
        for doc, tf in lst:
            dl = doc_len[doc]
            denom = tf + k1 * (1 - b + b * dl / avg_len)    # normalización por longitud
            scores[doc] += idf * (tf * (k1 + 1)) / denom
    hits = [(doc, s) for doc, s in enumerate(scores) if s > 0]
    return sorted(hits, key=lambda hit: hit[1], reverse=True)


query = "cómo hacen miel las abejas"
words = ", ".join(f'"{t}"' for t in sorted(set(analyze(query))))
print(f'Consulta: "{query}"')
print(f"Palabras relevantes de la consulta: [{words}]")
print("\nRanking de fragmentos por BM25:")
for doc, score in search(query):
    print(f"  [{score:.3f}]  {chunks[doc]}")
