<div align="center">

Este repositorio es el **código complementario** del libro, disponible en Amazon:

🇺🇸 [Amazon.com (EE. UU.)](https://www.amazon.com/dp/B0H7C1D3NT) · 🇪🇸 [Amazon.es (España)](https://www.amazon.es/dp/B0H7C1D3NT)

---

# 🧠 Cómo funciona un LLM — Ejemplos de código

### De cero a tu propio Transformer

*Código complementario del libro · comentarios en español*

#### Andrey Sapunov

</div>

---

## 📖 Sobre este repositorio

Este repositorio contiene los **ejemplos de código** del libro *«Cómo funciona un LLM:
de cero a tu propio Transformer»* (edición en español). Cada archivo es un programa
**autosuficiente en Swift puro**, sin dependencias externas, que ilustra una idea
concreta de los grandes modelos de lenguaje: desde la tokenización y los embeddings
hasta la atención, el muestreo y la cuantización.

Todos los comentarios están **en español**. La idea es que puedas leer el código como
si fuera parte del texto del libro: cada bloque está explicado paso a paso.

> 💡 Estos ejemplos son los pequeños fragmentos «de ilustración» (Nivel 1). No necesitan
> ni MLX ni tarjeta gráfica: se ejecutan en cualquier sitio donde haya un compilador de
> Swift (macOS, Linux o Windows). El **modelo mini-GPT completo** y el proyecto **RAG**
> viven en el repositorio [swift-language-models](https://github.com/asaptf/swift-language-models).

---

## 🚀 Cómo ejecutar los ejemplos

Solo hace falta el compilador de Swift.

**macOS** (Swift viene con las herramientas de desarrollo):

```bash
xcode-select --install      # una vez: instala las Command Line Tools (incl. swift)
swift --version             # comprobación: debe imprimirse la versión de Swift
```

**Linux / Windows:** instala Swift desde [swift.org/install](https://www.swift.org/install/).

**Ejecutar cualquier ejemplo** — sencillamente `swift <archivo>`:

```bash
swift ch05_softmax_loss.swift
swift ch08_attention.swift
swift ch20_bm25.swift
```

> 🧪 **Comprueba la instalación:** guarda `print("¡Hola, LLM!")` en `hello.swift` y
> ejecuta `swift hello.swift`. Si ves el texto, todo está listo.

---

## 🐍 Versiones en Python

En la carpeta [`python/`](python/) están los mismos ejemplos en Python 3 puro, sin
paquetes externos. Su salida coincide carácter por carácter con la de las versiones en
Swift, así que el texto del libro vale para ambas.

```bash
python3 python/ch05_softmax_loss.py
```

---

## 📚 Índice de ejemplos

| Archivo | Capítulo | De qué trata |
|---------|----------|--------------|
| [`ch03_tokenize.swift`](ch03_tokenize.swift) | 3 | Tokenización desde cero: texto ↔ lista de números |
| [`ch04_similarity.swift`](ch04_similarity.swift) | 4 | Vectores y embeddings: similitud por coseno |
| [`ch05_softmax_loss.swift`](ch05_softmax_loss.swift) | 5 | Softmax y la función de pérdida (cross-entropy) |
| [`ch06_forward.swift`](ch06_forward.swift) | 6 | Paso hacia delante de una red neuronal |
| [`ch07_gradient_descent.swift`](ch07_gradient_descent.swift) | 7 | Descenso de gradiente |
| [`ch08_attention.swift`](ch08_attention.swift) | 8 | El mecanismo de atención |
| [`ch09_ffn.swift`](ch09_ffn.swift) | 9 | Atención multicabeza y feed-forward |
| [`ch10_positional.swift`](ch10_positional.swift) | 10 | Codificación posicional |
| [`ch11_block.swift`](ch11_block.swift) | 11 | El bloque Transformer completo |
| [`ch12_training_pairs.swift`](ch12_training_pairs.swift) | 12 | Pares de entrenamiento del preentrenamiento |
| [`ch13_chat_template.swift`](ch13_chat_template.swift) | 13 | Plantillas de chat (instruction tuning) |
| [`ch14_scaling.swift`](ch14_scaling.swift) | 14 | Leyes de escalado |
| [`ch15_corpus_demo.swift`](ch15_corpus_demo.swift) | 15 | Preparación del corpus y el tokenizador |
| [`ch16_paramcount.swift`](ch16_paramcount.swift) | 16 | Cuenta de parámetros del modelo |
| [`ch17_generate.swift`](ch17_generate.swift) | 17 | Generación de texto |
| [`ch18_sampling.swift`](ch18_sampling.swift) | 18 | Inferencia y muestreo (temperature, top-k) |
| [`ch19_fewshot.swift`](ch19_fewshot.swift) | 19 | Ingeniería de prompts: few-shot |
| [`ch20_bm25.swift`](ch20_bm25.swift) | 20 | Búsqueda BM25 para RAG |
| [`ch22_quantization.swift`](ch22_quantization.swift) | 22 | Cuantización de modelos |

---

## 🔗 Enlaces relacionados

- 📦 **Modelos completos** (mini-GPT en MLX, RAG): [github.com/asaptf/swift-language-models](https://github.com/asaptf/swift-language-models)
- 🇷🇺 **Versión original** con comentarios en ruso: [github.com/asaptf/llm-book-code-ru](https://github.com/asaptf/llm-book-code-ru)

---

<div align="center">

*Edición 1.0 · Ejemplos en **Swift** puro · Comentarios en español.*

</div>
