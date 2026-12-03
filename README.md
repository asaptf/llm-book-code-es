<p align="center"><img src="images/cover.png" width="280" alt="Portada de Cómo funciona un LLM, edición 2.0"></p>

<h1 align="center">Cómo funciona un LLM</h1>

<p align="center"><b>Código del libro</b> de Andrey Sapunov · Edición 2.0</p>

<p align="center"><a href="https://github.com/asaptf/llm-book-code-ru">Русский</a> · <a href="https://github.com/asaptf/llm-book-code-en">English</a> · <b>Español</b></p>

<p align="center"><a href="https://www.amazon.es/dp/B0H7C1D3NT"><b>Amazon.es</b></a> · <a href="https://www.amazon.com/dp/B0H7C1D3NT"><b>Amazon.com</b></a></p>

---

## 📖 Sobre este repositorio

Este repositorio contiene los **ejemplos de código** del libro *«Cómo funciona un LLM:
del token a los modelos que razonan y los agentes»* (edición en español). Cada archivo es un programa
**autosuficiente en Swift puro**, sin dependencias externas, que ilustra una idea
concreta de los grandes modelos de lenguaje: desde la tokenización y los embeddings
hasta la atención, el muestreo y la cuantización.

Todos los comentarios están **en español**. La idea es que puedas leer el código como
si fuera parte del texto del libro: cada bloque está explicado paso a paso.

> 💡 Estos ejemplos son los pequeños fragmentos «de ilustración» (Nivel 1). Puedes ejecutarlos
> sin MLX ni tarjeta gráfica en macOS, Linux y Windows. La excepción es
> `ch18_gpu.swift`, que usa bibliotecas de macOS y necesita una GPU compatible
> con Metal para las pruebas de rendimiento. El **modelo mini-GPT completo**
> y el proyecto **RAG** viven en el repositorio [swift-language-models](https://github.com/asaptf/swift-language-models).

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
swift ch23_bm25.swift
```

> 🧪 **Comprueba la instalación:** guarda `print("¡Hola, LLM!")` en `hello.swift` y
> ejecuta `swift hello.swift`. Si ves el texto, todo está listo.

---

## 🐍 Versiones en Python

En la carpeta [`python/`](python/) están los mismos ejemplos en Python 3 puro, sin
paquetes externos. Su salida coincide carácter por carácter con la de las versiones en
Swift, así que el texto del libro vale para ambas. La excepción es `ch18_gpu`,
que mide la velocidad de tu equipo. Swift usa Accelerate y Metal. En Python,
NumPy y MLX son opcionales. Si ejecutas el ejemplo sin ellos, mide los bucles
y la velocidad de la memoria en la CPU. Las pruebas y sus resultados dependen
de la versión y del equipo.

```bash
python3 python/ch05_softmax_loss.py
```

---

## 📚 Índice de ejemplos

Los ejemplos de la primera edición conservan sus nombres de archivo para que los
enlaces sigan funcionando. A partir del capítulo 18, la numeración cambia entre
ediciones. La tabla indica en qué capítulo aparece cada ejemplo.

| Archivo | Capítulo (2.ª ed.) | Capítulo (1.ª ed.) | De qué trata |
|---|---|---|---|
| [`ch03_tokenize.swift`](ch03_tokenize.swift) | 3 | 3 | Tokenización desde cero: del texto a una lista de números y viceversa |
| [`ch04_similarity.swift`](ch04_similarity.swift) | 4 | 4 | Similitud por coseno entre embeddings |
| [`ch05_softmax_loss.swift`](ch05_softmax_loss.swift) | 5 | 5 | Softmax, entropía cruzada y perplejidad |
| [`ch06_forward.swift`](ch06_forward.swift) | 6 | 6 | Pasada hacia delante de una red neuronal diminuta |
| [`ch07_gradient_descent.swift`](ch07_gradient_descent.swift) | 7 | 7 | Descenso de gradiente paso a paso |
| [`ch08_attention.swift`](ch08_attention.swift) | 8 | 8 | Autoatención con máscara causal |
| [`ch09_ffn.swift`](ch09_ffn.swift) | 9 | 9 | Red feed-forward (FFN) del Transformer |
| [`ch10_positional.swift`](ch10_positional.swift) | 10 | 10 | Codificación posicional sinusoidal |
| [`ch11_block.swift`](ch11_block.swift) | 11 | 11 | Bloque Transformer completo con pre-LN y conexiones residuales |
| [`ch12_training_pairs.swift`](ch12_training_pairs.swift) | 12 | 12 | Preentrenamiento: las etiquetas salen del propio texto |
| [`ch13_chat_template.swift`](ch13_chat_template.swift) | 13 | 13 | Plantilla de chat |
| [`ch14_scaling.swift`](ch14_scaling.swift) | 14 | 14 | Leyes de escalado y regla de Chinchilla |
| [`ch15_corpus_demo.swift`](ch15_corpus_demo.swift) | 15 | 15 | Datos y tokenizador del mini-GPT |
| [`ch16_paramcount.swift`](ch16_paramcount.swift) | 16 | 16 | Recuento de parámetros del mini-GPT |
| [`ch17_generate.swift`](ch17_generate.swift) | 17 | 17 | Generación autorregresiva |
| [`ch18_gpu.swift`](ch18_gpu.swift) | 18 | — | Producto de matrices en CPU y GPU y ancho de banda de memoria |
| [`ch19_deepseek.swift`](ch19_deepseek.swift) | 19 | — | Parámetros, memoria y caché KV de DeepSeek-V3 a partir de su configuración |
| [`ch18_sampling.swift`](ch18_sampling.swift) | 20 | 18 | Muestreo con temperatura, top-k y top-p |
| [`ch20_watermark.swift`](ch20_watermark.swift) | 20 | — | Marca de agua en la selección de tokens y su detector |
| [`ch19_fewshot.swift`](ch19_fewshot.swift) | 21 | 19 | Cómo construir un prompt few-shot |
| [`ch22_voting.swift`](ch22_voting.swift) | 22 | — | Votación por mayoría y límites del aprendizaje por recompensas |
| [`ch23_bm25.swift`](ch23_bm25.swift) | 23 | — | Búsqueda BM25: coincidencias literales y sinónimos que se le escapan |
| [`ch24_agent.swift`](ch24_agent.swift) | 24 | — | Un agente con un modelo simulado, dos herramientas y límites de seguridad |
| [`ch26_hybrid.swift`](ch26_hybrid.swift) | 26 | — | Coste de un contexto largo: caché KV y modelos híbridos |
| [`ch20_bm25.swift`](ch20_bm25.swift) | — | 20 | Búsqueda BM25 en RAG |
| [`ch22_quantization.swift`](ch22_quantization.swift) | — | 22 | Cuantización: memoria de los pesos con distintas precisiones |

---

## 🔗 Enlaces relacionados

- 📦 **Modelos completos** (mini-GPT en MLX, RAG): [github.com/asaptf/swift-language-models](https://github.com/asaptf/swift-language-models)
- 🇷🇺 **Versión original** con comentarios en ruso: [github.com/asaptf/llm-book-code-ru](https://github.com/asaptf/llm-book-code-ru)

---

<div align="center">

*Edición 2.0 · Ejemplos en **Swift** y **Python** · Comentarios en español.*

</div>
