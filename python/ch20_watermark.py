# Capítulo 20. Cómo marcar el texto al elegir tokens y cómo
# detectar la marca de agua.
#
# En el método de Kirchenbauer et al. (2023), una clave secreta y
# el token anterior dividen el vocabulario en tokens verdes y rojos.
# Antes de aplicar softmax, se suma δ a los logits de los verdes
# para que salgan más a menudo. El detector usa la misma clave
# para contarlos. En un texto sin marca, cerca de la mitad son
# verdes. En uno con marca, la proporción es bastante mayor.
#
# Simulamos el modelo con un generador determinista de logits para
# cada par de tokens consecutivos. Solo importan sus identificadores.
# En el artículo, la división es en dos mitades exactas. Aquí la
# clave simula un lanzamiento de moneda por token, así que cerca
# de la mitad son verdes. Puedes reproducir el ejemplo sin conexión.
#
# Ejecución:
#     python3 ch20_watermark.py

import math

M64 = (1 << 64) - 1


def mix(x):
    """El finalizador de SplitMix64 mezcla los bits de entrada."""
    z = (x + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def unit(x):
    return (mix(x) >> 11) / 9_007_199_254_740_992.0  # [0, 1)


def pair(a, b, salt):
    return ((a * 1_000_003) & M64) ^ ((b * 0x9E3779B1) & M64) ^ salt


vocab = 1000  # tamaño del vocabulario
delta = 2.0  # aumento del logit de cada token verde
key = 2023  # clave secreta de la marca


def is_green(prev, token):
    """La clave decide el color con una «moneda» por par de tokens."""
    return (mix(pair(prev, token, key)) & 1) == 1


def logits(prev, confident):
    """Si el modelo está seguro, un token tiene un logit muy alto.
    Tras «El gato se sentó en la…», prefiere «alfombra»."""
    favorite = mix((prev + 777) & M64) % vocab
    out = []
    for i in range(vocab):
        z = 4.0 * unit(pair(prev, i, 0xABCDEF))
        if confident and i == favorite:
            z += 12.0
        out.append(z)
    return out


class Rng:
    def __init__(self, state):
        self.state = state

    def next(self):
        self.state = (self.state + 1) & M64
        return unit(self.state)


def generate(length, watermark, confident, seed):
    rng = Rng(seed)
    tokens = [0]  # token de inicio del texto
    for _ in range(length):
        prev = tokens[-1]
        z = logits(prev, confident)
        if watermark:
            for i in range(vocab):
                if is_green(prev, i):
                    z[i] += delta
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = 0.0
        for v in e:
            s += v
        r = rng.next() * s  # punto en un segmento de longitud s
        cumulative = 0.0
        pick = vocab - 1
        for i in range(vocab):
            cumulative += e[i]
            if r < cumulative:
                pick = i
                break
        tokens.append(pick)
    return tokens


def paraphrase(tokens, share, seed):
    """Con probabilidad share, sustituye el token por otro al azar."""
    rng = Rng(seed)
    out = []
    for t, tok in enumerate(tokens):
        if t > 0 and rng.next() < share:
            out.append(int(rng.next() * vocab))
        else:
            out.append(tok)
    return out


def detect(tokens):
    """Mide cuánto se desvía el recuento de verdes de la mitad."""
    green = sum(1 for t in range(1, len(tokens))
                if is_green(tokens[t - 1], tokens[t]))
    n = len(tokens) - 1
    z = (green - 0.5 * n) / (0.5 * math.sqrt(n))
    return n, green, z


samples = [
    (generate(200, True, False, 1), "con marca"),
    (generate(25, False, False, 2), "sin marca"),
    (generate(25, True, False, 3), "con marca, muestra corta"),
    (paraphrase(generate(200, True, False, 4), 0.3, 40),
     "con marca, se ha sustituido el 30 % de los tokens"),
    (generate(200, False, False, 5), "sin marca"),
    (generate(200, True, True, 6),
     "con marca, el modelo casi siempre está seguro"),
]

print("Seis muestras. ¿Cuáles llevan marca? "
      "Umbral del detector: z > 4.\n")
print("muestra    tokens   verdes "
      " esperados sin marca            z   dictamen")
for k, (tokens, _) in enumerate(samples):
    n, green, z = detect(tokens)
    verdict = "con marca" if z > 4 else "sin indicios"
    print(f"  {k + 1:5d}  {n:8d}  {green:7d}"
          f"  {0.5 * n:15.1f}  {z:13.1f}   " + verdict)
print("\nRespuestas:")
for k, (_, answer) in enumerate(samples):
    print(f"  {k + 1} — {answer}")
