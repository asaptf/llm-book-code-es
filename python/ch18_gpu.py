# Capítulo 18. Por qué las redes neuronales calculan en tarjetas
# gráficas (versión en Python).
#
# 1) Cuántas operaciones hacen falta para generar un token y
#    cuántas para multiplicar dos matrices.
# 2) El mismo producto de matrices con bucles en Python puro,
#    con NumPy (biblioteca optimizada para CPU) y en la GPU con MLX.
# 3) Qué relación hay entre la velocidad de la memoria y la de
#    generación.
#
# Python puro no tiene acceso directo a la GPU. Sin NumPy ni MLX
# puedes probar los bucles y medir la memoria en la CPU. Las partes
# 2 y 3 miden el rendimiento de tu equipo. La versión en Swift
# también incluye un kernel propio para la GPU escrito en Metal.
#
# Ejecución:
#     python3 ch18_gpu.py
# Para probar las bibliotecas opcionales:
#     pip install numpy mlx

import time

params = 7_000_000_000.0  # Modelo abierto de 7 mil millones.
flops_per_token = 2 * params  # Producto y suma por peso.
print("1) Número de operaciones:")
print("  Un token en un modelo de 7 mil millones de parámetros:"
      f" ≈ {flops_per_token / 1e9:.0f} mil millones de operaciones.")
n = 1024
print(f"  Producto de dos matrices de {n}×{n}: {n * n} celdas.")
print(f"  Cada celda requiere {n} multiplicaciones y {n} sumas."
      f" En total, ≈ {2 * n ** 3 / 1e9:.2f} mil millones"
      " de operaciones.")
print("  Las celdas son independientes: se calculan en paralelo.")


def matrix(n, seed):
    # Valores entre -0.5 y 0.5 sin generador de números aleatorios.
    return [((i * seed + 3) % 17) / 16 - 0.5 for i in range(n * n)]


def matmul_loops(a, b, n):
    # Tres bucles anidados, como en los manuales.
    c = [0.0] * (n * n)
    for i in range(n):  # fila del resultado
        for j in range(n):  # columna del resultado
            s = 0.0
            for k in range(n):
                s += a[i * n + k] * b[k * n + j]
            c[i * n + j] = s
    return c


def gflops(n, t):
    return 2 * n ** 3 / t / 1e9


def best_of(times, body):
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        body()
        best = min(best, time.perf_counter() - start)
    return best


print("\n2) Distintas formas de multiplicar las mismas matrices")
small = 128  # Matriz pequeña para los bucles en Python puro.
a1, b1 = matrix(small, 5), matrix(small, 11)
t_loops = best_of(1, lambda: matmul_loops(a1, b1, small))
loops = gflops(small, t_loops)
print(f"  Bucles en Python, un núcleo de CPU ({small}×{small}):"
      f"  {loops:.3f} GFLOP/s")

big = 2048
try:
    import numpy as np
    a2 = np.array(matrix(big, 5), dtype=np.float32).reshape(big, big)
    b2 = np.array(matrix(big, 11), dtype=np.float32).reshape(big, big)
    a2 @ b2  # calentamiento
    t_np = best_of(3, lambda: a2 @ b2)
    print(f"  NumPy, CPU ({big}×{big}):"
          f"  {gflops(big, t_np):.1f} GFLOP/s"
          f" ({gflops(big, t_np) / loops:.0f} veces más rápido"
          " que los bucles)")
except ImportError:
    print("  Sin NumPy. Puedes instalarlo con pip install numpy.")

mx = None
try:
    import mlx.core as mx
    ga = mx.array(matrix(big, 5)).reshape(big, big)
    gb = mx.array(matrix(big, 11)).reshape(big, big)
    mx.eval(ga @ gb)  # calentamiento: eval inicia el cálculo diferido
    t_mx = best_of(3, lambda: mx.eval(ga @ gb))
    print(f"  MLX, {mx.default_device()} ({big}×{big}):"
          f"  {gflops(big, t_mx):.1f} GFLOP/s"
          f" ({gflops(big, t_mx) / loops:.0f} veces más rápido"
          " que los bucles)")
except ImportError:
    print("  Sin MLX se omite la GPU. Para probarla: pip install mlx")

print("\n3) Memoria")
if mx is not None:
    # 1 GiB.
    data = mx.zeros((256 * 1024 * 1024,), dtype=mx.float32)
    mx.eval(data)
    t_read = best_of(5, lambda: mx.eval(mx.sum(data)))
    bandwidth = 1024 ** 3 / t_read / 1e9
    print(f"  {mx.default_device()} lee de la memoria"
          f" a ≈ {bandwidth:.0f} GB/s")
    # El modelo lee todos los pesos por cada token nuevo. En un modelo
    # denso con una única consulta, el ancho de banda dividido por el
    # tamaño de los pesos da el límite de velocidad de generación.
    for name, bytes_per_param in [("fp16", 2.0), ("int4", 0.5)]:
        model_gb = params * bytes_per_param / 1e9
        print(f"  7 mil millones de parámetros en {name}:"
              f" {model_gb:.1f} GB de pesos →"
              f" como máximo {bandwidth / model_gb:.0f} tokens/s")
else:
    # 256 MiB de bytes distintos de cero.
    buf = bytearray(b"\x01") * (256 * 1024 * 1024)
    t_copy = best_of(5, lambda: bytes(buf))
    bandwidth = 2 * len(buf) / t_copy / 1e9  # lectura y escritura
    print(f"  Un núcleo de CPU copia ≈ {bandwidth:.0f} GB/s"
          " entre lectura y escritura.")
    print("  Puedes calcular el límite de tokens/s de la GPU con"
          " la versión en Swift o con este programa si instalas MLX.")
