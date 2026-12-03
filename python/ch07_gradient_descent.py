# Capítulo 7. El descenso de gradiente en vivo — en Python puro.
#
# Entrenamos el modelo más simple, y = w*x + b, para que ajuste unos puntos generados
# por la regla y = 2x + 1. El modelo no conoce esa regla: encuentra w y b por sí mismo,
# bajando por la ladera del error. Se ve todo el ciclo: forward -> loss -> backward -> update.
#
# Ejecución:
#     python3 ch07_gradient_descent.py

# Datos generados por la regla y = 2x + 1 (el modelo NO la conoce).
data = [(1.0, 3.0), (2.0, 5.0), (3.0, 7.0), (4.0, 9.0)]

w = 0.0    # parámetros «aleatorios» iniciales (aquí, cero)
b = 0.0
lr = 0.01  # tasa de aprendizaje — el tamaño del paso cuesta abajo por la ladera
n = float(len(data))

for epoch in range(1, 1001):
    grad_w = grad_b = loss = 0.0
    for x, y in data:
        pred = w * x + b          # FORWARD: la predicción
        err = pred - y            # error en el ejemplo
        loss += err * err         # LOSS: error al cuadrado (MSE)
        grad_w += 2 * err * x     # BACKWARD: d(err^2)/dw
        grad_b += 2 * err         #           d(err^2)/db
    # UPDATE: paso contra el gradiente promediado
    w -= lr * grad_w / n
    b -= lr * grad_b / n
    if epoch % 200 == 0:
        print(f"época {epoch}: pérdida={loss / n:.4f}  w={w:.3f}  b={b:.3f}")

print(f"\nResultado: el modelo aprendió y = {w:.3f}*x + {b:.3f}  (verdad: 2*x + 1)")
