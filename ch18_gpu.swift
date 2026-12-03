// Capítulo 18. Por qué las redes neuronales calculan en tarjetas
// gráficas.
//
// 1) Cuántas operaciones hacen falta para generar un token y
//    cuántas para multiplicar dos matrices.
// 2) El mismo producto de matrices de cuatro formas: con bucles en
//    un núcleo de CPU, con Accelerate (biblioteca de Apple para CPU),
//    con un kernel propio en la GPU que asigna un hilo a cada celda
//    del resultado y con la biblioteca de Apple para GPU (MPS).
// 3) Cómo influye el ancho de banda de la memoria de la GPU en la
//    velocidad de generación.
//
// macOS incluye Accelerate y Metal. Las partes 2 y 3 miden el
// rendimiento de tu equipo, así que las cifras variarán.
//
// Ejecución:
//     swift ch18_gpu.swift
// Para comparar los bucles con las optimizaciones del compilador:
//     swiftc -O ch18_gpu.swift -o ch18_gpu && ./ch18_gpu

import Foundation
import Accelerate
import Metal
import MetalPerformanceShaders

func fmt(_ x: Double, _ digits: Int = 1) -> String {
    String(format: "%.\(digits)f", x)
}

// ---------------------------------------------------------------
// 1) Cálculo sin cronómetro.
// ---------------------------------------------------------------
let params = 7_000_000_000.0  // Modelo abierto de 7 mil millones.
let flopsPerToken = 2 * params  // Producto y suma por peso.
print("1) Número de operaciones:")
print("  Un token en un modelo de 7 mil millones de parámetros:",
      "≈ \(fmt(flopsPerToken / 1e9, 0)) mil millones de operaciones.")
let n = 1024
print("  Producto de dos matrices de \(n)×\(n): \(n * n) celdas.")
print("  Cada celda requiere \(n) multiplicaciones y \(n) sumas.",
      "En total, ≈ \(fmt(2 * pow(Double(n), 3) / 1e9, 2))",
      "mil millones de operaciones.")
print("  Las celdas son independientes: se calculan en paralelo.")

// ---------------------------------------------------------------
// 2) Cuatro formas de calcular el mismo producto.
// ---------------------------------------------------------------
// Matrices deterministas con valores entre -0.5 y 0.5, sin azar.
func matrix(_ n: Int, _ seed: Int) -> [Float] {
    (0 ..< n * n).map { Float(($0 * seed + 3) % 17) / 16 - 0.5 }
}

// (a) Producto de matrices con los tres bucles anidados del manual.
func matmulLoops(_ a: [Float], _ b: [Float], _ n: Int) -> [Float] {
    var c = [Float](repeating: 0, count: n * n)
    for i in 0 ..< n {  // fila del resultado
        for j in 0 ..< n {  // columna del resultado
            var sum: Float = 0
            for k in 0 ..< n { sum += a[i * n + k] * b[k * n + j] }
            c[i * n + j] = sum
        }
    }
    return c
}

// (b) Accelerate reparte el mismo cálculo entre los núcleos de CPU
// y usa las instrucciones vectoriales y las unidades matriciales.
func matmulAccelerate(
    _ a: [Float], _ b: [Float], _ n: Int
) -> [Float] {
    var c = [Float](repeating: 0, count: n * n)
    vDSP_mmul(a, 1, b, 1, &c, 1,
              vDSP_Length(n), vDSP_Length(n), vDSP_Length(n))
    return c
}

// (c) La GPU ejecuta el kernel en muchos hilos a la vez. La malla
// de hilos sustituye a los dos bucles externos: un hilo por celda.
let shaderSource = """
#include <metal_stdlib>
using namespace metal;

kernel void matmul(device const float* A [[buffer(0)]],
                   device const float* B [[buffer(1)]],
                   device float*       C [[buffer(2)]],
                   constant uint&      n [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= n || gid.y >= n) return;
    float sum = 0;
    for (uint k = 0; k < n; k++) {
        sum += A[gid.y * n + k] * B[k * n + gid.x];
    }
    C[gid.y * n + gid.x] = sum;
}

// Cada hilo lee su parte de un búfer grande y suma los valores.
kernel void readAll(device const float4* data [[buffer(0)]],
                    device float*        out  [[buffer(1)]],
                    constant uint&       count [[buffer(2)]],
                    uint id [[thread_position_in_grid]],
                    uint threads [[threads_per_grid]]) {
    float4 sum = 0;
    for (uint i = id; i < count; i += threads) sum += data[i];
    out[id] = sum.x + sum.y + sum.z + sum.w;
}
"""

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    print("\nSin GPU con Metal. Se omiten las partes 2 y 3.")
    exit(0)
}
let library = try! device.makeLibrary(source: shaderSource,
                                      options: nil)
let matmulPipeline = try! device.makeComputePipelineState(
    function: library.makeFunction(name: "matmul")!
)
let readPipeline = try! device.makeComputePipelineState(
    function: library.makeFunction(name: "readAll")!
)

// Lanza el kernel y devuelve el tiempo de GPU en segundos.
func runOnGPU(
    _ pipeline: MTLComputePipelineState,
    grid: MTLSize, group: MTLSize,
    _ setup: (MTLComputeCommandEncoder) -> Void
) -> Double {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    setup(enc)
    enc.dispatchThreads(grid, threadsPerThreadgroup: group)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return cb.gpuEndTime - cb.gpuStartTime
}

func matmulGPU(
    _ a: [Float], _ b: [Float], _ n: Int
) -> (result: [Float], seconds: Double) {
    let bytes = n * n * MemoryLayout<Float>.size
    let bufA = device.makeBuffer(bytes: a, length: bytes)!
    let bufB = device.makeBuffer(bytes: b, length: bytes)!
    let bufC = device.makeBuffer(length: bytes)!
    var size = UInt32(n)
    var best = Double.infinity
    for _ in 0 ..< 3 {  // el mejor de tres intentos
        let t = runOnGPU(
            matmulPipeline,
            grid: MTLSize(width: n, height: n, depth: 1),
            group: MTLSize(width: 16, height: 16, depth: 1)
        ) { enc in
            enc.setBuffer(bufA, offset: 0, index: 0)
            enc.setBuffer(bufB, offset: 0, index: 1)
            enc.setBuffer(bufC, offset: 0, index: 2)
            enc.setBytes(&size, length: 4, index: 3)
        }
        best = min(best, t)
    }
    let out = bufC.contents()
        .bindMemory(to: Float.self, capacity: n * n)
    return (Array(UnsafeBufferPointer(start: out, count: n * n)),
            best)
}

// (d) Metal Performance Shaders también multiplica en la GPU.
// Divide las matrices en bloques que caben en la memoria rápida,
// cerca de las unidades de cálculo. Así lee menos veces cada valor
// de la memoria lenta.
func matmulMPS(
    _ a: [Float], _ b: [Float], _ n: Int
) -> (result: [Float], seconds: Double) {
    let rowBytes = n * MemoryLayout<Float>.size
    let desc = MPSMatrixDescriptor(rows: n, columns: n,
                                   rowBytes: rowBytes,
                                   dataType: .float32)
    let mA = MPSMatrix(
        buffer: device.makeBuffer(bytes: a, length: n * rowBytes)!,
        descriptor: desc
    )
    let mB = MPSMatrix(
        buffer: device.makeBuffer(bytes: b, length: n * rowBytes)!,
        descriptor: desc
    )
    let bufC = device.makeBuffer(length: n * rowBytes)!
    let mC = MPSMatrix(
        buffer: bufC,
        descriptor: desc
    )
    let mul = MPSMatrixMultiplication(
        device: device, resultRows: n, resultColumns: n,
        interiorColumns: n
    )
    var best = Double.infinity
    for _ in 0 ..< 3 {
        let cb = queue.makeCommandBuffer()!
        mul.encode(commandBuffer: cb, leftMatrix: mA,
                   rightMatrix: mB, resultMatrix: mC)
        cb.commit()
        cb.waitUntilCompleted()
        best = min(best, cb.gpuEndTime - cb.gpuStartTime)
    }
    let out = bufC.contents()
        .bindMemory(to: Float.self, capacity: n * n)
    return (Array(UnsafeBufferPointer(start: out, count: n * n)),
            best)
}

func seconds(_ body: () -> Void) -> Double {
    let start = DispatchTime.now().uptimeNanoseconds
    body()
    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
}

func gflops(_ n: Int, _ t: Double) -> Double {
    2 * pow(Double(n), 3) / t / 1e9
}

// Primero comprobamos que los cuatro métodos dan el mismo resultado.
let small = 256
let a1 = matrix(small, 5), b1 = matrix(small, 11)
let ref = matmulLoops(a1, b1, small)
let diffAcc = zip(ref, matmulAccelerate(a1, b1, small))
    .map { abs($0 - $1) }.max()!
let diffGPU = zip(ref, matmulGPU(a1, b1, small).result)
    .map { abs($0 - $1) }.max()!
let diffMPS = zip(ref, matmulMPS(a1, b1, small).result)
    .map { abs($0 - $1) }.max()!
print("\n2) Distintas formas de multiplicar las mismas matrices")
print("  Prueba con \(small)×\(small). Diferencia máxima",
      "respecto a los bucles:",
      "Accelerate \(String(format: "%.1e", diffAcc)),",
      "kernel propio \(String(format: "%.1e", diffGPU)),",
      "MPS \(String(format: "%.1e", diffMPS))")

// Usamos una matriz menor para los bucles, que tardan más.
// Comparamos los GFLOP/s (miles de millones de operaciones por
// segundo), que apenas varían con el tamaño de la matriz.
let tLoops = seconds { _ = matmulLoops(a1, b1, small) }
let big = 2048
let a2 = matrix(big, 5), b2 = matrix(big, 11)
_ = matmulAccelerate(a2, b2, big)  // calentamiento
var tAcc = Double.infinity
for _ in 0 ..< 3 {
    tAcc = min(tAcc, seconds { _ = matmulAccelerate(a2, b2, big) })
}
let tGPU = matmulGPU(a2, b2, big).seconds
let tMPS = matmulMPS(a2, b2, big).seconds

let loops = gflops(small, tLoops)
print("  Bucles, un núcleo de CPU (\(small)×\(small)):",
      "\(fmt(loops, 2)) GFLOP/s")
func ms(_ t: Double) -> String { "\(fmt(t * 1000)) ms" }
print("  Accelerate, CPU (\(big)×\(big)):",
      "\(fmt(gflops(big, tAcc))) GFLOP/s, \(ms(tAcc))",
      "(\(fmt(gflops(big, tAcc) / loops, 0)) veces más rápido",
      "que los bucles)")
print("  Kernel propio, GPU (\(big)×\(big)):",
      "\(fmt(gflops(big, tGPU))) GFLOP/s, \(ms(tGPU))",
      "(\(fmt(gflops(big, tGPU) / loops, 0)) veces más rápido",
      "que los bucles)")
print("  Biblioteca de Apple, GPU (\(big)×\(big)):",
      "\(fmt(gflops(big, tMPS))) GFLOP/s, \(ms(tMPS))",
      "(\(fmt(gflops(big, tMPS) / loops, 0)) veces más rápido",
      "que los bucles)")

// ---------------------------------------------------------------
// 3) Memoria.
// ---------------------------------------------------------------
let floatCount = 256 * 1024 * 1024  // 1 GiB de valores float
let data = device.makeBuffer(length: floatCount * 4,
                             options: .storageModePrivate)!
let threads = 64 * 1024
let partial = device.makeBuffer(length: threads * 4)!
var count4 = UInt32(floatCount / 4)
var tRead = Double.infinity
for _ in 0 ..< 5 {
    tRead = min(tRead, runOnGPU(
        readPipeline,
        grid: MTLSize(width: threads, height: 1, depth: 1),
        group: MTLSize(width: 256, height: 1, depth: 1)
    ) { enc in
        enc.setBuffer(data, offset: 0, index: 0)
        enc.setBuffer(partial, offset: 0, index: 1)
        enc.setBytes(&count4, length: 4, index: 2)
    })
}
let bandwidth = Double(floatCount * 4) / tRead / 1e9  // GB/s
print("\n3) Memoria")
print("  La GPU lee de la memoria a ≈ \(fmt(bandwidth, 0)) GB/s")

// El modelo lee todos los pesos por cada token nuevo. En un modelo
// denso con una única consulta, el ancho de banda dividido por los
// bytes de los pesos da el límite de velocidad de generación.
// La caché KV y los demás accesos a memoria reducen ese límite.
for (name, bytesPerParam) in [("fp16", 2.0), ("int4", 0.5)] {
    let modelGB = params * bytesPerParam / 1e9
    let tokens = bandwidth / modelGB
    print("  7 mil millones de parámetros en \(name):",
          "\(fmt(modelGB)) GB de pesos →",
          "como máximo \(fmt(tokens, 0)) tokens/s")
}
let fp16Tokens = bandwidth / (params * 2 / 1e9)
let need = fp16Tokens * flopsPerToken / (gflops(big, tMPS) * 1e9)
print("  A ese ritmo basta con ≈ \(fmt(need * 100, 0)) %",
      "de la velocidad de la GPU al multiplicar matrices.")
