# MatOps Architecture

MatOps is a C++20 tensor and linear-algebra library organized around a
strided-matrix GEMM backend. Tensor operations adapt their views to that
rank-2 primitive rather than maintaining separate multiplication kernels.

## Layers

```text
Tensor<T> / Tensor_view<T>
        |
        +-- matmul: batch validation, broadcasting, batch iteration
        |       |
        |       +-- rank-2 matrix_view slices
        |               |
        |             GEMM
        |               |
        |       blocked panel packing
        |               |
        |         GEBP microkernel
        |
        +-- tensordot: axis validation, permute/pack, reshape
                |
              matmul
```

### Tensor storage and views

`Tensor<T>` owns row-major contiguous storage and records its logical shape
and strides. `Tensor_view<T>` is non-owning: it stores a data pointer, shape,
and element strides, so it can describe slices, permutations, transposes, and
broadcasted views without copying values. A broadcasted input uses stride zero
on expanded axes and is read-only through the broadcasting API.

The view does not own or know the extent of its backing allocation. The caller
must keep that allocation alive and ensure every address described by the
view is valid.

### Tensor operations

`matmul` supports `float` and `double` and computes

```text
C = alpha * A @ B + beta * C
```

The final two axes are matrix dimensions: `A[..., M, K]`,
`B[..., K, N]`, and `C[..., M, N]`. The leading axes are batch dimensions.
They follow standard right-aligned broadcasting rules; `M`, `K`, and `N` do
not broadcast. The output must have the exact broadcast batch shape and must
not be a broadcasted view. Rank-2 inputs take a direct GEMM path. Batched
inputs are broadcast as views, then iterated one matrix pair at a time; each
pair is passed to GEMM.

`tensordot` is currently a header-only composition of existing operations. It
validates paired contraction axes, packs each operand into the order needed
for matrix multiplication, flattens free and contracted dimensions, invokes
`matmul`, then reshapes the result. The result axes are A's uncontracted axes
in their original order followed by B's uncontracted axes in their original
order. It supports explicit axis lists and the common count form (A's final
axes with B's initial axes).

### GEMM and GEBP

`gemm` is the rank-2 backend and supports `float` and `double`. It validates
matrix dimensions, handles empty output and zero-product cases, and applies
the `alpha` and `beta` scaling semantics. GEMM divides the output into
`MC`-by-`NC` tiles and the reduction dimension into `KC` panels. A and B
panels are packed into the layouts expected by GEBP; edge panels are padded
where necessary. The block sizes are configurable through CMake.

GEBP operates on packed panels with a 4-by-4 microkernel tile (`MR = NR = 4`).
Full tiles use the 4-by-4 microkernel; edge tiles use a scalar loop. On ARM64,
full tiles with unit output column stride can use the NEON kernel. The ARM
selection is currently compile-time; runtime CPU-feature detection and
cross-architecture kernel dispatch are not implemented.

For sufficiently large GEMMs with at least two output tiles, GEMM can enqueue
independent output tiles on the shared `Threadpool`. Small operations and
single-tile work run serially. Batched matmul calls GEMM serially for each
batch item, leaving any parallelism to GEMM's tile scheduler.

## Tests and benchmarks

The GoogleTest suite covers matrix views, tensor metadata, GEBP, GEMM,
rank-2/batched matmul, and tensordot. Tests compare results with simple
reference calculations and exercise strided views, batch broadcasting,
contraction-axis ordering, empty dimensions, and invalid inputs.

`matops_benchmarks` measures GEMM. Benchmark reports and cache-block tuning
notes are in the `docs/` directory; they are measurements for the tested
machines and configurations, not universal performance guarantees.

## Current constraints and open work

- GEMM, matmul, and tensordot currently support only `float` and `double`.
- Aliasing/overlap between GEMM inputs and output has no general validation
  contract. Callers should not assume overlapping operands are supported.
- Matmul rejects zero-stride output axes that have more than one logical
  element, but general detection of overlapping non-zero-stride output views
  is not implemented.
- `Tensor_view` bounds and lifetime remain the caller's responsibility.
- Tensordot packs both operands on each call; copy-avoidance paths are future
  optimization work.
- Batched matmul has no batch-level parallel scheduler. Performance for many
  small matrices should be measured before changing the scheduling policy.
- SIMD dispatch is compile-time and currently targets ARM64 NEON; runtime
  feature detection and additional architecture-specific kernels remain open.
- Installation/package rules and a stable public API policy have not yet been
  established.

Correctness and API contracts should be settled before pursuing further
optimization. Keep the simple reference calculations in the tests as
regression checks when changing packing, kernels, or scheduling.
