# MatOps

MatOps is an experimental C++20 tensor and linear-algebra library. Its central
operation is matrix multiplication, implemented in the project rather than
delegated to BLAS, OpenBLAS, Accelerate, or another external math backend.

The implementation is layered: strided matrix views feed GEMM, which packs
cache-sized panels and dispatches to GEBP microkernels. The project also
provides dynamically ranked tensors and tensor views, batched matrix
multiplication with batch-dimension broadcasting, and `tensordot` built on top
of packing and matrix multiplication.

The library is under active development; APIs and performance policies may
change.

## Features

- C++20 and CMake
- Owning, dynamically ranked `Tensor<T>` and non-owning `Tensor_view<T>`
- Shape/stride-based views, including slicing, axis permutation, and
  zero-copy read-only broadcasting
- Rank-2 GEMM and batched `matmul`, with broadcastable leading batch axes
- `tensordot` over selected pairs of axes
- In-project GEMM/GEBP implementation with panel packing, SIMD kernel support,
  CPU feature detection, and a thread pool
- GoogleTest-based correctness tests and a GEMM benchmark executable

GEMM and `matmul` currently support `float` and `double`. The tensor container
and metadata operations are templated independently.

## Build

Requirements: a C++20 compiler and CMake 3.20 or newer.

```sh
cmake -S . -B build
cmake --build build --parallel
```

Tests and benchmarks are enabled by default. CMake uses an installed
GoogleTest package when available; otherwise it fetches GoogleTest v1.17.0
during configuration. Disable either option with:

```sh
cmake -S . -B build \
  -DMATOPS_BUILD_TESTS=OFF \
  -DMATOPS_BUILD_BENCHMARKS=OFF
```

Run the test suite:

```sh
ctest --test-dir build --output-on-failure
```

Run the GEMM benchmark:

```sh
./build/matops_benchmarks
```

GEMM cache block sizes can be configured at CMake time with
`MATOPS_GEMM_MC`, `MATOPS_GEMM_NC`, and `MATOPS_GEMM_KC`.

## Quick example

```cpp
#include "matops/matmul.hpp"
#include "matops/tensor.hpp"
#include "matops/tensordot.hpp"

int main() {
  matops::Tensor<double> A({2, 3});
  matops::Tensor<double> B({3, 4});
  matops::Tensor<double> C({2, 4});

  // Fill A and B here.
  matops::matmul(A.view(), B.view(), C.view()); // C = A * B

  // Contract A's final axis with B's first axis.
  auto D = matops::tensordot(A.view(), B.view(), 1);
}
```

For batched multiplication, the final two axes are matrix dimensions and
leading axes are batch dimensions. For example, `[batch, M, K]` multiplied by
`[K, N]` produces `[batch, M, N]`; the unbatched right-hand matrix is reused
without copying.

## Project layout

- `include/matops/` — public tensor, view, GEMM, matmul, and tensordot headers
- `src/gemm/`, `src/gebp/` — GEMM dispatch, packing, and microkernels
- `src/runtime/` — CPU feature detection and threading support
- `src/tensor/` — compiled tensor operation implementations
- `tests/` — correctness tests
- `benchmarks/` — GEMM benchmark
- `docs/` — architecture notes, design details, and benchmark results

See [`docs/architecture.md`](docs/architecture.md) for implementation
boundaries and design notes. GEMM performance documentation includes
[`docs/benchmark_baseline.md`](docs/benchmark_baseline.md),
[`docs/benchmark_register_microkernel.md`](docs/benchmark_register_microkernel.md),
[`docs/benchmark_panel_packing.md`](docs/benchmark_panel_packing.md),
[`docs/benchmark_simd_microkernel.md`](docs/benchmark_simd_microkernel.md),
and [`docs/gemm_block_tuning.md`](docs/gemm_block_tuning.md).

Run a Release block-size sweep with:

```sh
python3 scripts/tune_gemm_blocks.py
```
