#include "matops/matmul.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "matops/detail/tensor_utils.hpp"
#include "matops/gemm.hpp"

namespace matops::detail {
namespace {

// The leading (batch) axes of a rank >= 2 view.
template <typename T>
std::vector<index> leading_shape(Tensor_view<T> view) {
  const auto batch_rank = static_cast<std::size_t>(view.ndim() - 2);
  return std::vector<index>(view.shape().begin(),
                            view.shape().begin() +
                                static_cast<std::ptrdiff_t>(batch_rank));
}

template <typename T>
void matmul_dispatch(T alpha, Tensor_view<const T> A, Tensor_view<const T> B,
                     T beta, Tensor_view<T> C) {
  if (A.ndim() < 2 || B.ndim() < 2 || C.ndim() < 2) {
    throw std::invalid_argument("matmul requires at least rank-2 operands");
  }

  const index A_matrix_axis = A.ndim() - 2;
  const index B_matrix_axis = B.ndim() - 2;
  const index C_matrix_axis = C.ndim() - 2;

  // Final two axes are always [rows, columns]. These never broadcast.
  const index M = A.shape()[A_matrix_axis];
  const index K = A.shape()[A_matrix_axis + 1];
  const index N = B.shape()[B_matrix_axis + 1];

  if (B.shape()[B_matrix_axis] != K || C.shape()[C_matrix_axis] != M ||
      C.shape()[C_matrix_axis + 1] != N) {
    throw std::invalid_argument("matmul matrix dimensions are incompatible");
  }

  const std::vector<index> batch_A = leading_shape(A);
  const std::vector<index> batch_B = leading_shape(B);
  const std::vector<index> batch = broadcast_shapes(batch_A, batch_B);

  // The output must have exactly the broadcast batch shape. It is not an
  // input, so it may not introduce or broadcast axes of its own.
  if (static_cast<std::size_t>(C_matrix_axis) != batch.size()) {
    throw std::invalid_argument("matmul output batch rank is incompatible");
  }
  for (std::size_t axis = 0; axis < batch.size(); ++axis) {
    if (C.shape()[axis] != batch[axis]) {
      throw std::invalid_argument("matmul output batch shape is incompatible");
    }
  }

  // Nothing to compute or write when the output has no elements.
  if (C.size() == 0) {
    return;
  }

  // A zero stride would make distinct logical outputs alias one element.
  // Stride 0 is harmless when the axis has at most one element.
  for (index axis = 0; axis < C.ndim(); ++axis) {
    if (C.shape()[axis] > 1 && C.strides()[axis] == 0) {
      throw std::invalid_argument("matmul output cannot be broadcast");
    }
  }

  // Fast path: no batch axes.
  if (batch.empty()) {
    gemm(alpha, A.as_matrix_view(), B.as_matrix_view(), beta,
         C.as_matrix_view());
    return;
  }

  const index batch_count = checked_element_count(batch);

  // Expand A and B so both have the full broadcast batch shape. Missing and
  // size-1 axes become stride-0 views, so no data is copied.
  std::vector<index> full_shape_A(batch);
  full_shape_A.push_back(M);
  full_shape_A.push_back(K);

  std::vector<index> full_shape_B(batch);
  full_shape_B.push_back(K);
  full_shape_B.push_back(N);

  const Tensor_view<const T> A_full = A.broadcast_to(full_shape_A);
  const Tensor_view<const T> B_full = B.broadcast_to(full_shape_B);

  const index batch_rank = static_cast<index>(batch.size());
  std::vector<index> coordinate(batch.size(), 0);

  for (index item = 0; item < batch_count; ++item) {
    // Offsets into the first matrix element of this batch slice. Broadcast
    // axes have stride 0, so their coordinate contributes nothing.
    index offset_A = 0;
    index offset_B = 0;
    index offset_C = 0;
    for (index axis = 0; axis < batch_rank; ++axis) {
      offset_A += coordinate[static_cast<std::size_t>(axis)] *
                  A_full.strides()[static_cast<std::size_t>(axis)];
      offset_B += coordinate[static_cast<std::size_t>(axis)] *
                  B_full.strides()[static_cast<std::size_t>(axis)];
      offset_C += coordinate[static_cast<std::size_t>(axis)] *
                  C.strides()[static_cast<std::size_t>(axis)];
    }

    const matrix_view<const T> A_slice(
        A_full.data() + offset_A, M, K,
        A_full.strides()[static_cast<std::size_t>(batch_rank)],
        A_full.strides()[static_cast<std::size_t>(batch_rank) + 1]);
    const matrix_view<const T> B_slice(
        B_full.data() + offset_B, K, N,
        B_full.strides()[static_cast<std::size_t>(batch_rank)],
        B_full.strides()[static_cast<std::size_t>(batch_rank) + 1]);
    const matrix_view<T> C_slice(
        C.data() + offset_C, M, N,
        C.strides()[static_cast<std::size_t>(batch_rank)],
        C.strides()[static_cast<std::size_t>(batch_rank) + 1]);

    gemm(alpha, A_slice, B_slice, beta, C_slice);

    // Advance the mixed-radix batch coordinate, last axis fastest.
    for (index axis = batch_rank; axis-- > 0;) {
      const auto position = static_cast<std::size_t>(axis);
      if (++coordinate[position] < batch[position]) {
        break;
      }
      coordinate[position] = 0;
    }
  }
}

} // namespace

void matmul_impl(float alpha, Tensor_view<const float> A,
                 Tensor_view<const float> B, float beta,
                 Tensor_view<float> C) {
  matmul_dispatch(alpha, A, B, beta, C);
}

void matmul_impl(double alpha, Tensor_view<const double> A,
                 Tensor_view<const double> B, double beta,
                 Tensor_view<double> C) {
  matmul_dispatch(alpha, A, B, beta, C);
}

} // namespace matops::detail
