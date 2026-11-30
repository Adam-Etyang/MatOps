#pragma once

#include <concepts>
#include <type_traits>

#include "matops/tensor_view.hpp"

namespace matops {

namespace detail {

// Rank-2 and batched matmul kernels. Kept out of line so the header stays a
// thin forwarding layer and the GEMM backend is not re-instantiated per TU.
void matmul_impl(float alpha, Tensor_view<const float> A,
                 Tensor_view<const float> B, float beta, Tensor_view<float> C);
void matmul_impl(double alpha, Tensor_view<const double> A,
                 Tensor_view<const double> B, double beta,
                 Tensor_view<double> C);

template <typename T>
concept matmul_scalar = std::same_as<T, float> || std::same_as<T, double>;

} // namespace detail

// Computes C = alpha * A @ B + beta * C.
//
// Rank-2 operands:
//   A: [M, K]
//   B: [K, N]
//   C: [M, N]
//
// Batched operands:
//   A: [batch_A..., M, K]
//   B: [batch_B..., K, N]
//   C: [batch...,     M, N]
//
// Leading batch axes follow broadcasting rules. The final two axes are always
// the matrix dimensions and must match exactly.
//
// The element type is deduced from the views. Deduction cannot go through
// "const T", so the view element types are deduced separately and required to
// agree; this lets const inputs be mixed with a writable output.
template <typename TA, typename TB, typename TC>
  requires(std::same_as<std::remove_const_t<TA>, std::remove_const_t<TB>> &&
           std::same_as<std::remove_const_t<TA>, std::remove_const_t<TC>> &&
           !std::is_const_v<TC> &&
           detail::matmul_scalar<std::remove_const_t<TC>>)
void matmul(std::remove_const_t<TC> alpha, Tensor_view<TA> A,
            Tensor_view<TB> B, std::remove_const_t<TC> beta,
            Tensor_view<TC> C) {
  using T = std::remove_const_t<TC>;
  detail::matmul_impl(alpha, Tensor_view<const T>(A), Tensor_view<const T>(B),
                      beta, C);
}

// Convenience overload: C = A @ B.
template <typename TA, typename TB, typename TC>
  requires(std::same_as<std::remove_const_t<TA>, std::remove_const_t<TB>> &&
           std::same_as<std::remove_const_t<TA>, std::remove_const_t<TC>> &&
           !std::is_const_v<TC> &&
           detail::matmul_scalar<std::remove_const_t<TC>>)
void matmul(Tensor_view<TA> A, Tensor_view<TB> B, Tensor_view<TC> C) {
  using T = std::remove_const_t<TC>;
  matmul(T(1), A, B, T(0), C);
}

} // namespace matops
