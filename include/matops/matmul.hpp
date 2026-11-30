#pragma once

#include <concepts>
#include <stdexcept>
#include <type_traits>

#include "matops/matrix_view.hpp"
#include "matops/tensor_view.hpp"

namespace matops {

namespace detail {

// Rank-2 matmul kernels. Kept out of line so the header stays a thin
// forwarding layer and the GEMM backend is not re-instantiated per TU.
void matmul_impl(float alpha, matrix_view<const float> A,
                 matrix_view<const float> B, float beta, matrix_view<float> C);
void matmul_impl(double alpha, matrix_view<const double> A,
                 matrix_view<const double> B, double beta,
                 matrix_view<double> C);

template <typename T>
concept matmul_scalar = std::same_as<T, float> || std::same_as<T, double>;

} // namespace detail

template <typename TA, typename TB, typename TC>
  requires(std::same_as<std::remove_const_t<TA>, std::remove_const_t<TB>> &&
           std::same_as<std::remove_const_t<TA>, std::remove_const_t<TC>> &&
           !std::is_const_v<TC> &&
           detail::matmul_scalar<std::remove_const_t<TC>>)
void matmul(std::remove_const_t<TC> alpha, Tensor_view<TA> A,
            Tensor_view<TB> B, std::remove_const_t<TC> beta,
            Tensor_view<TC> C) {
  using T = std::remove_const_t<TC>;

  if (A.ndim() != 2 || B.ndim() != 2 || C.ndim() != 2) {
    throw std::invalid_argument("matmul requires rank-2 operands");
  }

  detail::matmul_impl(alpha, Tensor_view<const T>(A).as_matrix_view(),
                      Tensor_view<const T>(B).as_matrix_view(), beta,
                      C.as_matrix_view());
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
