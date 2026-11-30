#include "matops/matmul.hpp"

#include <stdexcept>

#include "matops/gemm.hpp"

namespace matops::detail {
namespace {

template <typename T>
void matmul_rank2(T alpha, matrix_view<const T> A, matrix_view<const T> B,
                  T beta, matrix_view<T> C) {
  const index M = A.rows();
  const index K = A.columns();
  const index N = B.columns();

  if (B.rows() != K || C.rows() != M || C.columns() != N) {
    throw std::invalid_argument("matmul dimensions are incompatible");
  }

  // A broadcast output would make several logical results alias one element.
  if (C.row_stride() == 0 || C.column_stride() == 0) {
    throw std::invalid_argument("matmul output cannot be broadcast");
  }

  gemm(alpha, A, B, beta, C);
}

} // namespace

void matmul_impl(float alpha, matrix_view<const float> A,
                 matrix_view<const float> B, float beta,
                 matrix_view<float> C) {
  matmul_rank2(alpha, A, B, beta, C);
}

void matmul_impl(double alpha, matrix_view<const double> A,
                 matrix_view<const double> B, double beta,
                 matrix_view<double> C) {
  matmul_rank2(alpha, A, B, beta, C);
}

} // namespace matops::detail
