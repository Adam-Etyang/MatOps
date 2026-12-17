#pragma once

#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "matops/detail/tensor_utils.hpp"
#include "matops/matmul.hpp"
#include "matops/tensor.hpp"

namespace matops {

namespace detail {

// Axes are assumed normalized and unique. Returns the remaining axes in
// increasing order, which becomes the free (uncontracted) axis order of the
// result.
inline std::vector<index> complement_axes(index rank,
                                          std::span<const index> axes) {
  std::vector<bool> used(static_cast<std::size_t>(rank), false);
  for (const index axis : axes) {
    const auto position = static_cast<std::size_t>(axis);
    if (used[position]) {
      throw std::invalid_argument("tensordot axes must be unique");
    }
    used[position] = true;
  }

  std::vector<index> free_axes;
  free_axes.reserve(static_cast<std::size_t>(rank) - axes.size());
  for (index axis = 0; axis < rank; ++axis) {
    if (!used[static_cast<std::size_t>(axis)]) {
      free_axes.push_back(axis);
    }
  }
  return free_axes;
}

} // namespace detail

// Generalized tensor contraction.
//
// Contract A's axes_A[i] with B's axes_B[i] pairwise, then multiply and sum
// over those axes. The result keeps A's free axes (in original order) followed
// by B's free axes (in original order).
//
//   A: [a_free..., contracted...]
//   B: [contracted..., b_free...]
//
// With no contracted axes this is the outer product.
template <typename TA, typename TB>
  requires(std::same_as<std::remove_const_t<TA>, std::remove_const_t<TB>> &&
           detail::matmul_scalar<std::remove_const_t<TA>>)
Tensor<std::remove_const_t<TA>>
tensordot(Tensor_view<TA> A, Tensor_view<TB> B,
          std::span<const index> axes_A, std::span<const index> axes_B) {
  using T = std::remove_const_t<TA>;

  if (axes_A.size() != axes_B.size()) {
    throw std::invalid_argument(
        "tensordot axis lists must have equal length");
  }

  // Normalize negative axes and check that paired dimensions agree.
  std::vector<index> contracted_A(axes_A.size());
  std::vector<index> contracted_B(axes_B.size());
  for (std::size_t i = 0; i < axes_A.size(); ++i) {
    contracted_A[i] = detail::normalize_axis(axes_A[i], A.ndim());
    contracted_B[i] = detail::normalize_axis(axes_B[i], B.ndim());

    if (A.shape()[contracted_A[i]] != B.shape()[contracted_B[i]]) {
      throw std::invalid_argument(
          "tensordot contracted dimensions do not match");
    }
  }

  const std::vector<index> free_A =
      detail::complement_axes(A.ndim(), contracted_A);
  const std::vector<index> free_B =
      detail::complement_axes(B.ndim(), contracted_B);

  // Move free axes first for A, contracted axes first for B. After packing,
  // both operands are contiguous and directly reshapable into matrices.
  std::vector<index> order_A(free_A);
  order_A.insert(order_A.end(), contracted_A.begin(), contracted_A.end());

  std::vector<index> order_B(contracted_B);
  order_B.insert(order_B.end(), free_B.begin(), free_B.end());

  Tensor<T> packed_A = pack(A, order_A);
  Tensor<T> packed_B = pack(B, order_B);

  std::vector<index> free_shape_A;
  free_shape_A.reserve(free_A.size());
  for (const index axis : free_A) {
    free_shape_A.push_back(A.shape()[axis]);
  }

  std::vector<index> contracted_shape;
  contracted_shape.reserve(contracted_A.size());
  for (const index axis : contracted_A) {
    contracted_shape.push_back(A.shape()[axis]);
  }

  std::vector<index> free_shape_B;
  free_shape_B.reserve(free_B.size());
  for (const index axis : free_B) {
    free_shape_B.push_back(B.shape()[axis]);
  }

  const index M = detail::checked_element_count(free_shape_A);
  const index K = detail::checked_element_count(contracted_shape);
  const index N = detail::checked_element_count(free_shape_B);

  packed_A.reshape({M, K});
  packed_B.reshape({K, N});

  Tensor<T> result({M, N});
  matmul(packed_A.view(), packed_B.view(), result.view());

  // Restore the logical free-axis order.
  std::vector<index> result_shape(free_shape_A);
  result_shape.insert(result_shape.end(), free_shape_B.begin(),
                      free_shape_B.end());
  result.reshape(result_shape);

  return result;
}

// Convenience overload: contract the last `axes` axes of A with the first
// `axes` axes of B, matching the common tensordot(A, B, axes) form.
template <typename TA, typename TB>
  requires(std::same_as<std::remove_const_t<TA>, std::remove_const_t<TB>> &&
           detail::matmul_scalar<std::remove_const_t<TA>>)
Tensor<std::remove_const_t<TA>> tensordot(Tensor_view<TA> A,
                                          Tensor_view<TB> B, index axes) {
  if (axes < 0) {
    throw std::invalid_argument(
        "tensordot axis count must be non-negative");
  }
  if (axes > A.ndim() || axes > B.ndim()) {
    throw std::invalid_argument(
        "tensordot contracts more axes than the operands have");
  }

  std::vector<index> axes_A(static_cast<std::size_t>(axes));
  std::vector<index> axes_B(static_cast<std::size_t>(axes));
  for (index i = 0; i < axes; ++i) {
    const auto position = static_cast<std::size_t>(i);
    axes_A[position] = A.ndim() - axes + i;
    axes_B[position] = i;
  }

  return tensordot(A, B, std::span<const index>(axes_A),
                   std::span<const index>(axes_B));
}

template <typename TA, typename TB>
  requires(std::same_as<std::remove_const_t<TA>, std::remove_const_t<TB>> &&
           detail::matmul_scalar<std::remove_const_t<TA>>)
Tensor<std::remove_const_t<TA>>
tensordot(Tensor_view<TA> A, Tensor_view<TB> B,
          std::initializer_list<index> axes_A,
          std::initializer_list<index> axes_B) {
  return tensordot(A, B, std::span<const index>(axes_A),
                   std::span<const index>(axes_B));
}

} // namespace matops
