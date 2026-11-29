#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "matops/detail/tensor_utils.hpp"
#include "matops/tensor_view.hpp"

namespace matops {

// Owning, dynamically-ranked, row-major tensor.
template <typename T>
class Tensor {
 public:
  using value_type = T;

  Tensor() = default;

  explicit Tensor(std::span<const index> dimensions) {
    reset_shape(dimensions);
  }

  Tensor(std::initializer_list<index> dimensions)
      : Tensor(std::span<const index>(dimensions)) {}

  [[nodiscard]] T* data() noexcept { return data_.data(); }
  [[nodiscard]] const T* data() const noexcept { return data_.data(); }
  [[nodiscard]] index size() const noexcept {
    return static_cast<index>(data_.size());
  }
  [[nodiscard]] index ndim() const noexcept {
    return static_cast<index>(shape_.size());
  }
  [[nodiscard]] std::span<const index> shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] std::span<const index> strides() const noexcept {
    return strides_;
  }
  [[nodiscard]] bool empty() const noexcept { return data_.empty(); }

  [[nodiscard]] Tensor_view<T> view() {
    if (data_.empty() && shape_.empty()) {
      return {};
    }
    return Tensor_view<T>(data(), shape_, strides_);
  }

  [[nodiscard]] Tensor_view<const T> view() const {
    if (data_.empty() && shape_.empty()) {
      return {};
    }
    return Tensor_view<const T>(data(), shape_, strides_);
  }

  template <std::integral... Indices>
  T& operator()(Indices... indices) {
    return view()(indices...);
  }

  template <std::integral... Indices>
  const T& operator()(Indices... indices) const {
    return view()(indices...);
  }

  T& at(std::span<const index> indices) { return view().at(indices); }
  const T& at(std::span<const index> indices) const {
    return view().at(indices);
  }

  T& at(std::initializer_list<index> indices) {
    return at(std::span<const index>(indices));
  }
  const T& at(std::initializer_list<index> indices) const {
    return at(std::span<const index>(indices));
  }

  void fill(const T& value) { view().fill(value); }

  // Changes metadata only. The tensor remains row-major contiguous.
  void reshape(std::span<const index> dimensions) {
    const index new_size = detail::checked_element_count(dimensions);
    if (new_size != size()) {
      throw std::invalid_argument("reshape must preserve element count");
    }
    shape_.assign(dimensions.begin(), dimensions.end());
    strides_ = detail::make_contiguous_strides(shape_);
  }

  void reshape(std::initializer_list<index> dimensions) {
    reshape(std::span<const index>(dimensions));
  }

  // Returns a non-owning permuted view.
  [[nodiscard]] Tensor_view<T>
  permute(std::span<const index> axes) {
    return view().permute(axes);
  }

  [[nodiscard]] Tensor_view<const T>
  permute(std::span<const index> axes) const {
    return view().permute(axes);
  }

  [[nodiscard]] Tensor_view<T>
  permute(std::initializer_list<index> axes) {
    return permute(std::span<const index>(axes));
  }

  [[nodiscard]] Tensor_view<const T>
  permute(std::initializer_list<index> axes) const {
    return permute(std::span<const index>(axes));
  }

  [[nodiscard]] Tensor_view<T> transpose() { return view().transpose(); }
  [[nodiscard]] Tensor_view<const T> transpose() const {
    return view().transpose();
  }

 private:
  void reset_shape(std::span<const index> dimensions) {
    const index count = detail::checked_element_count(dimensions);
    if (count < 0 ||
        static_cast<unsigned long long>(count) >
            static_cast<unsigned long long>(data_.max_size())) {
      throw std::length_error("tensor is too large");
    }

    shape_.assign(dimensions.begin(), dimensions.end());
    strides_ = detail::make_contiguous_strides(shape_);
    data_.resize(static_cast<std::size_t>(count));
  }

  std::vector<index> shape_;
  std::vector<index> strides_;
  std::vector<T> data_;
};

template <typename T>
using tensor = Tensor<T>;

namespace detail {

template <typename T, typename U>
void copy_contiguous_recursive(
    Tensor_view<T> source,
    Tensor<U>& destination,
    std::size_t axis,
    index source_offset,
    std::size_t& destination_offset) {
  if (axis == static_cast<std::size_t>(source.ndim())) {
    destination.data()[destination_offset++] =
        source.data()[source_offset];
    return;
  }

  const index extent = source.shape()[axis];
  const index stride = source.strides()[axis];

  for (index i = 0; i < extent; ++i) {
    copy_contiguous_recursive(
        source,
        destination,
        axis + 1,
        source_offset + i * stride,
        destination_offset);
  }
}

template <typename T, typename U>
void pack_recursive(
    Tensor_view<T> source,
    U* destination,
    std::span<const index> axis_order,
    std::size_t destination_axis,
    index source_offset,
    std::size_t& destination_offset) {
  if (destination_axis == axis_order.size()) {
    destination[destination_offset++] = source.data()[source_offset];
    return;
  }

  const index source_axis = axis_order[destination_axis];
  const auto source_axis_index = static_cast<std::size_t>(source_axis);
  const index extent = source.shape()[source_axis_index];
  const index stride = source.strides()[source_axis_index];

  for (index i = 0; i < extent; ++i) {
    pack_recursive(
        source,
        destination,
        axis_order,
        destination_axis + 1,
        source_offset + i * stride,
        destination_offset);
  }
}

} // namespace detail

// Return an owning contiguous tensor with the same logical values.
template <typename T>
[[nodiscard]] Tensor<std::remove_const_t<T>>
copy_to_contiguous(Tensor_view<T> view) {
  using U = std::remove_const_t<T>;

  if (view.ndim() == 0 && view.size() == 0) {
    return Tensor<U>{};
  }

  Tensor<U> result(view.shape());

  if (view.size() == 0) {
    return result;
  }

  if (view.is_contiguous()) {
    std::copy(view.data(), view.data() + view.size(), result.data());
    return result;
  }

  std::size_t destination_offset = 0;
  detail::copy_contiguous_recursive(
      view, result, 0, 0, destination_offset);
  return result;
}

// Return an owning contiguous tensor with axes reordered by axis_order.
template <typename T>
[[nodiscard]] Tensor<std::remove_const_t<T>>
pack(Tensor_view<T> source, std::span<const index> axis_order) {
  detail::validate_permutation(axis_order, source.ndim());

  using U = std::remove_const_t<T>;
  std::vector<index> target_shape(axis_order.size());

  for (std::size_t i = 0; i < axis_order.size(); ++i) {
    target_shape[i] =
        source.shape()[static_cast<std::size_t>(axis_order[i])];
  }

  Tensor<U> result(
      std::span<const index>(target_shape.data(), target_shape.size()));

  if (source.size() == 0) {
    return result;
  }

  std::size_t destination_offset = 0;
  detail::pack_recursive(
      source,
      result.data(),
      axis_order,
      0,
      0,
      destination_offset);

  return result;
}

template <typename T>
[[nodiscard]] Tensor<std::remove_const_t<T>>
pack(Tensor_view<T> source, std::initializer_list<index> axis_order) {
  return pack(source, std::span<const index>(axis_order));
}

} // namespace matops
