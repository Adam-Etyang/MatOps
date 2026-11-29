#pragma once

#include <initializer_list>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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

  // Returns a non-owning permuted view. Use copy_permuted() if a materialized
  // owning tensor is required.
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

}  // namespace matops
