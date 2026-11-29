#pragma once

#include <array>
#include <concepts>
#include <initializer_list>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "matops/detail/tensor_utils.hpp"

namespace matops {

// A non-owning, dynamically-ranked tensor view. Strides are measured in
// elements, not bytes. The view can represent contiguous, transposed, and
// otherwise strided tensors.
template <typename T>
class Tensor_view {
 public:
  using value_type = std::remove_const_t<T>;

  constexpr Tensor_view() noexcept = default;

  explicit Tensor_view(T* data, std::span<const index> dimensions)
      : Tensor_view(data, dimensions,
                    detail::make_contiguous_strides(dimensions)) {}

  Tensor_view(T* data, std::span<const index> dimensions,
              std::span<const index> strides)
      : data_(data), shape_(dimensions.begin(), dimensions.end()),
        strides_(strides.begin(), strides.end()),
        size_(detail::checked_element_count(dimensions)) {
    if (shape_.size() != strides_.size()) {
      throw std::invalid_argument("tensor shape and strides must have the same rank");
    }
    if (size_ != 0 && data_ == nullptr) {
      throw std::invalid_argument("non-empty tensor view requires data");
    }
  }

  Tensor_view(T* data, std::initializer_list<index> dimensions)
      : Tensor_view(data, std::span<const index>(dimensions)) {}

  Tensor_view(T* data, std::initializer_list<index> dimensions,
              std::initializer_list<index> strides)
      : Tensor_view(data, std::span<const index>(dimensions),
                    std::span<const index>(strides)) {}

  template <typename U>
    requires std::is_convertible_v<U*, T*>
  Tensor_view(const Tensor_view<U>& other)
      : data_(other.data_), shape_(other.shape_), strides_(other.strides_),
        size_(other.size_) {}

  [[nodiscard]] T* data() const noexcept { return data_; }
  [[nodiscard]] index size() const noexcept { return size_; }
  [[nodiscard]] index ndim() const noexcept {
    return static_cast<index>(shape_.size());
  }
  [[nodiscard]] std::span<const index> shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] std::span<const index> strides() const noexcept {
    return strides_;
  }

  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] bool is_contiguous() const noexcept {
    if (shape_.empty()) {
      return true;
    }

    index expected_stride = 1;
    for (std::size_t axis = shape_.size(); axis-- > 0;) {
      if (strides_[axis] != expected_stride) {
        return false;
      }
      if (shape_[axis] != 0) {
        expected_stride *= shape_[axis];
      }
    }
    return true;
  }

  // Checked dynamic-rank access.
  T& at(std::span<const index> indices) const {
    return data_[checked_offset(indices)];
  }

  T& at(std::initializer_list<index> indices) const {
    return at(std::span<const index>(indices));
  }

  // Checked variadic access, e.g. tensor(1, 2, 3).
  template <std::integral... Indices>
  T& operator()(Indices... indices) const {
    const std::array<index, sizeof...(Indices)> coordinates{
        static_cast<index>(indices)...};
    return at(std::span<const index>(coordinates));
  }

  // Return a contiguous reshaped view without moving elements.
  [[nodiscard]] Tensor_view reshape(std::span<const index> dimensions) const {
    if (!is_contiguous()) {
      throw std::invalid_argument(
          "only contiguous tensor views can be reshaped");
    }
    if (detail::checked_element_count(dimensions) != size_) {
      throw std::invalid_argument("reshape must preserve element count");
    }
    return Tensor_view(data_, dimensions);
  }

  [[nodiscard]] Tensor_view reshape(
      std::initializer_list<index> dimensions) const {
    return reshape(std::span<const index>(dimensions));
  }

  // Return a view with axes reordered. No data is copied.
  [[nodiscard]] Tensor_view
  permute(std::span<const index> axes) const {
    detail::validate_permutation(axes, ndim());

    std::vector<index> new_shape;
    std::vector<index> new_strides;
    new_shape.reserve(axes.size());
    new_strides.reserve(axes.size());
    for (const index axis : axes) {
      const auto position = static_cast<std::size_t>(axis);
      new_shape.push_back(shape_[position]);
      new_strides.push_back(strides_[position]);
    }
    return Tensor_view(data_, new_shape, new_strides);
  }

  [[nodiscard]] Tensor_view
  permute(std::initializer_list<index> axes) const {
    return permute(std::span<const index>(axes));
  }

  [[nodiscard]] Tensor_view transpose() const {
    std::vector<index> axes(shape_.size());
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
      axes[axis] = static_cast<index>(axes.size() - axis - 1);
    }
    return permute(axes);
  }

  template <typename U = T>
    requires(!std::is_const_v<U>)
  void fill(const value_type& value) {
    for_each_offset([this, &value](const index offset) {
      data_[offset] = value;
    });
  }

 private:
  template <typename U>
  friend class Tensor_view;

  [[nodiscard]] index checked_offset(std::span<const index> indices) const {
    if (indices.size() != shape_.size()) {
      throw std::invalid_argument("tensor index rank does not match shape");
    }

    index offset = 0;
    for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
      if (indices[axis] < 0 || indices[axis] >= shape_[axis]) {
        throw std::out_of_range("tensor index is out of bounds");
      }
      offset += indices[axis] * strides_[axis];
    }
    return offset;
  }

  template <typename Function>
  void for_each_offset(Function&& function) {
    if (size_ == 0) {
      return;
    }
    visit_offsets(0, 0, function);
  }

  template <typename Function>
  void visit_offsets(std::size_t axis, index offset, Function& function) {
    if (axis == shape_.size()) {
      function(offset);
      return;
    }
    for (index coordinate = 0; coordinate < shape_[axis]; ++coordinate) {
      visit_offsets(axis + 1, offset + coordinate * strides_[axis],
                    function);
    }
  }

  T* data_ = nullptr;
  std::vector<index> shape_;
  std::vector<index> strides_;
  index size_ = 0;
};

template <typename T>
using tensor_view = Tensor_view<T>;

}  // namespace matops
