#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <span>
#include <vector>

#include "matops/types.hpp"

namespace matops::detail {

inline index checked_element_count(std::span<const index> dimensions) {
  index count = 1;

  for (const index dimension : dimensions) {
    if (dimension < 0) {
      throw std::invalid_argument("tensor dimensions must be non-negative");
    }
    if (dimension != 0 &&
        count > std::numeric_limits<index>::max() / dimension) {
      throw std::length_error("tensor dimensions overflow");
    }
    count *= dimension;
  }

  return count;
}

inline std::vector<index>
make_contiguous_strides(std::span<const index> dimensions) {
  std::vector<index> strides(dimensions.size(), 1);
  index stride = 1;

  for (std::size_t axis = dimensions.size(); axis-- > 0;) {
    strides[axis] = stride;
    if (dimensions[axis] != 0 &&
        stride > std::numeric_limits<index>::max() / dimensions[axis]) {
      throw std::length_error("tensor strides overflow");
    }
    stride *= dimensions[axis];
  }

  return strides;
}

inline void validate_permutation(std::span<const index> axes, index rank) {
  if (axes.size() != static_cast<std::size_t>(rank)) {
    throw std::invalid_argument("axis permutation must match tensor rank");
  }

  std::vector<bool> seen(static_cast<std::size_t>(rank), false);
  for (const index axis : axes) {
    if (axis < 0 || axis >= rank ||
        seen[static_cast<std::size_t>(axis)]) {
      throw std::invalid_argument("axis permutation is invalid");
    }
    seen[static_cast<std::size_t>(axis)] = true;
  }
}

}  // namespace matops::detail
