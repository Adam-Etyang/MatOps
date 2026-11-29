#include <gtest/gtest.h>

#include "matops/tensor.hpp"

TEST(TensorTest, ConstructsContiguousRowMajorTensor) {
  matops::Tensor<int> values{2, 3, 4};

  EXPECT_EQ(values.ndim(), 3);
  EXPECT_EQ(values.size(), 24);
  EXPECT_EQ(values.strides()[0], 12);
  EXPECT_EQ(values.strides()[1], 4);
  EXPECT_EQ(values.strides()[2], 1);
}

TEST(TensorTest, SupportsCheckedVariadicAccessAndFill) {
  matops::Tensor<int> values{2, 3};
  values.fill(7);
  values(1, 2) = 11;

  EXPECT_EQ(values(0, 0), 7);
  EXPECT_EQ(values.at({1, 2}), 11);
  EXPECT_THROW(values.at({2, 0}), std::out_of_range);
  EXPECT_THROW(values.at({1}), std::invalid_argument);
}

TEST(TensorTest, ReshapePreservesStorage) {
  matops::Tensor<int> values{2, 3};
  values(1, 2) = 42;
  const int* original_data = values.data();

  values.reshape({3, 2});

  EXPECT_EQ(values.data(), original_data);
  EXPECT_EQ(values(2, 1), 42);
}

TEST(TensorTest, PermuteCreatesStridedViewWithoutCopying) {
  matops::Tensor<int> values{2, 3, 4};
  values(1, 2, 3) = 42;

  auto transposed = values.permute({2, 1, 0});

  EXPECT_EQ(transposed.shape()[0], 4);
  EXPECT_EQ(transposed.shape()[1], 3);
  EXPECT_EQ(transposed.shape()[2], 2);
  EXPECT_EQ(transposed(3, 2, 1), 42);
  EXPECT_FALSE(transposed.is_contiguous());
}

TEST(TensorTest, ConstViewPreventsMutationAtCompileTime) {
  const matops::Tensor<int> values{2, 2};
  matops::Tensor_view<const int> view = values.view();

  EXPECT_EQ(view(1, 1), 0);
}
