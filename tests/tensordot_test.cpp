#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "matops/tensor.hpp"
#include "matops/tensordot.hpp"

namespace {

using index_t = matops::index;

template <typename T>
void fill_pattern(matops::Tensor<T>& tensor, int seed = 0) {
  for (index_t i = 0; i < tensor.size(); ++i) {
    const int value =
        static_cast<int>((i * 5 + seed * 7) % 19) - 9;
    tensor.data()[i] = static_cast<T>(value) / static_cast<T>(5);
  }
}

}  // namespace

TEST(TensordotTest, TwoDimensionalContractionMatchesMatmul) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{3, 4};
  fill_pattern(A, 1);
  fill_pattern(B, 2);

  const auto result = matops::tensordot(A.view(), B.view(), 1);

  ASSERT_EQ(result.ndim(), 2);
  EXPECT_EQ(result.shape()[0], 2);
  EXPECT_EQ(result.shape()[1], 4);
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 4; ++j) {
      double expected = 0;
      for (index_t k = 0; k < 3; ++k) {
        expected += A(i, k) * B(k, j);
      }
      EXPECT_NEAR(result(i, j), expected, 1e-12);
    }
  }
}

TEST(TensordotTest, ContractsInteriorAxesAndKeepsFreeAxisOrder) {
  matops::Tensor<double> A{2, 3, 4};
  matops::Tensor<double> B{5, 3, 6};
  fill_pattern(A, 3);
  fill_pattern(B, 4);

  const auto result = matops::tensordot(A.view(), B.view(), {1}, {1});

  ASSERT_EQ(result.ndim(), 4);
  EXPECT_EQ(result.shape()[0], 2);
  EXPECT_EQ(result.shape()[1], 4);
  EXPECT_EQ(result.shape()[2], 5);
  EXPECT_EQ(result.shape()[3], 6);

  for (index_t a = 0; a < 2; ++a) {
    for (index_t c = 0; c < 4; ++c) {
      for (index_t d = 0; d < 5; ++d) {
        for (index_t e = 0; e < 6; ++e) {
          double expected = 0;
          for (index_t b = 0; b < 3; ++b) {
            expected += A(a, b, c) * B(d, b, e);
          }
          EXPECT_NEAR(result(a, c, d, e), expected, 1e-11);
        }
      }
    }
  }
}

TEST(TensordotTest, SupportsMultiplePairedAxesInRequestedOrder) {
  matops::Tensor<double> A{2, 3, 4};
  matops::Tensor<double> B{5, 4, 3, 2};
  fill_pattern(A, 5);
  fill_pattern(B, 6);

  // A axis 2 pairs with B axis 1, and A axis 1 pairs with B axis 2.
  const auto result = matops::tensordot(A.view(), B.view(), {2, 1}, {1, 2});

  ASSERT_EQ(result.ndim(), 3);
  EXPECT_EQ(result.shape()[0], 2);
  EXPECT_EQ(result.shape()[1], 5);
  EXPECT_EQ(result.shape()[2], 2);
  for (index_t a = 0; a < 2; ++a) {
    for (index_t b = 0; b < 5; ++b) {
      for (index_t c = 0; c < 2; ++c) {
        double expected = 0;
        for (index_t k2 = 0; k2 < 4; ++k2) {
          for (index_t k1 = 0; k1 < 3; ++k1) {
            expected += A(a, k1, k2) * B(b, k2, k1, c);
          }
        }
        EXPECT_NEAR(result(a, b, c), expected, 1e-10);
      }
    }
  }
}

TEST(TensordotTest, ZeroContractedAxesFormsOuterProduct) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{4, 2};
  fill_pattern(A, 7);
  fill_pattern(B, 8);

  const auto result = matops::tensordot(A.view(), B.view(), 0);

  ASSERT_EQ(result.ndim(), 4);
  EXPECT_EQ(result.shape()[0], 2);
  EXPECT_EQ(result.shape()[1], 3);
  EXPECT_EQ(result.shape()[2], 4);
  EXPECT_EQ(result.shape()[3], 2);
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 3; ++j) {
      for (index_t k = 0; k < 4; ++k) {
        for (index_t l = 0; l < 2; ++l) {
          EXPECT_NEAR(result(i, j, k, l), A(i, j) * B(k, l), 1e-12);
        }
      }
    }
  }
}

TEST(TensordotTest, FullContractionReturnsRankZeroTensor) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{2, 3};
  fill_pattern(A, 9);
  fill_pattern(B, 10);

  const auto result = matops::tensordot(A.view(), B.view(), {0, 1}, {0, 1});

  EXPECT_EQ(result.ndim(), 0);
  ASSERT_EQ(result.size(), 1);
  double expected = 0;
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 3; ++j) {
      expected += A(i, j) * B(i, j);
    }
  }
  EXPECT_NEAR(result.data()[0], expected, 1e-12);
}

TEST(TensordotTest, SupportsNegativeAxesAndConstInput) {
  matops::Tensor<double> A_storage{2, 3};
  matops::Tensor<double> B{2, 4};
  fill_pattern(A_storage, 11);
  fill_pattern(B, 12);
  const matops::Tensor<double>& A = A_storage;

  const auto result = matops::tensordot(A.view(), B.view(), {-2}, {-2});

  ASSERT_EQ(result.ndim(), 2);
  EXPECT_EQ(result.shape()[0], 3);
  EXPECT_EQ(result.shape()[1], 4);
  for (index_t j = 0; j < 3; ++j) {
    for (index_t l = 0; l < 4; ++l) {
      double expected = 0;
      for (index_t i = 0; i < 2; ++i) {
        expected += A(i, j) * B(i, l);
      }
      EXPECT_NEAR(result(j, l), expected, 1e-12);
    }
  }
}

TEST(TensordotTest, SupportsStridedInputs) {
  matops::Tensor<double> A_storage{3, 2};
  matops::Tensor<double> B_storage{4, 3};
  fill_pattern(A_storage, 13);
  fill_pattern(B_storage, 14);
  const auto A = A_storage.view().transpose();
  const auto B = B_storage.view().transpose();

  const auto result = matops::tensordot(A, B, 1);

  ASSERT_EQ(result.ndim(), 2);
  EXPECT_EQ(result.shape()[0], 2);
  EXPECT_EQ(result.shape()[1], 4);
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 4; ++j) {
      double expected = 0;
      for (index_t k = 0; k < 3; ++k) {
        expected += A(i, k) * B(k, j);
      }
      EXPECT_NEAR(result(i, j), expected, 1e-12);
    }
  }
}

TEST(TensordotTest, ZeroLengthContractedAxisProducesZeros) {
  matops::Tensor<double> A{2, 0};
  matops::Tensor<double> B{0, 3};

  const auto result = matops::tensordot(A.view(), B.view(), {1}, {0});

  ASSERT_EQ(result.ndim(), 2);
  EXPECT_EQ(result.shape()[0], 2);
  EXPECT_EQ(result.shape()[1], 3);
  for (index_t i = 0; i < result.size(); ++i) {
    EXPECT_DOUBLE_EQ(result.data()[i], 0.0);
  }
}

TEST(TensordotTest, ZeroLengthFreeAxisProducesEmptyResult) {
  matops::Tensor<double> A{0, 3};
  matops::Tensor<double> B{3, 4};

  const auto result = matops::tensordot(A.view(), B.view(), {1}, {0});

  ASSERT_EQ(result.ndim(), 2);
  EXPECT_EQ(result.shape()[0], 0);
  EXPECT_EQ(result.shape()[1], 4);
  EXPECT_EQ(result.size(), 0);
}

TEST(TensordotTest, RejectsUnequalAxisListLengths) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{2, 3};

  EXPECT_THROW((void)matops::tensordot(A.view(), B.view(), {0}, {}),
               std::invalid_argument);
}

TEST(TensordotTest, RejectsDuplicateAxes) {
  matops::Tensor<double> A{2, 2};
  matops::Tensor<double> B{2, 2};

  EXPECT_THROW((void)matops::tensordot(A.view(), B.view(), {0, 0}, {0, 1}),
               std::invalid_argument);
}

TEST(TensordotTest, RejectsOutOfRangeAxes) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{2, 3};

  EXPECT_THROW((void)matops::tensordot(A.view(), B.view(), {2}, {0}),
               std::out_of_range);
}

TEST(TensordotTest, RejectsMismatchedContractedDimensions) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{4, 2};

  EXPECT_THROW((void)matops::tensordot(A.view(), B.view(), {1}, {0}),
               std::invalid_argument);
}

TEST(TensordotTest, RejectsNegativeAxisCountAndTooManyAxes) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{2, 3};

  EXPECT_THROW((void)matops::tensordot(A.view(), B.view(), -1),
               std::invalid_argument);
  EXPECT_THROW((void)matops::tensordot(A.view(), B.view(), 3),
               std::invalid_argument);
}

TEST(TensordotTest, SupportsFloat) {
  matops::Tensor<float> A{2, 3};
  matops::Tensor<float> B{3, 2};
  fill_pattern(A, 15);
  fill_pattern(B, 16);

  const auto result = matops::tensordot(A.view(), B.view(), 1);

  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 2; ++j) {
      float expected = 0;
      for (index_t k = 0; k < 3; ++k) {
        expected += A(i, k) * B(k, j);
      }
      EXPECT_NEAR(result(i, j), expected, 1e-5f);
    }
  }
}
