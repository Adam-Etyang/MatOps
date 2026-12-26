#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "matops/matmul.hpp"
#include "matops/tensor.hpp"

namespace {

using index_t = matops::index;

template <typename T>
void fill_pattern(matops::Tensor<T>& tensor, int seed = 0) {
  for (index_t i = 0; i < tensor.size(); ++i) {
    const int value =
        static_cast<int>((i * 7 + seed * 3) % 17) - 8;
    tensor.data()[i] = static_cast<T>(value) / static_cast<T>(4);
  }
}

}  // namespace

TEST(MatmulTest, RankTwoComputesProductAndAppliesAlphaBeta) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{3, 2};
  matops::Tensor<double> C{2, 2};

  const double a_values[] = {1, 2, 3, 4, 5, 6};
  const double b_values[] = {7, 8, 9, 10, 11, 12};
  const double c_initial[] = {1, 2, 3, 4};
  for (index_t i = 0; i < A.size(); ++i) A.data()[i] = a_values[i];
  for (index_t i = 0; i < B.size(); ++i) B.data()[i] = b_values[i];
  for (index_t i = 0; i < C.size(); ++i) C.data()[i] = c_initial[i];

  matops::matmul(2.0, A.view(), B.view(), 0.5, C.view());

  EXPECT_DOUBLE_EQ(C(0, 0), 116.5);
  EXPECT_DOUBLE_EQ(C(0, 1), 129.0);
  EXPECT_DOUBLE_EQ(C(1, 0), 279.5);
  EXPECT_DOUBLE_EQ(C(1, 1), 310.0);
}

TEST(MatmulTest, ConvenienceOverloadComputesRankTwoProduct) {
  matops::Tensor<float> A{2, 3};
  matops::Tensor<float> B{3, 2};
  matops::Tensor<float> C{2, 2};

  fill_pattern(A, 1);
  fill_pattern(B, 2);
  matops::matmul(A.view(), B.view(), C.view());

  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 2; ++j) {
      float expected = 0;
      for (index_t k = 0; k < 3; ++k) {
        expected += A(i, k) * B(k, j);
      }
      EXPECT_NEAR(C(i, j), expected, 1e-5f);
    }
  }
}

TEST(MatmulTest, SupportsTransposedInputsAndStridedOutput) {
  // Logical A is [2,3] and B is [3,2], both represented by transpose views.
  matops::Tensor<double> A_storage{3, 2};
  matops::Tensor<double> B_storage{2, 3};
  fill_pattern(A_storage, 3);
  fill_pattern(B_storage, 4);
  const auto A = A_storage.view().transpose();
  const auto B = B_storage.view().transpose();

  // Logical C is [2,2], with a gap between adjacent output columns.
  matops::Tensor<double> C_storage{2, 4};
  C_storage.fill(-999.0);
  matops::Tensor_view<double> C(C_storage.data(), {2, 2}, {4, 2});

  double expected[2][2]{};
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 2; ++j) {
      for (index_t k = 0; k < 3; ++k) {
        expected[i][j] += A(i, k) * B(k, j);
      }
    }
  }

  matops::matmul(A, B, C);

  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 2; ++j) {
      EXPECT_NEAR(C(i, j), expected[i][j], 1e-12);
    }
  }
  EXPECT_DOUBLE_EQ(C_storage(0, 1), -999.0);
  EXPECT_DOUBLE_EQ(C_storage(0, 3), -999.0);
  EXPECT_DOUBLE_EQ(C_storage(1, 1), -999.0);
  EXPECT_DOUBLE_EQ(C_storage(1, 3), -999.0);
}

TEST(MatmulTest, BroadcastsBatchAxesAndAppliesBetaPerBatch) {
  matops::Tensor<double> A{2, 1, 2, 3};
  matops::Tensor<double> B{1, 3, 3, 2};
  matops::Tensor<double> C{2, 3, 2, 2};
  fill_pattern(A, 1);
  fill_pattern(B, 2);
  fill_pattern(C, 3);

  matops::Tensor<double> initial_C{2, 3, 2, 2};
  for (index_t i = 0; i < C.size(); ++i) {
    initial_C.data()[i] = C.data()[i];
  }

  constexpr double alpha = 1.5;
  constexpr double beta = -0.25;
  matops::matmul(alpha, A.view(), B.view(), beta, C.view());

  for (index_t batch_a = 0; batch_a < 2; ++batch_a) {
    for (index_t batch_b = 0; batch_b < 3; ++batch_b) {
      for (index_t i = 0; i < 2; ++i) {
        for (index_t j = 0; j < 2; ++j) {
          double product = 0;
          for (index_t k = 0; k < 3; ++k) {
            product += A(batch_a, 0, i, k) * B(0, batch_b, k, j);
          }
          const double expected =
              alpha * product + beta * initial_C(batch_a, batch_b, i, j);
          EXPECT_NEAR(C(batch_a, batch_b, i, j), expected, 1e-11);
        }
      }
    }
  }
}

TEST(MatmulTest, BroadcastsUnbatchedOperandAcrossBatch) {
  matops::Tensor<double> A{2, 2, 3};
  matops::Tensor<double> B{3, 2};
  matops::Tensor<double> C{2, 2, 2};
  fill_pattern(A, 5);
  fill_pattern(B, 6);

  matops::matmul(A.view(), B.view(), C.view());

  for (index_t batch = 0; batch < 2; ++batch) {
    for (index_t i = 0; i < 2; ++i) {
      for (index_t j = 0; j < 2; ++j) {
        double expected = 0;
        for (index_t k = 0; k < 3; ++k) {
          expected += A(batch, i, k) * B(k, j);
        }
        EXPECT_NEAR(C(batch, i, j), expected, 1e-12);
      }
    }
  }
}

TEST(MatmulTest, HandlesZeroSizedBatch) {
  matops::Tensor<double> A{0, 2, 3};
  matops::Tensor<double> B{0, 3, 4};
  matops::Tensor<double> C{0, 2, 4};

  EXPECT_NO_THROW(matops::matmul(A.view(), B.view(), C.view()));
  EXPECT_EQ(C.size(), 0);
}

TEST(MatmulTest, RejectsRankOneOperand) {
  matops::Tensor<double> A{3};
  matops::Tensor<double> B{3, 2};
  matops::Tensor<double> C{1, 2};

  EXPECT_THROW(matops::matmul(A.view(), B.view(), C.view()),
               std::invalid_argument);
}

TEST(MatmulTest, RejectsIncompatibleMatrixDimensions) {
  matops::Tensor<double> A{2, 3};
  matops::Tensor<double> B{4, 2};
  matops::Tensor<double> C{2, 2};

  EXPECT_THROW(matops::matmul(A.view(), B.view(), C.view()),
               std::invalid_argument);
}

TEST(MatmulTest, RejectsIncompatibleBatchShapes) {
  matops::Tensor<double> A{2, 2, 3};
  matops::Tensor<double> B{3, 3, 4};
  matops::Tensor<double> C{2, 2, 4};

  EXPECT_THROW(matops::matmul(A.view(), B.view(), C.view()),
               std::invalid_argument);
}

TEST(MatmulTest, RejectsWrongOutputBatchShape) {
  matops::Tensor<double> A{2, 2, 3};
  matops::Tensor<double> B{2, 3, 4};
  matops::Tensor<double> C{1, 2, 4};

  EXPECT_THROW(matops::matmul(A.view(), B.view(), C.view()),
               std::invalid_argument);
}

TEST(MatmulTest, RejectsBroadcastOutput) {
  matops::Tensor<double> A{2, 2, 3};
  matops::Tensor<double> B{2, 3, 2};
  matops::Tensor<double> storage{2, 2};
  matops::Tensor_view<double> C(storage.data(), {2, 2, 2}, {0, 2, 1});

  EXPECT_THROW(matops::matmul(A.view(), B.view(), C), std::invalid_argument);
}
