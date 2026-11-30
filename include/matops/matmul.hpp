#pragma once
#include "tensor_view.hpp"
#include<concepts>

namespace matops{
    template<typename T> requires(std::same_as<T, float>||std::same_as<T,double>)
    void matmul(
        T alpha,
        Tensor_view<const T>A,
        Tensor_view<const T>B,
        T beta,
        Tensor_view<T>C
    );

    template<typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)(
        Tensor_view<const T>A,
        Tensor_view<const T>B,
        Tensor_view<T> C
    ){
        matmul(T(1),A,B,T(0),C);
    }
}