#ifndef OPS_HPP
#define OPS_HPP

#include "tensor.hpp"

Tensor add(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor relu(const Tensor& a);
float dotProduct(const Tensor& a, const Tensor& b);
Tensor matMul(const Tensor& a, const Tensor& b);
Tensor transpose(const Tensor& a);
Tensor addGPU(const Tensor&a, const Tensor&b);
Tensor matMulGPU(const Tensor& a, const Tensor& b);

#endif