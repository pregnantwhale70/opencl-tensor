// tensor.hpp
// Multi-dimensional tensor with stride-based memory layout
// Supports arbitrary dimensional tensors with row-major (C-contiguous) memory ordering
// Example: Tensor({2, 3, 4}) creates a 2x3x4 tensor with 24 elements in a flat vector

#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <cstddef>

class Tensor {

public:

    explicit Tensor(
        const std::vector<size_t>& shape
    );

    size_t size() const;

    const std::vector<size_t>& shape() const;

    const std::vector<size_t>& strides() const;

    float* data();
    const float* data() const;

    float& operator[](size_t i);
    const float& operator[](size_t i) const;

    float& at(const std::vector<size_t>& indices);

    const float& at(const std::vector<size_t>& indices)const;

    float& operator()(size_t i, size_t j);
    const float& operator()(size_t i, size_t j) const;

private:

    size_t flattenIndex(
        const std::vector<size_t>& indices
    ) const;

    std::vector<size_t> m_shape;

    std::vector<size_t> m_strides;

    size_t m_size;

    std::vector<float> m_data;
};

#endif