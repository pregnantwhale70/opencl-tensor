// tensor.cpp

#include "tensor.hpp"

#include <stdexcept>

// Compute strides for row-major (C-contiguous) memory layout
// Strides determine how many elements to skip to move to the next element in each dimension
// For a 2x3 matrix: shape=[2,3], strides=[3,1]
// This means: to move to next row, skip 3 elements; to move to next column, skip 1 element
std::vector<size_t> computeStrides(const std::vector<size_t> &shape){

    std::vector<size_t> strides(shape.size());

    size_t stride = 1;

    // Build strides from innermost dimension outward
    for (int i = shape.size() - 1; i >= 0; i--)
    {

        strides[i] = stride;

        stride *= shape[i];
    }

    return strides;
}

Tensor::Tensor(const std::vector<size_t> &shape): m_shape(shape),  m_strides(computeStrides(shape)),  m_size(1){
    for (size_t dim : shape){
        m_size *= dim;
    }

    m_data.resize(m_size, 0.0f);
}

size_t Tensor::size() const{
    return m_size;
}

const std::vector<size_t> &Tensor::shape() const{
    return m_shape;
}

const std::vector<size_t> &Tensor::strides() const{
    return m_strides;
}

float *Tensor::data()
{
    return m_data.data();
}

const float *Tensor::data() const
{
    return m_data.data();
}

float &Tensor::operator[](size_t i)
{
    return m_data[i];
}

const float &
Tensor::operator[](size_t i) const
{

    return m_data[i];
}

float &Tensor::operator()(size_t i, size_t j){
    return at({i,j});
}
const float& Tensor::operator()(size_t i,size_t j) const {
    return at({i,j});
}

// Convert multi-dimensional indices to flat memory offset using strides
// Example: indices [1, 2] with strides [3, 1] -> offset = 1*3 + 2*1 = 5
size_t Tensor::flattenIndex(const std::vector<size_t> &indices) const{

    if (indices.size() != m_shape.size()){

        throw std::runtime_error(
            "Dimension mismatch");
    }

    size_t offset = 0;

    for (size_t i = 0; i < indices.size(); i++){

        if (indices[i] >= m_shape[i]){

            throw std::runtime_error(
                "Index out of bounds");
        }

        // Accumulate offset: each dimension contributes index * stride
        offset +=
            indices[i] * m_strides[i];
    }

    return offset;
}

float &Tensor::at(const std::vector<size_t> &indices){

    return m_data[flattenIndex(indices)];
}

const float &Tensor::at(const std::vector<size_t> &indices) const{

    return m_data[flattenIndex(indices)];
}