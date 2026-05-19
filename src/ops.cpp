// ops.cpp - Tensor Operations
// Implements both CPU and GPU versions of tensor operations
// CPU versions: Good for small tensors and development; easier to debug
// GPU versions: Better for large tensors (>10K elements) despite memory transfer overhead

#include "ops.hpp"
#include "runtime.hpp"

#include <stdexcept>

Tensor add(const Tensor& a, const Tensor& b) {

    if(a.shape() != b.shape()) {

        throw std::runtime_error(
            "Tensor shape mismatch in add()"
        );
    }

    Tensor out(a.shape());

    for(size_t i = 0; i < a.size(); i++) {

        out[i] = a[i] + b[i];
    }

    return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {

    if(a.shape() != b.shape()) {

        throw std::runtime_error(
            "Tensor shape mismatch in mul()"
        );
    }

    Tensor out(a.shape());

    for(size_t i = 0; i < a.size(); i++) {

        out[i] = a[i] * b[i];
    }

    return out;
}

Tensor relu(const Tensor& inVal) {

    Tensor out(inVal.shape());

    for(size_t i = 0; i < inVal.size(); i++) {

        out[i] =
            inVal[i] > 0.0f
            ? inVal[i]
            : 0.0f;
    }

    return out;
}

float dotProduct(
    const Tensor& firstIn,
    const Tensor& secondIn) {

    if(firstIn.shape() != secondIn.shape()) {

        throw std::runtime_error(
            "Tensor shape mismatch in dotProduct()"
        );
    }

    float out = 0.0f;

    for(size_t i = 0; i < firstIn.size(); i++) {

        out += firstIn[i] * secondIn[i];
    }

    return out;
}

Tensor matMul(
    const Tensor& matA,
    const Tensor& matB) {

    if(matA.shape()[1] != matB.shape()[0]) {

        throw std::runtime_error(
            "Tensor mismatch in matMul()"
        );
    }

    size_t rows = matA.shape()[0];

    size_t cols = matB.shape()[1];

    size_t inner = matA.shape()[1];

    Tensor out({rows, cols});

    for(size_t i = 0; i < rows; i++) {

        for(size_t j = 0; j < cols; j++) {

            float sum = 0.0f;

            for(size_t k = 0; k < inner; k++) {

                sum +=
                    matA.at({i,k}) *
                    matB.at({k,j});
            }

            out.at({i,j}) = sum;
        }
    }

    return out;
}

Tensor transpose(const Tensor& inMatrix) {
    if(inMatrix.shape().size() != 2) {
        throw std::runtime_error(
            "transpose() only supports 2D tensors"
        );
    }
    size_t rows = inMatrix.shape()[0];
    size_t cols = inMatrix.shape()[1];
    Tensor out({cols, rows});
    for(size_t i = 0; i < rows; i++) {
        for(size_t j = 0; j < cols; j++) {
            out.at({j,i}) = inMatrix.at({i,j});
        }
    }
    return out;
}

Tensor addGPU(const Tensor&a, const Tensor& b){
    // GPU-accelerated addition using OpenCL kernel
    // More efficient than CPU for large tensors due to parallel execution
    // Memory transfer overhead may make this slower for small tensors (<10K elements)
    
    if(a.shape() != b.shape()) {

        throw std::runtime_error(
            "Shape mismatch in addGPU()"
        );
    }

    CLRuntime& runtime =
        CLRuntime::get();

    cl::Context& context =
        runtime.getContext();

    cl::CommandQueue& queue =
        runtime.getQueue();

    cl::Kernel& kernel =
        runtime.getKernel("tensorAdd");

    Tensor out(a.shape());

    size_t bytes =
        sizeof(float) * a.size();

    // Allocate GPU buffers and copy input data
    cl::Buffer bufferA(context,CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,bytes, (void*)a.data());
    cl::Buffer bufferB(context,CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,bytes, (void*)b.data());
    cl::Buffer bufferOut(context,CL_MEM_WRITE_ONLY,bytes);
    
    // Set kernel arguments
    kernel.setArg(0, bufferA);
    kernel.setArg(1, bufferB);
    kernel.setArg(2, bufferOut);
    unsigned int size = static_cast<unsigned int>(a.size());
    kernel.setArg(3, size);

    // Launch kernel with work items equal to tensor size
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(a.size()), cl::NullRange);

    queue.finish();
    
    // Copy result back to CPU
    queue.enqueueReadBuffer(bufferOut,CL_TRUE,0,bytes,out.data());
    queue.finish();
    return out;
}

Tensor matMulGPU(const Tensor& matA, const Tensor& matB){
    if(matA.shape()[1] != matB.shape()[0]) {

        throw std::runtime_error(
            "Shape mismatch in matMulGPU()"
        );
    }

    CLRuntime& runtime =
        CLRuntime::get();

    cl::Context& context =
        runtime.getContext();

    cl::CommandQueue& queue =
        runtime.getQueue();

    cl::Kernel& kernel =
        runtime.getKernel("matMul");

    Tensor out({matA.shape()[0], matB.shape()[1]});

    size_t bytesA = sizeof(float)* matA.shape()[0] * matA.shape()[1];
    size_t bytesB = sizeof(float)* matB.shape()[0] * matB.shape()[1];
    size_t bytesOut = sizeof(float) * matA.shape()[0] * matB.shape()[1];

    cl::Buffer bufferA(context,CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,bytesA, (void*)matA.data());
    cl::Buffer bufferB(context,CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,bytesB, (void*)matB.data());
    cl::Buffer bufferOut(context,CL_MEM_WRITE_ONLY,bytesOut);
    
    kernel.setArg(0, bufferA);
    kernel.setArg(1, bufferB);
    kernel.setArg(2, bufferOut);unsigned int rowsA =
    static_cast<unsigned int>(matA.shape()[0]);

    unsigned int colsA =static_cast<unsigned int>(matA.shape()[1]);
    
    unsigned int colsB = static_cast<unsigned int>(matB.shape()[1]);
    
    kernel.setArg(3, rowsA);
    kernel.setArg(4, colsA);
    kernel.setArg(5, colsB);

    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(colsB,colsA), cl::NullRange);

    queue.finish();
    queue.enqueueReadBuffer(bufferOut,CL_TRUE,0,bytesOut,out.data());
    queue.finish();
    return out;
}