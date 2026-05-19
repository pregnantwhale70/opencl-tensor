# OpenCL-Torch

A GPU-accelerated tensor library built with OpenCL and C++. Demonstrates high-performance computing by offloading tensor operations to GPU while maintaining a clean, Pythonic API.

## Features

- **Multi-dimensional Tensors**: Full support for n-dimensional arrays with stride-based indexing
- **CPU Operations**: Basic linear algebra operations (add, multiply, ReLU, dot product, matrix multiply, transpose)
- **GPU Acceleration**: OpenCL kernels for performance-critical operations (addGPU, matMulGPU)
- **Error Handling**: Comprehensive shape validation and error checking
- **Singleton Runtime**: Thread-safe OpenCL context management

## Building

### Requirements
- C++17 compiler (g++, clang)
- OpenCL development headers
- CMake 3.10+

### Ubuntu/Debian
```bash
sudo apt-get install opencl-headers ocl-icd-libopencl1
cd torch
mkdir build && cd build
cmake ..
make
```

### macOS
```bash
brew install opencl-headers
cd torch
mkdir build && cd build
cmake ..
make
```

## Usage

```cpp
#include "tensor.hpp"
#include "ops.hpp"

// Create tensors
Tensor a({4});
Tensor b({4});

// Fill with data
for(size_t i = 0; i < 4; i++) {
    a[i] = i + 1;
    b[i] = (i + 1) * 10;
}

// CPU operations
Tensor c = add(a, b);
Tensor d = mul(a, b);
Tensor e = relu(c);
float dot = dotProduct(a, b);

// GPU operations for better performance on large tensors
Tensor result = addGPU(a, b);
Tensor matmul = matMulGPU(matrix1, matrix2);
```

## API

### Tensor Class
- `Tensor(shape)` - Create tensor with given shape
- `size()` - Total number of elements
- `shape()` - Tensor dimensions
- `data()` - Access raw float pointer
- `operator[]` - 1D indexing
- `operator()` - 2D indexing
- `at(indices)` - Multi-dimensional indexing

### Operations
- `add(a, b)` - Element-wise addition (CPU)
- `mul(a, b)` - Element-wise multiplication (CPU)
- `relu(a)` - ReLU activation (CPU)
- `dotProduct(a, b)` - Vector dot product (CPU)
- `matMul(a, b)` - 2D matrix multiplication (CPU)
- `transpose(a)` - 2D matrix transpose (CPU)
- `addGPU(a, b)` - Element-wise addition (GPU)
- `matMulGPU(a, b)` - Matrix multiplication (GPU)

## Architecture

### Core Components

**Tensor** (`tensor.hpp/cpp`)
- Manages multi-dimensional data with row-major stride-based indexing
- Handles shape validation and bounds checking

**CLRuntime** (`runtime.hpp/cpp`)
- Singleton managing OpenCL platform, device, context, and command queue
- Compiles kernels from `kernels.cl` at initialization
- Caches kernel objects for reuse

**Operations** (`ops.hpp/cpp`)
- CPU implementations for core tensor operations
- GPU implementations with OpenCL for scalable performance

**Kernels** (`kernels.cl`)
- OpenCL C kernels for parallel tensor operations
- Supports 1D and 2D work groups

## Performance

GPU acceleration is beneficial for:
- Large tensors (>10K elements)
- Batch operations
- Matrix multiplications
- Repeated kernel calls

For small tensors, CPU operations may be faster due to transfer overhead.

## Example

Run the included example:
```bash
./build/torch-app
```

Output:
```
OpenCL-Torch Application
OpenCL Runtime initialized successfully
Add:
5 12 19 26
Mul:
10 40 90 160
ReLU:
5 12 19 26
Dot Product:
300
```

## Future Enhancements

- Broadcasting for shape-mismatched operations
- More activation functions (sigmoid, tanh, softmax)
- Batch operations
- Gradient computation (autograd)
- More GPU kernels for remaining operations
