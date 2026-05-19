cmake_minimum_required(VERSION 3.10)
project(opencl-torch)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCL
find_package(OpenCL REQUIRED)

# Add source files
add_executable(torch-app
    src/main.cpp
    src/tensor.cpp
    src/runtime.cpp
    src/ops.cpp
)

# Link OpenCL
target_link_libraries(torch-app PUBLIC OpenCL::OpenCL)

# Include directories
target_include_directories(torch-app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Add kernel path as compile definition
target_compile_definitions(torch-app PRIVATE KERNEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cl")

# Build tests
enable_testing()
add_executable(test_operations
    tests/test_operations.cpp
    src/tensor.cpp
    src/runtime.cpp
    src/ops.cpp
)
target_link_libraries(test_operations PUBLIC OpenCL::OpenCL)
target_include_directories(test_operations PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test_operations PRIVATE KERNEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cl")
add_test(NAME TensorTests COMMAND test_operations)

