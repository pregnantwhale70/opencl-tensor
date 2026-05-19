// runtime.hpp

#ifndef RUNTIME_HPP
#define RUNTIME_HPP
#define CL_HPP_TARGET_OPENCL_VERSION 300
#include <CL/opencl.hpp>

#include <string>
#include <unordered_map>
#define KERNEL_PATH "../src/kernels.cl"

class CLRuntime {

public:

    static CLRuntime& get();

    cl::Context& getContext();

    cl::CommandQueue& getQueue();

    cl::Kernel& getKernel(
        const std::string& name
    );

private:

    CLRuntime();

    cl::Platform platform;

    cl::Device device;

    cl::Context context;

    cl::CommandQueue queue;

    cl::Program program;

    std::unordered_map<
        std::string,
        cl::Kernel
    > kernels;
};

#endif