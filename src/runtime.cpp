// runtime.cpp

#include "runtime.hpp"

#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>

using namespace std;

static string loadKernel(
    const string& path) {

    ifstream file(path);

    if(!file.is_open()) {

        throw runtime_error(
            "Failed to open kernel file"
        );
    }

    // Read entire kernel source into string
    stringstream ss;

    ss << file.rdbuf();

    return ss.str();
}

CLRuntime::CLRuntime() {

    // Get available OpenCL platforms (e.g., NVIDIA CUDA, AMD ROCm, Intel OpenCL)
    vector<cl::Platform> platforms;

    cl::Platform::get(&platforms);

    if(platforms.empty()) {

        throw runtime_error(
            "No OpenCL platforms found"
        );
    }

    // Select first available platform
    platform = platforms[0];

    // Get devices from platform (GPU, CPU, accelerators)
    vector<cl::Device> devices;

    platform.getDevices(
        CL_DEVICE_TYPE_ALL,
        &devices
    );

    if(devices.empty()) {

        throw runtime_error(
            "No OpenCL devices found"
        );
    }

    // Select first device (typically fastest GPU)
    device = devices[0];

    // Create OpenCL context for device
    context = cl::Context(device);

    // Create command queue for submitting kernels
    queue = cl::CommandQueue(
        context,
        device
    );

    // Load and compile kernel source code
    string src =
        loadKernel(KERNEL_PATH);

    program = cl::Program(
        context,
        src
    );

    try {

        program.build({device});
    }

    catch(...) {

        // Print compilation errors for debugging
        std::cout
            << program.getBuildInfo<
                CL_PROGRAM_BUILD_LOG
            >(device)
            << std::endl;

        throw;
    }

    // Cache kernel objects for reuse
    kernels["tensorAdd"] =
        cl::Kernel(program, "tensorAdd");

    kernels["tensorMul"] =
        cl::Kernel(program, "tensorMul");

    kernels["tensorScale"] =
        cl::Kernel(program, "tensorScale");
}

CLRuntime& CLRuntime::get() {

    static CLRuntime instance;

    return instance;
}

cl::Context& CLRuntime::getContext() {

    return context;
}

cl::CommandQueue& CLRuntime::getQueue() {

    return queue;
}

cl::Kernel& CLRuntime::getKernel(
    const string& name) {

    return kernels.at(name);
}