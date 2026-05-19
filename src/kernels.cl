// Element-wise addition kernel
// Each work item processes one output element in parallel
// Automatically scales to all available GPU cores
__kernel void tensorAdd(
    __global const float* a,
    __global const float* b,
    __global float* out,
    const unsigned int size) {

    // get_global_id(0) returns unique index for this work item
    unsigned int gid =
        get_global_id(0);

    if(gid < size) {

        out[gid] =
            a[gid] + b[gid];
    }
}

// Element-wise multiplication kernel
__kernel void tensorMul(
    __global const float* a,
    __global const float* b,
    __global float* out,
    const unsigned int size) {

    unsigned int gid =
        get_global_id(0);

    if(gid < size) {

        out[gid] =
            a[gid] * b[gid];
    }
}

// Matrix multiplication kernel
// Uses 2D work groups: row = get_global_id(1), col = get_global_id(0)
// Each work item computes one output element via reduction over inner dimension
__kernel void matMul(
    __global const float* a,
    __global const float* b,
    __global float* out,
    const unsigned int rowsA,
    const unsigned int colsA,
    const unsigned int colsB){

    unsigned int row = get_global_id(1);
    unsigned int col = get_global_id(0);

    if(row < rowsA && col < colsB){

        float sum = 0.0f;

        for(unsigned int k = 0; k < colsA; k++){
            sum +=
                a[row * colsA + k]
                *
                b[k * colsB + col];
        }

        out[row * colsB + col] = sum;
    }
}

// ReLU activation kernel
__kernel void reluGPU(__global const float* a, __global float* out){
    unsigned int gid = get_global_id(0);
    out[gid] = a[gid] > 0.0f ? a[gid] : 0.0f;
}

