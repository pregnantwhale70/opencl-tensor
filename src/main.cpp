// main.cpp - OpenCL-Torch Demo Application
// This demonstrates:
// - Tensor creation and indexing
// - CPU tensor operations (add, mul, relu, dotProduct)
// - GPU-accelerated operations (addGPU)
// - Error handling and type safety

#include "tensor.hpp"
#include "runtime.hpp"
#include "ops.hpp"

#include <iostream>

using namespace std;

void printTensor(const Tensor& t) {

    for(size_t i = 0; i < t.size(); i++) {
        cout << t[i] << " ";
    }

    cout << endl;
}

int main() {

    cout << "OpenCL-Torch Application\n";

    try {

        CLRuntime& runtime = CLRuntime::get();

        cout << "OpenCL Runtime initialized successfully\n";

        Tensor a({4});
        Tensor b({4});

        for(size_t i = 0; i < 4; i++) {

            a.data()[i] = i + 1;

            b.data()[i] = (i + 1) * 10;
        }

        Tensor c = addGPU(a,b);

        Tensor d = mul(a,b);

        Tensor e = relu(c);

        float dot = dotProduct(a,b);

        cout << "Add:\n";
        printTensor(c);

        cout << "Mul:\n";
        printTensor(d);

        cout << "ReLU:\n";
        printTensor(e);

        cout << "Dot Product:\n";
        cout << dot << endl;
    }

    catch(const exception& e) {

        cerr << "Error: "
             << e.what()
             << endl;

        return 1;
    }

    return 0;
}