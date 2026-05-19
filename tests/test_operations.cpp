// test_operations.cpp
// Simple unit tests for tensor operations

#include "../src/tensor.hpp"
#include "../src/ops.hpp"
#include <iostream>
#include <cmath>
#include <cassert>

using namespace std;

const float EPSILON = 1e-5f;

bool almostEqual(float a, float b) {
    return abs(a - b) < EPSILON;
}

void testTensorCreation() {
    cout << "Testing tensor creation... ";
    Tensor t({2, 3});
    assert(t.size() == 6);
    assert(t.shape()[0] == 2);
    assert(t.shape()[1] == 3);
    cout << "PASS\n";
}

void testTensorIndexing() {
    cout << "Testing tensor indexing... ";
    Tensor t({2, 3});
    t.at({0, 0}) = 1.0f;
    t.at({1, 2}) = 5.5f;
    assert(almostEqual(t.at({0, 0}), 1.0f));
    assert(almostEqual(t.at({1, 2}), 5.5f));
    cout << "PASS\n";
}

void testAdd() {
    cout << "Testing add operation... ";
    Tensor a({3});
    Tensor b({3});
    for(int i = 0; i < 3; i++) {
        a[i] = i + 1;
        b[i] = i + 2;
    }
    Tensor c = add(a, b);
    assert(almostEqual(c[0], 3.0f));
    assert(almostEqual(c[1], 5.0f));
    assert(almostEqual(c[2], 7.0f));
    cout << "PASS\n";
}

void testMul() {
    cout << "Testing mul operation... ";
    Tensor a({3});
    Tensor b({3});
    for(int i = 0; i < 3; i++) {
        a[i] = i + 1;
        b[i] = 2.0f;
    }
    Tensor c = mul(a, b);
    assert(almostEqual(c[0], 2.0f));
    assert(almostEqual(c[1], 4.0f));
    assert(almostEqual(c[2], 6.0f));
    cout << "PASS\n";
}

void testReLU() {
    cout << "Testing ReLU operation... ";
    Tensor a({4});
    a[0] = 1.0f;
    a[1] = -2.0f;
    a[2] = 0.0f;
    a[3] = -0.5f;
    Tensor b = relu(a);
    assert(almostEqual(b[0], 1.0f));
    assert(almostEqual(b[1], 0.0f));
    assert(almostEqual(b[2], 0.0f));
    assert(almostEqual(b[3], 0.0f));
    cout << "PASS\n";
}

void testDotProduct() {
    cout << "Testing dot product... ";
    Tensor a({3});
    Tensor b({3});
    a[0] = 1.0f; a[1] = 2.0f; a[2] = 3.0f;
    b[0] = 4.0f; b[1] = 5.0f; b[2] = 6.0f;
    float result = dotProduct(a, b);
    // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    assert(almostEqual(result, 32.0f));
    cout << "PASS\n";
}

void testMatrixMultiply() {
    cout << "Testing matrix multiply... ";
    Tensor a({2, 3});
    Tensor b({3, 2});
    
    // a = [[1, 2, 3], [4, 5, 6]]
    a.at({0, 0}) = 1; a.at({0, 1}) = 2; a.at({0, 2}) = 3;
    a.at({1, 0}) = 4; a.at({1, 1}) = 5; a.at({1, 2}) = 6;
    
    // b = [[7, 8], [9, 10], [11, 12]]
    b.at({0, 0}) = 7; b.at({0, 1}) = 8;
    b.at({1, 0}) = 9; b.at({1, 1}) = 10;
    b.at({2, 0}) = 11; b.at({2, 1}) = 12;
    
    Tensor c = matMul(a, b);
    
    // c[0,0] = 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
    // c[0,1] = 1*8 + 2*10 + 3*12 = 8 + 20 + 36 = 64
    // c[1,0] = 4*7 + 5*9 + 6*11 = 28 + 45 + 66 = 139
    // c[1,1] = 4*8 + 5*10 + 6*12 = 32 + 50 + 72 = 154
    
    assert(almostEqual(c.at({0, 0}), 58.0f));
    assert(almostEqual(c.at({0, 1}), 64.0f));
    assert(almostEqual(c.at({1, 0}), 139.0f));
    assert(almostEqual(c.at({1, 1}), 154.0f));
    cout << "PASS\n";
}

void testTranspose() {
    cout << "Testing transpose... ";
    Tensor a({2, 3});
    a.at({0, 0}) = 1; a.at({0, 1}) = 2; a.at({0, 2}) = 3;
    a.at({1, 0}) = 4; a.at({1, 1}) = 5; a.at({1, 2}) = 6;
    
    Tensor b = transpose(a);
    assert(b.shape()[0] == 3);
    assert(b.shape()[1] == 2);
    assert(almostEqual(b.at({0, 0}), 1.0f));
    assert(almostEqual(b.at({1, 0}), 2.0f));
    assert(almostEqual(b.at({2, 1}), 6.0f));
    cout << "PASS\n";
}

void testAddGPU() {
    cout << "Testing addGPU... ";
    try {
        Tensor a({4});
        Tensor b({4});
        for(int i = 0; i < 4; i++) {
            a[i] = i + 1;
            b[i] = i + 2;
        }
        Tensor c = addGPU(a, b);
        assert(almostEqual(c[0], 3.0f));
        assert(almostEqual(c[1], 5.0f));
        assert(almostEqual(c[2], 7.0f));
        assert(almostEqual(c[3], 9.0f));
        cout << "PASS\n";
    } catch(const exception& e) {
        cout << "SKIPPED (No OpenCL device)\n";
    }
}

int main() {
    cout << "\n=== Running Tensor Operation Tests ===\n\n";
    
    try {
        testTensorCreation();
        testTensorIndexing();
        testAdd();
        testMul();
        testReLU();
        testDotProduct();
        testMatrixMultiply();
        testTranspose();
        testAddGPU();
        
        cout << "\n=== All Tests Passed ===\n\n";
        return 0;
    } catch(const exception& e) {
        cerr << "\nTest failed with error: " << e.what() << endl;
        return 1;
    }
}
