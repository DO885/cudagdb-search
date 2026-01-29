#include <cuda_runtime.h>

typedef struct {
    int width;
    int height;
    float* elements;
} Matrix;

__device__ float CalculateProduct(Matrix B, Matrix C, int row, int col) {
    float value = 0;
    for (int k = 0; k < B.width; k++) {
        value += B.elements[row * B.width + k] * C.elements[k * C.width + col];
    }
    return value;
}

__global__ void MatrixMulKernel(Matrix A, Matrix B, Matrix C) {
    for (int i = 0; i < B.height; i++) {
        for (int j = 0; j < C.width; j++) {
            float product = CalculateProduct(B, C, i, j);
            int index = i * A.height + j;
            A.elements[index] = product;
        }
    }
}

int main() {
    Matrix h_A, h_B, h_C;
    h_B.width = 16;
    h_B.height = 16;
    h_C.width = 8;
    h_C.height = 16;
    h_A.width = h_C.width;
    h_A.height = h_B.height;
    size_t size_A = h_A.width * h_A.height * sizeof(float);
    size_t size_B = h_B.width * h_B.height * sizeof(float);
    size_t size_C = h_C.width * h_C.height * sizeof(float);
    h_A.elements = (float*)malloc(size_A);
    h_B.elements = (float*)malloc(size_B);
    h_C.elements = (float*)malloc(size_C);
    for (int i = 0; i < h_B.height; i++) {
        for (int j = 0; j < h_B.width; j++) {
            h_B.elements[i * h_B.width + j] = (float)(i + 1);
        }
    }
    for (int i = 0; i < h_C.height; i++) {
        for (int j = 0; j < h_C.width; j++) {
            h_C.elements[i * h_C.width + j] = (float)(j + 1);
        }
    }
    Matrix d_A, d_B, d_C;
    d_A.width = h_A.width;
    d_A.height = h_A.height;
    d_B.width = h_B.width;
    d_B.height = h_B.height;
    d_C.width = h_C.width;
    d_C.height = h_C.height;
    cudaMalloc(&d_A.elements, size_A);
    cudaMalloc(&d_B.elements, size_B);
    cudaMalloc(&d_C.elements, size_C);
    cudaMemcpy(d_B.elements, h_B.elements, size_B, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C.elements, h_C.elements, size_C, cudaMemcpyHostToDevice);
    MatrixMulKernel<<<1, 1>>>(d_A, d_B, d_C);
    cudaMemcpy(h_A.elements, d_A.elements, size_A, cudaMemcpyDeviceToHost);
    cudaFree(d_A.elements);
    cudaFree(d_B.elements);
    cudaFree(d_C.elements);
    free(h_A.elements);
    free(h_B.elements);
    free(h_C.elements);
}