#include "../include/simple_cuda.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

// 声明核函数启动器
extern "C" {
    void launch_matrix_add_kernel(const float* A, const float* B, float* C, int rows, int cols);
    void launch_vector_add_kernel(const float* A, const float* B, float* C, int size);
    void launch_matrix_multiply_kernel(const float* A, const float* B, float* C, int M, int N, int K);
    void launch_vector_dot_product_kernel(const float* A, const float* B, float* result, int size);
}

// 错误检查宏
#define CUDA_CHECK(call) do { \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        return SIMPLE_CUDA_ERROR_CUDA_RUNTIME; \
    } \
} while(0)

// 库初始化
SimpleCudaError simple_cuda_init() {
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    
    if (deviceCount == 0) {
        fprintf(stderr, "No CUDA capable devices found\n");
        return SIMPLE_CUDA_ERROR_CUDA_RUNTIME;
    }
    
    // 设置设备
    CUDA_CHECK(cudaSetDevice(0));
    
    return SIMPLE_CUDA_SUCCESS;
}

// 库清理
SimpleCudaError simple_cuda_cleanup() {
    CUDA_CHECK(cudaDeviceReset());
    return SIMPLE_CUDA_SUCCESS;
}

// 错误信息转换
const char* simple_cuda_get_error_string(SimpleCudaError error) {
    switch (error) {
        case SIMPLE_CUDA_SUCCESS:
            return "Success";
        case SIMPLE_CUDA_ERROR_INVALID_ARGUMENT:
            return "Invalid argument";
        case SIMPLE_CUDA_ERROR_MEMORY_ALLOCATION:
            return "Memory allocation failed";
        case SIMPLE_CUDA_ERROR_CUDA_RUNTIME:
            return "CUDA runtime error";
        default:
            return "Unknown error";
    }
}

// 内存管理函数
SimpleCudaError simple_cuda_malloc(void** ptr, size_t size) {
    if (ptr == NULL || size == 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    CUDA_CHECK(cudaMalloc(ptr, size));
    return SIMPLE_CUDA_SUCCESS;
}

SimpleCudaError simple_cuda_free(void* ptr) {
    if (ptr == NULL) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    CUDA_CHECK(cudaFree(ptr));
    return SIMPLE_CUDA_SUCCESS;
}

SimpleCudaError simple_cuda_memcpy_h2d(void* dst, const void* src, size_t size) {
    if (dst == NULL || src == NULL || size == 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
    return SIMPLE_CUDA_SUCCESS;
}

SimpleCudaError simple_cuda_memcpy_d2h(void* dst, const void* src, size_t size) {
    if (dst == NULL || src == NULL || size == 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost));
    return SIMPLE_CUDA_SUCCESS;
}

// 矩阵运算函数
SimpleCudaError simple_cuda_matrix_add(const float* A, const float* B, float* C, int rows, int cols) {
    if (A == NULL || B == NULL || C == NULL || rows <= 0 || cols <= 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    launch_matrix_add_kernel(A, B, C, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return SIMPLE_CUDA_SUCCESS;
}

SimpleCudaError simple_cuda_matrix_multiply(const float* A, const float* B, float* C, int M, int N, int K) {
    if (A == NULL || B == NULL || C == NULL || M <= 0 || N <= 0 || K <= 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    launch_matrix_multiply_kernel(A, B, C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return SIMPLE_CUDA_SUCCESS;
}

SimpleCudaError simple_cuda_vector_add(const float* A, const float* B, float* C, int size) {
    if (A == NULL || B == NULL || C == NULL || size <= 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    launch_vector_add_kernel(A, B, C, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return SIMPLE_CUDA_SUCCESS;
}

SimpleCudaError simple_cuda_vector_dot_product(const float* A, const float* B, float* result, int size) {
    if (A == NULL || B == NULL || result == NULL || size <= 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    launch_vector_dot_product_kernel(A, B, result, size);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return SIMPLE_CUDA_SUCCESS;
}

// 工具函数
SimpleCudaError simple_cuda_get_device_count(int* count) {
    if (count == NULL) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    CUDA_CHECK(cudaGetDeviceCount(count));
    return SIMPLE_CUDA_SUCCESS;
}

SimpleCudaError simple_cuda_get_device_properties(int device, char* name, size_t name_size) {
    if (name == NULL || name_size == 0) {
        return SIMPLE_CUDA_ERROR_INVALID_ARGUMENT;
    }
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    strncpy(name, prop.name, name_size - 1);
    name[name_size - 1] = '\0';
    
    return SIMPLE_CUDA_SUCCESS;
}
