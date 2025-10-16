#ifndef SIMPLE_CUDA_H
#define SIMPLE_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif

// 错误码定义
typedef enum {
    SIMPLE_CUDA_SUCCESS = 0,
    SIMPLE_CUDA_ERROR_INVALID_ARGUMENT = 1,
    SIMPLE_CUDA_ERROR_MEMORY_ALLOCATION = 2,
    SIMPLE_CUDA_ERROR_CUDA_RUNTIME = 3
} SimpleCudaError;

// 库版本信息
#define SIMPLE_CUDA_VERSION_MAJOR 1
#define SIMPLE_CUDA_VERSION_MINOR 0
#define SIMPLE_CUDA_VERSION_PATCH 0

// 基础函数
SimpleCudaError simple_cuda_init();
SimpleCudaError simple_cuda_cleanup();
const char* simple_cuda_get_error_string(SimpleCudaError error);

// 内存管理
SimpleCudaError simple_cuda_malloc(void** ptr, size_t size);
SimpleCudaError simple_cuda_free(void* ptr);
SimpleCudaError simple_cuda_memcpy_h2d(void* dst, const void* src, size_t size);
SimpleCudaError simple_cuda_memcpy_d2h(void* dst, const void* src, size_t size);

// 矩阵运算
SimpleCudaError simple_cuda_matrix_add(
    const float* A, const float* B, float* C, 
    int rows, int cols
);

SimpleCudaError simple_cuda_matrix_multiply(
    const float* A, const float* B, float* C,
    int M, int N, int K  // C(M,N) = A(M,K) * B(K,N)
);

SimpleCudaError simple_cuda_vector_add(
    const float* A, const float* B, float* C, 
    int size
);

SimpleCudaError simple_cuda_vector_dot_product(
    const float* A, const float* B, float* result, 
    int size
);

// 工具函数
SimpleCudaError simple_cuda_get_device_count(int* count);
SimpleCudaError simple_cuda_get_device_properties(int device, char* name, size_t name_size);

#ifdef __cplusplus
}
#endif

#endif // SIMPLE_CUDA_H
