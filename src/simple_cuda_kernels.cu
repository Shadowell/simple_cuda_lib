#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// 矩阵加法核函数
__global__ void matrix_add_kernel(const float* A, const float* B, float* C, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idx < cols && idy < rows) {
        int index = idy * cols + idx;
        C[index] = A[index] + B[index];
    }
}

// 向量加法核函数
__global__ void vector_add_kernel(const float* A, const float* B, float* C, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        C[idx] = A[idx] + B[idx];
    }
}

// 简单矩阵乘法核函数
__global__ void matrix_multiply_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 优化的矩阵乘法核函数（使用共享内存）
__global__ void matrix_multiply_shared_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    const int TILE_SIZE = 16;
    
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; tile++) {
        // 加载数据到共享内存
        if (row < M && tile * TILE_SIZE + tx < K) {
            As[ty][tx] = A[row * K + tile * TILE_SIZE + tx];
        } else {
            As[ty][tx] = 0.0f;
        }
        
        if (col < N && tile * TILE_SIZE + ty < K) {
            Bs[ty][tx] = B[(tile * TILE_SIZE + ty) * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        // 计算部分结果
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// 向量点积核函数（使用reduction）
__global__ void vector_dot_product_kernel(const float* A, const float* B, float* result, int size) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 每个线程计算一个元素的乘积
    sdata[tid] = (idx < size) ? A[idx] * B[idx] : 0.0f;
    __syncthreads();
    
    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // 第一个线程写回结果
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}

// C接口包装函数
extern "C" {
    void launch_matrix_add_kernel(const float* A, const float* B, float* C, int rows, int cols) {
        dim3 blockSize(16, 16);
        dim3 gridSize((cols + blockSize.x - 1) / blockSize.x, (rows + blockSize.y - 1) / blockSize.y);
        
        matrix_add_kernel<<<gridSize, blockSize>>>(A, B, C, rows, cols);
    }
    
    void launch_vector_add_kernel(const float* A, const float* B, float* C, int size) {
        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;
        
        vector_add_kernel<<<gridSize, blockSize>>>(A, B, C, size);
    }
    
    void launch_matrix_multiply_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
        dim3 blockSize(16, 16);
        dim3 gridSize((N + blockSize.x - 1) / blockSize.x, (M + blockSize.y - 1) / blockSize.y);
        
        // 选择使用优化版本
        matrix_multiply_shared_kernel<<<gridSize, blockSize>>>(A, B, C, M, N, K);
    }
    
    void launch_vector_dot_product_kernel(const float* A, const float* B, float* result, int size) {
        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;
        
        // 先将结果清零
        cudaMemset(result, 0, sizeof(float));
        
        vector_dot_product_kernel<<<gridSize, blockSize, blockSize * sizeof(float)>>>(A, B, result, size);
    }
}
