#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include "simple_cuda.h"

void print_matrix(const std::vector<float>& matrix, int rows, int cols, const std::string& name) {
    std::cout << name << " (" << rows << "x" << cols << "):\n";
    for (int i = 0; i < std::min(rows, 4); i++) {
        for (int j = 0; j < std::min(cols, 4); j++) {
            std::cout << matrix[i * cols + j] << " ";
        }
        if (cols > 4) std::cout << "...";
        std::cout << "\n";
    }
    if (rows > 4) std::cout << "...\n";
    std::cout << "\n";
}

int main() {
    std::cout << "=== Simple CUDA Library Test ===" << std::endl;
    
    // 初始化库
    SimpleCudaError error = simple_cuda_init();
    if (error != SIMPLE_CUDA_SUCCESS) {
        std::cerr << "Failed to initialize CUDA library: " 
                  << simple_cuda_get_error_string(error) << std::endl;
        return -1;
    }
    
    // 获取设备信息
    int device_count;
    simple_cuda_get_device_count(&device_count);
    std::cout << "Found " << device_count << " CUDA device(s)" << std::endl;
    
    char device_name[256];
    simple_cuda_get_device_properties(0, device_name, sizeof(device_name));
    std::cout << "Using device: " << device_name << std::endl << std::endl;
    
    // 测试参数
    const int MATRIX_SIZE = 1024;
    const int VECTOR_SIZE = 1000000;
    
    // 随机数生成器
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    // === 测试矩阵加法 ===
    std::cout << "Testing Matrix Addition..." << std::endl;
    {
        std::vector<float> h_A(MATRIX_SIZE * MATRIX_SIZE);
        std::vector<float> h_B(MATRIX_SIZE * MATRIX_SIZE);
        std::vector<float> h_C(MATRIX_SIZE * MATRIX_SIZE);
        
        // 初始化数据
        for (int i = 0; i < MATRIX_SIZE * MATRIX_SIZE; i++) {
            h_A[i] = dis(gen);
            h_B[i] = dis(gen);
        }
        
        // 分配GPU内存
        float *d_A, *d_B, *d_C;
        size_t size = MATRIX_SIZE * MATRIX_SIZE * sizeof(float);
        
        simple_cuda_malloc((void**)&d_A, size);
        simple_cuda_malloc((void**)&d_B, size);
        simple_cuda_malloc((void**)&d_C, size);
        
        // 复制数据到GPU
        simple_cuda_memcpy_h2d(d_A, h_A.data(), size);
        simple_cuda_memcpy_h2d(d_B, h_B.data(), size);
        
        // 执行计算
        auto start = std::chrono::high_resolution_clock::now();
        error = simple_cuda_matrix_add(d_A, d_B, d_C, MATRIX_SIZE, MATRIX_SIZE);
        auto end = std::chrono::high_resolution_clock::now();
        
        if (error != SIMPLE_CUDA_SUCCESS) {
            std::cerr << "Matrix addition failed: " 
                      << simple_cuda_get_error_string(error) << std::endl;
        } else {
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            std::cout << "Matrix addition completed in " << duration.count() << " μs" << std::endl;
        }
        
        // 复制结果回CPU
        simple_cuda_memcpy_d2h(h_C.data(), d_C, size);
        
        // 验证结果（检查前几个元素）
        bool correct = true;
        for (int i = 0; i < 10; i++) {
            float expected = h_A[i] + h_B[i];
            if (std::abs(h_C[i] - expected) > 1e-5) {
                correct = false;
                break;
            }
        }
        std::cout << "Result verification: " << (correct ? "PASSED" : "FAILED") << std::endl;
        
        // 清理内存
        simple_cuda_free(d_A);
        simple_cuda_free(d_B);
        simple_cuda_free(d_C);
    }
    
    // === 测试向量加法 ===
    std::cout << "\nTesting Vector Addition..." << std::endl;
    {
        std::vector<float> h_A(VECTOR_SIZE);
        std::vector<float> h_B(VECTOR_SIZE);
        std::vector<float> h_C(VECTOR_SIZE);
        
        // 初始化数据
        for (int i = 0; i < VECTOR_SIZE; i++) {
            h_A[i] = dis(gen);
            h_B[i] = dis(gen);
        }
        
        // 分配GPU内存
        float *d_A, *d_B, *d_C;
        size_t size = VECTOR_SIZE * sizeof(float);
        
        simple_cuda_malloc((void**)&d_A, size);
        simple_cuda_malloc((void**)&d_B, size);
        simple_cuda_malloc((void**)&d_C, size);
        
        // 复制数据到GPU
        simple_cuda_memcpy_h2d(d_A, h_A.data(), size);
        simple_cuda_memcpy_h2d(d_B, h_B.data(), size);
        
        // 执行计算
        auto start = std::chrono::high_resolution_clock::now();
        error = simple_cuda_vector_add(d_A, d_B, d_C, VECTOR_SIZE);
        auto end = std::chrono::high_resolution_clock::now();
        
        if (error != SIMPLE_CUDA_SUCCESS) {
            std::cerr << "Vector addition failed: " 
                      << simple_cuda_get_error_string(error) << std::endl;
        } else {
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            std::cout << "Vector addition completed in " << duration.count() << " μs" << std::endl;
        }
        
        // 复制结果回CPU并验证
        simple_cuda_memcpy_d2h(h_C.data(), d_C, size);
        
        bool correct = true;
        for (int i = 0; i < 100; i++) {  // 检查前100个元素
            float expected = h_A[i] + h_B[i];
            if (std::abs(h_C[i] - expected) > 1e-5) {
                correct = false;
                break;
            }
        }
        std::cout << "Result verification: " << (correct ? "PASSED" : "FAILED") << std::endl;
        
        // 清理内存
        simple_cuda_free(d_A);
        simple_cuda_free(d_B);
        simple_cuda_free(d_C);
    }
    
    // === 测试矩阵乘法 ===
    std::cout << "\nTesting Matrix Multiplication..." << std::endl;
    {
        const int M = 512, N = 512, K = 512;
        std::vector<float> h_A(M * K);
        std::vector<float> h_B(K * N);
        std::vector<float> h_C(M * N);
        
        // 初始化数据
        for (int i = 0; i < M * K; i++) h_A[i] = dis(gen);
        for (int i = 0; i < K * N; i++) h_B[i] = dis(gen);
        
        // 分配GPU内存
        float *d_A, *d_B, *d_C;
        simple_cuda_malloc((void**)&d_A, M * K * sizeof(float));
        simple_cuda_malloc((void**)&d_B, K * N * sizeof(float));
        simple_cuda_malloc((void**)&d_C, M * N * sizeof(float));
        
        // 复制数据到GPU
        simple_cuda_memcpy_h2d(d_A, h_A.data(), M * K * sizeof(float));
        simple_cuda_memcpy_h2d(d_B, h_B.data(), K * N * sizeof(float));
        
        // 执行计算
        auto start = std::chrono::high_resolution_clock::now();
        error = simple_cuda_matrix_multiply(d_A, d_B, d_C, M, N, K);
        auto end = std::chrono::high_resolution_clock::now();
        
        if (error != SIMPLE_CUDA_SUCCESS) {
            std::cerr << "Matrix multiplication failed: " 
                      << simple_cuda_get_error_string(error) << std::endl;
        } else {
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            std::cout << "Matrix multiplication (" << M << "x" << K << " * " << K << "x" << N 
                      << ") completed in " << duration.count() << " μs" << std::endl;
            
            // 计算GFLOPS
            double gflops = (2.0 * M * N * K) / (duration.count() * 1e3);
            std::cout << "Performance: " << gflops << " GFLOPS" << std::endl;
        }
        
        // 清理内存
        simple_cuda_free(d_A);
        simple_cuda_free(d_B);
        simple_cuda_free(d_C);
    }
    
    // 清理库
    simple_cuda_cleanup();
    
    std::cout << "\n=== All tests completed ===" << std::endl;
    return 0;
}
