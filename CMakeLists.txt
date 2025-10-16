cmake_minimum_required(VERSION 3.18)
project(SimpleCudaLib LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)

# 查找CUDA
find_package(CUDA REQUIRED)

# 设置CUDA架构
set(CMAKE_CUDA_ARCHITECTURES 60 61 70 75 80 86)

# 包含目录
include_directories(${CMAKE_SOURCE_DIR}/include)

# 源文件
set(CUDA_SOURCES
    src/simple_cuda.cu
    src/simple_cuda_kernels.cu
)

# 创建静态库
add_library(simple_cuda_static STATIC ${CUDA_SOURCES})
set_target_properties(simple_cuda_static PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# 创建动态库
add_library(simple_cuda_shared SHARED ${CUDA_SOURCES})
set_target_properties(simple_cuda_shared PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    OUTPUT_NAME simple_cuda
)

# 链接CUDA库
target_link_libraries(simple_cuda_static ${CUDA_LIBRARIES})
target_link_libraries(simple_cuda_shared ${CUDA_LIBRARIES})

# 示例程序
add_executable(test_example examples/test_example.cpp)
target_link_libraries(test_example simple_cuda_static ${CUDA_LIBRARIES})

# 安装规则
install(TARGETS simple_cuda_static simple_cuda_shared
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES include/simple_cuda.h
    DESTINATION include
)

# 编译选项
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_options(simple_cuda_static PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-G -g>)
    target_compile_options(simple_cuda_shared PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-G -g>)
else()
    target_compile_options(simple_cuda_static PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    target_compile_options(simple_cuda_shared PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
endif()
