cmake_minimum_required(VERSION 3.18)
project(cuda_matmul_optimizer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(cuda_matmul_optimizer src/matmul.cu)
set_target_properties(cuda_matmul_optimizer PROPERTIES
    CUDA_ARCHITECTURES "native"
    CUDA_SEPARABLE_COMPILATION ON)
