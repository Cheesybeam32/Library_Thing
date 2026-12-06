#include <cublas_v2.h>
#include <cuda_fp16.h>
#include "thing.h"

cublasHandle_t handle;

__global__ void sigmoid_kernel_f16(__half* matrix, __half* cache, int ndim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    __half one = 1.0;
    if (i < ndim) {
        cache[i] = one / (one + hexp(-matrix[i]));
    }
}

__global__ void silu_kernel_f16(__half* matrix, __half* cache, int ndim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    __half one = 1.0;
    if (x < ndim) {
        __half value = matrix[x];
        cache[x] = value / (one + hexp(-value));
    }
}

__global__ void multiply_kernel_f16(__half* matrix_a, __half* matrix_b, int ndim, __half* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[x] * matrix_b[x];
    }
}

__global__ void add_kernel_f16(__half* matrix_a, __half* matrix_b, int ndim, __half* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[x] + matrix_b[x];
    }
}

__global__ void subtract_kernel_f16(__half* matrix_a, __half* matrix_b, int ndim, __half* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[x] - matrix_b[x];
    }
}

__global__ void sigmoid_kernel_f32(float* matrix, float* cache, int ndim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ndim) {
        cache[i] = 1.0f / (1.0f + expf(-matrix[i]));
    }
}

__global__ void silu_kernel_f32(float* matrix, float* cache, int ndim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        float value = matrix[x];
        cache[x] = value / (1.0f + expf(-value));
    }
}

__global__ void multiply_kernel_f32(float* matrix_a, float* matrix_b, int ndim, float* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[x] * matrix_b[x];
    }
}

__global__ void add_kernel_f32(float* matrix_a, float* matrix_b, int ndim, float* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[x] + matrix_b[x];
    }
}

__global__ void subtract_kernel_f32(float* matrix_a, float* matrix_b, int ndim, float* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[x] - matrix_b[x];
    }
}
extern "C" {

void cuda_init() {
    cublasStatus_t status = cublasCreate(&handle);
}

void cuda_matmul_f16(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim_a, int ndim_b, int ndim_s, int nbatch, int mat_a_t, int mat_b_t) {
    __half alpha = 1.0f;
    __half beta = 0.0f;
    long long stride_a = 0;
    long long stride_b = (long long)ndim_s * ndim_b;
    long long stride_c = (long long)ndim_a * ndim_b;
    cublasOperation_t transpose_a = CUBLAS_OP_N;
    cublasOperation_t transpose_b = CUBLAS_OP_N;
    if (mat_a_t == 1) {
        transpose_a = CUBLAS_OP_T;
    }
    if (mat_b_t == 1) {
        transpose_b = CUBLAS_OP_T;
    }
    cublasStatus_t status = cublasGemmStridedBatchedEx(
        handle,
        transpose_b,
        transpose_a,
        ndim_b, ndim_a, ndim_s,
        &alpha,
        matrix_b->data, CUDA_R_16F, ndim_b, stride_b,
        matrix_a->data, CUDA_R_16F, ndim_s, stride_a,
        &beta,
        cache->data, CUDA_R_16F, ndim_b, stride_c,
        nbatch,
        CUDA_R_16F,
        CUBLAS_GEMM_DEFAULT
    );
}

void cuda_matmul_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim_a, int ndim_b, int ndim_s, int nbatch, int mat_a_t, int mat_b_t) {
    float alpha = 1.0f;
    float beta = 0.0f;
    long long stride_a = 0;
    long long stride_b = (long long)ndim_s * ndim_b;
    long long stride_c = (long long)ndim_a * ndim_b;
    cublasOperation_t transpose_a = CUBLAS_OP_N;
    cublasOperation_t transpose_b = CUBLAS_OP_N;
    if (mat_a_t == 1) {
        transpose_a = CUBLAS_OP_T;
    }
    if (mat_b_t == 1) {
        transpose_b = CUBLAS_OP_T;
    }
    cublasStatus_t status = cublasSgemmStridedBatched(
        handle,
        transpose_b,
        transpose_a,
        ndim_b, ndim_a, ndim_s,
        &alpha,
        (float*)matrix_b->data, ndim_b, stride_b,
        (float*)matrix_a->data, ndim_s, stride_a,
        &beta,
        (float*)cache->data, ndim_b, stride_c,
        nbatch
    );
}

void cuda_sigmoid_f16(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    sigmoid_kernel_f16<<<blocks, threads>>>(
        (__half*)matrix->data,
        (__half*)cache->data,
        ndim
    );
}

void cuda_silu_f16(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    sigmoid_kernel_f16<<<blocks, threads>>>(
        (__half*)matrix->data,
        (__half*)cache->data,
        ndim
    );
}

void cuda_multiply_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    multiply_kernel_f16<<<blocks, threads>>>(
        (__half*)a->data,
        (__half*)b->data,
        ndim,
        (__half*)cache->data
    );
}

void cuda_add_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    add_kernel_f16<<<blocks, threads>>>(
        (__half*)a->data,
        (__half*)b->data,
        ndim,
        (__half*)cache->data
    );
}

void cuda_subtract_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    subtract_kernel_f16<<<blocks, threads>>>(
        (__half*)a->data,
        (__half*)b->data,
        ndim,
        (__half*)cache->data
    );
}

void cuda_sigmoid_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    sigmoid_kernel_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}

void cuda_silu_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    sigmoid_kernel_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}

void cuda_multiply_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    multiply_kernel_f32<<<blocks, threads>>>(
        (float*)a->data,
        (float*)b->data,
        ndim,
        (float*)cache->data
    );
}

void cuda_add_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    add_kernel_f32<<<blocks, threads>>>(
        (float*)a->data,
        (float*)b->data,
        ndim,
        (float*)cache->data
    );
}

void cuda_subtract_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    subtract_kernel_f32<<<blocks, threads>>>(
        (float*)a->data,
        (float*)b->data,
        ndim,
        (float*)cache->data
    );
}

}