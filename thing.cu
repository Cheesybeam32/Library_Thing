#include <cublas_v2.h>
#include <cuda_fp16.h>
#include "thing.h"

cublasHandle_t handle;

extern "C" {

void cuda_init() {
    cublasStatus_t status = cublasCreate(&handle);
}

void cuda_matmul_f16(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim_a, int ndim_b, int ndim_s, int nbatch) {
    __half alpha = 1.0f;
    __half beta = 0.0f;
    long long stride_a = 0;
    long long stride_b = (long long)ndim_s * ndim_b;
    long long stride_c = (long long)ndim_a * ndim_b;
    cublasStatus_t status = cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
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

void cuda_matmul_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim_a, int ndim_b, int ndim_s, int nbatch) {
    float alpha = 1.0f;
    float beta = 0.0f;
    long long stride_a = 0;
    long long stride_b = (long long)ndim_s * ndim_b;
    long long stride_c = (long long)ndim_a * ndim_b;
    cublasStatus_t status = cublasSgemmStridedBatched(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        ndim_b, ndim_a, ndim_s,
        &alpha,
        (float*)matrix_b->data, ndim_b, stride_b,
        (float*)matrix_a->data, ndim_s, stride_a,
        &beta,
        (float*)cache->data, ndim_b, stride_c,
        nbatch
    );
}

}