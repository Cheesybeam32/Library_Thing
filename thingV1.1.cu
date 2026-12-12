#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "thing.h"
#include <cudnn.h>

cudnnHandle_t cudnn_handle;
cublasHandle_t handle;
cudnnReduceTensorDescriptor_t reduceDesc_f16;
cudnnReduceTensorDescriptor_t reduceDesc_f32;
cudnnReduceTensorDescriptor_t reduceDesc_sum_f16;
cudnnReduceTensorDescriptor_t reduceDesc_sum_f32;

__global__ void assign_kernel_f16(__half scalar, int ndim, __half* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = scalar;
    }
}

__global__ void assign_kernel_f32(float scalar, int ndim, float* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = scalar;
    }
}

__global__ void log_kernel_f16(__half* matrix, __half* cache, int ndim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = __float2half(logf(__half2float(matrix[x])));
    }
}

__global__ void log_kernel_f32(float* matrix, float* cache, int ndim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = __float2half(logf(__half2float(matrix[x])));
    }
}

__global__ void copy_kernel_f16(__half* matrix, int ndim, __half* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix[x];
    }
}

__global__ void copy_kernel_f32(float* matrix, int ndim, float* cache) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix[x];
    }
}

__global__ void exponent_kernel_f16(__half* matrix, __half* cache, int ndim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ndim) {
        cache[i] = hexp(matrix[i]);
    }
}

__global__ void exponent_kernel_f32(float* matrix, float* cache, int ndim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ndim) {
        cache[i] = expf(matrix[i]);
    }
}

__global__ void divide_kernel_f16(__half* matrix_a, __half* matrix_b, int ndim, __half* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] / matrix_b[b_scalar ? 0 : x];
    }
}


__global__ void divide_kernel_f32(float* matrix_a, float* matrix_b, int ndim, float* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] / matrix_b[b_scalar ? 0 : x];
    }
}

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

__global__ void multiply_kernel_f16(__half* matrix_a, __half* matrix_b, int ndim, __half* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] * matrix_b[b_scalar ? 0 : x];
    }
}

__global__ void add_kernel_f16(__half* matrix_a, __half* matrix_b, int ndim, __half* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] + matrix_b[b_scalar ? 0 : x];
    }
}

__global__ void subtract_kernel_f16(__half* matrix_a, __half* matrix_b, int ndim, __half* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] - matrix_b[b_scalar ? 0 : x];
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

__global__ void multiply_kernel_f32(float* matrix_a, float* matrix_b, int ndim, float* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] * matrix_b[b_scalar ? 0 : x];
    }
}

__global__ void add_kernel_f32(float* matrix_a, float* matrix_b, int ndim, float* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] + matrix_b[b_scalar ? 0 : x];
    }
}

__global__ void subtract_kernel_f32(float* matrix_a, float* matrix_b, int ndim, float* cache, int a_scalar, int b_scalar) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < ndim) {
        cache[x] = matrix_a[a_scalar ? 0 : x] - matrix_b[b_scalar ? 0 : x];
    }
}

extern "C" {

void cuda_init() {
    cublasCreate(&handle);
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
    cudnnCreate(&cudnn_handle);
    cudnnCreateReduceTensorDescriptor(&reduceDesc_f16);
    cudnnCreateReduceTensorDescriptor(&reduceDesc_f32);
    cudnnCreateReduceTensorDescriptor(&reduceDesc_sum_f16);
    cudnnCreateReduceTensorDescriptor(&reduceDesc_sum_f32);
    cudnnSetReduceTensorDescriptor(
        reduceDesc_f16,
        CUDNN_REDUCE_TENSOR_MAX,
        CUDNN_DATA_HALF,
        CUDNN_PROPAGATE_NAN,
        CUDNN_REDUCE_TENSOR_NO_INDICES,
        CUDNN_32BIT_INDICES
    );
    cudnnSetReduceTensorDescriptor(
        reduceDesc_f32,
        CUDNN_REDUCE_TENSOR_MAX,
        CUDNN_DATA_FLOAT,
        CUDNN_PROPAGATE_NAN,
        CUDNN_REDUCE_TENSOR_NO_INDICES,
        CUDNN_32BIT_INDICES
    );
    cudnnSetReduceTensorDescriptor(
        reduceDesc_sum_f16,
        CUDNN_REDUCE_TENSOR_ADD,
        CUDNN_DATA_HALF,
        CUDNN_PROPAGATE_NAN,
        CUDNN_REDUCE_TENSOR_NO_INDICES,
        CUDNN_32BIT_INDICES
    );
    cudnnSetReduceTensorDescriptor(
        reduceDesc_sum_f32,
        CUDNN_REDUCE_TENSOR_ADD,
        CUDNN_DATA_FLOAT,
        CUDNN_PROPAGATE_NAN,
        CUDNN_REDUCE_TENSOR_NO_INDICES,
        CUDNN_32BIT_INDICES
    );
}

void cuda_matmul_f16(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache,
                     int ndim_a, int ndim_b, int ndim_s, int nbatch,
                     int mat_a_t, int mat_b_t) {
    cublasOperation_t transpose_a = mat_a_t ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t transpose_b = mat_b_t ? CUBLAS_OP_T : CUBLAS_OP_N;
    long long stride_a = 0;
    long long stride_b = (long long)ndim_s * ndim_b;
    long long stride_c = (long long)ndim_a * ndim_b;
    int lda = transpose_b == CUBLAS_OP_N ? ndim_b : ndim_s;
    int ldb = transpose_a == CUBLAS_OP_N ? ndim_s : ndim_a;
    int ldc = ndim_b;
    __half alpha = __float2half(1.0f);
    __half beta = __float2half(0.0f);
    cublasStatus_t status = cublasGemmStridedBatchedEx(
        handle,
        transpose_b, transpose_a,
        ndim_b, ndim_a, ndim_s,
        &alpha,
        matrix_b->data, CUDA_R_16F, lda, stride_b,
        matrix_a->data, CUDA_R_16F, ldb, stride_a,
        &beta,
        cache->data, CUDA_R_16F, ldc, stride_c,
        nbatch,
        CUDA_R_16F,
        CUBLAS_GEMM_DEFAULT
    );
}



void cuda_matmul_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache,
                     int ndim_a, int ndim_b, int ndim_s, int nbatch,
                     int mat_a_t, int mat_b_t) {
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasOperation_t transpose_a = mat_a_t ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t transpose_b = mat_b_t ? CUBLAS_OP_T : CUBLAS_OP_N;
    long long stride_a = 0;
    long long stride_b = (long long)ndim_s * ndim_b;
    long long stride_c = (long long)ndim_a * ndim_b;
    int lda = transpose_b == CUBLAS_OP_N ? ndim_b : ndim_s;
    int ldb = transpose_a == CUBLAS_OP_N ? ndim_s : ndim_a;
    int ldc = ndim_b;
    cublasStatus_t status = cublasSgemmStridedBatched(
        handle,
        transpose_b,
        transpose_a,
        ndim_b, ndim_a, ndim_s,
        &alpha,
        (float*)matrix_b->data, lda, stride_b,
        (float*)matrix_a->data, ldb, stride_a,
        &beta,
        (float*)cache->data, ldc, stride_c,
        nbatch
    );
}

void cuda_softmax_f16(Matrix* matrix, Matrix* cache, int batch, int ndim) {
    cudnnTensorDescriptor_t desc;
    cudnnCreateTensorDescriptor(&desc);
    cudnnSetTensor4dDescriptor(
        desc,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_HALF,
        batch,
        1,
        1,
        ndim
    );
    float alpha = 1.0f;
    float beta = 0.0f;
    cudnnStatus_t status = cudnnSoftmaxForward(
        cudnn_handle,
        CUDNN_SOFTMAX_ACCURATE,
        CUDNN_SOFTMAX_MODE_INSTANCE,
        &alpha,
        desc,
        (__half*)matrix->data,
        &beta,
        desc,
        (__half*)cache->data
    );
    cudnnDestroyTensorDescriptor(desc);
}

void cuda_softmax_f32(Matrix* matrix, Matrix* cache, int batch, int ndim) {
    cudnnTensorDescriptor_t desc;
    cudnnCreateTensorDescriptor(&desc);
    cudnnSetTensor4dDescriptor(
        desc,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_FLOAT,
        batch,
        1,
        1,
        ndim
    );
    float alpha = 1.0f;
    float beta = 0.0f;
    cudnnStatus_t status = cudnnSoftmaxForward(
        cudnn_handle,
        CUDNN_SOFTMAX_ACCURATE,
        CUDNN_SOFTMAX_MODE_INSTANCE,
        &alpha,
        desc,
        (float*)matrix->data,
        &beta,
        desc,
        (float*)cache->data
    );
    cudnnDestroyTensorDescriptor(desc);
}

void cuda_max_f16(Matrix* matrix, Matrix* cache, int batch, int ndim) {
    cudnnTensorDescriptor_t desc;
    cudnnTensorDescriptor_t cac;
    cudnnCreateTensorDescriptor(&desc);
    cudnnCreateTensorDescriptor(&cac);
    cudnnSetTensor4dDescriptor(
        desc,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_HALF,
        batch,
        1,
        1,
        ndim
    );
    cudnnSetTensor4dDescriptor(
        cac,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_HALF,
        batch,
        1,
        1,
        1
    );
    __half alpha = 1.0f;
    __half beta = 0.0f;
    size_t req_space;
    cudnnGetReductionWorkspaceSize(
        cudnn_handle,
        reduceDesc_f16,
        desc,
        cac,
        &req_space
    );
    // Note, make a system to malloc once
    void* workspace = NULL;
    cudaMalloc(&workspace, req_space);
    cudnnReduceTensor(
        cudnn_handle,
        reduceDesc_f16,
        NULL,
        0,
        workspace,
        req_space,
        &alpha,
        desc,
        matrix->data,
        &beta,
        cac,
        cache->data
    );
    cudnnDestroyTensorDescriptor(desc);
    cudnnDestroyTensorDescriptor(cac);
    cudaFree(workspace);
}

void cuda_max_f32(Matrix* matrix, Matrix* cache, int batch, int ndim) {
    cudnnTensorDescriptor_t desc;
    cudnnTensorDescriptor_t cac;
    cudnnCreateTensorDescriptor(&desc);
    cudnnCreateTensorDescriptor(&cac);
    cudnnSetTensor4dDescriptor(
        desc,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_FLOAT,
        batch,
        1,
        1,
        ndim
    );
    cudnnSetTensor4dDescriptor(
        cac,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_FLOAT,
        batch,
        1,
        1,
        1
    );
    float alpha = 1.0f;
    float beta = 0.0f;
    size_t req_space;
    cudnnGetReductionWorkspaceSize(
        cudnn_handle,
        reduceDesc_f32,
        desc,
        cac,
        &req_space
    );
    // Note, make a system to malloc once
    void* workspace = NULL;
    cudaMalloc(&workspace, req_space);
    cudnnReduceTensor(
        cudnn_handle,
        reduceDesc_f32,
        NULL,
        0,
        workspace,
        req_space,
        &alpha,
        desc,
        matrix->data,
        &beta,
        cac,
        cache->data
    );
    cudnnDestroyTensorDescriptor(desc);
    cudnnDestroyTensorDescriptor(cac);
    cudaFree(workspace);
}

void cuda_sum_f16(Matrix* matrix, Matrix* cache, int batch, int ndim) {
    cudnnTensorDescriptor_t desc;
    cudnnTensorDescriptor_t cac;
    cudnnCreateTensorDescriptor(&desc);
    cudnnCreateTensorDescriptor(&cac);
    cudnnSetTensor4dDescriptor(
        desc,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_HALF,
        batch,
        1,
        1,
        ndim
    );
    cudnnSetTensor4dDescriptor(
        cac,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_HALF,
        batch,
        1,
        1,
        1
    );
    __half alpha = 1.0f;
    __half beta = 0.0f;
    size_t req_space;
    cudnnGetReductionWorkspaceSize(
        cudnn_handle,
        reduceDesc_f16,
        desc,
        cac,
        &req_space
    );
    // Note, make a system to malloc once
    void* workspace = NULL;
    cudaMalloc(&workspace, req_space);
    cudnnReduceTensor(
        cudnn_handle,
        reduceDesc_sum_f16,
        NULL,
        0,
        workspace,
        req_space,
        &alpha,
        desc,
        matrix->data,
        &beta,
        cac,
        cache->data
    );
    cudnnDestroyTensorDescriptor(desc);
    cudnnDestroyTensorDescriptor(cac);
    cudaFree(workspace);
}

void cuda_sum_f32(Matrix* matrix, Matrix* cache, int batch, int ndim) {
    cudnnTensorDescriptor_t desc;
    cudnnTensorDescriptor_t cac;
    cudnnCreateTensorDescriptor(&desc);
    cudnnCreateTensorDescriptor(&cac);
    cudnnSetTensor4dDescriptor(
        desc,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_FLOAT,
        batch,
        1,
        1,
        ndim
    );
    cudnnSetTensor4dDescriptor(
        cac,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_FLOAT,
        batch,
        1,
        1,
        1
    );
    float alpha = 1.0f;
    float beta = 0.0f;
    size_t req_space;
    cudnnGetReductionWorkspaceSize(
        cudnn_handle,
        reduceDesc_f32,
        desc,
        cac,
        &req_space
    );
    // Note, make a system to malloc once
    void* workspace = NULL;
    cudaMalloc(&workspace, req_space);
    cudnnReduceTensor(
        cudnn_handle,
        reduceDesc_sum_f32,
        NULL,
        0,
        workspace,
        req_space,
        &alpha,
        desc,
        matrix->data,
        &beta,
        cac,
        cache->data
    );
    cudnnDestroyTensorDescriptor(desc);
    cudnnDestroyTensorDescriptor(cac);
    cudaFree(workspace);
}

void cuda_dot_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim, int batch) {
    for (int i = 0; i < batch; i++) {
        cublasSdot(
            handle,
            ndim,
            (float*)matrix_a->data + i * ndim, 1,
            (float*)matrix_b->data + i * ndim, 1,
            (float*)cache->data + i * ndim
        );
    }
}

void cuda_dot_f16(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim, int batch) {
    for (int i = 0; i < batch; i++) {
        cublasDotEx(
            handle,
            ndim,
            (__half*)matrix_a->data + i * ndim, CUDA_R_16F, 1,
            (__half*)matrix_b->data + i * ndim, CUDA_R_16F, 1,
            (__half*)cache->data + i * ndim, CUDA_R_16F,
            CUDA_R_32F
        );
    }
}

void cuda_dot_back_f16(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    for (int i = 0; i < batch; i++) {
        multiply_kernel_f16<<<blocks, threads>>>(
            (__half*)a->data + i,
            (__half*)b->data + i * ndim,
            ndim,
            (__half*)cache->data + i * ndim,
            1,
            b->is_scalar
        );
    }
}

void cuda_dot_back_f32(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    for (int i = 0; i < batch; i++) {
        multiply_kernel_f32<<<blocks, threads>>>(
            (float*)a->data + i,
            (float*)b->data + i * ndim,
            ndim,
            (float*)cache->data + i * ndim,
            1,
            b->is_scalar
        );
    }
}

void cuda_cross_sub_f32(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    for (int i = 0; i < batch; i++) {
        subtract_kernel_f32<<<blocks, threads>>>(
            (float*)a->data + i,
            (float*)b->data + i * ndim,
            ndim,
            (float*)cache->data + i * ndim,
            0,
            1
        );
    }
}

void cuda_cross_sub_f16(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    for (int i = 0; i < batch; i++) {
        subtract_kernel_f16<<<blocks, threads>>>(
            (__half*)a->data + i,
            (__half*)b->data + i * ndim,
            ndim,
            (__half*)cache->data + i * ndim,
            0,
            1
        );
    }
}

void cuda_assign_f16(float scalar, int ndim, Matrix* cache) {
    int threads = 256;
    __half value = __float2half_rn(scalar);
    int blocks = (ndim + threads - 1) / threads;
    assign_kernel_f16<<<blocks, threads>>>(
        value,
        ndim,
        (__half*)cache->data
    );
}

void cuda_assign_f32(float scalar, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    assign_kernel_f32<<<blocks, threads>>>(
        scalar,
        ndim,
        (float*)cache->data
    );
}

void cuda_copy_f32(Matrix* matrix, int ndim, Matrix* cache, int offset) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    copy_kernel_f32<<<blocks, threads>>>(
        (float*)matrix->data + offset,
        ndim,
        (float*)cache->data
    );
}

void cuda_copy_f16(Matrix* matrix, int ndim, Matrix* cache, int offset) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    copy_kernel_f16<<<blocks, threads>>>(
        (__half*)matrix->data + offset,
        ndim,
        (__half*)cache->data
    );
}

void cuda_alt_copy_f32(Matrix* matrix, int ndim, Matrix* cache, int offset) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    copy_kernel_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        ndim,
        (float*)cache->data + offset
    );
}

void cuda_alt_copy_f16(Matrix* matrix, int ndim, Matrix* cache, int offset) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    copy_kernel_f16<<<blocks, threads>>>(
        (__half*)matrix->data,
        ndim,
        (__half*)cache->data + offset
    );
}

void cuda_exp_f16(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    exponent_kernel_f16<<<blocks, threads>>>(
        (__half*)matrix->data,
        (__half*)cache->data,
        ndim
    );
}

void cuda_exp_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    exponent_kernel_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}

void cuda_log_f16(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    log_kernel_f16<<<blocks, threads>>>(
        (__half*)matrix->data,
        (__half*)cache->data,
        ndim
    );
}

void cuda_log_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    log_kernel_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}

void cuda_divide_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    divide_kernel_f16<<<blocks, threads>>>(
        (__half*)a->data,
        (__half*)b->data,
        ndim,
        (__half*)cache->data,
        a->is_scalar,
        b->is_scalar
    );
}

void cuda_divide_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    divide_kernel_f32<<<blocks, threads>>>(
        (float*)a->data,
        (float*)b->data,
        ndim,
        (float*)cache->data,
        a->is_scalar,
        b->is_scalar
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
        (__half*)cache->data,
        a->is_scalar,
        b->is_scalar
    );
}

void cuda_add_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    add_kernel_f16<<<blocks, threads>>>(
        (__half*)a->data,
        (__half*)b->data,
        ndim,
        (__half*)cache->data,
        a->is_scalar,
        b->is_scalar
    );
}

void cuda_subtract_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    subtract_kernel_f16<<<blocks, threads>>>(
        (__half*)a->data,
        (__half*)b->data,
        ndim,
        (__half*)cache->data,
        a->is_scalar,
        b->is_scalar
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
        (float*)cache->data,
        a->is_scalar,
        b->is_scalar
    );
}

void cuda_add_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    add_kernel_f32<<<blocks, threads>>>(
        (float*)a->data,
        (float*)b->data,
        ndim,
        (float*)cache->data,
        a->is_scalar,
        b->is_scalar
    );
}

void cuda_subtract_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    subtract_kernel_f32<<<blocks, threads>>>(
        (float*)a->data,
        (float*)b->data,
        ndim,
        (float*)cache->data,
        a->is_scalar,
        b->is_scalar
    );
}

}