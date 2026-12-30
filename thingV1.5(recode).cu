#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "thing.h"
#include <cudnn.h>
 
cublasHandle_t handle;
cudnnReduceTensorDescriptor_t sum_desc_f32;
cudnnReduceTensorDescriptor_t max_desc_f32;
cudnnHandle_t cudnn_handle;
 
void cuda_init() {
    cublasCreate(&handle);
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    cudnnCreate(&cudnn_handle);
    cudnnCreateReduceTensorDescriptor(&sum_desc_f32);
    cudnnCreateReduceTensorDescriptor(&max_desc_f32);
    cudnnSetReduceTensorDescriptor(
        sum_desc_f32,
        CUDNN_REDUCE_TENSOR_ADD,
        CUDNN_DATA_FLOAT,
        CUDNN_PROPAGATE_NAN,
        CUDNN_REDUCE_TENSOR_NO_INDICES,
        CUDNN_32BIT_INDICES
    );
    cudnnSetReduceTensorDescriptor(
        max_desc_f32,
        CUDNN_REDUCE_TENSOR_MAX,
        CUDNN_DATA_FLOAT,
        CUDNN_PROPAGATE_NAN,
        CUDNN_REDUCE_TENSOR_NO_INDICES,
        CUDNN_32BIT_INDICES
    );
}
 
__device__ int index_calc(int4 ndims, int4 coords, int4 stride) {
    int rbatch = (ndims.x == 1) ? 0 : coords.x * stride.x;
    int rx = (ndims.y == 1) ? 0 : coords.y * stride.y;
    int ry = (ndims.z == 1) ? 0 : coords.z * stride.z;
    int rz = (ndims.w == 1) ? 0 : coords.w * stride.w;
    return rbatch + rx + ry + rz;
}
 
//Unused for now, might be useful later idk
int4 array_to_int4(int* array) {
    int4 value;
    value.x = array[0];
    value.y = array[1];
    value.z = array[2];
    value.w = array[3];
    return value;
}
 
void cuda_index_f32(Matrix* matrix_a, Matrix* cache, int offset_a, int offset_b, int length) {
    int threads = 256;
    int blocks = (length + threads - 1) / threads;
    kernel_index_f32<<<blocks, threads>>>(
        (float*)matrix_a->data + offset_a,
        (float*)cache->data + offset_b,
        length
    );
}
 
__global__ void kernel_index_f32(float* matrix_a, float* cache, int length) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < length) {
        cache[x] += matrix_a[x];
    }
}
 
void cuda_multiply_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache) {
    dim3 block(8, 8, 8);
    dim3 grid(
        (cache->dims.x + block.x - 1) / block.x,
        (cache->dims.y + block.y - 1) / block.y,
        (cache->dims.z * cache->dims.w + block.z - 1) / block.z
    );
    kernel_multiply_f32<<<grid, block>>>(
        (float*)matrix_a->data,
        (float*)matrix_b->data,
        (float*)cache->data,
        cache->dims, cache->strides,
        matrix_a->dims, matrix_a->strides,
        matrix_b->dims, matrix_b->strides
    );
}
 
__global__ void kernel_multiply_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride) {
    int4 coords;
    coords.x = blockIdx.x * blockDim.x + threadIdx.x;
    coords.y = blockIdx.y * blockDim.y + threadIdx.y;
    int zw = blockIdx.z * blockDim.z + threadIdx.z;
    coords.z = zw / ndims.w;
    coords.w = zw % ndims.w;
    if (coords.x < ndims.x && coords.y < ndims.y && coords.z < ndims.z && coords.w < ndims.w) {
        int cache_index = index_calc(ndims, coords, nstride);
        int a_index = index_calc(adims, coords, astride);
        int b_index = index_calc(bdims, coords, bstride);
        cache[cache_index] = matrix_a[a_index] * matrix_b[b_index];
    }
}
 
void cuda_divide_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache) {
    dim3 block(8, 8, 8);
    dim3 grid(
        (cache->dims.x + block.x - 1) / block.x,
        (cache->dims.y + block.y - 1) / block.y,
        (cache->dims.z * cache->dims.w + block.z - 1) / block.z
    );
    kernel_divide_f32<<<grid, block>>>(
        (float*)matrix_a->data,
        (float*)matrix_b->data,
        (float*)cache->data,
        cache->dims, cache->strides,
        matrix_a->dims, matrix_a->strides,
        matrix_b->dims, matrix_b->strides
    );
}
 
__global__ void kernel_divide_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride) {
    int4 coords;
    coords.x = blockIdx.x * blockDim.x + threadIdx.x;
    coords.y = blockIdx.y * blockDim.y + threadIdx.y;
    int zw = blockIdx.z * blockDim.z + threadIdx.z;
    coords.z = zw / ndims.w;
    coords.w = zw % ndims.w;
    if (coords.x < ndims.x && coords.y < ndims.y && coords.z < ndims.z && coords.w < ndims.w) {
        int cache_index = index_calc(ndims, coords, nstride);
        int a_index = index_calc(adims, coords, astride);
        int b_index = index_calc(bdims, coords, bstride);
        cache[cache_index] = matrix_a[a_index] / matrix_b[b_index];
    }
}
 
void cuda_add_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache) {
    dim3 block(8, 8, 8);
    dim3 grid(
        (cache->dims.x + block.x - 1) / block.x,
        (cache->dims.y + block.y - 1) / block.y,
        (cache->dims.z * cache->dims.w + block.z - 1) / block.z
    );
    kernel_add_f32<<<grid, block>>>(
        (float*)matrix_a->data,
        (float*)matrix_b->data,
        (float*)cache->data,
        cache->dims, cache->strides,
        matrix_a->dims, matrix_a->strides,
        matrix_b->dims, matrix_b->strides
    );
}
 
__global__ void kernel_add_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride) {
    int4 coords;
    coords.x = blockIdx.x * blockDim.x + threadIdx.x;
    coords.y = blockIdx.y * blockDim.y + threadIdx.y;
    int zw = blockIdx.z * blockDim.z + threadIdx.z;
    coords.z = zw / ndims.w;
    coords.w = zw % ndims.w;
    if (coords.x < ndims.x && coords.y < ndims.y && coords.z < ndims.z && coords.w < ndims.w) {
        int cache_index = index_calc(ndims, coords, nstride);
        int a_index = index_calc(adims, coords, astride);
        int b_index = index_calc(bdims, coords, bstride);
        cache[cache_index] = matrix_a[a_index] + matrix_b[b_index];
    }
}
 
void cuda_subtract_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache) {
    dim3 block(8, 8, 8);
    dim3 grid(
        (cache->dims.x + block.x - 1) / block.x,
        (cache->dims.y + block.y - 1) / block.y,
        (cache->dims.z * cache->dims.w + block.z - 1) / block.z
    );
    kernel_subtract_f32<<<grid, block>>>(
        (float*)matrix_a->data,
        (float*)matrix_b->data,
        (float*)cache->data,
        cache->dims, cache->strides,
        matrix_a->dims, matrix_a->strides,
        matrix_b->dims, matrix_b->strides
    );
}
 
__global__ void kernel_subtract_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride) {
    int4 coords;
    coords.x = blockIdx.x * blockDim.x + threadIdx.x;
    coords.y = blockIdx.y * blockDim.y + threadIdx.y;
    int zw = blockIdx.z * blockDim.z + threadIdx.z;
    coords.z = zw / ndims.w;
    coords.w = zw % ndims.w;
    if (coords.x < ndims.x && coords.y < ndims.y && coords.z < ndims.z && coords.w < ndims.w) {
        int cache_index = index_calc(ndims, coords, nstride);
        int a_index = index_calc(adims, coords, astride);
        int b_index = index_calc(bdims, coords, bstride);
        cache[cache_index] = matrix_a[a_index] - matrix_b[b_index];
    }
}
 
void cuda_matmul_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int mat_a_t, int mat_b_t) {
    float alpha = 1.0f;
    float beta = 0.0f;
    int M = cache->dims.z;
    int N = cache->dims.w;
    int K = mat_a_t ? matrix_a->dims.z : matrix_a->dims.w;
    cublasOperation_t transpose_a = mat_a_t ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t transpose_b = mat_b_t ? CUBLAS_OP_T : CUBLAS_OP_N;
    int a_batch = matrix_a->dims.x * matrix_a->dims.y;
    int b_batch = matrix_b->dims.x * matrix_b->dims.y;
    long long strideA = (a_batch == 1) ? 0 : (long long)M * K;
    long long strideB = (b_batch == 1) ? 0 : (long long)K * N;
    long long strideC = (long long)M * N;
    int batchCount = cache->dims.x * cache->dims.y;
    int lda = mat_a_t ? M : K;
    int ldb = mat_b_t ? K : N;
    cublasSgemmStridedBatched(
        handle,
        transpose_b, transpose_a,
        N, M, K,
        &alpha,
        (float*)matrix_b->data, ldb, strideB,
        (float*)matrix_a->data, lda, strideA,
        &beta,
        (float*)cache->data, N, strideC,
        batchCount
    );
}
 
/* shared by sum and max */
static void cudnn_reduce(Matrix* matrix_a, Matrix* cache, cudnnReduceTensorDescriptor_t op) {
    //Note, in later updates, cache these for better performance
    cudnnTensorDescriptor_t input_desc, output_desc;
    cudnnCreateTensorDescriptor(&input_desc);
    cudnnCreateTensorDescriptor(&output_desc);
    cudnnSetTensor4dDescriptor(
        input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        matrix_a->dims.x, matrix_a->dims.y, matrix_a->dims.z, matrix_a->dims.w
    );
    cudnnSetTensor4dDescriptor(
        output_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        cache->dims.x, cache->dims.y, cache->dims.z, cache->dims.w
    );
    size_t workspace_size = 0;
    void* workspace = NULL;
    cudnnGetReductionWorkspaceSize(
        cudnn_handle, op, input_desc, output_desc, &workspace_size
    );
    if (workspace_size > 0) cudaMalloc(&workspace, workspace_size);
    float alpha = 1.0f;
    float beta = 0.0f;
    cudnnReduceTensor(cudnn_handle, op, NULL, 0, workspace, workspace_size,
        &alpha, input_desc, matrix_a->data, &beta, output_desc, cache->data);
    cudnnDestroyTensorDescriptor(input_desc);
    cudnnDestroyTensorDescriptor(output_desc);
    cudaFree(workspace);
}
 
void cuda_sum_f32(Matrix* matrix_a, Matrix* cache) {
    cudnn_reduce(matrix_a, cache, sum_desc_f32);
}
 
void cuda_max_f32(Matrix* matrix_a, Matrix* cache) {
    cudnn_reduce(matrix_a, cache, max_desc_f32);
}
 
void cuda_exp_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    kernel_exp_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}
 
__global__ void kernel_exp_f32(float* matrix_a, float* cache, int length) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < length) {
        cache[x] = expf(matrix_a[x]);
    }
}
 
void cuda_log_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    kernel_log_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}
 
__global__ void kernel_log_f32(float* matrix_a, float* cache, int length) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < length) {
        cache[x] = logf(matrix_a[x]);
    }
}
 
void cuda_sigmoid_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    kernel_sigmoid_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}
 
__global__ void kernel_sigmoid_f32(float* matrix_a, float* cache, int length) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < length) {
        cache[x] = 1.0f / (1.0f + expf(-matrix_a[x]));
    }
}
 
void cuda_silu_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    kernel_silu_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}
 
__global__ void kernel_silu_f32(float* matrix_a, float* cache, int length) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < length) {
        float v = matrix_a[x];
        cache[x] = v / (1.0f + expf(-v));
    }
}
 
void cuda_assign_f32(float scalar, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    kernel_assign_f32<<<blocks, threads>>>(
        scalar,
        (float*)cache->data,
        ndim
    );
}
 
__global__ void kernel_assign_f32(float scalar, float* cache, int length) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < length) {
        cache[x] = scalar;
    }
}
 
void cuda_softmax_f32(Matrix* matrix_a, Matrix* cache, int mode) {
    cudnnTensorDescriptor_t input_desc, output_desc;
    cudnnCreateTensorDescriptor(&input_desc);
    cudnnCreateTensorDescriptor(&output_desc);
    cudnnSetTensor4dDescriptor(
        input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        matrix_a->dims.x, matrix_a->dims.y, matrix_a->dims.z, matrix_a->dims.w
    );
    cudnnSetTensor4dDescriptor(
        output_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        matrix_a->dims.x, matrix_a->dims.y, matrix_a->dims.z, matrix_a->dims.w
    );
    float alpha = 1.0f;
    float beta = 0.0f;
    cudnnSoftmaxForward(
        cudnn_handle,
        CUDNN_SOFTMAX_ACCURATE,
        mode == 0 ? CUDNN_SOFTMAX_MODE_INSTANCE : CUDNN_SOFTMAX_MODE_CHANNEL,
        &alpha,
        input_desc,
        matrix_a->data,
        &beta,
        output_desc,
        cache->data
    );
    cudnnDestroyTensorDescriptor(input_desc);
    cudnnDestroyTensorDescriptor(output_desc);
}
 
void cuda_tanh_f32(Matrix* matrix, Matrix* cache, int ndim) {
    int threads = 256;
    int blocks = (ndim + threads - 1) / threads;
    kernel_tanh_f32<<<blocks, threads>>>(
        (float*)matrix->data,
        (float*)cache->data,
        ndim
    );
}
 
__global__ void kernel_tanh_f32(float* matrix_a, float* cache, int length) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < length) {
        cache[x] = tanhf(matrix_a[x]);
    }
}
 