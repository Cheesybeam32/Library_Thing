#pragma once
#include <cuda_runtime.h>   /* int4 */

typedef struct {
    int id;
    int4 dims;
    int4 strides;
    int dtype;
    int is_param;
    int version;
    int size;
    void* data;
} Matrix;

typedef struct {
    int op_type;
    int mat_a;
    int a_ver;
    int mat_b;
    int b_ver;
    int cac;
    int c_ver;
    int mat_a_t;
    int mat_b_t;
    int red_dim;
    int4 off_a;
    int4 off_b;
    int4 pre_dims;
} Operation;

int assign(float scalar, int usr_cache);
int sum(int matrix_a, int dim, int usr_cache);
int multiply(int matrix_a, int matrix_b, int usr_cache);

#ifdef __cplusplus
extern "C" {
#endif

void cuda_init(void);
void cuda_index_f32(Matrix* matrix_a, Matrix* cache, int offset_a, int offset_b, int length);
void cuda_multiply_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache);
void cuda_divide_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache);
void cuda_add_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache);
void cuda_subtract_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache);
void cuda_matmul_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int mat_a_t, int mat_b_t);
void cuda_sum_f32(Matrix* matrix_a, Matrix* cache);
void cuda_max_f32(Matrix* matrix_a, Matrix* cache);
void cuda_exp_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_log_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_sigmoid_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_silu_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_assign_f32(float scalar, Matrix* cache, int ndim);
void cuda_softmax_f32(Matrix* matrix_a, Matrix* cache, int mode);
void cuda_tanh_f32(Matrix* matrix, Matrix* cache, int ndim);

#ifdef __cplusplus
}
#endif

__global__ void kernel_index_f32(float* matrix_a, float* cache, int length);
__global__ void kernel_multiply_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride);
__global__ void kernel_divide_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride);
__global__ void kernel_add_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride);
__global__ void kernel_subtract_f32(float* matrix_a, float* matrix_b, float* cache,
    int4 ndims, int4 nstride, int4 adims, int4 astride, int4 bdims, int4 bstride);
__global__ void kernel_exp_f32(float* matrix_a, float* cache, int length);
__global__ void kernel_log_f32(float* matrix_a, float* cache, int length);
__global__ void kernel_sigmoid_f32(float* matrix_a, float* cache, int length);
__global__ void kernel_silu_f32(float* matrix_a, float* cache, int length);
__global__ void kernel_assign_f32(float scalar, float* cache, int length);
__global__ void kernel_tanh_f32(float* matrix_a, float* cache, int length);