#ifndef TENSOR_H
#define TENSOR_H

typedef struct {
    int id;
    int ndims;
    int* dims;
    int dtype;
    int is_param;
    int is_scalar;
    void* data;
} Matrix;

typedef struct {
    int op_type;
    int mat_a;
    int mat_b;
    int cac;
    int offset;
    int batch_dim;
} Operation;

enum {
    DTYPE_FP16,
    DTYPE_FP32
};

#ifdef __cplusplus
extern "C" {
#endif

void initialise(int device, float learn_rate, int lr_dtype);
void synchronise(void);
int create_matrix(int* dims, int ndims, int dtype, int is_param, int is_scalar);
int assign(float scalar, int mat);

void cuda_init(void);

void cuda_matmul_f16(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim_a, int ndim_b, int ndim_s, int nbatch, int mat_a_t, int mat_b_t);
void cuda_softmax_f16(Matrix* matrix, Matrix* cache, int batch, int ndim);
void cuda_matmul_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim_a, int ndim_b, int ndim_s, int nbatch, int mat_a_t, int mat_b_t);
void cuda_softmax_f32(Matrix* matrix, Matrix* cache, int batch, int ndim);
void cuda_dot_f16(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim, int batch);
void cuda_dot_f32(Matrix* matrix_a, Matrix* matrix_b, Matrix* cache, int ndim, int batch);
void cuda_dot_back_f16(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache);
void cuda_dot_back_f32(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache);
void cuda_max_f16(Matrix* matrix, Matrix* cache, int batch, int ndim);
void cuda_max_f32(Matrix* matrix, Matrix* cache, int batch, int ndim);
void cuda_sum_f16(Matrix* matrix, Matrix* cache, int batch, int ndim);
void cuda_sum_f32(Matrix* matrix, Matrix* cache, int batch, int ndim);
void cuda_exp_f16(Matrix* matrix, Matrix* cache, int ndim);
void cuda_exp_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_log_f16(Matrix* matrix, Matrix* cache, int ndim);
void cuda_log_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_divide_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache);
void cuda_divide_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache);
void cuda_cross_sub_f16(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache);
void cuda_cross_sub_f32(Matrix* a, Matrix* b, int ndim, int batch, Matrix* cache);

void cuda_copy_f16(Matrix* matrix, int ndim, Matrix* cache, int offset);
void cuda_copy_f32(Matrix* matrix, int ndim, Matrix* cache, int offset);
void cuda_alt_copy_f16(Matrix* matrix, int ndim, Matrix* cache, int offset);
void cuda_alt_copy_f32(Matrix* matrix, int ndim, Matrix* cache, int offset);

void cuda_assign_f16(float scalar, int ndim, Matrix* cache);
void cuda_sigmoid_f16(Matrix* matrix, Matrix* cache, int ndim);
void cuda_silu_f16(Matrix* matrix, Matrix* cache, int ndim);
void cuda_multiply_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache);
void cuda_add_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache);
void cuda_subtract_f16(Matrix* a, Matrix* b, int ndim, Matrix* cache);

void cuda_assign_f32(float scalar, int ndim, Matrix* cache);
void cuda_sigmoid_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_silu_f32(Matrix* matrix, Matrix* cache, int ndim);
void cuda_multiply_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache);
void cuda_add_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache);
void cuda_subtract_f32(Matrix* a, Matrix* b, int ndim, Matrix* cache);

#ifdef __cplusplus
}
#endif

#endif // TENSOR_H