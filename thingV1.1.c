#include <string.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include "thing.h"

Matrix* matrix_list[300];
Operation* backward_list[100];

int matrix_count = 0;
int total_ops = 0;
int lr_mat;
int one;
int neg_one;
int scalar_cache;
int cross_scalar_cache;

void initialise(int device, float learn_rate, int lr_dtype, int nbatch) {
    cudaSetDevice(device);
    cuda_init();
    int* dims = malloc(sizeof(int));
    int* batch_dims = malloc(sizeof(int));
    dims[0] = 1;
    batch_dims[0] = nbatch;
    lr_mat = create_matrix(dims, 1, lr_dtype, 0, 1);
    assign(learn_rate, lr_mat);
    one = create_matrix(dims, 1, lr_dtype, 0, 1);
    assign(1, one);
    neg_one = create_matrix(dims, 1, lr_dtype, 0, 1);
    assign(-1, neg_one);
    scalar_cache = create_matrix(dims, 1, lr_dtype, 0, 1);
    cross_scalar_cache = create_matrix(batch_dims, 1, lr_dtype, 0, 1);
}

void synchronise() {
    cudaDeviceSynchronize();
}

int create_matrix(int* dims, int ndims, int dtype, int is_param, int is_scalar) {
    for (int e = 0; e <= 200; e = e+100) {
        Matrix* matrix = malloc(sizeof(Matrix));
        int size = 1;
        int unit_size;
        for (int i = 0; i < ndims; i++) {
            size *= dims[i];
        }
        matrix->id = matrix_count;
        matrix->ndims = ndims;
        matrix->dims = malloc(ndims * sizeof(int));
        memcpy(matrix->dims, dims, ndims * sizeof(int));
        matrix->dtype = dtype;
        matrix->is_param = is_param;
        matrix->is_scalar = is_scalar;
        if (dtype == 0) {
            unit_size = sizeof(float) / 2;
        } else {
            unit_size = sizeof(float);
        }
        cudaMalloc((void**)&matrix->data, size * unit_size);
        cudaMemset(matrix->data, 0, size * unit_size);
        matrix_list[matrix_count + e] = matrix;
    }
    matrix_count++;
    return matrix_count - 1;
}

int matmul(int mat_a, int mat_b, int cac, int mat_a_t, int mat_b_t, int backward) {
    /* ndim_a = matrix_a independent dimention
    ndim_b = matrix_b independent
    ndim_s = shared dimention
    nbatch = batch dimention (only for matrix b) */
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim_a = matrix_a->dims[0];
    int ndim_b = 1;
    int ndim_s;
    int nbatch = 1;
    if (matrix_b->ndims == 1) {
        ndim_s = matrix_b->dims[0];
    } else if (matrix_b->ndims == 2) {
        ndim_b = matrix_b->dims[1];
        ndim_s = matrix_b->dims[0];
    } else if (matrix_b->ndims == 3) {
        ndim_b = matrix_b->dims[2];
        ndim_s = matrix_b->dims[1];
        nbatch = matrix_b->dims[0];
    }
    if (matrix_a->dtype == 0) {
        cuda_matmul_f16(matrix_a, matrix_b, cache, ndim_a, ndim_b, ndim_s, nbatch, mat_a_t, mat_b_t);
    } else {
        cuda_matmul_f32(matrix_a, matrix_b, cache, ndim_a, ndim_b, ndim_s, nbatch, mat_a_t, mat_b_t);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 0;
        cur_op->mat_a = mat_a;
        cur_op->mat_b = mat_b;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int assign(float scalar, int mat) {
    Matrix* matrix = matrix_list[mat];
    int sum = matrix->dims[0];
    int ndim = matrix->ndims;
    for (int i = 1; i < ndim; i++) {
        sum *= matrix->dims[i];
    }
    if (matrix->dtype == 0) {
        cuda_assign_f16(scalar, sum, matrix);
    } else {
        cuda_assign_f32(scalar, sum, matrix);
    }
    return mat;
}

int b_to_s_copy(int mat, int cac, int off, int backward) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int ndim_a = matrix->dims[0];
    int offset = off * ndim_a;
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_copy_f16(matrix, sum, cache, offset);
    } else {
        cuda_copy_f32(matrix, sum, cache, offset);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 6;
        cur_op->mat_a = mat;
        cur_op->cac = cac;
        cur_op->offset = offset;
        backward_list[total_ops] = cur_op;

        total_ops++;
    }
}

int s_to_b_copy(int mat, int cac, int off, int backward) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int ndim_a = cache->dims[0];
    int offset = off * ndim_a;
    int ndim = matrix->ndims;
    int sum = matrix->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= matrix->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_alt_copy_f16(matrix, sum, cache, offset);
    } else {
        cuda_alt_copy_f32(matrix, sum, cache, offset);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 7;
        cur_op->mat_a = mat;
        cur_op->cac = cac;
        cur_op->offset = offset;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int texp(int mat, int cac, int backward) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_exp_f16(matrix, cache, sum);
    } else {
        cuda_exp_f32(matrix, cache, sum);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 10;
        cur_op->mat_a = mat;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int tlog(int mat, int cac, int backward) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_log_f16(matrix, cache, sum);
    } else {
        cuda_log_f32(matrix, cache, sum);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 12;
        cur_op->mat_a = mat;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int sigmoid(int mat, int cac, int backward) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_sigmoid_f16(matrix, cache, sum);
    } else {
        cuda_sigmoid_f32(matrix, cache, sum);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 1;
        cur_op->mat_a = mat;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int silu(int mat, int cac, int backward) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_silu_f16(matrix, cache, sum);
    } else {
        cuda_silu_f32(matrix, cache, sum);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 2;
        cur_op->mat_a = mat;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int multiply(int mat_a,int mat_b, int cac, int backward) {
    //Add support for scalar
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_multiply_f16(matrix_a, matrix_b, sum, cache);
    } else {
        cuda_multiply_f32(matrix_a, matrix_b, sum, cache);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 3;
        cur_op->mat_a = mat_a;
        cur_op->mat_b = mat_b;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int divide(int mat_a,int mat_b, int cac, int backward) {
    //Add support for scalar
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_divide_f16(matrix_a, matrix_b, sum, cache);
    } else {
        cuda_divide_f32(matrix_a, matrix_b, sum, cache);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 11;
        cur_op->mat_a = mat_a;
        cur_op->mat_b = mat_b;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int softmax(int mat, int cac, int batch_dim, int backward) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int batch;
    if (batch_dim == -1) {
        batch = 1;
    } else {
        batch = cache->dims[batch_dim];
    }
    int flag = 0;
    int ndim = cache->ndims;
    int sum;
    for (int i = 1; i < ndim; i++) {
        if (i == batch_dim) {
            continue;
        } else if (flag == 0) {
            sum = matrix->dims[i];
            flag = 1;
        } else {
            sum *= matrix->dims[i];
        }
    }
    if (cache->dtype == 0) {
        cuda_softmax_f16(matrix, cache, batch, sum);
    } else {
        cuda_softmax_f32(matrix, cache, batch, sum);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 8;
        cur_op->mat_a = mat;
        cur_op->cac = cac;
        cur_op->batch_dim = batch_dim;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int max(int mat, int cac, int batch_dim) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int batch;
    if (batch_dim == -1) {
        batch = 1;
    } else {
        batch = cache->dims[batch_dim];
    }
    int flag = 0;
    int ndim = cache->ndims;
    int sum;
    for (int i = 1; i < ndim; i++) {
        if (i == batch_dim) {
            continue;
        } else if (flag == 0) {
            sum = matrix->dims[i];
            flag = 1;
        } else {
            sum *= matrix->dims[i];
        }
    }
    if (cache->dtype == 0) {
        cuda_max_f16(matrix, cache, batch, sum);
    } else {
        cuda_max_f32(matrix, cache, batch, sum);
    }
    return cac;
}

int sum(int mat, int cac, int batch_dim) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[cac];
    int batch;
    if (batch_dim == -1) {
        batch = 1;
    } else {
        batch = cache->dims[batch_dim];
    }
    int flag = 0;
    int ndim = cache->ndims;
    int sum;
    for (int i = 1; i < ndim; i++) {
        if (i == batch_dim) {
            continue;
        } else if (flag == 0) {
            sum = matrix->dims[i];
            flag = 1;
        } else {
            sum *= matrix->dims[i];
        }
    }
    if (cache->dtype == 0) {
        cuda_sum_f16(matrix, cache, batch, sum);
    } else {
        cuda_sum_f32(matrix, cache, batch, sum);
    }
    return cac;
}

int dot_product(int mat_a, int mat_b, int cac, int batch_dim, int backward) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int batch;
    if (batch_dim == -1) {
        batch = 1;
    } else {
        batch = cache->dims[batch_dim];
    }
    int flag = 0;
    int ndim = matrix_a->ndims;
    int sum;
    for (int i = 0; i < ndim; i++) {
        if (i == batch_dim) {
            continue;
        } else if (flag == 0) {
            sum = matrix_a->dims[i];
            flag = 1;
        } else {
            sum *= matrix_a->dims[i];
        }
    }
    if (cache->dtype == 0) {
        cuda_dot_f16(matrix_a, matrix_b, cache, sum, batch);
    } else {
        cuda_dot_f32(matrix_a, matrix_b, cache, sum, batch);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 9;
        cur_op->mat_a = mat_a;
        cur_op->mat_b = mat_b;
        cur_op->cac = cac;
        cur_op->batch_dim = batch_dim;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int add(int mat_a,int mat_b, int cac, int backward) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_add_f16(matrix_a, matrix_b, sum, cache);
    } else {
        cuda_add_f32(matrix_a, matrix_b, sum, cache);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 4;
        cur_op->mat_a = mat_a;
        cur_op->mat_b = mat_b;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int subtract(int mat_a,int mat_b, int cac, int backward) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim = cache->ndims;
    int sum = cache->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= cache->dims[i];
    }
    if (cache->dtype == 0) {
        cuda_subtract_f16(matrix_a, matrix_b, sum, cache);
    } else {
        cuda_subtract_f32(matrix_a, matrix_b, sum, cache);
    }
    if (backward == 0) {
        Operation* cur_op = malloc(sizeof(Operation));
        cur_op->op_type = 5;
        cur_op->mat_a = mat_a;
        cur_op->mat_b = mat_b;
        cur_op->cac = cac;
        backward_list[total_ops] = cur_op;
        total_ops++;
    }
    return cac;
}

int dot_back_multiply(int mat_a, int mat_b, int cac, int batch_dim) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int batch;
    if (batch_dim == -1) {
        batch = 1;
    } else {
        batch = cache->dims[batch_dim];
    }
    int flag = 0;
    int ndim = cache->ndims;
    int sum;
    for (int i = 1; i < ndim; i++) {
        if (i == batch_dim) {
            continue;
        } else if (flag == 0) {
            sum = matrix_a->dims[i];
            flag = 1;
        } else {
            sum *= matrix_a->dims[i];
        }
    }
    if (cache->dtype == 0) {
        cuda_dot_back_f16(matrix_a, matrix_b, sum, batch, cache);
    } else {
        cuda_dot_back_f32(matrix_a, matrix_b, sum, batch, cache);
    }
    return cac;
}

int cross_sub(int mat_a, int mat_b, int cac, int batch_dim) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int batch;
    if (batch_dim == -1) {
        batch = 1;
    } else {
        batch = cache->dims[batch_dim];
    }
    int flag = 0;
    int ndim = cache->ndims;
    int sum;
    for (int i = 1; i < ndim; i++) {
        if (i == batch_dim) {
            continue;
        } else if (flag == 0) {
            sum = matrix_a->dims[i];
            flag = 1;
        } else {
            sum *= matrix_a->dims[i];
        }
    }
    if (cache->dtype == 0) {
        cuda_cross_sub_f16(matrix_a, matrix_b, sum, batch, cache);
    } else {
        cuda_cross_sub_f32(matrix_a, matrix_b, sum, batch, cache);
    }
    return cac;
}

int scalar_loss(int output, int target) {
int out_grad = 100 * 2 + output;
    subtract(target, output, out_grad, 1);
    return out_grad;
}

int cross_entropy(int result, int target, int batch) {
    int result_cache = result + 100;
    max(result, cross_scalar_cache, batch);
    cross_sub(result, cross_scalar_cache, result_cache, batch);
    texp(result_cache, result_cache, 1);
    sum(result_cache, cross_scalar_cache, batch);
    //Insert batched division function here
    tlog(cross_scalar_cache, cross_scalar_cache, 1);
    //I did smth wrong here but figure out tmrw
}

void backward() {
    /*0 = matmul
    1 = sigmoid
    2 = silu
    3 = multiply
    4 = add
    5 = subtract
    6 = big to small copy
    7 = small to big copy*/
    for (int i = total_ops - 1; i >= 0; i--) {
        //Curent operation variables
        Operation* step = backward_list[i];
        int matrix_a = step->mat_a;
        int cache = step->cac;
        int grad_cache_a = 100 + step->mat_a;
        int grad_write_a = 100 * 2 + step->mat_a;
        int matrix_b;
        int grad_cache_b;
        int grad_write_b;
        int in_grad = 100 * 2 + step->cac;
        int req_dual_grad = 0;
        int batch_dims;
        if (step->op_type == 0 || step->op_type == 3 || step->op_type == 4 || step->op_type == 5 || step->op_type == 9 || step->op_type == 11) {
            grad_cache_b = 100 + step->mat_b;
            grad_write_b = 100 * 2 + step->mat_b;
            matrix_b = step->mat_b;
            req_dual_grad = 1;
        }
        if (step->op_type == 8 || step->op_type == 9) {
            batch_dims = step->batch_dim;
        }
        //Fix in grad for those with 2 gradient outputs
        if (step->op_type == 0) {
            matmul(in_grad, matrix_b, grad_cache_a, 0, 1, 1);
            matmul(matrix_a, in_grad, grad_cache_b, 1, 0, 1);
        } else if (step->op_type == 1) {
            subtract(one, cache, grad_cache_a, 1);
            multiply(cache, grad_cache_a, grad_cache_a, 1);
            multiply(in_grad, grad_cache_a, grad_cache_a, 1);
        } else if (step->op_type == 2) {
            //Just as processing cache, note that means no grad accum
            sigmoid(matrix_a, grad_cache_a, 1);
            multiply(matrix_a, grad_cache_a, grad_write_a, 1);
            multiply(grad_write_a, subtract(one, grad_cache_a, grad_cache_a, 1), grad_write_a, 1);
            add(grad_cache_a, grad_write_a, grad_cache_a, 1);
            multiply(in_grad, grad_cache_a, grad_cache_a, 1);
        } else if (step->op_type == 3) {
            multiply(in_grad, matrix_b, grad_cache_a, 1);
            multiply(in_grad, matrix_a, grad_cache_b, 1);
        } else if (step->op_type == 4) {
            grad_cache_a = in_grad;
            grad_cache_b = in_grad;
        } else if (step->op_type == 5) {
            grad_cache_a = in_grad;
            multiply(in_grad, neg_one, grad_cache_b, 1);
        } else if (step->op_type == 6) {
            int back_off = step->offset;
            grad_cache_a = s_to_b_copy(in_grad, grad_cache_a, back_off, 1);
        }
        else if (step->op_type == 7) {
            int back_off = step->offset;
            grad_cache_a = b_to_s_copy(grad_cache_a, in_grad, back_off, 1);
        } else if (step->op_type == 8) {
            dot_product(in_grad, cache, scalar_cache, batch_dims, 1);
            subtract(in_grad, scalar_cache, grad_cache_a, 1);
            multiply(grad_cache_a, cache, grad_cache_a, 1);
        } else if (step->op_type == 9) {
            dot_back_multiply(in_grad, matrix_a, grad_cache_a, batch_dims);
            dot_back_multiply(in_grad, matrix_b, grad_cache_b, batch_dims);
        } else if (step->op_type == 10) {
            multiply(in_grad, cache, grad_cache_a, 1);
        } else if (step->op_type == 11) {
            multiply(matrix_a, neg_one, grad_cache_a, 1);
            multiply(matrix_b, matrix_b, grad_cache_b, 1);
            divide(grad_cache_a, grad_cache_b, grad_cache_b, 1);
            multiply(in_grad, grad_cache_b, grad_cache_b, 1);
            //Using grad_cache_a as extra, make sure to overwrite for actual gradient
            divide(in_grad, matrix_b, grad_cache_a, 1);
        } else if (step->op_type == 12) {
            divide(one, matrix_a, grad_cache_a, 1);
            multiply(grad_cache_a, in_grad, grad_cache_a, 1);
        }
        add(grad_cache_a, grad_write_a, grad_write_a, 1);
        if (req_dual_grad == 1) {
            add(grad_cache_b, grad_write_b, grad_write_b, 1);
        }
    }
}

void apply_gradient() {
    for (int i = 0; i < matrix_count; i++) {
        Matrix* matrix = matrix_list[i];
        int mat = i;
        int grad_cache = 100 + i;
        int gradient = 100 * 2 + i;
        if (matrix->is_param == 1) {
            multiply(lr_mat, gradient, grad_cache, 1);
            subtract(mat, grad_cache, mat, 1);
        }
    }
}

void zero_gradient() {
    for (int i = 0; i < matrix_count; i++) {
        int gradient = 100 * 2 + i;
        assign(0, gradient);
    }
    for (int i = 0; i < total_ops; i++) {
        free(backward_list[i]);
    }
    total_ops = 0;
}