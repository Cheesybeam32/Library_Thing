#include <string.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include "thing.h"

Matrix* matrix_list[100];
Operation* backward_list[100];

int matrix_count = 0;
int total_ops = 0;
Matrix* LR;

void initialise(int device, int learn_rate) {
    cudaSetDevice(device);
    cuda_init();
    LR = learn_rate;
}

void synchronise() {
    cudaDeviceSynchronize();
}

int create_matrix(int* dims, int ndims, int dtype, int is_param) {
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
    if (dtype == 0) {
        unit_size = sizeof(float) / 2;
    } else {
        unit_size = sizeof(float);
    }
    cudaMalloc((void**)&matrix->data, size * unit_size);
    cudaMemset(matrix->data, 0, size * unit_size);
    matrix_list[matrix_count] = matrix;
    matrix_count++;
    return matrix_count - 1;
}

int matmul(int mat_a, int mat_b, int cac, int mat_a_t, int mat_b_t) {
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
    return cac;
}

int sigmoid(int mat, int cac) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[mat];
    int ndim = matrix->ndims;
    int sum = matrix->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= matrix->dims[i];
    }
    if (matrix->dtype == 0) {
        cuda_sigmoid_f16(matrix, cache, sum);
    } else {
        cuda_sigmoid_f32(matrix, cache, sum);
    }
    return cac;
}

int silu(int mat, int cac) {
    Matrix* matrix = matrix_list[mat];
    Matrix* cache = matrix_list[mat];
    int ndim = matrix->ndims;
    int sum = matrix->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= matrix->dims[i];
    }
    if (matrix->dtype == 0) {
        cuda_silu_f16(matrix, cache, sum);
    } else {
        cuda_silu_f32(matrix, cache, sum);
    }
    return cac;
}

int multiply(int mat_a,int mat_b, int cac) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim = matrix_a->ndims;
    int sum = matrix_a->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= matrix_a->dims[i];
    }
    if (matrix_a->dtype == 0) {
        cuda_multiply_f16(matrix_a, matrix_b, sum, cache);
    } else {
        cuda_multiply_f32(matrix_a, matrix_b, sum, cache);
    }
    return cac;
}

int add(int mat_a,int mat_b, int cac) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim = matrix_a->ndims;
    int sum = matrix_a->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= matrix_a->dims[i];
    }
    if (matrix_a->dtype == 0) {
        cuda_add_f16(matrix_a, matrix_b, sum, cache);
    } else {
        cuda_add_f32(matrix_a, matrix_b, sum, cache);
    }
    return cac;
}

int subtract(int mat_a,int mat_b, int cac) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache = matrix_list[cac];
    int ndim = matrix_a->ndims;
    int sum = matrix_a->dims[0];
    for (int i = 1; i < ndim; i++) {
        sum *= matrix_a->dims[i];
    }
    if (matrix_a->dtype == 0) {
        cuda_subtract_f16(matrix_a, matrix_b, sum, cache);
    } else {
        cuda_subtract_f32(matrix_a, matrix_b, sum, cache);
    }
    return cac;
}

void backward() {
    /*0 = matmul
    1 = sigmoid
    2 = silu
    3 = multiply
    4 = add*/
    //Placeholder for matrix system to keep track of gradients
    int grad_cache_a;
    int grad_cache_b;
    int in_grad;
    int process_cache;

    for (int i = total_ops; i != 0; i--) {
        Operation* step = backward_list[i];
        Matrix* matrix_a = matrix_list[step->mat_a];
        Matrix* cache = matrix_list[step->cac];
        if (step->op_type == 0) {
            Matrix* matrix_b = matrix_list[step->mat_b];
            //Assuming no grad for matrix_b, bcus input
            matmul(in_grad, matrix_b, grad_cache_b, 0, 1);
            matmul(matrix_a, in_grad, grad_cache_a, 1, 0);
            if (matrix_a->is_param == 1) {
                //Also add scalar multiplication later
                multiply(grad_cache_a, LR, process_cache);
                subtract(process_cache, matrix_a, matrix_a);
            }
            if (matrix_b->is_param == 1) {
                //Also add scalar multiplication later
                multiply(grad_cache_b, LR, process_cache);
                subtract(process_cache, matrix_b, matrix_b);
            }
        } else if (step->op_type == 1) {
            subtract(1, cache, grad_cache_a);
            multiply(cache, grad_cache_a, grad_cache_a);
            multiply(in_grad, grad_cache_a, grad_cache_a);
            if (matrix_a->is_param == 1) {
                //Also add scalar multiplication later
                multiply(grad_cache_a, LR, process_cache);
                subtract(process_cache, matrix_a, matrix_a);
            }
        } else if (step->op_type == 2) {
            sigmoid(matrix_a, grad_cache_a);
            multiply(matrix_a, grad_cache_a, process_cache);
            multiply(process_cache, subtract(1, grad_cache_a, grad_cache_a), process_cache);
            add(grad_cache_a, process_cache, grad_cache_a);
            multiply(in_grad, grad_cache_a, grad_cache_a);
            if (matrix_a->is_param == 1) {
                //Also add scalar multiplication later
                multiply(grad_cache_a, LR, process_cache);
                subtract(process_cache, matrix_a, matrix_a);
            }
        } else if (step->op_type == 3) {
            Matrix* matrix_b = matrix_list[step->mat_b];
            multiply(in_grad, matrix_b, grad_cache_a);
            multiply(in_grad, matrix_a, grad_cache_b);
            if (matrix_a->is_param == 1) {
                //Also add scalar multiplication later
                multiply(grad_cache_a, LR, process_cache);
                subtract(process_cache, matrix_a, matrix_a);
            }
            if (matrix_b->is_param == 1) {
                //Also add scalar multiplication later
                multiply(grad_cache_b, LR, process_cache);
                subtract(process_cache, matrix_b, matrix_b);
            }
        }
    }
}