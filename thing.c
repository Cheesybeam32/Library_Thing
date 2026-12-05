#include <string.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include "thing.h"

Matrix* matrix_list[100];
int matrix_count = 0;

void initialise(int device) {
    cudaSetDevice(device);
    cuda_init();
}

void synchronise() {
    cudaDeviceSynchronize();
}

int create_matrix(int* dims, int ndims, int dtype) {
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

int matmul(int mat_a, int mat_b, int cac) {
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
        cuda_matmul_f16(matrix_a, matrix_b, cache, ndim_a, ndim_b, ndim_s, nbatch);
    } else {
        cuda_matmul_f32(matrix_a, matrix_b, cache, ndim_a, ndim_b, ndim_s, nbatch);
    }
    return cac;
}