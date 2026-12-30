#include <string.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdint.h>
#include "thing.h"

Matrix** matrix_list;
int* gradient_list;
Operation** backward_list;

int matrix_count = 0;
int total_ops = 0;
int compile_step = 1;

int mat_len = 100;
int op_len = 100;

//Scalar matrixes
int neg_one;
int zero;
int one;
int learn_rate;
int non_zero;

//Cross entropy persistent

int batch_scalar;

int4 stride_calc(int4 dims) {
    int4 strides;
    strides.w = 1;
    strides.z = strides.w * dims.w;
    strides.y = strides.z * dims.z;
    strides.x = strides.y * dims.y;
    return strides;
}

void mat_add(Matrix* matrix) {
    if (matrix_count >= mat_len) {
        int old = mat_len;
        mat_len += 100;
        matrix_list = realloc(matrix_list, mat_len * sizeof(*matrix_list));
        gradient_list = realloc(gradient_list, mat_len * sizeof(*gradient_list));
        memset(gradient_list + old, 0, (mat_len - old) * sizeof(*gradient_list));
    }
    matrix_list[matrix_count] = matrix;
}

void op_add(Operation* birdbrain) {
    //Teto reference #2 :3
    if (total_ops >= op_len) {
        op_len += 100;
        backward_list = realloc(backward_list, op_len * sizeof(*backward_list));
    }
    backward_list[total_ops] = birdbrain;
}

int create_matrix(int x, int y, int z, int w, int dtype, int is_param) {
    int index;
    Operation* cur_step;
    if (compile_step == 1) {
        Matrix* matrix = malloc(sizeof(Matrix));
        int size = x * y * z * w;
        int dtype_size;
        if (dtype == 16) {
            dtype_size = sizeof(float) / 2;
        } if (dtype == 32) {
            dtype_size = sizeof(float);
        }

        int4 dims;
        dims.x = x;
        dims.y = y;
        dims.z = z;
        dims.w = w;
        matrix->dims = dims;
        matrix->dtype = dtype;

        int4 strides = stride_calc(dims);
        matrix->strides = strides;

        matrix->is_param = is_param;
        matrix->version = 0;
        matrix->size = size;
        cudaMalloc((void**)&matrix->data, size * dtype_size);
        cudaMemset(matrix->data, 0, size * dtype_size);
        matrix->id = matrix_count;
        mat_add(matrix);

        cur_step = malloc(sizeof(Operation));
        index = matrix_count;
        cur_step->op_type = -1;
        cur_step->mat_a = index;
        op_add(cur_step);
        matrix_count++;
    } else {
        cur_step = backward_list[total_ops];
        index = cur_step->mat_a;
        Matrix* matrix = matrix_list[index];
        int dingus;
        if (matrix->dtype == 16) {
            dingus = sizeof(int16_t);
        } else {
            dingus = sizeof(float);
        }
        cudaMemset(matrix->data, 0, matrix->size * dingus);
    }
    return index;
}

void initialise(int device, int dtype, float LR) {
    matrix_list = malloc(100 * sizeof(Matrix));
    gradient_list = calloc(100, sizeof(*gradient_list));
    backward_list = malloc(100 * sizeof(Operation));
    cudaSetDevice(device);
    cuda_init();
    neg_one = create_matrix(1, 1, 1, 1, dtype, 0);
    assign(-1, neg_one);
    zero = create_matrix(1, 1, 1, 1, dtype, 0);
    assign(0, zero);
    one = create_matrix(1, 1, 1, 1, dtype, 0);
    assign(1, one);
    learn_rate = create_matrix(1, 1, 1, 1, dtype, 0);
    assign(LR, learn_rate);
    non_zero = create_matrix(1, 1, 1, 1, dtype, 0);
    assign(1e-9, non_zero);
}

void synchronise() {
    cudaDeviceSynchronize();
}

int create_cache(Matrix* matrix_a, Matrix* matrix_b, int4 cache_dims) {
    cache_dims.x = (matrix_a->dims.x > matrix_b->dims.x) ? matrix_a->dims.x : matrix_b->dims.x;
    cache_dims.y = (matrix_a->dims.y > matrix_b->dims.y) ? matrix_a->dims.y : matrix_b->dims.y;
    cache_dims.z = (matrix_a->dims.z > matrix_b->dims.z) ? matrix_a->dims.z : matrix_b->dims.z;
    cache_dims.w = (matrix_a->dims.w > matrix_b->dims.w) ? matrix_a->dims.w : matrix_b->dims.w;
    int cac = create_matrix(cache_dims.x, cache_dims.y, cache_dims.z, cache_dims.w, matrix_a->dtype, 0);
    return cac;
}

int matmul_cache(Matrix* matrix_a, Matrix* matrix_b, int4 cache_dims, int a_t, int b_t) {
    cache_dims.x = matrix_a->dims.x;
    cache_dims.y = matrix_a->dims.y;
    cache_dims.z = a_t ? matrix_a->dims.w : matrix_a->dims.z;
    cache_dims.w = b_t ? matrix_b->dims.z : matrix_b->dims.w;
    int cac = create_matrix(cache_dims.x, cache_dims.y, cache_dims.z, cache_dims.w, matrix_a->dtype, 0);
    return cac;
}

int reduction_cache(Matrix* matrix_a, int4 cache_dims, int dim) {
    cache_dims.x = (dim == 0) ? 1 : matrix_a->dims.x;
    cache_dims.y = (dim == 1) ? 1 : matrix_a->dims.y;
    cache_dims.z = (dim == 2) ? 1 : matrix_a->dims.z;
    cache_dims.w = matrix_a->dims.x * (dim == 3) ? 1 : matrix_a->dims.w;
    int cac = create_matrix(cache_dims.x, cache_dims.y, cache_dims.z, cache_dims.w, matrix_a->dtype, 0);
    return cac;
}

int copy_cache(Matrix* matrix_a, int4 cache_dims) {
    cache_dims.x = matrix_a->dims.x;
    cache_dims.y = matrix_a->dims.y;
    cache_dims.z = matrix_a->dims.z;
    cache_dims.w = matrix_a->dims.w;
    int cac = create_matrix(cache_dims.x, cache_dims.y, cache_dims.z, cache_dims.w, matrix_a->dtype, 0);
    return cac;
}

int index_len(Matrix* matrix_a, int4 offset) {
    int x = offset.x == -1 ? matrix_a->dims.x : 1;
    x *= offset.y == -1 ? matrix_a->dims.y : 1;
    x *= offset.z == -1 ? matrix_a->dims.z : 1;
    x *= offset.w == -1 ? matrix_a->dims.w : 1;
    return x;
}

int index_cache(Matrix* matrix_a, int4 offset) {
    int x = offset.x == -1 ? matrix_a->dims.x : 1;
    int y = offset.y == -1 ? matrix_a->dims.y : 1;
    int z = offset.z == -1 ? matrix_a->dims.z : 1;
    int w = offset.w == -1 ? matrix_a->dims.w : 1;
    int dtype = matrix_a->dtype;
    int cac = create_matrix(x, y, z, w, dtype, 0);
    return cac;
}


int length_calc(Matrix* matrix_a) {
    int result = matrix_a->dims.x * matrix_a->dims.y * matrix_a->dims.z * matrix_a->dims.w;
    return result; 
}

int unbroadcast(int grad, int original, int usr_cache) {
    Matrix* target = matrix_list[original];
    Matrix* current = matrix_list[grad];
    if (target->dims.x == 1 && current->dims.x > 1) {
        grad = sum(grad, 0, usr_cache);
    }
    current = matrix_list[grad];
    if (target->dims.y == 1 && current->dims.y > 1) {
        grad = sum(grad, 1, usr_cache);
    }
    current = matrix_list[grad];
    if (target->dims.z == 1 && current->dims.z > 1) {
        grad = sum(grad, 2, usr_cache);
    }
    current = matrix_list[grad];
    if (target->dims.w == 1 && current->dims.w > 1) {
        grad = sum(grad, 3, usr_cache);
    }
    return grad;
}

int broadcast(int grad, int original) {
    int blank = multiply(original, zero, -1);
    assign(1, blank);
    multiply(grad, blank, blank);
    return blank;
}

int index(int mat_a, int usr_cache, int a_x, int a_y, int a_z, int a_w, 
    int b_x, int b_y, int b_z, int b_w) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    Operation* cur_step;
    int4 index_a;
    index_a.x = a_x;
    index_a.y = a_y;
    index_a.z = a_z;
    index_a.w = a_w;
    int4 index_b;
    index_b.x = b_x;
    index_b.y = b_y;
    index_b.z = b_z;
    index_b.w = b_w;
    if (compile_step == 1 && usr_cache == -1) {
        cac = index_cache(matrix_a, index_a);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    //Reset values to 0 since creating a new matrix anyway
    if (usr_cache == -1) {if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 11;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        cur_step->off_a = index_a;
        cur_step->off_b = index_b;
        op_add(cur_step);
    }
        cudaMemset(cache->data, 0, length_calc(cache) * sizeof(float));
    }
    a_x = a_x == -1 ? 0 : a_x;
    a_y = a_y == -1 ? 0 : a_y;
    a_z = a_z == -1 ? 0 : a_z;
    a_w = a_w == -1 ? 0 : a_w;
    b_x = b_x == -1 ? 0 : b_x;
    b_y = b_y == -1 ? 0 : b_y;
    b_z = b_z == -1 ? 0 : b_z;
    b_w = b_w == -1 ? 0 : b_w;
    int result_a = a_x * matrix_a->strides.x + a_y * matrix_a->strides.y + a_z * matrix_a->strides.z + a_w * matrix_a->strides.w;
    int result_b = b_x * cache->strides.x + b_y * cache->strides.y + b_z * cache->strides.z + b_w * cache->strides.w;
    int length = index_len(matrix_a, index_a);
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_index_f32(matrix_a, cache, result_a, result_b, length);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 11;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        cur_step->off_a = index_a;
        cur_step->off_b = index_b;
        op_add(cur_step);
    } else {
        cur_step = backward_list[total_ops];
        cur_step->off_a = index_a;
        cur_step->off_b = index_b;
    }
    total_ops++;
    return cac;
}

int array_to_matrix() {

}

int multiply(int mat_a, int mat_b, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = create_cache(matrix_a, matrix_b, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_multiply_f32(matrix_a, matrix_b, cache);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 0;
        cur_step->mat_a = mat_a;
        cur_step->mat_b = mat_b;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int divide(int mat_a, int mat_b, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = create_cache(matrix_a, matrix_b, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_divide_f32(matrix_a, matrix_b, cache);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 1;
        cur_step->mat_a = mat_a;
        cur_step->mat_b = mat_b;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int add(int mat_a, int mat_b, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = create_cache(matrix_a, matrix_b, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_add_f32(matrix_a, matrix_b, cache);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 2;
        cur_step->mat_a = mat_a;
        cur_step->mat_b = mat_b;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int subtract(int mat_a, int mat_b, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = create_cache(matrix_a, matrix_b, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_subtract_f32(matrix_a, matrix_b, cache);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 3;
        cur_step->mat_a = mat_a;
        cur_step->mat_b = mat_b;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int matmul(int mat_a, int mat_b, int mat_a_t, int mat_b_t, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* matrix_b = matrix_list[mat_b];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = matmul_cache(matrix_a, matrix_b, cache_dims, mat_a_t, mat_b_t);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_matmul_f32(matrix_a, matrix_b, cache, mat_a_t, mat_b_t);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 4;
        cur_step->mat_a = mat_a;
        cur_step->mat_b = mat_b;
        cur_step->cac = cac;
        cur_step->mat_a_t = mat_a_t;
        cur_step->mat_b_t = mat_b_t;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int sum(int mat_a, int red_dim, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = reduction_cache(matrix_a, cache_dims, red_dim);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (length_calc(matrix_a) == length_calc(cache)) {
    // nothing to reduce (the dim is already 1), so just copy
        cudaMemcpy(cache->data, matrix_a->data, length_calc(matrix_a) * sizeof(float), cudaMemcpyDeviceToDevice);
    } else if (matrix_a->dtype == 32) {
        cuda_sum_f32(matrix_a, cache);
    } 
    else if (matrix_a->dtype == 32) {
        cuda_sum_f32(matrix_a, cache);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 5;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        cur_step->red_dim = red_dim;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int max(int mat_a, int red_dim, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = reduction_cache(matrix_a, cache_dims, red_dim);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (length_calc(matrix_a) == length_calc(cache)) {
    // nothing to reduce (the dim is already 1), so just copy
        cudaMemcpy(cache->data, matrix_a->data, length_calc(matrix_a) * sizeof(float), cudaMemcpyDeviceToDevice);
    } else if (matrix_a->dtype == 32) {
        cuda_max_f32(matrix_a, cache);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = -1;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        cur_step->red_dim = red_dim;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int exp(int mat_a, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = copy_cache(matrix_a, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    int length = length_calc(matrix_a);
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_exp_f32(matrix_a, cache, length);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 6;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int log(int mat_a, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = copy_cache(matrix_a, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    int length = length_calc(matrix_a);
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_log_f32(matrix_a, cache, length);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 7;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int sigmoid(int mat_a, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = copy_cache(matrix_a, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    int length = length_calc(matrix_a);
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_sigmoid_f32(matrix_a, cache, length);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 8;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int silu(int mat_a, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = copy_cache(matrix_a, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    int length = length_calc(matrix_a);
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_silu_f32(matrix_a, cache, length);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 9;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int softmax(int mat_a, int mode, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = copy_cache(matrix_a, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_softmax_f32(matrix_a, cache, mode);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 10;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        cur_step->red_dim = mode;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int tanh(int mat_a, int usr_cache) {
    Matrix* matrix_a = matrix_list[mat_a];
    Matrix* cache;
    int cac;
    int4 cache_dims;
    Operation* cur_step;
    if (compile_step == 1 && usr_cache == -1) {
        cac = copy_cache(matrix_a, cache_dims);
    } else if (compile_step == 1) {
        cac = usr_cache;
    } else {
        cur_step = backward_list[total_ops];
        cac = cur_step->cac;
    }
    cache = matrix_list[cac];
    int length = length_calc(matrix_a);
    if (matrix_a->dtype == 16) {
        //Insert fp16 func here
    } else if (matrix_a->dtype == 32) {
        cuda_tanh_f32(matrix_a, cache, length);
    }
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 13;
        cur_step->mat_a = mat_a;
        cur_step->cac = cac;
        op_add(cur_step);
    }
    total_ops++;
    return cac;
}

int assign(float scalar, int usr_cache) {
    Matrix* cache = matrix_list[usr_cache];
    int length = length_calc(cache);
    if (cache->dtype == 16) {
        //Insert fp16 func here
    } else if (cache->dtype == 32) {
        cuda_assign_f32(scalar, cache, length);
    }
    return usr_cache;
}

int view(int mat, int x, int y, int z, int w) {
    Matrix* matrix = matrix_list[mat];
    Operation* cur_step;
    int4 pre_dims;
    int4 post_dims;
    pre_dims.x = matrix->dims.x;
    pre_dims.y = matrix->dims.y;
    pre_dims.z = matrix->dims.z;
    pre_dims.w = matrix->dims.w;
    post_dims.x = x;
    post_dims.y = y;
    post_dims.z = z;
    post_dims.w = w;
    matrix->strides = stride_calc(post_dims);
    matrix->dims.x = x;
    matrix->dims.y = y;
    matrix->dims.z = z;
    matrix->dims.w = w;
    if (compile_step == 1) {
        cur_step = malloc(sizeof(Operation));
        cur_step->op_type = 12;
        cur_step->mat_a = mat;
        cur_step->pre_dims = pre_dims;
        op_add(cur_step);
    }
    total_ops++;
    return mat;
}

int backward() {
    /* 
    0 = multiply
    1 = divide
    2 = add
    3 = subtract
    4 = matmul
    5 = sum
    6 = exp
    7 = log
    8 = sigmoid
    9 = silu
    10 = softmax
    11 = index
    */
    int frozen_ops = total_ops;
    for (int i = frozen_ops - 1; i >= 0; i--) {
        Operation* step = backward_list[i];
        int op_type = step->op_type;
        if (op_type == -1) {
            continue;
        }
        int cache;
        if (op_type != 12) {
            cache = step->cac;
        } else {
            cache = 0;
        }
        int in_grad = gradient_list[cache];
        int matrix_a = step->mat_a;
        int grad_a;
        int matrix_b;
        int grad_b;

        int mat_a_t;
        int mat_b_t;
        int red_dim;

        int4 off_a;
        int4 off_b;

        int4 pre_dims;
        if (op_type <= 4) {
            matrix_b = step->mat_b;
            if (op_type != 4) {
                red_dim = step->red_dim;
            } else {
                mat_a_t = step->mat_a_t;
                mat_b_t = step->mat_b_t;
            }
        }
        if (op_type == 10) {
            red_dim = step->red_dim;
        }
        if (op_type == 11) {
            off_a = step->off_a;
            off_b = step->off_b;
        } if (op_type == 12) {
            pre_dims = step->pre_dims;
        }
        //Note, each operation assigns memory as if it was a forward pass, fix in later updates (As shown in silu)
        if (step->op_type == 0) {
            grad_a = multiply(in_grad, matrix_b, -1);
            grad_b = multiply(in_grad, matrix_a, -1);           
            grad_a = unbroadcast(grad_a, matrix_a, -1);
            grad_b = unbroadcast(grad_b, matrix_b, -1);
        } else if (step->op_type == 1) {
            grad_a = divide(in_grad, matrix_b, -1);
            grad_a = unbroadcast(grad_a, matrix_a, -1);
            //Teto word of the day!
            int teto = multiply(in_grad, matrix_a, -1);
            grad_b = multiply(matrix_b, matrix_b, -1);
            grad_b = divide(teto, grad_b, -1);
            grad_b = unbroadcast(grad_b, matrix_b, -1);
            grad_b = multiply(neg_one, grad_b, grad_b);
        } else if (step->op_type == 2) {
            //Note, this creates double the matrixes
            grad_a = unbroadcast(in_grad, matrix_a, -1);
            grad_a = add(grad_a, zero, -1);
            grad_b = unbroadcast(in_grad, matrix_b, -1);
            grad_b = add(grad_b, zero, -1);
        } else if (step->op_type == 3) {
            //Note, this creates double the matrixes
            grad_a = unbroadcast(in_grad, matrix_a, -1);
            grad_a = add(grad_a, zero, -1);
            grad_b = unbroadcast(in_grad, matrix_b, -1);
            grad_b = subtract(zero, grad_b, -1);
        } else if (step->op_type == 4) {
            grad_a = mat_a_t ? matmul(matrix_b, in_grad, mat_b_t, 1, -1) : matmul(in_grad, matrix_b, 0, !mat_b_t, -1);
            grad_b = mat_b_t ? matmul(in_grad, matrix_a, 1, mat_a_t, -1) : matmul(matrix_a, in_grad, !mat_a_t, 0, -1);
            grad_a = unbroadcast(grad_a, matrix_a, -1);
            grad_b = unbroadcast(grad_b, matrix_b, -1);
        } else if (op_type == 5) {
            grad_a = broadcast(in_grad, matrix_a);
        } else if (op_type == 6) {
            grad_a = multiply(in_grad, cache, -1);
        } else if (op_type == 7) {
            grad_a = divide(in_grad, matrix_a, -1);
        } else if (op_type == 8) {
            grad_a = subtract(one, cache, -1);
            grad_a = multiply(cache, grad_a, grad_a);
            grad_a = multiply(in_grad, grad_a, grad_a);
        } else if (op_type == 9) {
            grad_a = add(matrix_a, one, -1);
            grad_a = subtract(grad_a, cache, grad_a);
            grad_a = multiply(cache, grad_a, grad_a);
            grad_a = divide(grad_a, matrix_a, grad_a);
            grad_a = multiply(in_grad, grad_a, grad_a);
        } else if (op_type == 10) {
            int gs = multiply(in_grad, cache, -1);
            int total = sum(gs, 1, -1); // new buffer for each sum
            if (red_dim == 0) {
                total = sum(total, 2, -1);
                total = sum(total, 3, -1);
            }
            grad_a = subtract(in_grad, total, -1);
            grad_a = multiply(cache, grad_a, grad_a);
        } else if (op_type == 12) {
            view(matrix_a, pre_dims.x, pre_dims.y, pre_dims.z, pre_dims.w);
        } else if (op_type == 13) {
            grad_a = multiply(cache, cache, -1);
            grad_a = subtract(one, grad_a, grad_a);
            grad_a = multiply(in_grad, grad_a, grad_a);
        }
        //Writing gradients
        if (op_type == 11) {
            if (gradient_list[matrix_a] == 0) {
                gradient_list[matrix_a] = multiply(matrix_a, zero, -1);
            }
            gradient_list[matrix_a] = index(in_grad, gradient_list[matrix_a], off_b.x, off_b.y, off_b.z, off_b.w, off_a.x, off_a.y, off_a.z, off_a.w);
        } else if (op_type == 12) {
            if (gradient_list[matrix_a] != 0) {
                view(gradient_list[matrix_a], pre_dims.x, pre_dims.y, pre_dims.z, pre_dims.w);
            }
        } 
        else if (gradient_list[matrix_a] == 0) {
                gradient_list[matrix_a] = grad_a;
        } else {
            gradient_list[matrix_a] = add(gradient_list[matrix_a], grad_a, gradient_list[matrix_a]);
        }
        if (op_type <= 4) {
            if (gradient_list[matrix_b] == 0) {
                gradient_list[matrix_b] = grad_b;
            } else {
                gradient_list[matrix_b] = add(gradient_list[matrix_b], grad_b, gradient_list[matrix_b]);
            }
        }
    }
}

float cross_entropy(int logits, int* target, int batch) {
    int pre_step = total_ops;
    int* copy = malloc(batch * sizeof(int));
    memcpy(copy, target, batch * sizeof(int));

    //Single target only 4 now, assuming logits are shape 1, batch, 1, logits
    Matrix* matrix = matrix_list[logits];
    if (compile_step == 1) {
        batch_scalar = create_matrix(1, 1, 1, 1, matrix->dtype, 0);
        assign(batch, batch_scalar);
    }
    int largest = max(logits, 3, -1);
    int subtracted = subtract(logits, largest, -1);
    int exponent = exp(subtracted, -1);
    int summed = sum(exponent, 3, -1);
    log(summed, summed);
    //Double check if -1 is needed, see if can reuse subtracted
    int mikudayoo = subtract(summed, subtracted, -1);
    int target_index = index(mikudayoo, -1, -1, 0, -1, copy[0], -1, -1, -1, -1);
    for (int i = 1; i < batch; i++) {
        index(mikudayoo, target_index, -1, i, -1, copy[i], -1, -1, -1, -1);
    }
    divide(target_index, batch_scalar, target_index);
    //This part is getting the actual value to print/return
    Matrix* wawa = matrix_list[target_index];
    float print_loss;
    int size;
    if (wawa->dtype == 16) {
        size = sizeof(float) / 2;
    } else {
        size = sizeof(float);
    }
    cudaMemcpy(&print_loss, wawa->data, size, cudaMemcpyDeviceToHost); 
    //This only works bcus index is += not =
    int Vsize = matrix->dims.w; //Saved pre view
    view(logits, batch, 1, 1, Vsize);
    int peter = softmax(logits, 0, -1);
    view(logits, 1, batch, 1, Vsize);
    view(peter, 1, batch, 1, Vsize);
    for (int i = 0; i < batch; i++) {
        index(neg_one, peter, -1, -1, -1, -1, -1, i, -1, copy[i]);
    }
    divide(peter, batch_scalar, peter);
    gradient_list[logits] = peter;
    //Makes these operations invisible to backward engine
    if (compile_step == 1) {
        for (int i = pre_step; i < total_ops; i++) {
            backward_list[i]->op_type = -1;
        }
    }
    free(copy);
    return print_loss;
}

void SGD_Apply() {
    for (int i = 0; i < matrix_count; i++) {
        Matrix* matrix = matrix_list[i];
        int gradient = gradient_list[i];
        if (gradient == 0) {
            continue;
        } else if (matrix->is_param == 1) {
            multiply(learn_rate, gradient, gradient);
            subtract(i, gradient, i);
        }
    }
}

void clear_grad() {
    for (int i = 0; i < matrix_count; i++) {
        gradient_list[i] = 0;
    }
    total_ops = 0;
    compile_step = 0;
}