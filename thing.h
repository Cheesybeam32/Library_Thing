#ifndef TENSOR_H
#define TENSOR_H

typedef struct {
    int id;
    int ndims;
    int* dims;
    int dtype;
    void* data;
} Matrix;

enum {
    DTYPE_FP16,
    DTYPE_FP32
};

#ifdef __cplusplus
extern "C" {
#endif

void initialise(int device);
void synchronise(void);

void cuda_init(void);

void cuda_matmul_f16(
    Matrix* matrix_a,
    Matrix* matrix_b,
    Matrix* cache,
    int ndim_a,
    int ndim_b,
    int ndim_s,
    int nbatch
);

void cuda_matmul_f32(
    Matrix* matrix_a,
    Matrix* matrix_b,
    Matrix* cache,
    int ndim_a,
    int ndim_b,
    int ndim_s,
    int nbatch
);

#ifdef __cplusplus
}
#endif

#endif