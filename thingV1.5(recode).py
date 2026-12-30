import ctypes
lib = ctypes.CDLL("./libthing.so")

g_dtype = 32

def initialise(device, dtype, LR):
    global g_dtype
    g_dtype = dtype
    lib.initialise.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.initialise.restype = None
    lib.initialise(device, dtype, LR)

def synchronise():
    lib.synchronise.argtypes = []
    lib.synchronise.restype = None
    lib.synchronise()

def create_matrix(dims, dtype=g_dtype, is_param=1):
    lib.create_matrix.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.create_matrix.restype = ctypes.c_int
    while len(dims) < 4:
        dims.insert(0, 1)
    cache = lib.create_matrix(dims[0], dims[1], dims[2], dims[3], dtype, is_param)
    return cache

def index(matrix, index_a, result=-1, index_b=[-1, -1, -1, -1]):
    lib.index.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.index.restype = ctypes.c_int
    while len(index_a) < 4:
        index_a.insert(0, -1)
    while len(index_b) < 4:
        index_b.insert(0, -1)
    cache = lib.index(matrix, result, index_a[0], index_a[1], index_a[2], index_a[3], index_b[0], index_b[1], index_b[2], index_b[3])
    return cache

def multiply(matrix_a, matrix_b, cache=-1):
    lib.multiply.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.multiply.restype = ctypes.c_int
    cache = lib.multiply(matrix_a, matrix_b, cache)
    return cache

def divide(matrix_a, matrix_b, cache=-1):
    lib.divide.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.divide.restype = ctypes.c_int
    cache = lib.divide(matrix_a, matrix_b, cache)
    return cache

def add(matrix_a, matrix_b, cache=-1):
    lib.add.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.add.restype = ctypes.c_int
    cache = lib.add(matrix_a, matrix_b, cache)
    return cache

def subtract(matrix_a, matrix_b, cache=-1):
    lib.subtract.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.subtract.restype = ctypes.c_int
    cache = lib.subtract(matrix_a, matrix_b, cache)
    return cache

def matmul(matrix_a, matrix_b, mat_a_t=0, mat_b_t=0, usr_cache=-1):
    lib.matmul.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.matmul.restypin_grad = e = ctypes.c_int
    cache = lib.matmul(matrix_a, matrix_b, mat_a_t, mat_b_t, usr_cache)
    return cache

def sum(matrix, red_dim, cache=-1):
    lib.sum.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sum.restype = ctypes.c_int
    cache = lib.sum(matrix, red_dim, cache)
    return cache

def max(matrix, red_dim, cache=-1):
    lib.max.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.max.restype = ctypes.c_int
    cache = lib.max(matrix, red_dim, cache)
    return cache

def exp(matrix, cache=-1):
    lib.exp.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.exp.restype = ctypes.c_int
    cache = lib.exp(matrix, cache)
    return cache

def log(matrix, cache=-1):
    lib.log.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.log.restype = ctypes.c_int
    cache = lib.log(matrix, cache)
    return cache

def sigmoid(matrix, cache=-1):
    lib.sigmoid.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.sigmoid.restype = ctypes.c_int
    cache = lib.sigmoid(matrix, cache)
    return cache

def silu(matrix, cache=-1):
    lib.silu.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.silu.restype = ctypes.c_int
    cache = lib.silu(matrix, cache)
    return cache

def softmax(matrix, mode, cache=-1):
    lib.softmax.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.softmax.restype = ctypes.c_int
    cache = lib.softmax(matrix, mode, cache)
    return cache

def tanh(matrix, cache=-1):
    lib.silu.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.silu.restype = ctypes.c_int
    cache = lib.tanh(matrix, cache)
    return cache

def assign(scalar, cache):
    lib.assign.argtypes = [ctypes.c_float, ctypes.c_int]
    lib.assign.restype = ctypes.c_int
    cache = lib.assign(scalar, cache)
    return cache

def view(mat, dims):
    lib.view.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.view.restype = ctypes.c_int
    mikudayo = lib.view(mat, dims[0], dims[1], dims[2], dims[3])
    return mikudayo


def cross_entropy(logits, targets):
    lib.cross_entropy.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cross_entropy.restype = ctypes.c_float
    n = len(targets)
    arr = (ctypes.c_int * n)(*targets)
    loss = lib.cross_entropy(logits, arr, n)
    return loss

def backward():
    lib.backward.argtypes = []
    lib.backward.restype = None
    lib.backward()

def SGD_Apply():
    lib.SGD_Apply.argtypes = []
    lib.SGD_Apply.restype = None
    lib.SGD_Apply()

def clear_grad():
    lib.clear_grad.argtypes = []
    lib.clear_grad.restype = None
    lib.clear_grad()