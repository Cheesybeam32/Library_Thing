import ctypes
lib = ctypes.CDLL("./libthing.so")

def initialise(device, learn_rate, lr_dtype):
    lib.initialise.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.initialise.restype = None
    lib.initialise(device, learn_rate, lr_dtype)

def synchronise():
    lib.synchronise.argtypes = []
    lib.synchronise.restype = None
    lib.synchronise()

def create_matrix(dims, dtype, is_param=0, is_scalar=0):
    lib.create_matrix.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,  ctypes.c_int]
    lib.create_matrix.restype = ctypes.c_int
    c_dims = (ctypes.c_int * len(dims))(*dims)
    matrix = lib.create_matrix(c_dims, len(dims), dtype, is_param, is_scalar)
    return matrix

def matmul(mat_a, mat_b, cac, mat_a_t=0, mat_b_t=0, backward=0):
    lib.matmul.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.matmul.restype = ctypes.c_int
    cache = lib.matmul(mat_a, mat_b, cac, mat_a_t, mat_b_t, backward)
    return cache

def b_to_s_copy(mat, cac, off, backward=0):
    lib.b_to_s_copy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.b_to_s_copy.restype = ctypes.c_int
    lib.b_to_s_copy(mat, cac, off, backward)

def s_to_b_copy(mat, cac, off, backward=0):
    lib.s_to_b_copy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.s_to_b_copy.restype = ctypes.c_int
    lib.s_to_b_copy(mat, cac, off, backward)

def assign(scalar, mat):
    lib.assign.argtypes = [ctypes.c_float, ctypes.c_int]
    lib.assign.restype = ctypes.c_int
    matrix = lib.assign(scalar, mat)
    return matrix

def sigmoid(mat, cac, backward=0):
    lib.sigmoid.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.matmul.restype = ctypes.c_int
    result = lib.sigmoid(mat, cac, backward)
    return result

def silu(mat, cac, backward=0):
    lib.silu.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.silu.restype = ctypes.c_int
    result = lib.silu(mat, cac, backward)
    return result

def multiply(mat_a, mat_b, cac, backward=0):
    lib.multiply.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.multiply.restype = ctypes.c_int
    cache = lib.multiply(mat_a, mat_b, cac, backward)
    return cache

def add(mat_a, mat_b, cac, backward=0):
    lib.add.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.add.restype = ctypes.c_int
    cache = lib.add(mat_a, mat_b, cac, backward)
    return cache

def subtract(mat_a, mat_b, cac, backward=0):
    lib.subtract.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.subtract.restype = ctypes.c_int
    cache = lib.subtract(mat_a, mat_b, cac, backward)
    return cache

def dot(mat_a, mat_b, cac, batch_dim=-1, backward=0):
    lib.dot_product.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.dot_product.restype = ctypes.c_int
    cache = lib.dot_product(mat_a, mat_b, cac, batch_dim, backward)
    return cache

def softmax(mat, cac, batch_dim=-1, backward=0):
    lib.softmax.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.softmax.restype = ctypes.c_int
    cache = lib.softmax(mat, cac, batch_dim, backward)
    return cache

def max(mat, cac, batch_dim=-1):
    lib.softmax.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.softmax.restype = ctypes.c_int
    cache = lib.softmax(mat, cac, batch_dim)
    return cache

def divide(mat_a, mat_b, cac, backward=0):
    lib.divide.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.divide.restype = ctypes.c_int
    cache = lib.divide(mat_a, mat_b, cac, backward)
    return cache

def log(mat, cac, backward=0):
    lib.tlog.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.tlog.restype = ctypes.c_int
    cache = lib.tflog(mat, cac, backward)
    return cache

def exp(mat, cac, backward=0):
    lib.texp.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.texp.restype = ctypes.c_int
    cache = lib.texp(mat, cac, backward)
    return cache

def scalar_loss(out, tar):
    lib.scalar_loss.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.scalar_loss.restype = ctypes.c_int
    gradient = lib.scalar_loss(out, tar)
    return gradient

def backward():
    lib.backward.argtypes = []
    lib.backward.restype = None
    lib.backward()

def apply_gradient():
    lib.apply_gradient.argtypes = []
    lib.apply_gradient.restype = None
    lib.apply_gradient()

def zero_gradient():
    lib.zero_gradient.argtypes = []
    lib.zero_gradient.restype = None
    lib.zero_gradient()