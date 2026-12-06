import ctypes
lib = ctypes.CDLL("./libthing.so")

def initialise(device):
    lib.initialise.argtypes = [ctypes.c_int]
    lib.initialise.restype = None
    lib.initialise(device)

def create_matrix(dims, dtype):
    lib.create_matrix.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.create_matrix.restype = ctypes.c_int
    c_dims = (ctypes.c_int * len(dims))(*dims)
    matrix = lib.create_matrix(c_dims, len(dims), dtype)
    return matrix

def synchronise():
    lib.synchronise.argtypes = []
    lib.synchronise.restype = None
    lib.synchronise()

def matmul(mat_a, mat_b, cac):
    lib.matmul.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.matmul.restype = ctypes.c_int
    cache = lib.matmul(mat_a, mat_b, cac)
    return cache

def sigmoid(mat, cac):
    lib.sigmoid.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.matmul.restype = ctypes.c_int
    result = lib.sigmoid(mat, cac)
    return result

def silu(mat, cac):
    lib.silu.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.silu.restype = ctypes.c_int
    result = lib.silu(mat, cac)
    return result

def multiply(mat_a, mat_b, cac):
    lib.multiply.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.multiply.restype = ctypes.c_int
    cache = lib.multiply(mat_a, mat_b, cac)
    return cache

def add(mat_a, mat_b, cac):
    lib.add.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.add.restype = ctypes.c_int
    cache = lib.add(mat_a, mat_b, cac)
    return cache