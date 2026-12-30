CUDA = /usr/local/cuda-12.9
CC = gcc
NVCC = $(CUDA)/bin/nvcc

CFLAGS = -O2 -fPIC -std=c11 -fno-builtin -I$(CUDA)/targets/x86_64-linux/include
NVCCFLAGS = -O2 -arch=sm_60 -Xcompiler -fPIC

OBJS = thing_c.o thing_cu.o

libthing.so: $(OBJS)
	$(NVCC) -shared $(OBJS) -o $@ -Xlinker -Bsymbolic-functions -lcublas -lcudnn

thing_c.o: thing.c thing.h
	$(CC) $(CFLAGS) -c $< -o $@

thing_cu.o: thing.cu thing.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) libthing.so test_helpers.o