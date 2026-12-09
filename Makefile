CC = gcc
CPPFLAGS = -Iinclude
CFLAGS = -O3 -march=native -flto -std=c11 -Wall -Wextra -Wpedantic
OMPFLAGS = -fopenmp
SANFLAGS = -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -std=c11 -Wall -Wextra -Wpedantic

SRCS = src/io.c src/graph.c src/kernels.c src/main.c
HDRS = include/triangle_count.h

.PHONY: all test test-asan clean
all: build/triangle_count

build/triangle_count: $(SRCS) $(HDRS) Makefile
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) $(SRCS) $(LDFLAGS) $(LDLIBS) -o $@
	@printf '%s\n' '$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) $(SRCS) $(LDFLAGS) $(LDLIBS) -o $@' > $@.build.txt

build/triangle_count_asan: $(SRCS) $(HDRS) Makefile
	mkdir -p build
	$(CC) $(CPPFLAGS) $(SANFLAGS) $(OMPFLAGS) $(SRCS) $(LDFLAGS) $(LDLIBS) -o $@

test: build/triangle_count
	python3 tests/test_triangle_count.py ./build/triangle_count
	python3 tests/test_workflow.py ./build/triangle_count

test-asan: build/triangle_count_asan
	python3 tests/test_triangle_count.py ./build/triangle_count_asan

clean:
	rm -rf build
