CC = gcc
CFLAGS = -O2 -g -std=c11 -Wall -Wextra -Wpedantic
OMPFLAGS = -fopenmp

.PHONY: all test clean
all: build/triangle_count

build/triangle_count: src/triangle_count.c Makefile
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@
	@printf '%s\n' '$(CC) $(CPPFLAGS) $(CFLAGS) $(OMPFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@' > $@.build.txt

test: build/triangle_count
	python3 tests/test_triangle_count.py ./build/triangle_count
	python3 tests/test_workflow.py ./build/triangle_count

clean:
	rm -rf build
