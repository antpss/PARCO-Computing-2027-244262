#ifndef TRIANGLE_COUNT_H
#define TRIANGLE_COUNT_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t u;
    uint64_t v;
} Edge;

typedef struct {
    size_t n;            /* Number of vertices in the cleaned graph. */
    size_t m;            /* Number of unique undirected non-loop edges. */
    uint64_t *offset;    /* Forward neighbors of rank u occupy [offset[u], offset[u + 1]). */
    uint32_t *neighbor;  /* Destination rank IDs (u < neighbor[e]), sorted ascending per row. */
    uint32_t *degree;    /* Simple undirected degree of ranked vertex u. */
} Graph;

typedef struct {
    const char *path;
    const char *mode;
    const char *kernel;
    const char *ordering;
    const char *schedule;
    int threads;
    int chunk;
    int repeat;
    int warmup;
    int batch;
    int json;
} Options;

void tc_fail(const char *message);
void *tc_alloc(size_t count, size_t size);
int tc_parse_positive_int(const char *text, int allow_zero);

Options tc_parse_options(int argc, char **argv);
Edge *tc_read_edges(const char *path, size_t *count_out);
void tc_print_output(const Options *opt, const Graph *g, size_t input_edges,
                     uint64_t triangles, int actual_threads,
                     double read_seconds, double preprocess_seconds,
                     double *samples);

Graph tc_build_graph(const Edge *edges, size_t raw_count, const char *ordering);
void tc_free_graph(Graph *g);

uint64_t tc_count_vertex(const Graph *g, size_t u, int use_binary);
uint64_t tc_count_serial(const Graph *g, int use_binary);
uint64_t tc_count_parallel(const Graph *g, int use_binary, int *actual_threads);

#endif
