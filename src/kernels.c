#include "triangle_count.h"

#include <omp.h>

/* Intersect two non-empty, strictly increasing rank slices with O(1) range pruning. */
static inline uint64_t intersect_merge_slices(const uint32_t *restrict a, size_t len_a,
                                              const uint32_t *restrict b, size_t len_b)
{
    if (a[0] > b[len_b - 1] || b[0] > a[len_a - 1]) return 0;

    uint64_t matches = 0;
    const uint32_t *pa = a, *const a_end = a + len_a;
    const uint32_t *pb = b, *const b_end = b + len_b;
    while (pa < a_end && pb < b_end) {
        uint32_t va = *pa, vb = *pb;
        if (va < vb) ++pa;
        else if (vb < va) ++pb;
        else { ++matches; ++pa; ++pb; }
    }
    return matches;
}

/* Probe the shorter sorted slice inside the longer slice with monotonic lower-bound narrowing. */
static inline uint64_t intersect_binary_slices(const uint32_t *a, size_t len_a,
                                               const uint32_t *b, size_t len_b)
{
    if (len_a > len_b) {
        const uint32_t *tmp_ptr = a; a = b; b = tmp_ptr;
        size_t tmp_len = len_a; len_a = len_b; len_b = tmp_len;
    }
    uint32_t b_last = b[len_b - 1];
    if (a[0] > b_last || b[0] > a[len_a - 1]) return 0;

    uint64_t matches = 0;
    size_t lo = 0;
    for (size_t i = 0; i < len_a && lo < len_b; ++i) {
        uint32_t key = a[i];
        if (key > b_last) break;
        size_t left = lo, right = len_b;
        while (left < right) {
            size_t mid = left + (right - left) / 2;
            if (b[mid] < key) left = mid + 1;
            else right = mid;
        }
        if (left < len_b && b[left] == key) {
            ++matches;
            lo = left + 1;
        } else {
            lo = left;
        }
    }
    return matches;
}

uint64_t tc_count_vertex(const Graph *g, size_t u, int use_binary)
{
    uint64_t triangles = 0;
    uint64_t u_beg = g->offset[u], u_end = g->offset[u + 1];
    if (u_end - u_beg < 2) return 0;

    for (uint64_t e = u_beg; e + 1 < u_end; ++e) {
        uint32_t v = g->neighbor[e];
        uint64_t v_beg = g->offset[v], v_end = g->offset[v + 1];
        if (v_beg == v_end) continue;

        const uint32_t *a = g->neighbor + (e + 1);
        size_t len_a = (size_t)(u_end - (e + 1));
        const uint32_t *b = g->neighbor + v_beg;
        size_t len_b = (size_t)(v_end - v_beg);

        if (use_binary)
            triangles += intersect_binary_slices(a, len_a, b, len_b);
        else
            triangles += intersect_merge_slices(a, len_a, b, len_b);
    }
    return triangles;
}

uint64_t tc_count_serial(const Graph *g, int use_binary)
{
    uint64_t triangles = 0;
    if (use_binary) {
        for (size_t u = 0; u < g->n; ++u)
            triangles += tc_count_vertex(g, u, 1);
    } else {
        for (size_t u = 0; u < g->n; ++u)
            triangles += tc_count_vertex(g, u, 0);
    }
    return triangles;
}

uint64_t tc_count_parallel(const Graph *g, int use_binary, int *actual_threads)
{
    uint64_t triangles = 0;
    #pragma omp parallel default(none) shared(g, use_binary, actual_threads) \
        reduction(+:triangles)
    {
        #pragma omp single
        *actual_threads = omp_get_num_threads();

        if (use_binary) {
            #pragma omp for schedule(runtime)
            for (size_t u = 0; u < g->n; ++u)
                triangles += tc_count_vertex(g, u, 1);
        } else {
            #pragma omp for schedule(runtime)
            for (size_t u = 0; u < g->n; ++u)
                triangles += tc_count_vertex(g, u, 0);
        }
    }
    return triangles;
}
