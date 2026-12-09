#include "triangle_count.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t u;
    uint32_t v;
} CompactEdge;

static int compare_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint32_t lookup_sparse_id(const uint64_t *ids, size_t n, uint64_t key)
{
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (ids[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= n || ids[lo] != key) tc_fail("internal vertex mapping error");
    return (uint32_t)lo;
}

/* Map arbitrary 64-bit endpoints onto dense [0, n) preserving ascending ID order,
 * and emit canonical non-loop undirected pairs (u < v).
 */
static CompactEdge *compact_endpoints(const Edge *edges, size_t raw_count,
                                      size_t *n_out, size_t *kept_out)
{
    uint64_t max_id = 0;
    for (size_t i = 0; i < raw_count; ++i) {
        if (edges[i].u > max_id) max_id = edges[i].u;
        if (edges[i].v > max_id) max_id = edges[i].v;
    }

    CompactEdge *cedges = tc_alloc(raw_count, sizeof(*cedges));
    size_t n = 0, kept = 0;
    const uint64_t direct_cap = 67108864ULL; /* 64M IDs -> at most 256 MB LUT */
    const uint64_t density_bound = raw_count <= (UINT64_MAX - 1024ULL) / 8ULL
                                   ? 8ULL * (uint64_t)raw_count + 1024ULL : UINT64_MAX;

    if (max_id <= direct_cap && max_id <= density_bound) {
        size_t span = (size_t)max_id + 1;
        uint32_t *lut = tc_alloc(span, sizeof(*lut));
        for (size_t i = 0; i < raw_count; ++i) {
            lut[(size_t)edges[i].u] = 1u;
            lut[(size_t)edges[i].v] = 1u;
        }
        for (size_t id = 0; id < span; ++id) {
            if (lut[id]) {
                if (n >= UINT32_MAX) { free(lut); free(cedges); tc_fail("too many vertices for 32-bit CSR"); }
                lut[id] = (uint32_t)n++;
            }
        }
        for (size_t i = 0; i < raw_count; ++i) {
            if (edges[i].u == edges[i].v) continue;
            uint32_t a = lut[(size_t)edges[i].u];
            uint32_t b = lut[(size_t)edges[i].v];
            if (a > b) { uint32_t t = a; a = b; b = t; }
            cedges[kept++] = (CompactEdge){a, b};
        }
        free(lut);
    } else {
        if (raw_count > SIZE_MAX / 2) { free(cedges); tc_fail("too many endpoints"); }
        uint64_t *ids = tc_alloc(2 * raw_count, sizeof(*ids));
        for (size_t i = 0; i < raw_count; ++i) {
            ids[2 * i] = edges[i].u;
            ids[2 * i + 1] = edges[i].v;
        }
        qsort(ids, 2 * raw_count, sizeof(*ids), compare_u64);
        for (size_t i = 0; i < 2 * raw_count; ++i) {
            if (n == 0 || ids[i] != ids[n - 1]) ids[n++] = ids[i];
        }
        if (n > UINT32_MAX) { free(ids); free(cedges); tc_fail("too many vertices for 32-bit CSR"); }
        for (size_t i = 0; i < raw_count; ++i) {
            if (edges[i].u == edges[i].v) continue;
            uint32_t a = lookup_sparse_id(ids, n, edges[i].u);
            uint32_t b = lookup_sparse_id(ids, n, edges[i].v);
            if (a > b) { uint32_t t = a; a = b; b = t; }
            cedges[kept++] = (CompactEdge){a, b};
        }
        free(ids);
    }

    *n_out = n;
    *kept_out = kept;
    return cedges;
}

/* Two-pass stable counting sort orders (u, v) pairs lexicographically in O(n + count). */
static void radix_sort_edges(CompactEdge *edges, CompactEdge *scratch,
                             uint64_t *counts, size_t n, size_t count)
{
    memset(counts, 0, (n + 1) * sizeof(*counts));
    for (size_t i = 0; i < count; ++i) ++counts[(size_t)edges[i].v + 1];
    for (size_t v = 0; v < n; ++v) counts[v + 1] += counts[v];
    for (size_t i = 0; i < count; ++i) scratch[counts[edges[i].v]++] = edges[i];

    memset(counts, 0, (n + 1) * sizeof(*counts));
    for (size_t i = 0; i < count; ++i) ++counts[(size_t)scratch[i].u + 1];
    for (size_t u = 0; u < n; ++u) counts[u + 1] += counts[u];
    for (size_t i = 0; i < count; ++i) edges[counts[scratch[i].u]++] = scratch[i];
}

Graph tc_build_graph(const Edge *edges, size_t raw_count, const char *ordering)
{
    if (raw_count == 0) {
        Graph empty = {0, 0, tc_alloc(1, sizeof(uint64_t)),
                       tc_alloc(0, sizeof(uint32_t)), tc_alloc(0, sizeof(uint32_t))};
        return empty;
    }

    size_t n = 0, kept = 0;
    CompactEdge *cedges = compact_endpoints(edges, raw_count, &n, &kept);
    if (n == SIZE_MAX) { free(cedges); tc_fail("too many vertices"); }

    if (kept == 0) {
        free(cedges);
        Graph loop_only = {n, 0, tc_alloc(n + 1, sizeof(uint64_t)),
                           tc_alloc(0, sizeof(uint32_t)), tc_alloc(n, sizeof(uint32_t))};
        return loop_only;
    }

    CompactEdge *scratch = tc_alloc(kept, sizeof(*scratch));
    uint64_t *counts = tc_alloc(n + 1, sizeof(*counts));
    radix_sort_edges(cedges, scratch, counts, n, kept);

    uint32_t *raw_degree = tc_alloc(n, sizeof(*raw_degree));
    size_t m = 0;
    for (size_t i = 0; i < kept; ++i) {
        if (m == 0 || cedges[i].u != cedges[m - 1].u || cedges[i].v != cedges[m - 1].v) {
            cedges[m++] = cedges[i];
            ++raw_degree[cedges[i].u];
            ++raw_degree[cedges[i].v];
        }
    }

    Graph g = {
        .n = n,
        .m = m,
        .offset = tc_alloc(n + 1, sizeof(uint64_t)),
        .neighbor = tc_alloc(m, sizeof(uint32_t)),
        .degree = NULL,
    };

    if (strcmp(ordering, "degree") == 0) {
        uint32_t max_deg = 0;
        for (size_t u = 0; u < n; ++u)
            if (raw_degree[u] > max_deg) max_deg = raw_degree[u];

        uint32_t *deg_head = tc_alloc((size_t)max_deg + 2, sizeof(*deg_head));
        uint32_t *rank = tc_alloc(n, sizeof(*rank));
        g.degree = tc_alloc(n, sizeof(*g.degree));

        for (size_t u = 0; u < n; ++u) ++deg_head[(size_t)raw_degree[u] + 1];
        for (size_t d = 0; d <= (size_t)max_deg; ++d) deg_head[d + 1] += deg_head[d];
        for (size_t u = 0; u < n; ++u) {
            uint32_t r = deg_head[raw_degree[u]]++;
            rank[u] = r;
            g.degree[r] = raw_degree[u];
        }
        free(deg_head);
        free(raw_degree);

        for (size_t i = 0; i < m; ++i) {
            uint32_t ru = rank[cedges[i].u], rv = rank[cedges[i].v];
            if (ru > rv) { uint32_t t = ru; ru = rv; rv = t; }
            cedges[i] = (CompactEdge){ru, rv};
        }
        free(rank);

        /* Transpose-sort oriented edges directly into sorted CSR rows in O(n + m). */
        memset(counts, 0, (n + 1) * sizeof(*counts));
        for (size_t i = 0; i < m; ++i) ++counts[(size_t)cedges[i].v + 1];
        for (size_t v = 0; v < n; ++v) counts[v + 1] += counts[v];
        for (size_t i = 0; i < m; ++i) scratch[counts[cedges[i].v]++] = cedges[i];

        for (size_t i = 0; i < m; ++i) ++g.offset[(size_t)scratch[i].u + 1];
        for (size_t u = 0; u < n; ++u) g.offset[u + 1] += g.offset[u];
        memcpy(counts, g.offset, n * sizeof(*counts));
        for (size_t i = 0; i < m; ++i) g.neighbor[counts[scratch[i].u]++] = scratch[i].v;
    } else {
        g.degree = raw_degree;
        for (size_t i = 0; i < m; ++i) {
            ++g.offset[(size_t)cedges[i].u + 1];
            g.neighbor[i] = cedges[i].v;
        }
        for (size_t u = 0; u < n; ++u) g.offset[u + 1] += g.offset[u];
    }

    free(counts);
    free(scratch);
    free(cedges);
    return g;
}

void tc_free_graph(Graph *g)
{
    free(g->offset);
    free(g->neighbor);
    free(g->degree);
    *g = (Graph){0, 0, NULL, NULL, NULL};
}
