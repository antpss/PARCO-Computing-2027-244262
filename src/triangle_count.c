#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t u, v; } Edge;
typedef struct {
    size_t n, m;
    size_t *offset;    /* Neighbors of u occupy [offset[u], offset[u + 1]). */
    size_t *neighbor;
    size_t *degree;    /* Degrees in the cleaned undirected graph. */
} Graph;

typedef struct {
    const char *path, *mode, *kernel, *ordering, *schedule;
    int threads, chunk, repeat, warmup, batch, json;
} Options;

static void fail(const char *message)
{
    fprintf(stderr, "error: %s\n", message);
    exit(EXIT_FAILURE);
}

static void *allocate(size_t count, size_t size)
{
    if (count > SIZE_MAX / size) fail("allocation size overflow");
    void *p = calloc(count ? count : 1, size);
    if (!p) fail("out of memory");
    return p;
}

static int compare_id(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int compare_edge(const void *a, const void *b)
{
    const Edge *x = a, *y = b;
    if (x->u != y->u) return (x->u > y->u) - (x->u < y->u);
    return (x->v > y->v) - (x->v < y->v);
}

static void skip_space(char **p)
{
    while (isspace((unsigned char)**p)) ++*p;
}

static int read_id(char **p, uint64_t *id)
{
    skip_space(p);
    if (!isdigit((unsigned char)**p)) return 0;
    errno = 0;
    char *end;
    uintmax_t value = strtoumax(*p, &end, 10);
    if (errno == ERANGE || value > UINT64_MAX) return 0;
    *id = (uint64_t)value;
    *p = end;
    return 1;
}

/* Input: two nonnegative integer IDs per line; blank/# comment lines allowed. */
static Edge *read_edges(const char *path, size_t *count)
{
    FILE *file = fopen(path, "r");
    if (!file) { perror(path); exit(EXIT_FAILURE); }
    size_t capacity = 16, length = 0, line_number = 0;
    Edge *edges = allocate(capacity, sizeof(*edges));
    char *line = NULL;
    size_t line_capacity = 0;
    while (getline(&line, &line_capacity, file) != -1) {
        ++line_number;
        char *p = line;
        skip_space(&p);
        if (*p == '\0' || *p == '#') continue;
        Edge edge;
        if (!read_id(&p, &edge.u) || !isspace((unsigned char)*p) ||
            !read_id(&p, &edge.v)) {
            fprintf(stderr, "error: invalid edge at line %zu\n", line_number);
            exit(EXIT_FAILURE);
        }
        skip_space(&p);
        if (*p != '\0' && *p != '#') {
            fprintf(stderr, "error: unexpected data at line %zu\n", line_number);
            exit(EXIT_FAILURE);
        }
        if (length == capacity) {
            if (capacity > SIZE_MAX / 2 / sizeof(*edges))
                fail("too many edges");
            capacity *= 2;
            Edge *grown = realloc(edges, capacity * sizeof(*edges));
            if (!grown) fail("out of memory");
            edges = grown;
        }
        edges[length++] = edge;
    }
    if (ferror(file) || !feof(file)) fail("could not read input completely");
    free(line);
    if (fclose(file) != 0) fail("could not close input");
    *count = length;
    return edges;
}

static size_t vertex_index(const uint64_t *ids, size_t n, uint64_t id)
{
    const uint64_t *found = bsearch(&id, ids, n, sizeof(*ids), compare_id);
    if (!found) fail("internal vertex mapping error");
    return (size_t)(found - ids);
}

static Graph build_graph(Edge *edges, size_t count, const char *ordering)
{
    /* Compact sorted IDs preserve ID order without allocating up to max ID. */
    if (count > SIZE_MAX / 2) fail("too many endpoints");
    uint64_t *ids = allocate(2 * count, sizeof(*ids));
    for (size_t i = 0; i < count; ++i) {
        ids[2*i] = edges[i].u;
        ids[2*i + 1] = edges[i].v;
    }
    qsort(ids, 2 * count, sizeof(*ids), compare_id);
    size_t n = 0;
    for (size_t i = 0; i < 2 * count; ++i)
        if (n == 0 || ids[i] != ids[n - 1]) ids[n++] = ids[i];

    /* Canonicalize every undirected edge as (smaller ID, larger ID). */
    size_t kept = 0;
    for (size_t i = 0; i < count; ++i) {
        Edge e = edges[i];
        if (e.u == e.v) continue;
        if (e.u > e.v) { uint64_t tmp = e.u; e.u = e.v; e.v = tmp; }
        edges[kept++] = e;
    }
    qsort(edges, kept, sizeof(*edges), compare_edge);
    size_t m = 0;
    for (size_t i = 0; i < kept; ++i)
        if (m == 0 || compare_edge(&edges[i], &edges[m - 1]) != 0)
            edges[m++] = edges[i];

    if (n == SIZE_MAX) fail("too many vertices");
    Graph g = {n, m, allocate(n + 1, sizeof(size_t)),
                       allocate(m, sizeof(size_t)), allocate(n, sizeof(size_t))};
    /* Degree ordering must use degrees AFTER deduplication and loop removal. */
    for (size_t i = 0; i < m; ++i) {
        size_t u = vertex_index(ids, n, edges[i].u);
        size_t v = vertex_index(ids, n, edges[i].v);
        edges[i] = (Edge){u, v};
        ++g.degree[u];
        ++g.degree[v];
    }
    if (strcmp(ordering, "degree") == 0) {
        for (size_t i = 0; i < m; ++i) {
            size_t u = (size_t)edges[i].u, v = (size_t)edges[i].v;
            if (g.degree[u] > g.degree[v] ||
                (g.degree[u] == g.degree[v] && u > v))
                edges[i] = (Edge){v, u};
        }
    }
    /* Sorting by compact ID gives both kernels the SAME ascending list order,
       even when edge orientation follows (degree, ID). */
    qsort(edges, m, sizeof(*edges), compare_edge);
    for (size_t i = 0; i < m; ++i) {
        ++g.offset[(size_t)edges[i].u + 1];
        g.neighbor[i] = (size_t)edges[i].v;
    }
    for (size_t u = 0; u < n; ++u) g.offset[u + 1] += g.offset[u];
    free(ids);
    return g;
}

static uint64_t intersect_merge(const Graph *g, size_t u, size_t v)
{
    uint64_t matches = 0;
    size_t i = g->offset[u], j = g->offset[v];
    while (i < g->offset[u + 1] && j < g->offset[v + 1]) {
        if (g->neighbor[i] < g->neighbor[j]) ++i;
        else if (g->neighbor[j] < g->neighbor[i]) ++j;
        else { ++matches; ++i; ++j; }
    }
    return matches;
}

static uint64_t intersect_binary(const Graph *g, size_t u, size_t v)
{
    if (g->offset[u + 1] - g->offset[u] > g->offset[v + 1] - g->offset[v]) {
        size_t tmp = u; u = v; v = tmp;
    }
    uint64_t matches = 0;
    for (size_t i = g->offset[u]; i < g->offset[u + 1]; ++i) {
        size_t lo = g->offset[v], hi = g->offset[v + 1];
        size_t key = g->neighbor[i];
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (g->neighbor[mid] < key) lo = mid + 1;
            else hi = mid;
        }
        if (lo < g->offset[v + 1] && g->neighbor[lo] == key) ++matches;
    }
    return matches;
}

static uint64_t count_vertex(const Graph *g, size_t u, int use_binary)
{
    uint64_t triangles = 0;
    for (size_t e = g->offset[u]; e < g->offset[u + 1]; ++e) {
        size_t v = g->neighbor[e];
        if (use_binary) triangles += intersect_binary(g, u, v);
        else triangles += intersect_merge(g, u, v);
    }
    return triangles;
}

/* As in the lab counters, the exact total must fit in the counter type. */
static uint64_t count_serial(const Graph *g, int use_binary)
{
    uint64_t triangles = 0;
    for (size_t u = 0; u < g->n; ++u)
        triangles += count_vertex(g, u, use_binary);
    return triangles;
}

static uint64_t count_parallel(const Graph *g, int use_binary, int *actual_threads)
{
    uint64_t triangles = 0;
    #pragma omp parallel default(none) shared(g, use_binary, actual_threads) \
        reduction(+:triangles)
    {
        #pragma omp single
        *actual_threads = omp_get_num_threads();
        #pragma omp for schedule(runtime)
        for (size_t u = 0; u < g->n; ++u)
            triangles += count_vertex(g, u, use_binary);
    }
    return triangles;
}

static int positive_int(const char *text, int allow_zero)
{
    if (!isdigit((unsigned char)*text)) fail("expected a nonnegative integer option");
    errno = 0;
    char *end;
    long value = strtol(text, &end, 10);
    if (errno || *end || value > INT_MAX || value < (allow_zero ? 0 : 1))
        fail("integer option out of range");
    return (int)value;
}

static void usage(const char *program)
{
    printf("usage: %s EDGE_LIST [options]\n"
           "  --mode serial|omp          default serial\n"
           "  --kernel merge|binary      default merge\n"
           "  --ordering degree|id       default degree\n"
           "  --threads P                default 1; serial requires 1\n"
           "  --schedule static|dynamic|guided  default static\n"
           "  --chunk N                  static: 0 means default blocks; otherwise >=1\n"
           "  --repeat N                 measured calls, default 1\n"
           "  --warmup N                 untimed calls, default 0\n"
           "  --batch N                  counting calls per timing sample, default 1\n"
           "  --json                     samples, statistics and configuration\n", program);
}

static Options parse_options(int argc, char **argv)
{
    Options o = {NULL, "serial", "merge", "degree", "static", 1, 0, 1, 0, 1, 0};
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (strcmp(key, "--help") == 0) { usage(argv[0]); exit(EXIT_SUCCESS); }
        if (strcmp(key, "--json") == 0) { o.json = 1; continue; }
        if (strncmp(key, "--", 2) != 0) {
            if (o.path) fail("expected exactly one edge-list path");
            o.path = key;
            continue;
        }
        if (++i == argc) fail("missing option value");
        const char *value = argv[i];
        if (strcmp(key, "--mode") == 0) o.mode = value;
        else if (strcmp(key, "--kernel") == 0) o.kernel = value;
        else if (strcmp(key, "--ordering") == 0) o.ordering = value;
        else if (strcmp(key, "--schedule") == 0) o.schedule = value;
        else if (strcmp(key, "--threads") == 0) o.threads = positive_int(value, 0);
        else if (strcmp(key, "--chunk") == 0) o.chunk = positive_int(value, 1);
        else if (strcmp(key, "--repeat") == 0) o.repeat = positive_int(value, 0);
        else if (strcmp(key, "--warmup") == 0) o.warmup = positive_int(value, 1);
        else if (strcmp(key, "--batch") == 0) o.batch = positive_int(value, 0);
        else fail("unknown option");
    }
    if (!o.path) { usage(argv[0]); exit(EXIT_FAILURE); }
    if (strcmp(o.mode, "serial") && strcmp(o.mode, "omp")) fail("invalid mode");
    if (strcmp(o.kernel, "merge") && strcmp(o.kernel, "binary")) fail("invalid kernel");
    if (strcmp(o.ordering, "degree") && strcmp(o.ordering, "id")) fail("invalid ordering");
    if (strcmp(o.schedule, "static") && strcmp(o.schedule, "dynamic") &&
        strcmp(o.schedule, "guided")) fail("invalid schedule");
    if (strcmp(o.mode, "serial") == 0 && o.threads != 1)
        fail("serial mode requires --threads 1");
    if (strcmp(o.schedule, "static") != 0 && o.chunk == 0) o.chunk = 1;
    return o;
}

static int compare_size(const void *a, const void *b)
{
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Nearest-rank p90; median averages the two middle samples for even N. */
static size_t rank90(size_t n) { return n ? n - n / 10 - 1 : 0; }

static void print_graph_stats(const Graph *g)
{
    size_t *degree = allocate(g->n, sizeof(*degree));
    double *ratios = allocate(g->m, sizeof(*ratios));
    size_t nonempty = 0, max_forward = 0;
    for (size_t u = 0; u < g->n; ++u) {
        degree[u] = g->degree[u];
        size_t a = g->offset[u + 1] - g->offset[u];
        if (a > max_forward) max_forward = a;
        for (size_t e = g->offset[u]; e < g->offset[u + 1]; ++e) {
            size_t v = g->neighbor[e];
            size_t b = g->offset[v + 1] - g->offset[v];
            if (a && b) ratios[nonempty++] = (double)(a > b ? a : b) / (a < b ? a : b);
        }
    }
    qsort(degree, g->n, sizeof(*degree), compare_size);
    qsort(ratios, nonempty, sizeof(*ratios), compare_double);
    printf("\"graph_stats\":{\"degree_mean\":%.17g,\"degree_max\":%zu,"
           "\"degree_p90\":%zu,\"forward_degree_max\":%zu,"
           "\"empty_intersections\":%zu,\"list_ratio_p90\":%.17g,\"list_ratio_max\":%.17g},",
           g->n ? 2.0 * g->m / g->n : 0.0,
           g->n ? degree[g->n - 1] : 0, g->n ? degree[rank90(g->n)] : 0,
           max_forward, g->m - nonempty,
           nonempty ? ratios[rank90(nonempty)] : 0.0,
           nonempty ? ratios[nonempty - 1] : 0.0);
    free(degree); free(ratios);
}

int main(int argc, char **argv)
{
    Options o = parse_options(argc, argv);
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    omp_sched_t schedule = strcmp(o.schedule, "static") == 0 ? omp_sched_static :
                          strcmp(o.schedule, "dynamic") == 0 ? omp_sched_dynamic : omp_sched_guided;
    omp_set_schedule(schedule, o.chunk);
    int use_binary = strcmp(o.kernel, "binary") == 0;
    int parallel = strcmp(o.mode, "omp") == 0, actual_threads = 1;
    size_t count;
    double start = omp_get_wtime();
    Edge *edges = read_edges(o.path, &count);
    double read_seconds = omp_get_wtime() - start;
    start = omp_get_wtime();
    Graph graph = build_graph(edges, count, o.ordering);
    free(edges);
    double preprocess_seconds = omp_get_wtime() - start;
    double *samples = allocate((size_t)o.repeat, sizeof(*samples));
    uint64_t *batch_counts = allocate((size_t)o.batch, sizeof(*batch_counts));
    uint64_t triangles = 0;
    int have_result = 0;
    /* Use separate loops to avoid warmup + repeat integer overflow. */
    for (int phase = 0; phase < 2; ++phase) {
        int repetitions = phase ? o.repeat : o.warmup;
        for (int rep = 0; rep < repetitions; ++rep) {
            start = omp_get_wtime();
            for (int call = 0; call < o.batch; ++call)
                batch_counts[call] = parallel ? count_parallel(&graph, use_binary, &actual_threads) :
                                               count_serial(&graph, use_binary);
            double elapsed = omp_get_wtime() - start;
            if (parallel && actual_threads != o.threads) fail("actual OpenMP team differs from requested threads");
            for (int call = 0; call < o.batch; ++call) {
                if (have_result && triangles != batch_counts[call]) fail("count changed between repetitions");
                triangles = batch_counts[call];
                have_result = 1;
            }
            if (phase) samples[rep] = elapsed / o.batch;
        }
    }
    if (!o.json) {
        printf("vertices=%zu edges=%zu triangles=%" PRIu64 "\n",
               graph.n, graph.m, triangles);
    } else {
        printf("{\"vertices\":%zu,\"edges\":%zu,\"triangles\":%" PRIu64 ","
               "\"input_edges\":%zu,\"mode\":\"%s\",\"kernel\":\"%s\",\"ordering\":\"%s\","
               "\"threads\":%d,\"actual_threads\":%d,\"schedule\":\"%s\",\"chunk\":%d,"
               "\"warmup\":%d,\"repeat\":%d,\"batch\":%d,\"timer_tick_seconds\":%.17g,"
               "\"compiler\":\"%s\",\"openmp\":%d,"
               "\"read_seconds\":%.17g,\"preprocess_seconds\":%.17g,",
               graph.n, graph.m, triangles, count, o.mode, o.kernel, o.ordering,
               o.threads, actual_threads, o.schedule, o.chunk, o.warmup, o.repeat, o.batch, omp_get_wtick(),
               __VERSION__, _OPENMP, read_seconds, preprocess_seconds);
        /* Diagnostic scans are AFTER counting and outside every reported timer. */
        print_graph_stats(&graph);
        printf("\"count_seconds\":[");
        for (int i = 0; i < o.repeat; ++i) printf("%s%.17g", i ? "," : "", samples[i]);
        qsort(samples, (size_t)o.repeat, sizeof(*samples), compare_double);
        double median = samples[o.repeat / 2];
        if (o.repeat % 2 == 0) median = (median + samples[o.repeat / 2 - 1]) / 2;
        printf("],\"median_seconds\":%.17g,\"p90_seconds\":%.17g}\n",
               median, samples[rank90((size_t)o.repeat)]);
    }
    free(samples);
    free(batch_counts);
    free(graph.offset);
    free(graph.neighbor);
    free(graph.degree);
    return EXIT_SUCCESS;
}
