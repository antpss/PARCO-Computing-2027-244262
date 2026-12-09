#include "triangle_count.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void tc_fail(const char *message)
{
    fprintf(stderr, "error: %s\n", message);
    exit(EXIT_FAILURE);
}

void *tc_alloc(size_t count, size_t size)
{
    if (size != 0 && count > SIZE_MAX / size) tc_fail("allocation size overflow");
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) tc_fail("out of memory");
    return p;
}

int tc_parse_positive_int(const char *text, int allow_zero)
{
    if (!isdigit((unsigned char)*text)) tc_fail("expected a nonnegative integer option");
    errno = 0;
    char *end = NULL;
    long value = strtol(text, &end, 10);
    if (errno || *end || value > INT_MAX || value < (allow_zero ? 0 : 1))
        tc_fail("integer option out of range");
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

Options tc_parse_options(int argc, char **argv)
{
    Options o = {NULL, "serial", "merge", "degree", "static", 1, 0, 1, 0, 1, 0};
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (strcmp(key, "--help") == 0) { usage(argv[0]); exit(EXIT_SUCCESS); }
        if (strcmp(key, "--json") == 0) { o.json = 1; continue; }
        if (strncmp(key, "--", 2) != 0) {
            if (o.path) tc_fail("expected exactly one edge-list path");
            o.path = key;
            continue;
        }
        if (++i == argc) tc_fail("missing option value");
        const char *value = argv[i];
        if (strcmp(key, "--mode") == 0) o.mode = value;
        else if (strcmp(key, "--kernel") == 0) o.kernel = value;
        else if (strcmp(key, "--ordering") == 0) o.ordering = value;
        else if (strcmp(key, "--schedule") == 0) o.schedule = value;
        else if (strcmp(key, "--threads") == 0) o.threads = tc_parse_positive_int(value, 0);
        else if (strcmp(key, "--chunk") == 0) o.chunk = tc_parse_positive_int(value, 1);
        else if (strcmp(key, "--repeat") == 0) o.repeat = tc_parse_positive_int(value, 0);
        else if (strcmp(key, "--warmup") == 0) o.warmup = tc_parse_positive_int(value, 1);
        else if (strcmp(key, "--batch") == 0) o.batch = tc_parse_positive_int(value, 0);
        else tc_fail("unknown option");
    }
    if (!o.path) { usage(argv[0]); exit(EXIT_FAILURE); }
    if (strcmp(o.mode, "serial") && strcmp(o.mode, "omp")) tc_fail("invalid mode");
    if (strcmp(o.kernel, "merge") && strcmp(o.kernel, "binary")) tc_fail("invalid kernel");
    if (strcmp(o.ordering, "degree") && strcmp(o.ordering, "id")) tc_fail("invalid ordering");
    if (strcmp(o.schedule, "static") && strcmp(o.schedule, "dynamic") &&
        strcmp(o.schedule, "guided")) tc_fail("invalid schedule");
    if (strcmp(o.mode, "serial") == 0 && o.threads != 1)
        tc_fail("serial mode requires --threads 1");
    if (strcmp(o.schedule, "static") != 0 && o.chunk == 0) o.chunk = 1;
    return o;
}

static char *slurp_file(const char *path, size_t *length_out)
{
    FILE *file = fopen(path, "rb");
    if (!file) { perror(path); exit(EXIT_FAILURE); }

    size_t capacity = 65536;
    if (fseek(file, 0, SEEK_END) == 0) {
        long hinted = ftell(file);
        if (hinted >= 0 && (uintmax_t)hinted < SIZE_MAX - 1)
            capacity = (size_t)hinted + 1;
        if (fseek(file, 0, SEEK_SET) != 0) {
            fclose(file);
            tc_fail("could not rewind input");
        }
    }

    char *buf = malloc(capacity ? capacity : 1);
    if (!buf) { fclose(file); tc_fail("out of memory"); }

    size_t total = 0;
    while (1) {
        if (total == capacity) {
            if (capacity > SIZE_MAX / 2) { free(buf); fclose(file); tc_fail("input file too large"); }
            capacity *= 2;
            char *grown = realloc(buf, capacity);
            if (!grown) { free(buf); fclose(file); tc_fail("out of memory"); }
            buf = grown;
        }
        size_t got = fread(buf + total, 1, capacity - total, file);
        total += got;
        if (got == 0) break;
    }
    if (ferror(file) || !feof(file)) { free(buf); fclose(file); tc_fail("could not read input completely"); }
    if (fclose(file) != 0) { free(buf); tc_fail("could not close input"); }
    *length_out = total;
    return buf;
}

static int parse_u64(const char **pp, const char *end, uint64_t *out)
{
    const char *p = *pp;
    if (p >= end || *p < '0' || *p > '9') return 0;
    uint64_t val = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        uint64_t digit = (uint64_t)(*p - '0');
        if (val > (UINT64_MAX - digit) / 10) return 0;
        val = val * 10 + digit;
        ++p;
    }
    *pp = p;
    *out = val;
    return 1;
}

/* Input: two nonnegative integer IDs per line; blank and '#' comment lines allowed. */
Edge *tc_read_edges(const char *path, size_t *count_out)
{
    size_t bytes = 0;
    char *buf = slurp_file(path, &bytes);
    const char *p = buf;
    const char *const end = buf + bytes;

    size_t capacity = 1024, length = 0, line_number = 0;
    Edge *edges = tc_alloc(capacity, sizeof(*edges));

    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        const char *lend = nl ? nl : end;
        const char *next = nl ? nl + 1 : end;
        ++line_number;

        while (p < lend && isspace((unsigned char)*p)) ++p;
        if (p == lend || *p == '#') {
            p = next;
            continue;
        }
        Edge edge;
        if (!parse_u64(&p, lend, &edge.u) || p == lend || !isspace((unsigned char)*p)) {
            free(buf); free(edges);
            fprintf(stderr, "error: invalid edge at line %zu\n", line_number);
            exit(EXIT_FAILURE);
        }
        while (p < lend && isspace((unsigned char)*p)) ++p;
        if (!parse_u64(&p, lend, &edge.v)) {
            free(buf); free(edges);
            fprintf(stderr, "error: invalid edge at line %zu\n", line_number);
            exit(EXIT_FAILURE);
        }
        while (p < lend && isspace((unsigned char)*p)) ++p;
        if (p != lend && *p != '#') {
            free(buf); free(edges);
            fprintf(stderr, "error: unexpected data at line %zu\n", line_number);
            exit(EXIT_FAILURE);
        }
        if (length == capacity) {
            if (capacity > SIZE_MAX / 2 / sizeof(*edges)) {
                free(buf); free(edges);
                tc_fail("too many edges");
            }
            capacity *= 2;
            Edge *grown = realloc(edges, capacity * sizeof(*edges));
            if (!grown) { free(buf); free(edges); tc_fail("out of memory"); }
            edges = grown;
        }
        edges[length++] = edge;
        p = next;
    }

    free(buf);
    *count_out = length;
    return edges;
}

static int compare_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static size_t rank90(size_t n)
{
    return n ? n - n / 10 - 1 : 0;
}

static void print_graph_stats(const Graph *g)
{
    uint32_t *degree = tc_alloc(g->n, sizeof(*degree));
    double *ratios = tc_alloc(g->m, sizeof(*ratios));
    size_t nonempty = 0, max_forward = 0;

    for (size_t u = 0; u < g->n; ++u) {
        degree[u] = g->degree[u];
        size_t full_a = (size_t)(g->offset[u + 1] - g->offset[u]);
        if (full_a > max_forward) max_forward = full_a;
        for (uint64_t e = g->offset[u]; e < g->offset[u + 1]; ++e) {
            size_t a = (size_t)(g->offset[u + 1] - (e + 1));
            uint32_t v = g->neighbor[e];
            size_t b = (size_t)(g->offset[v + 1] - g->offset[v]);
            if (a && b)
                ratios[nonempty++] = (double)(a > b ? a : b) / (double)(a < b ? a : b);
        }
    }
    qsort(degree, g->n, sizeof(*degree), compare_u32);
    qsort(ratios, nonempty, sizeof(*ratios), compare_double);

    printf("\"graph_stats\":{\"degree_mean\":%.17g,\"degree_max\":%" PRIu32 ","
           "\"degree_p90\":%" PRIu32 ",\"forward_degree_max\":%zu,"
           "\"empty_intersections\":%zu,\"list_ratio_p90\":%.17g,\"list_ratio_max\":%.17g},",
           g->n ? 2.0 * (double)g->m / (double)g->n : 0.0,
           g->n ? degree[g->n - 1] : 0u,
           g->n ? degree[rank90(g->n)] : 0u,
           max_forward, g->m - nonempty,
           nonempty ? ratios[rank90(nonempty)] : 0.0,
           nonempty ? ratios[nonempty - 1] : 0.0);
    free(degree);
    free(ratios);
}

void tc_print_output(const Options *opt, const Graph *g, size_t input_edges,
                     uint64_t triangles, int actual_threads,
                     double read_seconds, double preprocess_seconds,
                     double *samples)
{
    if (!opt->json) {
        printf("vertices=%zu edges=%zu triangles=%" PRIu64 "\n",
               g->n, g->m, triangles);
        return;
    }

    printf("{\"vertices\":%zu,\"edges\":%zu,\"triangles\":%" PRIu64 ","
           "\"input_edges\":%zu,\"mode\":\"%s\",\"kernel\":\"%s\",\"ordering\":\"%s\","
           "\"threads\":%d,\"actual_threads\":%d,\"schedule\":\"%s\",\"chunk\":%d,"
           "\"warmup\":%d,\"repeat\":%d,\"batch\":%d,\"timer_tick_seconds\":%.17g,"
           "\"compiler\":\"%s\",\"openmp\":%d,"
           "\"read_seconds\":%.17g,\"preprocess_seconds\":%.17g,",
           g->n, g->m, triangles, input_edges, opt->mode, opt->kernel, opt->ordering,
           opt->threads, actual_threads, opt->schedule, opt->chunk,
           opt->warmup, opt->repeat, opt->batch, omp_get_wtick(),
           __VERSION__, _OPENMP, read_seconds, preprocess_seconds);

    /* Diagnostic scans execute after counting, outside every reported timer. */
    print_graph_stats(g);

    printf("\"count_seconds\":[");
    for (int i = 0; i < opt->repeat; ++i)
        printf("%s%.17g", i ? "," : "", samples[i]);

    qsort(samples, (size_t)opt->repeat, sizeof(*samples), compare_double);
    double median = samples[opt->repeat / 2];
    if (opt->repeat % 2 == 0)
        median = (median + samples[opt->repeat / 2 - 1]) / 2.0;

    printf("],\"median_seconds\":%.17g,\"p90_seconds\":%.17g}\n",
           median, samples[rank90((size_t)opt->repeat)]);
}
