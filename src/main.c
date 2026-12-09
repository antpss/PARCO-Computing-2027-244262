#include "triangle_count.h"

#include <omp.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    Options opt = tc_parse_options(argc, argv);
    omp_set_dynamic(0);
    omp_set_num_threads(opt.threads);
    omp_sched_t schedule = strcmp(opt.schedule, "static") == 0 ? omp_sched_static :
                           strcmp(opt.schedule, "dynamic") == 0 ? omp_sched_dynamic :
                                                                  omp_sched_guided;
    omp_set_schedule(schedule, opt.chunk);

    int use_binary = strcmp(opt.kernel, "binary") == 0;
    int parallel = strcmp(opt.mode, "omp") == 0;
    int actual_threads = 1;

    size_t raw_count = 0;
    double start = omp_get_wtime();
    Edge *edges = tc_read_edges(opt.path, &raw_count);
    double read_seconds = omp_get_wtime() - start;

    start = omp_get_wtime();
    Graph graph = tc_build_graph(edges, raw_count, opt.ordering);
    free(edges);
    double preprocess_seconds = omp_get_wtime() - start;

    double *samples = tc_alloc((size_t)opt.repeat, sizeof(*samples));
    uint64_t *batch_counts = tc_alloc((size_t)opt.batch, sizeof(*batch_counts));
    uint64_t triangles = 0;
    int have_result = 0;

    /* Separate warm-up and timed phases to avoid warmup + repeat overflow. */
    for (int phase = 0; phase < 2; ++phase) {
        int repetitions = phase ? opt.repeat : opt.warmup;
        for (int rep = 0; rep < repetitions; ++rep) {
            start = omp_get_wtime();
            for (int call = 0; call < opt.batch; ++call) {
                batch_counts[call] = parallel
                    ? tc_count_parallel(&graph, use_binary, &actual_threads)
                    : tc_count_serial(&graph, use_binary);
            }
            double elapsed = omp_get_wtime() - start;
            if (parallel && actual_threads != opt.threads)
                tc_fail("actual OpenMP team differs from requested threads");
            for (int call = 0; call < opt.batch; ++call) {
                if (have_result && triangles != batch_counts[call])
                    tc_fail("count changed between repetitions");
                triangles = batch_counts[call];
                have_result = 1;
            }
            if (phase) samples[rep] = elapsed / opt.batch;
        }
    }

    tc_print_output(&opt, &graph, raw_count, triangles, actual_threads,
                    read_seconds, preprocess_seconds, samples);

    free(samples);
    free(batch_counts);
    tc_free_graph(&graph);
    return EXIT_SUCCESS;
}
