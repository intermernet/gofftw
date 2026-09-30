/* bench.c is a standalone benchmark harness for FFTW3, used by the
 * benchmarks/ suite to produce numbers directly comparable to the Go
 * harness in benchmarks/go. It is deliberately structured to match
 * go/main.go step for step (same warmup/timed-loop methodology, same
 * input generation, same output format) so the two languages are
 * measured identically rather than each using its own idiom.
 *
 * Usage:
 *   bench_c -label=NAME [-warmup=N] [-mintime-ms=N] SIZE:CATEGORY ...
 *
 * Output (stdout): a "#lang=..." metadata line, a CSV header, then one
 * CSV row per size: label,size,category,plan_ns,exec_ns_per_op,iterations,mb_per_s
 */

#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void die(const char *msg, const char *arg) {
    fprintf(stderr, "bench_c: %s: %s\n", msg, arg ? arg : "");
    exit(1);
}

/* PLAN_MIN_SECONDS: see the matching comment in benchmarks/go/main.go --
 * a single timed plan creation can be small enough to be dominated by
 * timer/scheduler noise, so this times a time-boxed loop of creations as
 * one block and divides by the rep count, the same technique the timed
 * execute loop below uses. This self-scales: many reps for tiny/fast n,
 * few for huge/slow n. */
#define PLAN_MIN_SECONDS 0.005

static void run_one(const char *label, int n, const char *category, int warmup, double min_seconds) {
    fftw_complex *in = fftw_malloc(sizeof(fftw_complex) * (size_t)n);
    fftw_complex *out = fftw_malloc(sizeof(fftw_complex) * (size_t)n);
    if (!in || !out) die("allocation failed for size", category);

    for (int i = 0; i < n; i++) {
        double theta = 2.0 * M_PI * (double)i / (double)n;
        in[i][0] = sin(theta);
        in[i][1] = cos(theta);
    }

    /* FFTW_ESTIMATE: heuristic planning only, no runtime measurement.
     * This matches gofftw's design (no "wisdom"/measurement planner),
     * which is the fair baseline for this comparison -- see the
     * benchmarks/README.md caveats section. */
    fftw_plan plan = NULL;
    long plan_reps = 0;
    double plan_t0 = now_seconds();
    while (now_seconds() - plan_t0 < PLAN_MIN_SECONDS || plan_reps == 0) {
        if (plan) fftw_destroy_plan(plan);
        plan = fftw_plan_dft_1d(n, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        plan_reps++;
    }
    double plan_ns = (now_seconds() - plan_t0) * 1e9 / (double)plan_reps;

    for (int i = 0; i < warmup; i++) {
        fftw_execute(plan);
    }

    long iterations = 0;
    double start = now_seconds();
    double elapsed = 0.0;
    while (elapsed < min_seconds) {
        fftw_execute(plan);
        iterations++;
        elapsed = now_seconds() - start;
    }

    double exec_ns_per_op = (elapsed * 1e9) / (double)iterations;
    double mb_per_sec = ((double)n * 16.0 * (double)iterations) / elapsed / 1e6;

    printf("%s,%d,%s,%.0f,%.1f,%ld,%.2f\n", label, n, category, plan_ns, exec_ns_per_op, iterations, mb_per_sec);

    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);
}

int main(int argc, char **argv) {
    const char *label = "c-fftw";
    int warmup = 3;
    int min_ms = 300;
    int first_positional = argc;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-label=", 7) == 0) {
            label = argv[i] + 7;
        } else if (strncmp(argv[i], "-warmup=", 8) == 0) {
            warmup = atoi(argv[i] + 8);
        } else if (strncmp(argv[i], "-mintime-ms=", 12) == 0) {
            min_ms = atoi(argv[i] + 12);
        } else {
            first_positional = i;
            break;
        }
    }

    printf("#lang=C,fftw_version=%s\n", fftw_version);
    printf("label,size,category,plan_ns,exec_ns_per_op,iterations,mb_per_s\n");

    double min_seconds = (double)min_ms / 1000.0;

    for (int i = first_positional; i < argc; i++) {
        char *colon = strchr(argv[i], ':');
        if (!colon) die("bad size token, want N:category", argv[i]);
        *colon = '\0';
        int n = atoi(argv[i]);
        const char *category = colon + 1;
        if (n <= 0) die("bad size token", argv[i]);
        run_one(label, n, category, warmup, min_seconds);
    }

    fftw_cleanup();
    return 0;
}
