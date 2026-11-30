/* c-interface's test code: what the C interface refuses, and its small
 * functions. Each case is a line on standard output: its name, the status,
 * and the error's message or `-`; the digests, the flags, and the fields of
 * grobx_params_new's result print their values instead.
 */
#include <stdio.h>
#include <string.h>

#include "grobx.h"

static const char *TINY = "x,y\n7\nx^2+y,\nx*y-1\n";

/* Calls grobx_groebner, prints the case, and frees the result. */
static void call(const char *name, const char *text, const grobx_params *p) {
    grobx_result r;
    int status = grobx_groebner(text, p, &r);
    printf("%s %d %s\n", name, status, r.error ? r.error : "-");
    grobx_result_free(&r);
}

int main(void) {
    grobx_params p = grobx_params_new(GROBX_GREVLEX, 1, 1);
    call("null-text", NULL, &p);
    call("null-params", TINY, NULL);
    printf("null-result %d -\n", grobx_groebner(TINY, &p, NULL));
    grobx_params q = p;
    q.order = 4;
    call("order-4", TINY, &q);
    q.order = GROBX_BLOCK;
    q.nblocks = 1;
    call("null-blocks", TINY, &q);
    q.nblocks = 0;
    call("block-none", TINY, &q);
    static const size_t zero[] = {0};
    q.blocks = zero;
    q.nblocks = 1;
    call("block-0", TINY, &q);
    call("text-not-utf8", "\xff\xfe", &p);
    call("empty-text", "", &p);
    q = p;
    q.checker = 3;
    call("checker-3", TINY, &q);
    q.checker = GROBX_CHECKER_ON;
    q.error = 1.0;
    call("error-1", TINY, &q);
    q = p;
    q.flags = GROBX_EXACT_REDUCTION | (UINT64_C(1) << 63);
    grobx_result f;
    int flagged = grobx_groebner(TINY, &q, &f);
    printf("flags-unknown %d %llu %d %s\n", flagged, (unsigned long long)f.flags, f.basis == NULL,
           f.error ? f.error : "-");
    grobx_result_free(&f);

    grobx_cancel_set(NULL);
    grobx_cancel_free(NULL);
    printf("cancel-null %d\n", grobx_cancel_is_set(NULL));
    grobx_cancel *c = grobx_cancel_new();
    int before = grobx_cancel_is_set(c);
    grobx_cancel_set(c);
    printf("cancel %d %d\n", before, grobx_cancel_is_set(c));
    grobx_cancel_free(c);

    grobx_params n = grobx_params_new(GROBX_LEX, 7, 11);
    printf("params %u %d %zu %zu %llu %llu %d %llu %u %g %llu\n", n.order, n.blocks == NULL, n.nblocks,
           n.threads, (unsigned long long)n.seed, (unsigned long long)n.deadline, n.cancel == NULL,
           (unsigned long long)n.memory, n.checker, n.error, (unsigned long long)n.flags);
    grobx_params d = grobx_params_default();
    grobx_params e = grobx_params_default();
    printf("default %u %d %zu %zu %d %llu %d %llu %u %g %llu\n", d.order, d.blocks == NULL, d.nblocks,
           d.threads, d.seed != e.seed, (unsigned long long)d.deadline, d.cancel == NULL,
           (unsigned long long)d.memory, d.checker, d.error, (unsigned long long)d.flags);
    return 0;
}
