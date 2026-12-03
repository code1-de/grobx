/* polys.c -- the test code of grobx_groebner_polys from C: the basis of
 * x0^2 - 2 and x0*x1 - 1 over Q in grevlex, printed as the canonical basis
 * text, which polys.rs compares with the text call's. Every coefficient of
 * this basis fits one limb; a wider one is a failure.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "grobx.h"

/* The monomial of `e` on `n` variables, "1" for none. */
static void print_monomial(const uint32_t *e, size_t n)
{
    bool any = false;
    for (size_t i = 0; i < n; i++) {
        if (e[i] == 0)
            continue;
        printf("%sx%zu", any ? "*" : "", i);
        if (e[i] > 1)
            printf("^%u", (unsigned)e[i]);
        any = true;
    }
    if (!any)
        printf("1");
}

static bool is_one(const uint32_t *e, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (e[i] != 0)
            return false;
    return true;
}

int main(void)
{
    const size_t ends[] = {2, 4};
    const uint32_t exponents[] = {2, 0, 0, 0, 1, 1, 0, 0};
    const int32_t sizes[] = {1, -1, 1, -1};
    const uint64_t limbs[] = {1, 2, 1, 1};
    const grobx_polys gens = {2, 2, ends, exponents, sizes, limbs, NULL, NULL};
    grobx_params params = grobx_params_new(GROBX_GREVLEX, 1, 3);
    grobx_polys_result result;
    int status = grobx_groebner_polys(&gens, 0, &params, &result);
    if (status != GROBX_OK) {
        fprintf(stderr, "polys.c: status %d: %s\n", status, result.error ? result.error : "no message");
        grobx_polys_result_free(&result);
        return 1;
    }
    const grobx_polys *b = &result.basis;
    size_t t = 0, at = 0;
    printf("[");
    for (size_t k = 0; k < b->npolys; k++) {
        if (k > 0)
            printf(",\n");
        for (bool first = true; t < b->ends[k]; t++, first = false) {
            int32_t size = b->sizes[t];
            if (size != 1 && size != -1) {
                fprintf(stderr, "polys.c: term %zu has %d limbs; this program prints one-limb coefficients alone\n",
                        t, (int)size);
                grobx_polys_result_free(&result);
                return 1;
            }
            uint64_t a = b->limbs[at++];
            if (size < 0)
                printf("-");
            else if (!first)
                printf("+");
            const uint32_t *e = b->exponents + t * b->nvars;
            if (is_one(e, b->nvars))
                printf("%llu", (unsigned long long)a);
            else if (a == 1)
                print_monomial(e, b->nvars);
            else {
                printf("%llu*", (unsigned long long)a);
                print_monomial(e, b->nvars);
            }
        }
    }
    printf("]:\n");
    grobx_polys_result_free(&result);
    return 0;
}
