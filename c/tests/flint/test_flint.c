/* test_flint.c -- grobx_flint.h against grobx_groebner on the instance text.
 *
 * Each basis grobx_nmod_mpoly_groebner and grobx_fmpq_mpoly_groebner return
 * must be the basis grobx_groebner computes from the instance text of the
 * same polynomials, as FLINT writes it, parsed back by FLINT and made monic,
 * and FLINT must hold every polynomial written in canonical form. The make
 * file of this directory builds it against the system's FLINT and the tree's
 * libgrobxc, and runs it. It exits non-zero on any disagreement.
 */
#include "grobx_flint.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The variables of every context of the test. */
#define NVARS 4

static int g_failures = 0;

static const char *g_vars[NVARS] = {"x0", "x1", "x2", "x3"};

static void fail(const char *what, const char *why)
{
    fprintf(stderr, "test_flint: %s: %s\n", what, why);
    g_failures++;
}

/* grobx.h's order of FLINT's ordering_t. */
static uint32_t order_of(ordering_t ord)
{
    switch (ord) {
    case ORD_LEX:
        return GROBX_LEX;
    case ORD_DEGLEX:
        return GROBX_DEGLEX;
    case ORD_DEGREVLEX:
        return GROBX_GREVLEX;
    }
    fprintf(stderr, "test_flint: FLINT's ordering %d, which the test does not know\n", (int)ord);
    abort();
}

/* Appends `s` to the text at *text of *len bytes, grown by realloc. */
static void append(char **text, size_t *len, const char *s)
{
    size_t n = strlen(s);
    char *grown = realloc(*text, *len + n + 1);
    if (grown == NULL) {
        fprintf(stderr, "test_flint: no memory for a text of %zu bytes\n", *len + n + 1);
        abort();
    }
    memcpy(grown + *len, s, n + 1);
    *text = grown;
    *len += n;
}

/* The first line of an instance text and its characteristic `p`. */
static char *header(const char *p)
{
    char *text = NULL;
    size_t len = 0;
    for (size_t i = 0; i < NVARS; i++) {
        append(&text, &len, g_vars[i]);
        append(&text, &len, i + 1 < NVARS ? "," : "\n");
    }
    append(&text, &len, p);
    append(&text, &len, "\n");
    return text;
}

/* The basis text's elements, cut out of `basis`, which they overwrite:
 * *count of them in a vector the caller frees. */
static char **elements(char *basis, size_t *count)
{
    size_t len = strlen(basis);
    if (len < 4 || basis[0] != '[' || strcmp(basis + len - 3, "]:\n") != 0) {
        fprintf(stderr, "test_flint: a basis text that is no bracketed list: %s\n", basis);
        abort();
    }
    basis[len - 3] = '\0';
    char *body = basis + 1;
    *count = 0;
    char **out = NULL;
    if (*body == '\0')
        return out;
    for (char *at = body;;) {
        char **grown = realloc(out, (*count + 1) * sizeof *out);
        if (grown == NULL) {
            fprintf(stderr, "test_flint: no memory for %zu elements\n", *count + 1);
            abort();
        }
        out = grown;
        out[(*count)++] = at;
        char *next = strstr(at, ",\n");
        if (next == NULL)
            break;
        *next = '\0';
        at = next + 2;
    }
    return out;
}

static grobx_params params_of(uint32_t order)
{
    grobx_params params = grobx_params_new(order, 1, 7);
    return params;
}

/* Where the nmod_mpoly basis of gens[0..n) is not their text's. */
static void check_nmod(const char *what, const nmod_mpoly_struct *const *gens, size_t n, const nmod_mpoly_ctx_t ctx)
{
    char p[24];
    snprintf(p, sizeof p, "%llu", (unsigned long long)nmod_mpoly_ctx_modulus(ctx));
    char *text = header(p);
    size_t len = strlen(text);
    for (size_t i = 0; i < n; i++) {
        char *s = nmod_mpoly_get_str_pretty(gens[i], g_vars, ctx);
        append(&text, &len, s);
        append(&text, &len, i + 1 < n ? ",\n" : "\n");
        flint_free(s);
    }
    grobx_params params = params_of(order_of(nmod_mpoly_ctx_ord(ctx)));
    grobx_result want;
    if (grobx_groebner(text, &params, &want) != GROBX_OK || want.basis == NULL) {
        fail(what, want.error != NULL ? want.error : "the text's call returned no basis");
        grobx_result_free(&want);
        free(text);
        return;
    }
    nmod_mpoly_struct *basis;
    size_t count;
    grobx_flint_result result;
    int status = grobx_nmod_mpoly_groebner(&basis, &count, NULL, gens, n, ctx, &params, &result);
    size_t expected;
    char **texts = elements(want.basis, &expected);
    if (status != GROBX_OK) {
        fail(what, result.error != NULL ? result.error : "the FLINT call failed");
    } else if (count != expected) {
        fail(what, "the FLINT call's basis holds another count of elements than the text's");
    } else {
        nmod_mpoly_t parsed;
        nmod_mpoly_init(parsed, ctx);
        for (size_t i = 0; i < count; i++) {
            if (!nmod_mpoly_is_canonical(basis + i, ctx))
                fail(what, "an element the FLINT call wrote is not canonical");
            if (nmod_mpoly_set_str_pretty(parsed, texts[i], g_vars, ctx) != 0) {
                fail(what, "FLINT does not parse an element of the basis text");
                continue;
            }
            nmod_mpoly_make_monic(parsed, parsed, ctx);
            if (!nmod_mpoly_equal(parsed, basis + i, ctx))
                fail(what, "an element differs from the text's");
        }
        nmod_mpoly_clear(parsed, ctx);
    }
    for (size_t i = 0; i < count; i++)
        nmod_mpoly_clear(basis + i, ctx);
    flint_free(basis);
    free(texts);
    grobx_flint_result_free(&result);
    grobx_result_free(&want);
    free(text);
}

/* Where the fmpq_mpoly basis of gens[0..n) is not their text's. */
static void check_fmpq(const char *what, const fmpq_mpoly_struct *const *gens, size_t n, const fmpq_mpoly_ctx_t ctx)
{
    char *text = header("0");
    size_t len = strlen(text);
    for (size_t i = 0; i < n; i++) {
        char *s = fmpq_mpoly_get_str_pretty(gens[i], g_vars, ctx);
        append(&text, &len, s);
        append(&text, &len, i + 1 < n ? ",\n" : "\n");
        flint_free(s);
    }
    grobx_params params = params_of(order_of(fmpq_mpoly_ctx_ord(ctx)));
    grobx_result want;
    if (grobx_groebner(text, &params, &want) != GROBX_OK || want.basis == NULL) {
        fail(what, want.error != NULL ? want.error : "the text's call returned no basis");
        grobx_result_free(&want);
        free(text);
        return;
    }
    fmpq_mpoly_struct *basis;
    size_t count;
    grobx_flint_result result;
    int status = grobx_fmpq_mpoly_groebner(&basis, &count, NULL, gens, n, ctx, &params, &result);
    size_t expected;
    char **texts = elements(want.basis, &expected);
    if (status != GROBX_OK) {
        fail(what, result.error != NULL ? result.error : "the FLINT call failed");
    } else if (count != expected) {
        fail(what, "the FLINT call's basis holds another count of elements than the text's");
    } else {
        fmpq_mpoly_t parsed;
        fmpq_mpoly_init(parsed, ctx);
        for (size_t i = 0; i < count; i++) {
            if (!fmpq_mpoly_is_canonical(basis + i, ctx))
                fail(what, "an element the FLINT call wrote is not canonical");
            if (fmpq_mpoly_set_str_pretty(parsed, texts[i], g_vars, ctx) != 0) {
                fail(what, "FLINT does not parse an element of the basis text");
                continue;
            }
            fmpq_mpoly_make_monic(parsed, parsed, ctx);
            if (!fmpq_mpoly_equal(parsed, basis + i, ctx))
                fail(what, "an element differs from the text's");
        }
        fmpq_mpoly_clear(parsed, ctx);
    }
    for (size_t i = 0; i < count; i++)
        fmpq_mpoly_clear(basis + i, ctx);
    flint_free(basis);
    free(texts);
    grobx_flint_result_free(&result);
    grobx_result_free(&want);
    free(text);
}

/* The cyclic system of NVARS variables, the generators' texts in FLINT's
 * spelling. */
static const char *const g_cyclic[NVARS] = {
    "x0 + x1 + x2 + x3",
    "x0*x1 + x1*x2 + x2*x3 + x3*x0",
    "x0*x1*x2 + x1*x2*x3 + x2*x3*x0 + x3*x0*x1",
    "x0*x1*x2*x3 - 1",
};

/* A system over Q with coefficients past a limb and fractions. */
static const char *const g_rational[3] = {
    "1361129467683753853853498429727072845831/717897987691852588770249*x0^2 - x1 + 1/7",
    "x1^2*x2 - 1361129467683753853853498429727072845831/717897987691852588770249*x0 + x3",
    "x2^3 + 5/3*x0 - x3^2",
};

/* A system over GF(p) of no special shape. */
static const char *const g_plain[3] = {
    "x0^2*x1 - 3*x2",
    "x1^3 - x0*x3 + 5",
    "x2*x3 - x0 + 1",
};

static void parse_nmod(nmod_mpoly_struct *out, const char *const *texts, size_t n, const nmod_mpoly_ctx_t ctx)
{
    for (size_t i = 0; i < n; i++) {
        nmod_mpoly_init(out + i, ctx);
        if (nmod_mpoly_set_str_pretty(out + i, texts[i], g_vars, ctx) != 0) {
            fprintf(stderr, "test_flint: FLINT does not parse the generator %s\n", texts[i]);
            abort();
        }
    }
}

static void parse_fmpq(fmpq_mpoly_struct *out, const char *const *texts, size_t n, const fmpq_mpoly_ctx_t ctx)
{
    for (size_t i = 0; i < n; i++) {
        fmpq_mpoly_init(out + i, ctx);
        if (fmpq_mpoly_set_str_pretty(out + i, texts[i], g_vars, ctx) != 0) {
            fprintf(stderr, "test_flint: FLINT does not parse the generator %s\n", texts[i]);
            abort();
        }
    }
}

/* Where the cofactors grobx_nmod_mpoly_groebner returns for `gens` do not give their basis: each element
 * g_i the sum over j of c_ij * f_j, a row per element and a column per generator, summed by FLINT's own
 * arithmetic. */
static void cofactors_nmod(const char *what, const nmod_mpoly_struct *const *gens, size_t n,
                           const nmod_mpoly_ctx_t ctx)
{
    grobx_params params = grobx_params_new(GROBX_GREVLEX, 1, 1);
    params.flags |= GROBX_COFACTORS;
    grobx_flint_result result;
    nmod_mpoly_struct *basis, *cofactors;
    size_t rows;
    int status = grobx_nmod_mpoly_groebner(&basis, &rows, &cofactors, gens, n, ctx, &params, &result);
    if (status != GROBX_OK || cofactors == NULL) {
        fail(what, "no cofactors");
        grobx_flint_result_free(&result);
        return;
    }
    nmod_mpoly_t t, sum;
    nmod_mpoly_init(t, ctx);
    nmod_mpoly_init(sum, ctx);
    for (size_t i = 0; i < rows; i++) {
        nmod_mpoly_zero(sum, ctx);
        for (size_t j = 0; j < n; j++) {
            nmod_mpoly_mul(t, cofactors + i * n + j, gens[j], ctx);
            nmod_mpoly_add(sum, sum, t, ctx);
        }
        if (!nmod_mpoly_equal(sum, basis + i, ctx))
            fail(what, "the cofactors do not give an element");
    }
    nmod_mpoly_clear(t, ctx);
    nmod_mpoly_clear(sum, ctx);
    for (size_t k = 0; k < rows * n; k++)
        nmod_mpoly_clear(cofactors + k, ctx);
    for (size_t k = 0; k < rows; k++)
        nmod_mpoly_clear(basis + k, ctx);
    flint_free(cofactors);
    flint_free(basis);
    grobx_flint_result_free(&result);
}

/* As cofactors_nmod, over Q: the cofactors of the generators as given, in the monic elements, each
 * canonical. */
static void cofactors_fmpq(const char *what, const fmpq_mpoly_struct *const *gens, size_t n,
                           const fmpq_mpoly_ctx_t ctx)
{
    grobx_params params = grobx_params_new(GROBX_GREVLEX, 1, 1);
    params.flags |= GROBX_COFACTORS;
    grobx_flint_result result;
    fmpq_mpoly_struct *basis, *cofactors;
    size_t rows;
    int status = grobx_fmpq_mpoly_groebner(&basis, &rows, &cofactors, gens, n, ctx, &params, &result);
    if (status != GROBX_OK || cofactors == NULL) {
        fail(what, "no cofactors");
        grobx_flint_result_free(&result);
        return;
    }
    fmpq_mpoly_t t, sum;
    fmpq_mpoly_init(t, ctx);
    fmpq_mpoly_init(sum, ctx);
    for (size_t i = 0; i < rows; i++) {
        fmpq_mpoly_zero(sum, ctx);
        for (size_t j = 0; j < n; j++) {
            if (!fmpq_mpoly_is_canonical(cofactors + i * n + j, ctx))
                fail(what, "a cofactor not canonical");
            fmpq_mpoly_mul(t, cofactors + i * n + j, gens[j], ctx);
            fmpq_mpoly_add(sum, sum, t, ctx);
        }
        if (!fmpq_mpoly_equal(sum, basis + i, ctx))
            fail(what, "the cofactors do not give an element");
    }
    fmpq_mpoly_clear(t, ctx);
    fmpq_mpoly_clear(sum, ctx);
    for (size_t k = 0; k < rows * n; k++)
        fmpq_mpoly_clear(cofactors + k, ctx);
    for (size_t k = 0; k < rows; k++)
        fmpq_mpoly_clear(basis + k, ctx);
    flint_free(cofactors);
    flint_free(basis);
    grobx_flint_result_free(&result);
}

static void bases(void)
{
    const ordering_t ords[3] = {ORD_DEGREVLEX, ORD_DEGLEX, ORD_LEX};
    /* 2^64 - 59 is the largest prime below 2^64, 2^61 - 1 one past 2^31. */
    const ulong primes[4] = {2, 65521, (UWORD(1) << 61) - 1, UWORD(18446744073709551557)};
    for (size_t o = 0; o < 3; o++) {
        for (size_t k = 0; k < 4; k++) {
            nmod_mpoly_ctx_t ctx;
            nmod_mpoly_ctx_init(ctx, NVARS, ords[o], primes[k]);
            nmod_mpoly_struct cyclic[NVARS], plain[3], zero[1];
            parse_nmod(cyclic, g_cyclic, NVARS, ctx);
            parse_nmod(plain, g_plain, 3, ctx);
            nmod_mpoly_init(zero, ctx);
            const nmod_mpoly_struct *c[NVARS] = {cyclic, cyclic + 1, cyclic + 2, cyclic + 3};
            const nmod_mpoly_struct *s[3] = {plain, plain + 1, plain + 2};
            const nmod_mpoly_struct *z[1] = {zero};
            check_nmod("cyclic-4 over GF(p)", c, NVARS, ctx);
            check_nmod("a system over GF(p)", s, 3, ctx);
            check_nmod("the zero ideal over GF(p)", z, 1, ctx);
            if (ords[o] == ORD_DEGREVLEX) {
                cofactors_nmod("cyclic-4's cofactors over GF(p)", c, NVARS, ctx);
                cofactors_nmod("a system's cofactors over GF(p)", s, 3, ctx);
            }
            for (size_t i = 0; i < NVARS; i++)
                nmod_mpoly_clear(cyclic + i, ctx);
            for (size_t i = 0; i < 3; i++)
                nmod_mpoly_clear(plain + i, ctx);
            nmod_mpoly_clear(zero, ctx);
            nmod_mpoly_ctx_clear(ctx);
        }
        fmpq_mpoly_ctx_t ctx;
        fmpq_mpoly_ctx_init(ctx, NVARS, ords[o]);
        fmpq_mpoly_struct cyclic[NVARS], rational[3];
        parse_fmpq(cyclic, g_cyclic, NVARS, ctx);
        parse_fmpq(rational, g_rational, 3, ctx);
        const fmpq_mpoly_struct *c[NVARS] = {cyclic, cyclic + 1, cyclic + 2, cyclic + 3};
        const fmpq_mpoly_struct *r[3] = {rational, rational + 1, rational + 2};
        check_fmpq("cyclic-4 over Q", c, NVARS, ctx);
        check_fmpq("a system over Q", r, 3, ctx);
        if (ords[o] == ORD_DEGREVLEX) {
            cofactors_fmpq("cyclic-4's cofactors over Q", c, NVARS, ctx);
            cofactors_fmpq("a system's cofactors over Q", r, 3, ctx);
        }
        for (size_t i = 0; i < NVARS; i++)
            fmpq_mpoly_clear(cyclic + i, ctx);
        for (size_t i = 0; i < 3; i++)
            fmpq_mpoly_clear(rational + i, ctx);
        fmpq_mpoly_ctx_clear(ctx);
    }
}

static void expect(const char *what, int got, int want, grobx_flint_result *result)
{
    if (got != want) {
        char why[160];
        snprintf(why, sizeof why, "status %d, not %d: %s", got, want,
                 result->error != NULL ? result->error : "no message");
        fail(what, why);
    } else if (want != GROBX_OK && result->error == NULL) {
        fail(what, "an error without a message");
    }
    grobx_flint_result_free(result);
}

static void errors(void)
{
    nmod_mpoly_ctx_t ctx;
    nmod_mpoly_ctx_init(ctx, NVARS, ORD_DEGREVLEX, 65521);
    nmod_mpoly_struct cyclic[NVARS];
    parse_nmod(cyclic, g_cyclic, NVARS, ctx);
    const void *c[NVARS] = {cyclic, cyclic + 1, cyclic + 2, cyclic + 3};
    grobx_nmod_mpoly_fns fns = grobx_nmod_mpoly_fns_flint();
    grobx_params params = params_of(GROBX_GREVLEX);
    grobx_flint_result result;

    expect("NULL generators", grobx_groebner_nmod_mpoly(NULL, 1, ctx, &fns, &params, &result), GROBX_ARGUMENT,
           &result);
    expect("a NULL generator", grobx_groebner_nmod_mpoly((const void *[]){cyclic, NULL}, 2, ctx, &fns, &params,
                                                         &result),
           GROBX_ARGUMENT, &result);
    expect("NULL ctx", grobx_groebner_nmod_mpoly(c, NVARS, NULL, &fns, &params, &result), GROBX_ARGUMENT, &result);
    expect("NULL fns", grobx_groebner_nmod_mpoly(c, NVARS, ctx, NULL, &params, &result), GROBX_ARGUMENT, &result);
    expect("NULL params", grobx_groebner_nmod_mpoly(c, NVARS, ctx, &fns, NULL, &result), GROBX_ARGUMENT, &result);
    if (grobx_groebner_nmod_mpoly(c, NVARS, ctx, &fns, &params, NULL) != GROBX_ARGUMENT)
        fail("NULL result", "not GROBX_ARGUMENT");
    grobx_nmod_mpoly_fns missing = fns;
    missing.push_term_ui_ui = NULL;
    expect("a NULL function", grobx_groebner_nmod_mpoly(c, NVARS, ctx, &missing, &params, &result), GROBX_ARGUMENT,
           &result);
    grobx_params checker = params;
    checker.checker = GROBX_CHECKER_ON;
    expect("the checker", grobx_groebner_nmod_mpoly(c, NVARS, ctx, &fns, &checker, &result), GROBX_OK, &result);
    grobx_params cofactors = params;
    cofactors.flags |= GROBX_COFACTORS;
    expect("the cofactors", grobx_groebner_nmod_mpoly(c, NVARS, ctx, &fns, &cofactors, &result), GROBX_OK, &result);

    nmod_mpoly_t far;
    nmod_mpoly_init(far, ctx);
    nmod_mpoly_set_str_pretty(far, "x0^1099511627776 - 1", g_vars, ctx);
    const void *f[1] = {far};
    expect("a degree past 2^31 - 1", grobx_groebner_nmod_mpoly(f, 1, ctx, &fns, &params, &result), GROBX_OVERFLOW,
           &result);
    nmod_mpoly_clear(far, ctx);

    nmod_mpoly_ctx_t composite;
    nmod_mpoly_ctx_init(composite, NVARS, ORD_DEGREVLEX, 15);
    nmod_mpoly_t x;
    nmod_mpoly_init(x, composite);
    nmod_mpoly_gen(x, 0, composite);
    const void *g[1] = {x};
    expect("a modulus 15", grobx_groebner_nmod_mpoly(g, 1, composite, &fns, &params, &result), GROBX_CHARACTERISTIC,
           &result);
    nmod_mpoly_clear(x, composite);
    nmod_mpoly_ctx_clear(composite);

    /* A write past the last element, or over the other field, leaves the
     * polynomial as it was. */
    if (grobx_groebner_nmod_mpoly(c, NVARS, ctx, &fns, &params, &result) != GROBX_OK) {
        fail("cyclic-4", result.error);
    } else {
        nmod_mpoly_t out;
        nmod_mpoly_init(out, ctx);
        nmod_mpoly_set_ui(out, 3, ctx);
        size_t n = grobx_basis_len(result.basis);
        if (grobx_basis_write_nmod_mpoly(result.basis, n, out, ctx, &fns) != GROBX_ARGUMENT)
            fail("a write past the last element", "not GROBX_ARGUMENT");
        if (grobx_basis_write_nmod_mpoly(NULL, 0, out, ctx, &fns) != GROBX_ARGUMENT)
            fail("a write of NULL", "not GROBX_ARGUMENT");
        grobx_fmpq_mpoly_fns q = grobx_fmpq_mpoly_fns_flint();
        fmpq_mpoly_ctx_t qctx;
        fmpq_mpoly_ctx_init(qctx, NVARS, ORD_DEGREVLEX);
        fmpq_mpoly_t qout;
        fmpq_mpoly_init(qout, qctx);
        if (grobx_basis_write_fmpq_mpoly(result.basis, 0, qout, qctx, &q) != GROBX_ARGUMENT)
            fail("a basis over GF(p) into an fmpq_mpoly", "not GROBX_ARGUMENT");
        if (!nmod_mpoly_equal_ui(out, 3, ctx) || !fmpq_mpoly_is_zero(qout, qctx))
            fail("a refused write", "touched the polynomial");
        fmpq_mpoly_clear(qout, qctx);
        fmpq_mpoly_ctx_clear(qctx);
        nmod_mpoly_clear(out, ctx);
        grobx_flint_result_free(&result);
        grobx_flint_result_free(&result);
    }
    if (grobx_basis_len(NULL) != 0)
        fail("the length of NULL", "not 0");
    grobx_flint_result_free(NULL);

    /* A deadline 0 stops the call: GROBX_STOPPED, the error's message, no basis. */
    grobx_params stopped = params;
    stopped.deadline = 0;
    int status = grobx_groebner_nmod_mpoly(c, NVARS, ctx, &fns, &stopped, &result);
    if (status != GROBX_STOPPED || result.basis != NULL || result.stopped != GROBX_STOP_DEADLINE ||
        result.flaw != NULL || result.error == NULL)
        fail("a deadline 0", "no stop");
    grobx_flint_result_free(&result);

    for (size_t i = 0; i < NVARS; i++)
        nmod_mpoly_clear(cyclic + i, ctx);
    nmod_mpoly_ctx_clear(ctx);
}

int main(void)
{
    bases();
    errors();
    flint_cleanup_master();
    if (g_failures > 0) {
        fprintf(stderr, "test_flint: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    printf("test_flint: every basis is its text's\n");
    return EXIT_SUCCESS;
}
