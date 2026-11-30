/* grobx_flint.h -- grobx's C interface to FLINT's nmod_mpoly and fmpq_mpoly.
 *
 * grobx_nmod_mpoly_groebner and grobx_fmpq_mpoly_groebner compute the
 * reduced Groebner basis of FLINT polynomials of one context, in the
 * context's order, and return it as polynomials of that context: monic, in
 * increasing order of their leading monomials. The polynomials reach grobx
 * as FLINT's own structs, with no text between.
 *
 * libgrobxc links no FLINT. This header, compiled against the caller's
 * FLINT, hands the library FLINT's functions in a table, each wrapped in a
 * function of void pointers, and the offsets of the fields of FLINT's
 * structs it reaches; the library calls them to read the generators' terms
 * and to write the basis's. Over Q it reads each generator's integer
 * polynomial, zpoly, which spans the ideal the generator does, and writes
 * each element as its integers and the content 1 over its leading integer.
 *
 * Include it after grobx.h's directory is on the include path, link with
 * -lgrobxc -lflint. The manual, grobx/MANUAL.md, section C, says more.
 */
#ifndef GROBX_FLINT_H
#define GROBX_FLINT_H

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <flint/fmpq_mpoly.h>
#include <flint/nmod_mpoly.h>

#include "grobx.h"

#ifdef __cplusplus
extern "C" {
#endif

/* FLINT's functions on nmod_mpoly, each the one its name says. */
typedef struct grobx_nmod_mpoly_fns {
    int64_t (*ctx_nvars)(const void *ctx);
    int (*ctx_ord)(const void *ctx);
    uint64_t (*ctx_modulus)(const void *ctx);
    int64_t (*length)(const void *a, const void *ctx);
    int (*degrees_fit_si)(const void *a, const void *ctx);
    void (*get_term_exp_ui)(uint64_t *exp, const void *a, int64_t i, const void *ctx);
    uint64_t (*get_term_coeff_ui)(const void *a, int64_t i, const void *ctx);
    void (*zero)(void *a, const void *ctx);
    void (*fit_length)(void *a, int64_t len, const void *ctx);
    void (*push_term_ui_ui)(void *a, uint64_t c, const uint64_t *exp, const void *ctx);
} grobx_nmod_mpoly_fns;

/* FLINT's functions on fmpq_mpoly, those on its integer polynomial and its
 * context fmpz_mpoly's, and the offsets of the fields they reach. */
typedef struct grobx_fmpq_mpoly_fns {
    size_t content_offset; /* offsetof(fmpq_mpoly_struct, content) */
    size_t zpoly_offset;   /* offsetof(fmpq_mpoly_struct, zpoly) */
    size_t zctx_offset;    /* offsetof(fmpq_mpoly_ctx_struct, zctx) */
    int64_t (*ctx_nvars)(const void *zctx);
    int (*ctx_ord)(const void *zctx);
    int64_t (*length)(const void *z, const void *zctx);
    int (*degrees_fit_si)(const void *z, const void *zctx);
    void (*get_term_exp_ui)(uint64_t *exp, const void *z, int64_t i, const void *zctx);
    const int64_t *(*term_coeff_ref)(const void *z, int64_t i, const void *zctx);
    void (*zero)(void *a, const void *ctx); /* fmpq_mpoly_zero */
    void (*fit_length)(void *z, int64_t len, const void *zctx);
    void (*push_term_fmpz_ui)(void *z, const int64_t *c, const uint64_t *exp, const void *zctx);
    uint64_t (*fmpz_bits)(const int64_t *f);
    int (*fmpz_sgn)(const int64_t *f);
    void (*fmpz_abs)(int64_t *f, const int64_t *g);
    void (*fmpz_neg)(int64_t *f, const int64_t *g);
    void (*fmpz_one)(int64_t *f);
    void (*fmpz_clear)(int64_t *f);
    void (*fmpz_get_ui_array)(uint64_t *out, int64_t n, const int64_t *f);
    void (*fmpz_set_ui_array)(int64_t *f, const uint64_t *in, int64_t n);
    void (*fmpq_set_fmpz_frac)(void *q, const int64_t *num, const int64_t *den);
} grobx_fmpq_mpoly_fns;

/* A basis the library computed, which it writes into FLINT polynomials. */
typedef struct grobx_basis grobx_basis;

/* The cofactors the library computed, which it writes into FLINT
 * polynomials: entry (i, j) the cofactor of generator j in element i of the
 * basis, g_i = sum over j of c_ij * f_j. */
typedef struct grobx_cofactors grobx_cofactors;

/* What a FLINT call returns. Every pointer is the library's. */
typedef struct grobx_flint_result {
    grobx_basis *basis;         /* NULL where the status is not GROBX_OK */
    grobx_cofactors *cofactors; /* where params->flags holds GROBX_COFACTORS and
                                   the status is GROBX_OK, else NULL */
    int stopped;                /* as grobx_result's fields of the same names */
    char *flaw;
    char *error;
    char *report;
    uint64_t flags;
} grobx_flint_result;

/* The reduced Groebner basis of gens[0], ..., gens[ngens-1], polynomials of
 * the context `ctx`, under `params`, in the context's order: params->order
 * and params->blocks are not read. `fns` is the table of the FLINT that
 * initialized them, as grobx_nmod_mpoly_fns_flint fills it. The call writes
 * every field of `*result`. Returns GROBX_OK with the basis; GROBX_STOPPED
 * where a bound stopped the call, GROBX_REJECTED where params->checker had
 * the checker rule and it rejected the basis; or the status of the error,
 * whose message result->error holds: GROBX_ARGUMENT for a NULL pointer, a
 * NULL function of `fns`, or a context out of range; GROBX_CHARACTERISTIC
 * for a modulus that is no prime; and GROBX_OVERFLOW for an exponent past
 * 2^63 - 1 or a generator's degree past 2^31 - 1. A NULL `result` returns
 * GROBX_ARGUMENT and writes nothing. */
int grobx_groebner_nmod_mpoly(const void *const *gens, size_t ngens, const void *ctx,
                              const grobx_nmod_mpoly_fns *fns, const grobx_params *params,
                              grobx_flint_result *result);

/* As grobx_groebner_nmod_mpoly, of fmpq_mpoly polynomials, `fns` as
 * grobx_fmpq_mpoly_fns_flint fills it. */
int grobx_groebner_fmpq_mpoly(const void *const *gens, size_t ngens, const void *ctx,
                              const grobx_fmpq_mpoly_fns *fns, const grobx_params *params,
                              grobx_flint_result *result);

/* The basis's elements; 0 for NULL. */
size_t grobx_basis_len(const grobx_basis *basis);

/* Writes element i of `basis`, a basis of grobx_groebner_nmod_mpoly, into
 * `poly`, an initialized polynomial of the context `ctx` of the call, through
 * `fns`. GROBX_OK, or GROBX_ARGUMENT for a NULL pointer, an element past the
 * last, a basis over Q, or a context of another count of variables, `poly`
 * then untouched. */
int grobx_basis_write_nmod_mpoly(const grobx_basis *basis, size_t i, void *poly, const void *ctx,
                                 const grobx_nmod_mpoly_fns *fns);

/* As grobx_basis_write_nmod_mpoly, of a basis of grobx_groebner_fmpq_mpoly
 * into an fmpq_mpoly. */
int grobx_basis_write_fmpq_mpoly(const grobx_basis *basis, size_t i, void *poly, const void *ctx,
                                 const grobx_fmpq_mpoly_fns *fns);

/* The cofactors' rows, an element of the basis each, and columns, a
 * generator each; 0 for NULL. */
size_t grobx_cofactors_rows(const grobx_cofactors *cofactors);
size_t grobx_cofactors_columns(const grobx_cofactors *cofactors);

/* Writes the cofactor of generator j in element i, of the cofactors of
 * grobx_groebner_nmod_mpoly, into `poly` as grobx_basis_write_nmod_mpoly
 * writes an element: GROBX_OK, or GROBX_ARGUMENT for a NULL pointer, an
 * entry past the matrix, cofactors over Q, or a context of another count of
 * variables. */
int grobx_cofactors_write_nmod_mpoly(const grobx_cofactors *cofactors, size_t i, size_t j, void *poly,
                                     const void *ctx, const grobx_nmod_mpoly_fns *fns);

/* As grobx_cofactors_write_nmod_mpoly, of the cofactors of
 * grobx_groebner_fmpq_mpoly into an fmpq_mpoly: the cofactor of the
 * generator as given in the monic element. */
int grobx_cofactors_write_fmpq_mpoly(const grobx_cofactors *cofactors, size_t i, size_t j, void *poly,
                                     const void *ctx, const grobx_fmpq_mpoly_fns *fns);

/* Frees what `result` holds and sets each pointer NULL, so that a second
 * call frees nothing. A NULL `result` frees nothing. */
void grobx_flint_result_free(grobx_flint_result *result);

/* The wrappers of FLINT's functions the tables hold. */
static inline int64_t grobx_nmod_ctx_nvars_(const void *ctx)
{
    return nmod_mpoly_ctx_nvars((const nmod_mpoly_ctx_struct *)ctx);
}

static inline int grobx_nmod_ctx_ord_(const void *ctx)
{
    return (int)nmod_mpoly_ctx_ord((const nmod_mpoly_ctx_struct *)ctx);
}

static inline uint64_t grobx_nmod_ctx_modulus_(const void *ctx)
{
    return nmod_mpoly_ctx_modulus((const nmod_mpoly_ctx_struct *)ctx);
}

static inline int64_t grobx_nmod_length_(const void *a, const void *ctx)
{
    return nmod_mpoly_length((const nmod_mpoly_struct *)a, (const nmod_mpoly_ctx_struct *)ctx);
}

static inline int grobx_nmod_degrees_fit_si_(const void *a, const void *ctx)
{
    return nmod_mpoly_degrees_fit_si((const nmod_mpoly_struct *)a, (const nmod_mpoly_ctx_struct *)ctx);
}

static inline void grobx_nmod_get_term_exp_ui_(uint64_t *exp, const void *a, int64_t i, const void *ctx)
{
    nmod_mpoly_get_term_exp_ui((ulong *)exp, (const nmod_mpoly_struct *)a, (slong)i,
                               (const nmod_mpoly_ctx_struct *)ctx);
}

static inline uint64_t grobx_nmod_get_term_coeff_ui_(const void *a, int64_t i, const void *ctx)
{
    return nmod_mpoly_get_term_coeff_ui((const nmod_mpoly_struct *)a, (slong)i,
                                        (const nmod_mpoly_ctx_struct *)ctx);
}

static inline void grobx_nmod_zero_(void *a, const void *ctx)
{
    nmod_mpoly_zero((nmod_mpoly_struct *)a, (const nmod_mpoly_ctx_struct *)ctx);
}

static inline void grobx_nmod_fit_length_(void *a, int64_t len, const void *ctx)
{
    nmod_mpoly_fit_length((nmod_mpoly_struct *)a, (slong)len, (const nmod_mpoly_ctx_struct *)ctx);
}

static inline void grobx_nmod_push_term_ui_ui_(void *a, uint64_t c, const uint64_t *exp, const void *ctx)
{
    nmod_mpoly_push_term_ui_ui((nmod_mpoly_struct *)a, (ulong)c, (const ulong *)exp,
                               (const nmod_mpoly_ctx_struct *)ctx);
}

static inline int64_t grobx_fmpz_ctx_nvars_(const void *zctx)
{
    return fmpz_mpoly_ctx_nvars((const fmpz_mpoly_ctx_struct *)zctx);
}

static inline int grobx_fmpz_ctx_ord_(const void *zctx)
{
    return (int)fmpz_mpoly_ctx_ord((const fmpz_mpoly_ctx_struct *)zctx);
}

static inline int64_t grobx_fmpz_length_(const void *z, const void *zctx)
{
    return fmpz_mpoly_length((const fmpz_mpoly_struct *)z, (const fmpz_mpoly_ctx_struct *)zctx);
}

static inline int grobx_fmpz_degrees_fit_si_(const void *z, const void *zctx)
{
    return fmpz_mpoly_degrees_fit_si((const fmpz_mpoly_struct *)z, (const fmpz_mpoly_ctx_struct *)zctx);
}

static inline void grobx_fmpz_get_term_exp_ui_(uint64_t *exp, const void *z, int64_t i, const void *zctx)
{
    fmpz_mpoly_get_term_exp_ui((ulong *)exp, (const fmpz_mpoly_struct *)z, (slong)i,
                               (const fmpz_mpoly_ctx_struct *)zctx);
}

static inline const int64_t *grobx_fmpz_term_coeff_ref_(const void *z, int64_t i, const void *zctx)
{
    return (const int64_t *)fmpz_mpoly_term_coeff_ref((fmpz_mpoly_struct *)z, (slong)i,
                                                      (const fmpz_mpoly_ctx_struct *)zctx);
}

static inline void grobx_fmpq_zero_(void *a, const void *ctx)
{
    fmpq_mpoly_zero((fmpq_mpoly_struct *)a, (const fmpq_mpoly_ctx_struct *)ctx);
}

static inline void grobx_fmpz_fit_length_(void *z, int64_t len, const void *zctx)
{
    fmpz_mpoly_fit_length((fmpz_mpoly_struct *)z, (slong)len, (const fmpz_mpoly_ctx_struct *)zctx);
}

static inline void grobx_fmpz_push_term_fmpz_ui_(void *z, const int64_t *c, const uint64_t *exp, const void *zctx)
{
    fmpz_mpoly_push_term_fmpz_ui((fmpz_mpoly_struct *)z, (const fmpz *)c, (const ulong *)exp,
                                 (const fmpz_mpoly_ctx_struct *)zctx);
}

static inline uint64_t grobx_fmpz_bits_(const int64_t *f)
{
    return fmpz_bits((const fmpz *)f);
}

static inline int grobx_fmpz_sgn_(const int64_t *f)
{
    return fmpz_sgn((const fmpz *)f);
}

static inline void grobx_fmpz_abs_(int64_t *f, const int64_t *g)
{
    fmpz_abs((fmpz *)f, (const fmpz *)g);
}

static inline void grobx_fmpz_neg_(int64_t *f, const int64_t *g)
{
    fmpz_neg((fmpz *)f, (const fmpz *)g);
}

static inline void grobx_fmpz_one_(int64_t *f)
{
    fmpz_one((fmpz *)f);
}

static inline void grobx_fmpz_clear_(int64_t *f)
{
    fmpz_clear((fmpz *)f);
}

static inline void grobx_fmpz_get_ui_array_(uint64_t *out, int64_t n, const int64_t *f)
{
    fmpz_get_ui_array((ulong *)out, (slong)n, (const fmpz *)f);
}

static inline void grobx_fmpz_set_ui_array_(int64_t *f, const uint64_t *in, int64_t n)
{
    fmpz_set_ui_array((fmpz *)f, (const ulong *)in, (slong)n);
}

static inline void grobx_fmpq_set_fmpz_frac_(void *q, const int64_t *num, const int64_t *den)
{
    fmpq_set_fmpz_frac((fmpq *)q, (const fmpz *)num, (const fmpz *)den);
}

/* The table of this FLINT's nmod_mpoly. */
static inline grobx_nmod_mpoly_fns grobx_nmod_mpoly_fns_flint(void)
{
    grobx_nmod_mpoly_fns fns = {
        grobx_nmod_ctx_nvars_,      grobx_nmod_ctx_ord_,       grobx_nmod_ctx_modulus_,
        grobx_nmod_length_,         grobx_nmod_degrees_fit_si_, grobx_nmod_get_term_exp_ui_,
        grobx_nmod_get_term_coeff_ui_, grobx_nmod_zero_,       grobx_nmod_fit_length_,
        grobx_nmod_push_term_ui_ui_,
    };
    return fns;
}

/* The table of this FLINT's fmpq_mpoly. */
static inline grobx_fmpq_mpoly_fns grobx_fmpq_mpoly_fns_flint(void)
{
    grobx_fmpq_mpoly_fns fns = {
        offsetof(fmpq_mpoly_struct, content),
        offsetof(fmpq_mpoly_struct, zpoly),
        offsetof(fmpq_mpoly_ctx_struct, zctx),
        grobx_fmpz_ctx_nvars_,
        grobx_fmpz_ctx_ord_,
        grobx_fmpz_length_,
        grobx_fmpz_degrees_fit_si_,
        grobx_fmpz_get_term_exp_ui_,
        grobx_fmpz_term_coeff_ref_,
        grobx_fmpq_zero_,
        grobx_fmpz_fit_length_,
        grobx_fmpz_push_term_fmpz_ui_,
        grobx_fmpz_bits_,
        grobx_fmpz_sgn_,
        grobx_fmpz_abs_,
        grobx_fmpz_neg_,
        grobx_fmpz_one_,
        grobx_fmpz_clear_,
        grobx_fmpz_get_ui_array_,
        grobx_fmpz_set_ui_array_,
        grobx_fmpq_set_fmpz_frac_,
    };
    return fns;
}

/* The reduced Groebner basis of gens[0], ..., gens[ngens-1] in the context
 * `ctx`'s order, as grobx_groebner_nmod_mpoly computes it, into *basis: a
 * vector of *nbasis polynomials of `ctx` the call allocates by flint_malloc
 * and initializes, which the caller clears with nmod_mpoly_clear and frees
 * with flint_free; NULL and 0 where the status is not GROBX_OK. Where
 * params->flags holds GROBX_COFACTORS and `cofactors` is not NULL,
 * *cofactors is the cofactor
 * matrix, allocated and freed as *basis is: *nbasis rows of ngens
 * polynomials, entry i * ngens + j the cofactor of generator j in element i,
 * so that element i is the sum over j of the entry times gens[j]; else
 * NULL. The caller frees `*result` by grobx_flint_result_free.
 * The status as grobx_groebner_nmod_mpoly's, or after its GROBX_OK that of
 * the first grobx_basis_write_nmod_mpoly or grobx_cofactors_write_nmod_mpoly
 * that fails, result->error then NULL. */
static inline int grobx_nmod_mpoly_groebner(nmod_mpoly_struct **basis, size_t *nbasis,
                                            nmod_mpoly_struct **cofactors,
                                            const nmod_mpoly_struct *const *gens, size_t ngens,
                                            const nmod_mpoly_ctx_t ctx, const grobx_params *params,
                                            grobx_flint_result *result)
{
    assert(basis != NULL && nbasis != NULL);
    grobx_nmod_mpoly_fns fns = grobx_nmod_mpoly_fns_flint();
    int status = grobx_groebner_nmod_mpoly((const void *const *)gens, ngens, ctx, &fns, params, result);
    size_t n = status == GROBX_OK ? grobx_basis_len(result->basis) : 0;
    size_t m = cofactors != NULL && result->cofactors != NULL ? n * ngens : 0;
    *basis = NULL;
    *nbasis = 0;
    if (cofactors != NULL)
        *cofactors = NULL;
    if (n == 0)
        return status;
    nmod_mpoly_struct *b = (nmod_mpoly_struct *)flint_malloc(n * sizeof(nmod_mpoly_struct));
    nmod_mpoly_struct *c = m > 0 ? (nmod_mpoly_struct *)flint_malloc(m * sizeof(nmod_mpoly_struct)) : NULL;
    size_t written = 0, entries = 0;
    for (; written < n && status == GROBX_OK; written++) {
        nmod_mpoly_init(b + written, ctx);
        status = grobx_basis_write_nmod_mpoly(result->basis, written, b + written, ctx, &fns);
    }
    for (; entries < m && status == GROBX_OK; entries++) {
        nmod_mpoly_init(c + entries, ctx);
        status = grobx_cofactors_write_nmod_mpoly(result->cofactors, entries / ngens, entries % ngens,
                                                  c + entries, ctx, &fns);
    }
    if (status != GROBX_OK) {
        for (size_t k = 0; k < written; k++)
            nmod_mpoly_clear(b + k, ctx);
        for (size_t k = 0; k < entries; k++)
            nmod_mpoly_clear(c + k, ctx);
        flint_free(b);
        flint_free(c);
        return status;
    }
    *basis = b;
    *nbasis = n;
    if (cofactors != NULL)
        *cofactors = c;
    return GROBX_OK;
}

/* As grobx_nmod_mpoly_groebner, of fmpq_mpoly polynomials, cleared with
 * fmpq_mpoly_clear: the cofactors those of the generators as given, in the
 * monic elements. */
static inline int grobx_fmpq_mpoly_groebner(fmpq_mpoly_struct **basis, size_t *nbasis,
                                            fmpq_mpoly_struct **cofactors,
                                            const fmpq_mpoly_struct *const *gens, size_t ngens,
                                            const fmpq_mpoly_ctx_t ctx, const grobx_params *params,
                                            grobx_flint_result *result)
{
    assert(basis != NULL && nbasis != NULL);
    grobx_fmpq_mpoly_fns fns = grobx_fmpq_mpoly_fns_flint();
    int status = grobx_groebner_fmpq_mpoly((const void *const *)gens, ngens, ctx, &fns, params, result);
    size_t n = status == GROBX_OK ? grobx_basis_len(result->basis) : 0;
    size_t m = cofactors != NULL && result->cofactors != NULL ? n * ngens : 0;
    *basis = NULL;
    *nbasis = 0;
    if (cofactors != NULL)
        *cofactors = NULL;
    if (n == 0)
        return status;
    fmpq_mpoly_struct *b = (fmpq_mpoly_struct *)flint_malloc(n * sizeof(fmpq_mpoly_struct));
    fmpq_mpoly_struct *c = m > 0 ? (fmpq_mpoly_struct *)flint_malloc(m * sizeof(fmpq_mpoly_struct)) : NULL;
    size_t written = 0, entries = 0;
    for (; written < n && status == GROBX_OK; written++) {
        fmpq_mpoly_init(b + written, ctx);
        status = grobx_basis_write_fmpq_mpoly(result->basis, written, b + written, ctx, &fns);
    }
    for (; entries < m && status == GROBX_OK; entries++) {
        fmpq_mpoly_init(c + entries, ctx);
        status = grobx_cofactors_write_fmpq_mpoly(result->cofactors, entries / ngens, entries % ngens,
                                                  c + entries, ctx, &fns);
    }
    if (status != GROBX_OK) {
        for (size_t k = 0; k < written; k++)
            fmpq_mpoly_clear(b + k, ctx);
        for (size_t k = 0; k < entries; k++)
            fmpq_mpoly_clear(c + k, ctx);
        flint_free(b);
        flint_free(c);
        return status;
    }
    *basis = b;
    *nbasis = n;
    if (cofactors != NULL)
        *cofactors = c;
    return GROBX_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* GROBX_FLINT_H */
