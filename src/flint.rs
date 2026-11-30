//! `groebner` on the polynomials of the crate `flint-mpoly`, FLINT's
//! `fmpq_mpoly` over Q and `nmod_mpoly` over GF(p), in and out, with no text
//! between.
//!
//! The bridge (`bridge::flint`) reads and writes FLINT's structs through
//! `flint-mpoly`'s pointer accessors and the functions of `flint3-sys`.

use std::ffi::{c_int, c_void};
use std::mem::offset_of;
use std::ptr;

use flint_mpoly::generic::{Context, Poly};
use flint_mpoly::{PrimeField, Rationals};
use flint3_sys::{
    flint_bitcnt_t, fmpq, fmpq_mpoly_ctx_struct, fmpq_mpoly_struct, fmpq_mpoly_zero,
    fmpq_set_fmpz_frac, fmpz, fmpz_abs, fmpz_bits, fmpz_clear, fmpz_get_ui_array,
    fmpz_mpoly_ctx_nvars, fmpz_mpoly_ctx_ord, fmpz_mpoly_ctx_struct, fmpz_mpoly_degrees_fit_si,
    fmpz_mpoly_fit_length, fmpz_mpoly_get_term_exp_ui, fmpz_mpoly_length,
    fmpz_mpoly_push_term_fmpz_ui, fmpz_mpoly_struct, fmpz_mpoly_term_coeff_ref, fmpz_neg, fmpz_one,
    fmpz_set_ui_array, fmpz_sgn, nmod_mpoly_ctx_modulus, nmod_mpoly_ctx_nvars, nmod_mpoly_ctx_ord,
    nmod_mpoly_ctx_struct, nmod_mpoly_degrees_fit_si, nmod_mpoly_fit_length,
    nmod_mpoly_get_term_coeff_ui, nmod_mpoly_get_term_exp_ui, nmod_mpoly_length,
    nmod_mpoly_push_term_ui_ui, nmod_mpoly_struct, nmod_mpoly_zero, ordering_t,
};

use crate::bridge::flint::{
    self as bridge, Bridge, Fmpq, Fmpz, Nmod, Refusal, grobx_fmpq_mpoly_fns, grobx_nmod_mpoly_fns,
};
use crate::{BadGenerator, Error, Options, Outcome, Params};

/// A field whose polynomials `groebner` takes: `flint_mpoly::Rationals` and
/// `flint_mpoly::PrimeField`. No other type can implement it.
pub trait FlintField: flint_mpoly::Field + tables::Tables {}

impl FlintField for Rationals {}
impl FlintField for PrimeField {}

/// The private half of `FlintField`.
mod tables {
    use crate::bridge::flint::{Bridge, Refusal};

    pub trait Tables {
        /// The bridge of the field's polynomials, its table filled from
        /// `flint3-sys`.
        fn bridge() -> Result<Bridge, Refusal>;
    }
}

impl tables::Tables for Rationals {
    fn bridge() -> Result<Bridge, Refusal> {
        Fmpq::new(&fmpq_functions()).map(Bridge::Fmpq)
    }
}

impl tables::Tables for PrimeField {
    fn bridge() -> Result<Bridge, Refusal> {
        Nmod::new(&nmod_functions()).map(Bridge::Nmod)
    }
}

/// The reduced Gröbner basis of `gens` in the order of their ring, as monic
/// polynomials of it by increasing leading monomials, none for the zero
/// ideal. The cofactors, where `options` asks for them, are polynomials of
/// the ring too: per element a polynomial per generator.
///
/// The generators are polynomials over Q, `flint_mpoly::Poly`, or over
/// GF(p), `flint_mpoly::nmod::Poly`. The ring is the first generator's, and
/// every generator is one of its polynomials. The zero ideal is that of
/// `[ring.zero()]`.
///
/// ```
/// use flint_mpoly::{Context, nmod};
///
/// let ring = Context::degrevlex(&["x", "y"])?;
/// let gens = [ring.parse("x^2 + y")?, ring.parse("x*y - 1")?];
/// let result = grobx::flint::groebner(&gens, &grobx::Options::default())?;
/// let basis: Vec<String> = result.basis.iter().map(ToString::to_string).collect();
/// assert_eq!(basis, ["y^2 + x", "x*y - 1", "x^2 + y"]);
///
/// let ring = nmod::Context::degrevlex(7, &["x", "y"])?;
/// let gens = [ring.parse("x^2 + y")?, ring.parse("x*y - 1")?];
/// let result = grobx::flint::groebner(&gens, &grobx::Options::default())?;
/// let basis: Vec<String> = result.basis.iter().map(ToString::to_string).collect();
/// assert_eq!(basis, ["y^2+x", "x*y+6", "x^2+y"]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// `Error::Unsupported` without a generator, which names no ring, and where
/// `options` asks for the derivation. `Error::Ring` for a generator of
/// another ring than the first one's, another `Context` than it. As
/// `crate::groebner` for the rest. The string of a `BadGenerator` is the
/// polynomial as `flint-mpoly` writes it.
#[allow(
    clippy::type_complexity,
    reason = "the outcome of a call, its basis and its cofactors the ring's polynomials"
)]
pub fn groebner<'a, F: FlintField>(
    gens: &[Poly<'a, F>],
    options: &Options,
) -> Result<Outcome<Vec<Poly<'a, F>>, Vec<Vec<Poly<'a, F>>>>, Error> {
    if options.derivation {
        return Err(Error::Unsupported {
            what: "the derivation of a call on FLINT's polynomials",
        });
    }
    let Some(first) = gens.first() else {
        return Err(Error::Unsupported {
            what: "a call without a generator, which names no ring",
        });
    };
    let ring: &'a Context<F> = first.context();
    if let Some((index, other)) = gens
        .iter()
        .enumerate()
        .find(|(_, g)| !ptr::eq(g.context(), ring))
    {
        return Err(Error::Ring {
            at: BadGenerator::new(index, other),
        });
    }

    let flint = F::bridge().map_err(refused)?;
    let ctx: *const c_void = ring.as_ptr().cast();
    let pointers: Vec<*const c_void> = gens.iter().map(|g| g.as_ptr().cast()).collect();
    // SAFETY: `ctx` is the context of `ring`, each pointer a polynomial of
    // it, which `gens` borrows through the call, the bridge is that of their
    // field, and its offsets and functions are those of the FLINT that
    // flint3-sys builds for both.
    let (instance, order, contents) = unsafe { flint.read(&pointers, ctx) }
        .map_err(refused)
        .map_err(|e| shown(e, gens))?;
    // The bridge sets the order, the context's.
    let params = Params::of(order.clone(), options.clone());
    let outcome = bridge::groebner(&instance, order, &params).map_err(|e| shown(e, gens))?;

    let mut basis = Vec::with_capacity(outcome.basis.len());
    for i in 0..outcome.basis.len() {
        let mut element = ring.zero();
        // SAFETY: as above; `element` is a polynomial of `ring` that nothing
        // else holds, and the bridge leaves it in FLINT's canonical form.
        unsafe { flint.write(&outcome.basis, i, element.as_mut_ptr().cast(), ctx) }
            .map_err(refused)?;
        basis.push(element);
    }
    let cofactors = match &outcome.cofactors {
        None => None,
        Some(cofactors) => {
            let mut rows = Vec::with_capacity(cofactors.rows());
            for i in 0..cofactors.rows() {
                let mut row = Vec::with_capacity(cofactors.columns());
                for j in 0..cofactors.columns() {
                    let mut entry = ring.zero();
                    // SAFETY: as for the basis's elements.
                    unsafe {
                        flint.write_cofactor(
                            (cofactors, &outcome.basis, &contents),
                            (i, j),
                            entry.as_mut_ptr().cast(),
                            ctx,
                        )
                    }
                    .map_err(refused)?;
                    row.push(entry);
                }
                rows.push(row);
            }
            Some(rows)
        }
    };
    Ok(Outcome {
        basis,
        cofactors,
        derivation: None,
        stats: outcome.stats,
        report: outcome.report,
        sink_error: outcome.sink_error,
    })
}

/// The bridge's refusal as the call's error. It refuses arguments that
/// `flint-mpoly`'s polynomials cannot be, so the core's error is what is
/// left.
#[allow(
    clippy::expect_used,
    reason = "the invariant the message names makes a refused argument impossible"
)]
fn refused(refusal: Refusal) -> Error {
    match refusal {
        Refusal::Call(e) => Some(e),
        Refusal::Argument(_) => None,
    }
    .expect(
        "a complete table, and polynomials of one context of flint-mpoly's, whose order is one of \
         FLINT's three, are arguments the bridge takes",
    )
}

/// `e`, its generator written as `flint-mpoly` writes it.
fn shown<F: FlintField>(mut e: Error, gens: &[Poly<'_, F>]) -> Error {
    if let Some(at) = e.generator_mut()
        && let Some(g) = gens.get(at.index)
    {
        *at = BadGenerator::new(at.index, g);
    }
    e
}

/// The bridge's table of the functions of `flint3-sys` over GF(p).
fn nmod_functions() -> grobx_nmod_mpoly_fns {
    grobx_nmod_mpoly_fns {
        ctx_nvars: Some(residue_ctx_nvars),
        ctx_ord: Some(residue_ctx_ord),
        ctx_modulus: Some(residue_ctx_modulus),
        length: Some(residue_length),
        degrees_fit_si: Some(residue_degrees_fit_si),
        get_term_exp_ui: Some(residue_get_term_exp_ui),
        get_term_coeff_ui: Some(residue_get_term_coeff_ui),
        zero: Some(residue_zero),
        fit_length: Some(residue_fit_length),
        push_term_ui_ui: Some(residue_push_term_ui_ui),
    }
}

/// The bridge's table of the functions of `flint3-sys` over Q.
fn fmpq_functions() -> grobx_fmpq_mpoly_fns {
    grobx_fmpq_mpoly_fns {
        content_offset: offset_of!(fmpq_mpoly_struct, content),
        zpoly_offset: offset_of!(fmpq_mpoly_struct, zpoly),
        zctx_offset: offset_of!(fmpq_mpoly_ctx_struct, zctx),
        ctx_nvars: Some(ctx_nvars),
        ctx_ord: Some(ctx_ord),
        length: Some(length),
        degrees_fit_si: Some(degrees_fit_si),
        get_term_exp_ui: Some(get_term_exp_ui),
        term_coeff_ref: Some(term_coeff_ref),
        zero: Some(zero),
        fit_length: Some(fit_length),
        push_term_fmpz_ui: Some(push_term_fmpz_ui),
        fmpz_bits: Some(bits),
        fmpz_sgn: Some(sgn),
        fmpz_abs: Some(abs),
        fmpz_neg: Some(neg),
        fmpz_one: Some(one),
        fmpz_clear: Some(clear),
        fmpz_get_ui_array: Some(get_ui_array),
        fmpz_set_ui_array: Some(set_ui_array),
        fmpq_set_fmpz_frac: Some(set_fmpz_frac),
    }
}

/// A function of the table: FLINT's, its pointers cast from the bridge's,
/// which point to the same structs.
macro_rules! shim {
    ($name:ident($($arg:ident: $given:ty => $taken:expr),*) $(-> $out:ty)? = $flint:ident) => {
        unsafe extern "C" fn $name($($arg: $given),*) $(-> $out)? {
            // SAFETY: the bridge calls the function as FLINT's own, whose
            // conditions its caller meets.
            unsafe { $flint($($taken),*) }
        }
    };
}

type Ctx = *const c_void;
type Const = *const c_void;
type Mut = *mut c_void;

shim!(ctx_nvars(ctx: Ctx => ctx.cast::<fmpz_mpoly_ctx_struct>()) -> i64 = fmpz_mpoly_ctx_nvars);
shim!(length(a: Const => a.cast::<fmpz_mpoly_struct>(), ctx: Ctx => ctx.cast()) -> i64
    = fmpz_mpoly_length);
shim!(degrees_fit_si(a: Const => a.cast::<fmpz_mpoly_struct>(), ctx: Ctx => ctx.cast()) -> c_int
    = fmpz_mpoly_degrees_fit_si);
shim!(get_term_exp_ui(
    e: *mut u64 => e.cast(),
    a: Const => a.cast::<fmpz_mpoly_struct>(),
    i: i64 => i,
    ctx: Ctx => ctx.cast()
) = fmpz_mpoly_get_term_exp_ui);
shim!(zero(a: Mut => a.cast::<fmpq_mpoly_struct>(), ctx: Ctx => ctx.cast()) = fmpq_mpoly_zero);
shim!(fit_length(a: Mut => a.cast::<fmpz_mpoly_struct>(), n: i64 => n, ctx: Ctx => ctx.cast())
    = fmpz_mpoly_fit_length);
shim!(push_term_fmpz_ui(
    a: Mut => a.cast::<fmpz_mpoly_struct>(),
    c: *const Fmpz => c.cast::<fmpz>(),
    e: *const u64 => e.cast(),
    ctx: Ctx => ctx.cast()
) = fmpz_mpoly_push_term_fmpz_ui);
shim!(bits(f: *const Fmpz => f.cast::<fmpz>()) -> flint_bitcnt_t = fmpz_bits);
shim!(sgn(f: *const Fmpz => f.cast::<fmpz>()) -> c_int = fmpz_sgn);
shim!(abs(f: *mut Fmpz => f.cast::<fmpz>(), g: *const Fmpz => g.cast()) = fmpz_abs);
shim!(neg(f: *mut Fmpz => f.cast::<fmpz>(), g: *const Fmpz => g.cast()) = fmpz_neg);
shim!(one(f: *mut Fmpz => f.cast::<fmpz>()) = fmpz_one);
shim!(clear(f: *mut Fmpz => f.cast::<fmpz>()) = fmpz_clear);
shim!(get_ui_array(out: *mut u64 => out.cast(), n: i64 => n, f: *const Fmpz => f.cast::<fmpz>())
    = fmpz_get_ui_array);
shim!(set_ui_array(f: *mut Fmpz => f.cast::<fmpz>(), limbs: *const u64 => limbs.cast(), n: i64 => n)
    = fmpz_set_ui_array);
shim!(set_fmpz_frac(
    q: Mut => q.cast::<fmpq>(),
    num: *const Fmpz => num.cast::<fmpz>(),
    den: *const Fmpz => den.cast()
) = fmpq_set_fmpz_frac);

shim!(residue_ctx_nvars(ctx: Ctx => ctx.cast::<nmod_mpoly_ctx_struct>()) -> i64
    = nmod_mpoly_ctx_nvars);
shim!(residue_ctx_modulus(ctx: Ctx => ctx.cast::<nmod_mpoly_ctx_struct>()) -> u64
    = nmod_mpoly_ctx_modulus);
shim!(residue_length(a: Const => a.cast::<nmod_mpoly_struct>(), ctx: Ctx => ctx.cast()) -> i64
    = nmod_mpoly_length);
shim!(residue_degrees_fit_si(a: Const => a.cast::<nmod_mpoly_struct>(), ctx: Ctx => ctx.cast())
    -> c_int = nmod_mpoly_degrees_fit_si);
shim!(residue_get_term_exp_ui(
    e: *mut u64 => e.cast(),
    a: Const => a.cast::<nmod_mpoly_struct>(),
    i: i64 => i,
    ctx: Ctx => ctx.cast()
) = nmod_mpoly_get_term_exp_ui);
shim!(residue_get_term_coeff_ui(
    a: Const => a.cast::<nmod_mpoly_struct>(),
    i: i64 => i,
    ctx: Ctx => ctx.cast()
) -> u64 = nmod_mpoly_get_term_coeff_ui);
shim!(residue_zero(a: Mut => a.cast::<nmod_mpoly_struct>(), ctx: Ctx => ctx.cast())
    = nmod_mpoly_zero);
shim!(residue_fit_length(
    a: Mut => a.cast::<nmod_mpoly_struct>(),
    n: i64 => n,
    ctx: Ctx => ctx.cast()
) = nmod_mpoly_fit_length);
shim!(residue_push_term_ui_ui(
    a: Mut => a.cast::<nmod_mpoly_struct>(),
    c: u64 => c,
    e: *const u64 => e.cast(),
    ctx: Ctx => ctx.cast()
) = nmod_mpoly_push_term_ui_ui);

/// FLINT's `ordering_t` as the int a table holds: a value past an int is no
/// order of FLINT's, which the bridge refuses.
fn ordering(ord: ordering_t) -> c_int {
    c_int::try_from(ord).unwrap_or(c_int::MAX)
}

/// `fmpz_mpoly_ctx_ord`.
unsafe extern "C" fn ctx_ord(ctx: Ctx) -> c_int {
    // SAFETY: as in `shim`.
    ordering(unsafe { fmpz_mpoly_ctx_ord(ctx.cast()) })
}

/// `nmod_mpoly_ctx_ord`.
unsafe extern "C" fn residue_ctx_ord(ctx: Ctx) -> c_int {
    // SAFETY: as in `shim`.
    ordering(unsafe { nmod_mpoly_ctx_ord(ctx.cast()) })
}

/// `fmpz_mpoly_term_coeff_ref`, which takes the polynomial as mutable and
/// writes nothing.
unsafe extern "C" fn term_coeff_ref(a: Const, i: i64, ctx: Ctx) -> *const Fmpz {
    // SAFETY: as in `shim`.
    unsafe {
        fmpz_mpoly_term_coeff_ref(a.cast_mut().cast(), i, ctx.cast())
            .cast_const()
            .cast()
    }
}
