//! The bridge between FLINT's multivariate polynomials and the core's terms
//! (`crate::terms`): `nmod_mpoly` over GF(p) and `fmpq_mpoly` over Q read
//! into an `Instance`, and a `Basis` written into them.
//!
//! The bridge links no FLINT. Its caller hands it the addresses of the
//! polynomials and of their context, and a table of FLINT's functions,
//! which the bridge calls through their pointers: `grobx_flint.h` fills the
//! tables from the FLINT it is compiled against, and grobx's Python module
//! from the libflint python-flint loaded. Over Q the bridge
//! reads and writes the integer polynomial an `fmpq_mpoly` holds beside its
//! content, at the offsets its table names: a generator is read as that
//! integer polynomial, which spans the ideal the generator does, and an
//! element is written as its integers and the content 1 over its leading
//! integer, which makes it monic with no pass over its terms.

use std::ffi::{c_int, c_void};
use std::fmt;
use std::ops::Range;

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;

use crate::limbs::{big, is_negative};
use crate::terms::{
    Basis, Coefficient, Cofactors, Derivation, Element, Instance, TermSink, TermSource,
};
use crate::text::bits_limbs;
use crate::{BadGenerator, Error, MonomialOrder, Outcome, Params};

/// The string of a generator that the bridge cannot read, and its table's
/// functions cannot write: FLINT holds an exponent of it past a word.
const UNREAD: &str = "(an exponent past 2^63 - 1)";

/// FLINT's `ordering_t`: `ORD_LEX`.
pub const ORD_LEX: c_int = 0;
/// FLINT's `ordering_t`: `ORD_DEGLEX`.
pub const ORD_DEGLEX: c_int = 1;
/// FLINT's `ordering_t`: `ORD_DEGREVLEX`.
pub const ORD_DEGREVLEX: c_int = 2;

/// FLINT's `fmpz`, a word that the bridge touches through the table's
/// functions alone. 0 is FLINT's zero, which `fmpz_init` writes.
pub type Fmpz = i64;

type Ctx = *const c_void;
type Poly = *const c_void;
type PolyMut = *mut c_void;

/// What the bridge refuses, or the core's error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// An argument the bridge cannot take: a NULL pointer, a function the
    /// table lacks, a count or order of a context out of range, or a basis
    /// that does not fit the polynomial it is written into.
    Argument(String),
    Call(Error),
}

impl From<Error> for Refusal {
    fn from(e: Error) -> Refusal {
        Refusal::Call(e)
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Argument(message) => f.write_str(message),
            Refusal::Call(e) => e.fmt(f),
        }
    }
}

/// The table's function `$field`, or the refusal that names it.
macro_rules! needed {
    ($fns:expr, $table:literal, $field:ident) => {
        $fns.$field.ok_or_else(|| {
            Refusal::Argument(concat!($table, ".", stringify!($field), " is NULL").to_string())
        })?
    };
}

/// FLINT's functions on `nmod_mpoly`, as `grobx_flint.h` declares them:
/// each the function of FLINT's that its name says.
#[allow(
    non_camel_case_types,
    reason = "the C name that grobx_flint.h declares"
)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct grobx_nmod_mpoly_fns {
    pub ctx_nvars: Option<unsafe extern "C" fn(Ctx) -> i64>,
    pub ctx_ord: Option<unsafe extern "C" fn(Ctx) -> c_int>,
    pub ctx_modulus: Option<unsafe extern "C" fn(Ctx) -> u64>,
    pub length: Option<unsafe extern "C" fn(Poly, Ctx) -> i64>,
    pub degrees_fit_si: Option<unsafe extern "C" fn(Poly, Ctx) -> c_int>,
    pub get_term_exp_ui: Option<unsafe extern "C" fn(*mut u64, Poly, i64, Ctx)>,
    pub get_term_coeff_ui: Option<unsafe extern "C" fn(Poly, i64, Ctx) -> u64>,
    pub zero: Option<unsafe extern "C" fn(PolyMut, Ctx)>,
    pub fit_length: Option<unsafe extern "C" fn(PolyMut, i64, Ctx)>,
    pub push_term_ui_ui: Option<unsafe extern "C" fn(PolyMut, u64, *const u64, Ctx)>,
}

/// FLINT's functions on `fmpq_mpoly`, as `grobx_flint.h` declares them, and
/// the offsets of the fields of FLINT's structs the bridge reaches: each
/// function the one of FLINT's that its name says, those on the integer
/// polynomial and its context `fmpz_mpoly_*`'s.
#[allow(
    non_camel_case_types,
    reason = "the C name that grobx_flint.h declares"
)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct grobx_fmpq_mpoly_fns {
    /// `offsetof(fmpq_mpoly_struct, content)`.
    pub content_offset: usize,
    /// `offsetof(fmpq_mpoly_struct, zpoly)`.
    pub zpoly_offset: usize,
    /// `offsetof(fmpq_mpoly_ctx_struct, zctx)`.
    pub zctx_offset: usize,
    /// `fmpz_mpoly_ctx_nvars`.
    pub ctx_nvars: Option<unsafe extern "C" fn(Ctx) -> i64>,
    /// `fmpz_mpoly_ctx_ord`.
    pub ctx_ord: Option<unsafe extern "C" fn(Ctx) -> c_int>,
    /// `fmpz_mpoly_length`.
    pub length: Option<unsafe extern "C" fn(Poly, Ctx) -> i64>,
    /// `fmpz_mpoly_degrees_fit_si`.
    pub degrees_fit_si: Option<unsafe extern "C" fn(Poly, Ctx) -> c_int>,
    /// `fmpz_mpoly_get_term_exp_ui`.
    pub get_term_exp_ui: Option<unsafe extern "C" fn(*mut u64, Poly, i64, Ctx)>,
    /// `fmpz_mpoly_term_coeff_ref`.
    pub term_coeff_ref: Option<unsafe extern "C" fn(Poly, i64, Ctx) -> *const Fmpz>,
    /// `fmpq_mpoly_zero`, on the `fmpq_mpoly` and its context.
    pub zero: Option<unsafe extern "C" fn(PolyMut, Ctx)>,
    /// `fmpz_mpoly_fit_length`.
    pub fit_length: Option<unsafe extern "C" fn(PolyMut, i64, Ctx)>,
    /// `fmpz_mpoly_push_term_fmpz_ui`.
    pub push_term_fmpz_ui: Option<unsafe extern "C" fn(PolyMut, *const Fmpz, *const u64, Ctx)>,
    /// `fmpz_bits`, whose `flint_bitcnt_t` is a word everywhere, where
    /// `fmpz_size`'s `mp_size_t` is 32 bits on 64-bit Windows.
    pub fmpz_bits: Option<unsafe extern "C" fn(*const Fmpz) -> u64>,
    pub fmpz_sgn: Option<unsafe extern "C" fn(*const Fmpz) -> c_int>,
    pub fmpz_abs: Option<unsafe extern "C" fn(*mut Fmpz, *const Fmpz)>,
    pub fmpz_neg: Option<unsafe extern "C" fn(*mut Fmpz, *const Fmpz)>,
    pub fmpz_one: Option<unsafe extern "C" fn(*mut Fmpz)>,
    pub fmpz_clear: Option<unsafe extern "C" fn(*mut Fmpz)>,
    pub fmpz_get_ui_array: Option<unsafe extern "C" fn(*mut u64, i64, *const Fmpz)>,
    pub fmpz_set_ui_array: Option<unsafe extern "C" fn(*mut Fmpz, *const u64, i64)>,
    /// `fmpq_set_fmpz_frac`, on the content.
    pub fmpq_set_fmpz_frac: Option<unsafe extern "C" fn(*mut c_void, *const Fmpz, *const Fmpz)>,
}

/// The reduced Gröbner basis of `instance` in `order`, the order of the
/// polynomials' context, under `params` but its order, with the cofactors,
/// as terms.
///
/// # Errors
///
/// As `crate::groebner_terms`.
pub fn groebner(
    instance: &Instance,
    order: MonomialOrder,
    params: &Params,
) -> Result<Outcome<Basis, Cofactors, Derivation>, Error> {
    let mut params = params.clone();
    params.order = order;
    crate::groebner_terms(instance, &params)
}

/// Each generator's content over Q, ±num/den, by which the integer
/// polynomial the bridge reads of it is the generator; none over GF(p),
/// where the bridge reads each generator as it is. The engine's cofactors
/// are those of the integer polynomials, and `Fmpq::write_cofactor` turns
/// them into the generators' by these.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contents(Vec<(BigInt, BigUint)>);

/// The bridge of either kind of polynomial.
#[derive(Clone, Copy, Debug)]
pub enum Bridge {
    Nmod(Nmod),
    Fmpq(Fmpq),
}

impl Bridge {
    /// As `Nmod::read` or `Fmpq::read`.
    ///
    /// # Errors
    ///
    /// As `Nmod::read`.
    ///
    /// # Safety
    ///
    /// As `Nmod::read` or `Fmpq::read`, of the bridge's kind.
    pub unsafe fn read(
        &self,
        gens: &[Poly],
        ctx: Ctx,
    ) -> Result<(Instance, MonomialOrder, Contents), Refusal> {
        // SAFETY: the arguments are of the bridge's kind, this function's
        // condition.
        unsafe {
            match self {
                Bridge::Nmod(b) => b.read(gens, ctx),
                Bridge::Fmpq(b) => b.read(gens, ctx),
            }
        }
    }

    /// As `Nmod::write` or `Fmpq::write`.
    ///
    /// # Errors
    ///
    /// As `Nmod::write` or `Fmpq::write`.
    ///
    /// # Safety
    ///
    /// As `Nmod::write` or `Fmpq::write`, of the bridge's kind.
    pub unsafe fn write(
        &self,
        basis: &Basis,
        i: usize,
        poly: PolyMut,
        ctx: Ctx,
    ) -> Result<(), Refusal> {
        // SAFETY: the arguments are of the bridge's kind, this function's
        // condition.
        unsafe {
            match self {
                Bridge::Nmod(b) => b.write(basis, i, poly, ctx),
                Bridge::Fmpq(b) => b.write(basis, i, poly, ctx),
            }
        }
    }

    /// As `Nmod::write_cofactor` or `Fmpq::write_cofactor`.
    ///
    /// # Errors
    ///
    /// As `Nmod::write_cofactor` or `Fmpq::write_cofactor`.
    ///
    /// # Safety
    ///
    /// As `write`.
    pub unsafe fn write_cofactor(
        &self,
        (cofactors, basis, contents): (&Cofactors, &Basis, &Contents),
        entry: (usize, usize),
        poly: PolyMut,
        ctx: Ctx,
    ) -> Result<(), Refusal> {
        // SAFETY: the arguments are of the bridge's kind, this function's
        // condition.
        unsafe {
            match self {
                Bridge::Nmod(b) => b.write_cofactor(cofactors, entry, poly, ctx),
                Bridge::Fmpq(b) => b.write_cofactor((cofactors, basis, contents), entry, poly, ctx),
            }
        }
    }
}

/// `nmod_mpoly`'s bridge: its table, every function present.
#[derive(Clone, Copy, Debug)]
pub struct Nmod {
    ctx_nvars: unsafe extern "C" fn(Ctx) -> i64,
    ctx_ord: unsafe extern "C" fn(Ctx) -> c_int,
    ctx_modulus: unsafe extern "C" fn(Ctx) -> u64,
    length: unsafe extern "C" fn(Poly, Ctx) -> i64,
    degrees_fit_si: unsafe extern "C" fn(Poly, Ctx) -> c_int,
    get_term_exp_ui: unsafe extern "C" fn(*mut u64, Poly, i64, Ctx),
    get_term_coeff_ui: unsafe extern "C" fn(Poly, i64, Ctx) -> u64,
    zero: unsafe extern "C" fn(PolyMut, Ctx),
    fit_length: unsafe extern "C" fn(PolyMut, i64, Ctx),
    push_term_ui_ui: unsafe extern "C" fn(PolyMut, u64, *const u64, Ctx),
}

impl Nmod {
    /// The bridge of `fns`, or the refusal that names a function it lacks.
    ///
    /// # Errors
    ///
    /// `Refusal::Argument` where a function is NULL.
    pub fn new(fns: &grobx_nmod_mpoly_fns) -> Result<Nmod, Refusal> {
        Ok(Nmod {
            ctx_nvars: needed!(fns, "grobx_nmod_mpoly_fns", ctx_nvars),
            ctx_ord: needed!(fns, "grobx_nmod_mpoly_fns", ctx_ord),
            ctx_modulus: needed!(fns, "grobx_nmod_mpoly_fns", ctx_modulus),
            length: needed!(fns, "grobx_nmod_mpoly_fns", length),
            degrees_fit_si: needed!(fns, "grobx_nmod_mpoly_fns", degrees_fit_si),
            get_term_exp_ui: needed!(fns, "grobx_nmod_mpoly_fns", get_term_exp_ui),
            get_term_coeff_ui: needed!(fns, "grobx_nmod_mpoly_fns", get_term_coeff_ui),
            zero: needed!(fns, "grobx_nmod_mpoly_fns", zero),
            fit_length: needed!(fns, "grobx_nmod_mpoly_fns", fit_length),
            push_term_ui_ui: needed!(fns, "grobx_nmod_mpoly_fns", push_term_ui_ui),
        })
    }

    /// The generators `gens` of the context `ctx` as an instance over the
    /// context's modulus, and the context's order. The call refuses a
    /// modulus that is no prime as `Error::Characteristic`.
    ///
    /// # Errors
    ///
    /// `Refusal::Argument` for a NULL pointer or a context whose count of
    /// variables or order is out of range; `Error::Overflow` in a generator
    /// with an exponent past 2^63 − 1.
    ///
    /// # Safety
    ///
    /// `ctx` is NULL or points to an initialized `nmod_mpoly_ctx`, each of
    /// `gens` is NULL or points to an initialized `nmod_mpoly` of it, and the
    /// table's functions are those of the FLINT that initialized them.
    pub unsafe fn read(
        &self,
        gens: &[Poly],
        ctx: Ctx,
    ) -> Result<(Instance, MonomialOrder, Contents), Refusal> {
        if ctx.is_null() {
            return Err(Refusal::Argument("ctx is NULL".to_string()));
        }
        // SAFETY: `ctx` points to an initialized context, this function's
        // condition, and the functions are FLINT's.
        let (nvars, ord, p) = unsafe {
            (
                (self.ctx_nvars)(ctx),
                (self.ctx_ord)(ctx),
                (self.ctx_modulus)(ctx),
            )
        };
        let mut instance = Instance::new(count("the context's variables", nvars)?, p);
        let order = order_of(ord)?;
        for (g, &a) in gens.iter().enumerate() {
            if a.is_null() {
                return Err(Refusal::Argument(format!("generator {g} is NULL")));
            }
            // SAFETY: `a` points to an initialized polynomial of `ctx`, this
            // function's condition.
            if unsafe { (self.degrees_fit_si)(a, ctx) } == 0 {
                return Err(unread(g));
            }
            // SAFETY: as above.
            let len = unsafe { (self.length)(a, ctx) };
            terms_of(g, len)?;
            let variables = instance.variables();
            instance.read(&mut NmodTerms {
                bridge: self,
                a,
                ctx,
                variables,
                terms: 0..len,
            })?;
        }
        Ok((instance, order, Contents::default()))
    }

    /// Writes element `i` of `basis`, a basis over GF(p), into `poly` of
    /// the context `ctx`, which takes its terms in its order.
    ///
    /// # Errors
    ///
    /// `Refusal::Argument` for a NULL pointer, an element past the last, a
    /// basis over Q, or a context of another count of variables.
    ///
    /// # Safety
    ///
    /// `ctx` is NULL or points to an initialized `nmod_mpoly_ctx`, `poly` is
    /// NULL or points to an initialized `nmod_mpoly` of it that nothing else
    /// reads or writes during the call, and the table's functions are those
    /// of the FLINT that initialized them.
    pub unsafe fn write(
        &self,
        basis: &Basis,
        i: usize,
        poly: PolyMut,
        ctx: Ctx,
    ) -> Result<(), Refusal> {
        // SAFETY: `ctx` is NULL or points to an initialized context, this
        // function's condition, and `fit` calls nothing on NULL.
        let element = fit(basis, i, false, poly, ctx, |ctx| unsafe {
            (self.ctx_nvars)(ctx)
        })?;
        // SAFETY: as this function's condition.
        unsafe { self.put(element, basis.variables(), poly, ctx) }
    }

    /// Writes entry (i, j) of `cofactors`, cofactors over GF(p), into `poly`
    /// of the context `ctx`, as `write` writes an element.
    ///
    /// # Errors
    ///
    /// As `write`, an entry past the matrix for an element past the last.
    ///
    /// # Safety
    ///
    /// As `write`.
    pub unsafe fn write_cofactor(
        &self,
        cofactors: &Cofactors,
        (i, j): (usize, usize),
        poly: PolyMut,
        ctx: Ctx,
    ) -> Result<(), Refusal> {
        // SAFETY: as in `write`.
        let entry = fit_entry(cofactors, (i, j), false, poly, ctx, |ctx| unsafe {
            (self.ctx_nvars)(ctx)
        })?;
        // SAFETY: as this function's condition.
        unsafe { self.put(entry, cofactors.variables(), poly, ctx) }
    }

    /// Writes `element`, on `n` variables, into `poly`, which `fit` checked.
    ///
    /// # Safety
    ///
    /// As `write`, `poly` and `ctx` not NULL.
    unsafe fn put(
        &self,
        element: Element<'_>,
        n: usize,
        poly: PolyMut,
        ctx: Ctx,
    ) -> Result<(), Refusal> {
        element.write(&mut NmodSink {
            bridge: self,
            poly,
            ctx,
            exps: vec![0; n],
        })
    }
}

/// The terms of one `nmod_mpoly`, which `Nmod::read` makes: `a` an
/// initialized polynomial of `ctx`, on `variables` variables, `terms` below
/// its length.
struct NmodTerms<'a> {
    bridge: &'a Nmod,
    a: Poly,
    ctx: Ctx,
    variables: usize,
    terms: Range<i64>,
}

impl TermSource for NmodTerms<'_> {
    type Error = Refusal;

    fn next(&mut self, exponents: &mut [u64]) -> Result<Option<Coefficient<'_>>, Refusal> {
        debug_assert_eq!(exponents.len(), self.variables);
        let Some(i) = self.terms.next() else {
            return Ok(None);
        };
        // SAFETY: `i` lies below the length of `a`, a polynomial of `ctx`,
        // and `exponents` holds the context's variables, an exponent each.
        let c = unsafe {
            (self.bridge.get_term_exp_ui)(exponents.as_mut_ptr(), self.a, i, self.ctx);
            (self.bridge.get_term_coeff_ui)(self.a, i, self.ctx)
        };
        Ok(Some(Coefficient::Residue(c)))
    }
}

/// An `nmod_mpoly` being written, which `Nmod::put` makes: `poly` an
/// initialized polynomial of `ctx` that nothing else touches, `exps` an
/// exponent per variable of the context.
struct NmodSink<'a> {
    bridge: &'a Nmod,
    poly: PolyMut,
    ctx: Ctx,
    exps: Vec<u64>,
}

impl TermSink for NmodSink<'_> {
    type Error = Refusal;

    fn begin(&mut self, terms: usize) -> Result<(), Refusal> {
        // SAFETY: `poly` is a polynomial of `ctx`, which nothing else touches.
        unsafe { (self.bridge.zero)(self.poly, self.ctx) };
        let len = length_of(terms)?;
        // SAFETY: as above.
        unsafe { (self.bridge.fit_length)(self.poly, len, self.ctx) };
        Ok(())
    }

    fn term(&mut self, exponents: &[u32], coefficient: Coefficient<'_>) -> Result<(), Refusal> {
        let c = match coefficient {
            Coefficient::Residue(c) => c,
            Coefficient::Integer { .. } | Coefficient::Rational { .. } => {
                return Err(Refusal::Argument(
                    "a term over Q in polynomials over GF(p)".to_string(),
                ));
            }
        };
        widen(&mut self.exps, exponents);
        // SAFETY: `exps` holds the context's variables, an exponent each.
        unsafe { (self.bridge.push_term_ui_ui)(self.poly, c, self.exps.as_ptr(), self.ctx) };
        Ok(())
    }

    fn end(&mut self) -> Result<(), Refusal> {
        Ok(())
    }
}

/// `fmpq_mpoly`'s bridge: its table, every function present.
#[derive(Clone, Copy, Debug)]
pub struct Fmpq {
    content_offset: usize,
    zpoly_offset: usize,
    zctx_offset: usize,
    ctx_nvars: unsafe extern "C" fn(Ctx) -> i64,
    ctx_ord: unsafe extern "C" fn(Ctx) -> c_int,
    length: unsafe extern "C" fn(Poly, Ctx) -> i64,
    degrees_fit_si: unsafe extern "C" fn(Poly, Ctx) -> c_int,
    get_term_exp_ui: unsafe extern "C" fn(*mut u64, Poly, i64, Ctx),
    term_coeff_ref: unsafe extern "C" fn(Poly, i64, Ctx) -> *const Fmpz,
    zero: unsafe extern "C" fn(PolyMut, Ctx),
    fit_length: unsafe extern "C" fn(PolyMut, i64, Ctx),
    push_term_fmpz_ui: unsafe extern "C" fn(PolyMut, *const Fmpz, *const u64, Ctx),
    fmpz_bits: unsafe extern "C" fn(*const Fmpz) -> u64,
    fmpz_sgn: unsafe extern "C" fn(*const Fmpz) -> c_int,
    fmpz_abs: unsafe extern "C" fn(*mut Fmpz, *const Fmpz),
    fmpz_neg: unsafe extern "C" fn(*mut Fmpz, *const Fmpz),
    fmpz_one: unsafe extern "C" fn(*mut Fmpz),
    fmpz_clear: unsafe extern "C" fn(*mut Fmpz),
    fmpz_get_ui_array: unsafe extern "C" fn(*mut u64, i64, *const Fmpz),
    fmpz_set_ui_array: unsafe extern "C" fn(*mut Fmpz, *const u64, i64),
    /// `fmpq_set_fmpz_frac`, on the content.
    set_content: unsafe extern "C" fn(*mut c_void, *const Fmpz, *const Fmpz),
}

impl Fmpq {
    /// The bridge of `fns`, or the refusal that names a function it lacks.
    ///
    /// # Errors
    ///
    /// `Refusal::Argument` where a function is NULL.
    pub fn new(fns: &grobx_fmpq_mpoly_fns) -> Result<Fmpq, Refusal> {
        Ok(Fmpq {
            content_offset: fns.content_offset,
            zpoly_offset: fns.zpoly_offset,
            zctx_offset: fns.zctx_offset,
            ctx_nvars: needed!(fns, "grobx_fmpq_mpoly_fns", ctx_nvars),
            ctx_ord: needed!(fns, "grobx_fmpq_mpoly_fns", ctx_ord),
            length: needed!(fns, "grobx_fmpq_mpoly_fns", length),
            degrees_fit_si: needed!(fns, "grobx_fmpq_mpoly_fns", degrees_fit_si),
            get_term_exp_ui: needed!(fns, "grobx_fmpq_mpoly_fns", get_term_exp_ui),
            term_coeff_ref: needed!(fns, "grobx_fmpq_mpoly_fns", term_coeff_ref),
            zero: needed!(fns, "grobx_fmpq_mpoly_fns", zero),
            fit_length: needed!(fns, "grobx_fmpq_mpoly_fns", fit_length),
            push_term_fmpz_ui: needed!(fns, "grobx_fmpq_mpoly_fns", push_term_fmpz_ui),
            fmpz_bits: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_bits),
            fmpz_sgn: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_sgn),
            fmpz_abs: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_abs),
            fmpz_neg: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_neg),
            fmpz_one: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_one),
            fmpz_clear: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_clear),
            fmpz_get_ui_array: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_get_ui_array),
            fmpz_set_ui_array: needed!(fns, "grobx_fmpq_mpoly_fns", fmpz_set_ui_array),
            set_content: needed!(fns, "grobx_fmpq_mpoly_fns", fmpq_set_fmpz_frac),
        })
    }

    /// The generators `gens` of the context `ctx` as an instance over Q,
    /// each its integer polynomial, and the context's order.
    ///
    /// # Errors
    ///
    /// As `Nmod::read`.
    ///
    /// # Safety
    ///
    /// `ctx` is NULL or points to an initialized `fmpq_mpoly_ctx`, each of
    /// `gens` is NULL or points to an initialized `fmpq_mpoly` of it, the
    /// offsets are those of FLINT's structs, and the table's functions are
    /// those of the FLINT that initialized them.
    pub unsafe fn read(
        &self,
        gens: &[Poly],
        ctx: Ctx,
    ) -> Result<(Instance, MonomialOrder, Contents), Refusal> {
        if ctx.is_null() {
            return Err(Refusal::Argument("ctx is NULL".to_string()));
        }
        let zctx = at(ctx, self.zctx_offset);
        // SAFETY: `zctx` is the integer context of an initialized context,
        // this function's condition, and the functions are FLINT's.
        let (nvars, ord) = unsafe { ((self.ctx_nvars)(zctx), (self.ctx_ord)(zctx)) };
        let mut instance = Instance::new(count("the context's variables", nvars)?, 0);
        let order = order_of(ord)?;
        let mut contents = Vec::with_capacity(gens.len());
        let mut abs: Fmpz = 0;
        let mut limbs: Vec<u64> = Vec::new();
        let read = (|| {
            for (g, &a) in gens.iter().enumerate() {
                if a.is_null() {
                    return Err(Refusal::Argument(format!("generator {g} is NULL")));
                }
                let z = at(a, self.zpoly_offset);
                // SAFETY: `z` is the integer polynomial of an initialized
                // polynomial of `ctx`, this function's condition.
                if unsafe { (self.degrees_fit_si)(z, zctx) } == 0 {
                    return Err(unread(g));
                }
                // SAFETY: as above.
                let len = unsafe { (self.length)(z, zctx) };
                terms_of(g, len)?;
                let variables = instance.variables();
                instance.read(&mut FmpqTerms {
                    bridge: self,
                    z,
                    zctx,
                    variables,
                    terms: 0..len,
                    abs: &mut abs,
                    limbs: &mut limbs,
                })?;
                // The generator is its content, an fmpq, the numerator's
                // fmpz before the denominator's, times its integer
                // polynomial.
                let content = at(a, self.content_offset).cast::<Fmpz>();
                // SAFETY: the content is the fmpq of an initialized
                // polynomial, its two fmpz in turn, and `abs` as above.
                let negative = unsafe { self.magnitude(content, &mut abs, &mut limbs) }?;
                let num = BigInt::from_biguint(sign(negative), big(&limbs));
                // SAFETY: as above, the denominator one fmpz on.
                unsafe { self.magnitude(content.wrapping_add(1), &mut abs, &mut limbs) }?;
                contents.push((num, big(&limbs)));
            }
            Ok(())
        })();
        // SAFETY: `abs` is an fmpz, 0 or what fmpz_abs wrote.
        unsafe { (self.fmpz_clear)(&raw mut abs) };
        read?;
        Ok((instance, order, Contents(contents)))
    }

    /// Whether the fmpz `c` is negative, its magnitude's limbs written to
    /// `limbs` through `abs`.
    ///
    /// # Errors
    ///
    /// `Refusal::Argument` for a magnitude past the address space.
    ///
    /// # Safety
    ///
    /// `c` points to an initialized fmpz and `abs` is an fmpz, of the FLINT
    /// of the table's functions.
    unsafe fn magnitude(
        &self,
        c: *const Fmpz,
        abs: &mut Fmpz,
        limbs: &mut Vec<u64>,
    ) -> Result<bool, Refusal> {
        // SAFETY: as this function's condition.
        let (negative, bits) = unsafe {
            (self.fmpz_abs)(abs, c);
            ((self.fmpz_sgn)(c) < 0, (self.fmpz_bits)(abs))
        };
        let size = usize::try_from(bits_limbs(bits)).map_err(|_| {
            Refusal::Argument(format!(
                "a coefficient of {bits} bits past the address space"
            ))
        })?;
        limbs.resize(size, 0);
        if size > 0 {
            let n = length_of(size)?;
            // SAFETY: `limbs` holds the `size` limbs of |c|.
            unsafe { (self.fmpz_get_ui_array)(limbs.as_mut_ptr(), n, abs) };
        }
        Ok(negative)
    }

    /// Writes element `i` of `basis`, a basis over Q, into `poly` of the
    /// context `ctx`, monic: its integers, the leading one positive, times
    /// the content 1 over the leading integer.
    ///
    /// # Errors
    ///
    /// As `Nmod::write`, a basis over GF(p) in place of one over Q.
    ///
    /// # Safety
    ///
    /// `ctx` is NULL or points to an initialized `fmpq_mpoly_ctx`, `poly` is
    /// NULL or points to an initialized `fmpq_mpoly` of it that nothing else
    /// reads or writes during the call, the offsets are those of FLINT's
    /// structs, and the table's functions are those of the FLINT that
    /// initialized them.
    pub unsafe fn write(
        &self,
        basis: &Basis,
        i: usize,
        poly: PolyMut,
        ctx: Ctx,
    ) -> Result<(), Refusal> {
        // SAFETY: `ctx` is NULL or points to an initialized context, this
        // function's condition, and `fit` calls nothing on NULL.
        let element = fit(basis, i, true, poly, ctx, |ctx| unsafe {
            (self.ctx_nvars)(at(ctx, self.zctx_offset))
        })?;
        // SAFETY: as this function's condition, which `fit` checked.
        let writer = unsafe { self.writer(basis.variables(), poly, ctx) };
        element.write(&mut FmpqElement {
            writer,
            lead: Vec::new(),
        })
    }

    /// Writes the cofactor of generator `j` in element `i` of `basis`, both
    /// as `write` writes them, into `poly` of the context `ctx`: entry
    /// (i, j) of `cofactors`, the engine's of the generator's integer
    /// polynomial in the element's integers, over the generator's content in
    /// `contents` and the element's leading integer. FLINT holds it as an
    /// integer polynomial whose integers have no common factor, the leading
    /// one positive, times the content.
    ///
    /// # Errors
    ///
    /// As `write`, an entry past the matrix for an element past the last.
    ///
    /// # Safety
    ///
    /// As `write`.
    pub unsafe fn write_cofactor(
        &self,
        (cofactors, basis, contents): (&Cofactors, &Basis, &Contents),
        (i, j): (usize, usize),
        poly: PolyMut,
        ctx: Ctx,
    ) -> Result<(), Refusal> {
        // SAFETY: as in `write`.
        let entry = fit_entry(cofactors, (i, j), true, poly, ctx, |ctx| unsafe {
            (self.ctx_nvars)(at(ctx, self.zctx_offset))
        })?;
        // The entry times den_j/(num_j·lead_i). A zero generator, of content
        // 0, takes 1 for its content, the entry over lead_i alone: any
        // cofactor multiplies it.
        let lead = match basis
            .element(i)
            .and_then(|e| e.terms().next())
            .map(|t| t.coefficient)
        {
            Some(Coefficient::Integer { magnitude, .. }) => big(magnitude),
            Some(Coefficient::Residue(_) | Coefficient::Rational { .. }) | None => {
                return Err(Refusal::Argument(format!(
                    "element {i} of a basis over Q has no leading integer"
                )));
            }
        };
        let one = (BigInt::from(1u8), BigUint::from(1u8));
        let (num_j, den_j) = contents
            .0
            .get(j)
            .filter(|(n, _)| n.magnitude().bits() > 0)
            .unwrap_or(&one);
        // SAFETY: as this function's condition, which `fit_entry` checked.
        let writer = unsafe { self.writer(cofactors.variables(), poly, ctx) };
        entry.write(&mut FmpqCofactor {
            writer,
            num_j,
            den_j,
            lead,
            rationals: Vec::new(),
        })
    }

    /// A writer of `poly`, on `n` variables.
    ///
    /// # Safety
    ///
    /// As `write`, `poly` and `ctx` not NULL, which `fit` checked, and `n`
    /// the context's variables; both outlive the writer.
    unsafe fn writer(&self, n: usize, poly: PolyMut, ctx: Ctx) -> FmpqWriter<'_> {
        FmpqWriter {
            bridge: self,
            poly,
            ctx,
            exps: vec![0; n],
            c: 0,
            top: 0,
            bottom: 0,
        }
    }
}

/// The terms of one `fmpq_mpoly`'s integer polynomial, which `Fmpq::read`
/// makes: `z` an initialized integer polynomial of `zctx`, on `variables`
/// variables, `terms` below its length, and `abs` an fmpz of the FLINT of
/// the bridge's functions.
struct FmpqTerms<'a> {
    bridge: &'a Fmpq,
    z: Poly,
    zctx: Ctx,
    variables: usize,
    terms: Range<i64>,
    abs: &'a mut Fmpz,
    limbs: &'a mut Vec<u64>,
}

impl TermSource for FmpqTerms<'_> {
    type Error = Refusal;

    fn next(&mut self, exponents: &mut [u64]) -> Result<Option<Coefficient<'_>>, Refusal> {
        debug_assert_eq!(exponents.len(), self.variables);
        let Some(i) = self.terms.next() else {
            return Ok(None);
        };
        // SAFETY: `i` lies below the length, so the coefficient is an fmpz
        // of `z`, `abs` is an fmpz, and `exponents` holds the context's
        // variables, an exponent each.
        let negative = unsafe {
            (self.bridge.get_term_exp_ui)(exponents.as_mut_ptr(), self.z, i, self.zctx);
            let c = (self.bridge.term_coeff_ref)(self.z, i, self.zctx);
            self.bridge.magnitude(c, self.abs, self.limbs)
        }?;
        Ok(Some(Coefficient::Integer {
            negative,
            magnitude: self.limbs,
        }))
    }
}

/// An `fmpq_mpoly` being written, which `Fmpq::writer` makes: the integers
/// of its integer polynomial, term by term in the context's order, then its
/// content. A polynomial of no term is zero, with no content to write.
struct FmpqWriter<'a> {
    bridge: &'a Fmpq,
    poly: PolyMut,
    ctx: Ctx,
    /// An exponent per variable of the context.
    exps: Vec<u64>,
    /// The fmpz the writes go through, 0 or what the table's functions wrote.
    c: Fmpz,
    top: Fmpz,
    bottom: Fmpz,
}

impl FmpqWriter<'_> {
    /// Starts the polynomial, of `terms` terms.
    fn start(&mut self, terms: usize) -> Result<(), Refusal> {
        // SAFETY: `poly` is a polynomial of `ctx`, which nothing else touches.
        unsafe { (self.bridge.zero)(self.poly, self.ctx) };
        if terms == 0 {
            return Ok(());
        }
        let z = at_mut(self.poly, self.bridge.zpoly_offset);
        let zctx = at(self.ctx, self.bridge.zctx_offset);
        let len = length_of(terms)?;
        // SAFETY: `z` is the integer polynomial of `poly`.
        unsafe { (self.bridge.fit_length)(z, len, zctx) };
        Ok(())
    }

    /// Appends the integer ±`magnitude`, not 0, times the monomial of
    /// `exponents`.
    fn push(
        &mut self,
        negative: bool,
        magnitude: &[u64],
        exponents: &[u32],
    ) -> Result<(), Refusal> {
        let size = length_of(magnitude.len())?;
        if size == 0 {
            return Err(Refusal::Argument(
                "a term whose coefficient is 0".to_string(),
            ));
        }
        widen(&mut self.exps, exponents);
        let z = at_mut(self.poly, self.bridge.zpoly_offset);
        let zctx = at(self.ctx, self.bridge.zctx_offset);
        let c = &raw mut self.c;
        // SAFETY: `c` is an fmpz that the writer's drop clears, `magnitude`
        // holds `size` limbs, `z` is the integer polynomial of `poly`, and
        // `exps` holds the context's variables, an exponent each.
        unsafe {
            (self.bridge.fmpz_set_ui_array)(c, magnitude.as_ptr(), size);
            if negative {
                (self.bridge.fmpz_neg)(c, c);
            }
            (self.bridge.push_term_fmpz_ui)(z, c, self.exps.as_ptr(), zctx);
        }
        Ok(())
    }

    /// Ends a polynomial of at least one term with `content`.
    fn finish(&mut self, content: Content<'_>) -> Result<(), Refusal> {
        let (negative, num, den) = match content {
            Content::OneOver(den) => (false, None, den),
            Content::Fraction { negative, num, den } => (negative, Some(num), den),
        };
        let den_size = length_of(den.len())?;
        let top = &raw mut self.top;
        // SAFETY: `top` and `bottom` are fmpz that the writer's drop clears,
        // `num` and `den` hold their limbs, and the content is the fmpq of
        // `poly`, at its offset.
        unsafe {
            match num {
                None => (self.bridge.fmpz_one)(top),
                Some(num) => {
                    (self.bridge.fmpz_set_ui_array)(top, num.as_ptr(), length_of(num.len())?);
                }
            }
            if negative {
                (self.bridge.fmpz_neg)(top, top);
            }
            (self.bridge.fmpz_set_ui_array)(&raw mut self.bottom, den.as_ptr(), den_size);
            (self.bridge.set_content)(
                at_mut(self.poly, self.bridge.content_offset),
                top,
                &raw const self.bottom,
            );
        }
        Ok(())
    }
}

impl Drop for FmpqWriter<'_> {
    fn drop(&mut self) {
        // SAFETY: each is an fmpz, 0 or what the table's functions wrote.
        unsafe {
            (self.bridge.fmpz_clear)(&raw mut self.c);
            (self.bridge.fmpz_clear)(&raw mut self.top);
            (self.bridge.fmpz_clear)(&raw mut self.bottom);
        }
    }
}

/// A basis element being written, monic: its integers times the content 1
/// over the leading one, `lead`, empty before the first term.
struct FmpqElement<'a> {
    writer: FmpqWriter<'a>,
    lead: Vec<u64>,
}

impl TermSink for FmpqElement<'_> {
    type Error = Refusal;

    fn begin(&mut self, terms: usize) -> Result<(), Refusal> {
        self.writer.start(terms)
    }

    fn term(&mut self, exponents: &[u32], coefficient: Coefficient<'_>) -> Result<(), Refusal> {
        let (negative, magnitude) = match coefficient {
            Coefficient::Integer {
                negative,
                magnitude,
            } => (negative, magnitude),
            Coefficient::Residue(_) | Coefficient::Rational { .. } => {
                return Err(Refusal::Argument(
                    "a basis over Q of other terms than integers".to_string(),
                ));
            }
        };
        if self.lead.is_empty() {
            self.lead.extend_from_slice(magnitude);
        }
        self.writer.push(negative, magnitude, exponents)
    }

    fn end(&mut self) -> Result<(), Refusal> {
        if self.lead.is_empty() {
            return Ok(());
        }
        self.writer.finish(Content::OneOver(&self.lead))
    }
}

/// A cofactor being written: the engine's entry times `den_j/(num_j·lead_i)`,
/// `num_j`/`den_j` the generator's content and `lead` the element's leading
/// integer. The content of the whole needs every term, so the terms gather in
/// `rationals`, each its numerator, its denominator, and its exponents, and
/// `end` writes them.
struct FmpqCofactor<'a> {
    writer: FmpqWriter<'a>,
    num_j: &'a BigInt,
    den_j: &'a BigUint,
    lead: BigUint,
    rationals: Vec<(BigInt, BigUint, Vec<u32>)>,
}

impl TermSink for FmpqCofactor<'_> {
    type Error = Refusal;

    fn begin(&mut self, terms: usize) -> Result<(), Refusal> {
        self.rationals.reserve(terms);
        Ok(())
    }

    fn term(&mut self, exponents: &[u32], coefficient: Coefficient<'_>) -> Result<(), Refusal> {
        match coefficient {
            Coefficient::Rational {
                negative,
                numerator,
                denominator,
            } => {
                let top = BigInt::from_biguint(sign(negative), big(numerator))
                    * BigInt::from(self.den_j.clone())
                    * BigInt::from_biguint(self.num_j.sign(), BigUint::from(1u8));
                let below = big(denominator) * self.num_j.magnitude() * &self.lead;
                self.rationals.push((top, below, exponents.to_vec()));
                Ok(())
            }
            Coefficient::Residue(_) | Coefficient::Integer { .. } => Err(Refusal::Argument(
                "cofactors over Q of other terms than rationals".to_string(),
            )),
        }
    }

    fn end(&mut self) -> Result<(), Refusal> {
        // Over the common denominator d, divided by the integers' gcd g and
        // the leading one's sign s: the integers n_k·(d/d_k)/(s·g), and the
        // content s·g/d.
        let common = self
            .rationals
            .iter()
            .fold(BigUint::from(1u8), |acc, (_, below, _)| acc.lcm(below));
        let scaled: Vec<BigInt> = self
            .rationals
            .iter()
            .map(|(top, below, _)| top * BigInt::from(&common / below))
            .collect();
        let gcd = scaled
            .iter()
            .fold(BigUint::from(0u8), |acc, x| acc.gcd(x.magnitude()));
        let lead = scaled.first().map_or(Sign::Plus, BigInt::sign);
        let unit = BigInt::from_biguint(lead, gcd.clone());
        self.writer.start(scaled.len())?;
        for (x, (_, _, exponents)) in scaled.iter().zip(&self.rationals) {
            let primitive = x / &unit;
            self.writer.push(
                is_negative(&primitive),
                &primitive.magnitude().to_u64_digits(),
                exponents,
            )?;
        }
        if scaled.is_empty() {
            return Ok(());
        }
        self.writer.finish(Content::Fraction {
            negative: is_negative(&unit),
            num: &gcd.to_u64_digits(),
            den: &common.to_u64_digits(),
        })
    }
}

/// The content of a polynomial over Q that `FmpqWriter::finish` writes.
#[derive(Clone, Copy, Debug)]
enum Content<'a> {
    /// 1 over the integer of these limbs: a basis element's, monic.
    OneOver(&'a [u64]),
    /// ±num/den, each its limbs, a minus where `negative`.
    Fraction {
        negative: bool,
        num: &'a [u64],
        den: &'a [u64],
    },
}

/// The sign of a magnitude a flag calls negative.
fn sign(negative: bool) -> Sign {
    if negative { Sign::Minus } else { Sign::Plus }
}

/// Element `i` of `basis`, which is over Q where `over_q` and over GF(p)
/// where not, checked against `poly` and the context `ctx`, whose
/// variables `nvars` counts.
fn fit(
    basis: &Basis,
    i: usize,
    over_q: bool,
    poly: PolyMut,
    ctx: Ctx,
    nvars: impl FnOnce(Ctx) -> i64,
) -> Result<Element<'_>, Refusal> {
    let element = basis.element(i).ok_or_else(|| {
        Refusal::Argument(format!(
            "element {i} past the basis's {len}",
            len = basis.len()
        ))
    });
    fitted(
        "a basis",
        (basis.over_q(), basis.variables()),
        element,
        over_q,
        poly,
        ctx,
        nvars,
    )
}

/// Entry (i, j) of `cofactors`, checked as `fit` checks an element.
fn fit_entry(
    cofactors: &Cofactors,
    (i, j): (usize, usize),
    over_q: bool,
    poly: PolyMut,
    ctx: Ctx,
    nvars: impl FnOnce(Ctx) -> i64,
) -> Result<Element<'_>, Refusal> {
    let entry = cofactors.entry(i, j).ok_or_else(|| {
        Refusal::Argument(format!(
            "entry ({i}, {j}) past the cofactors' {rows} rows of {columns}",
            rows = cofactors.rows(),
            columns = cofactors.columns()
        ))
    });
    fitted(
        "cofactors",
        (cofactors.over_q(), cofactors.variables()),
        entry,
        over_q,
        poly,
        ctx,
        nvars,
    )
}

/// `element` of `what`, over Q or GF(p) and on the variables `have` says,
/// checked against `poly` and the context `ctx`, as `fit` says.
fn fitted<'e>(
    what: &str,
    (have_q, have_n): (bool, usize),
    element: Result<Element<'e>, Refusal>,
    over_q: bool,
    poly: PolyMut,
    ctx: Ctx,
    nvars: impl FnOnce(Ctx) -> i64,
) -> Result<Element<'e>, Refusal> {
    if poly.is_null() {
        return Err(Refusal::Argument("poly is NULL".to_string()));
    }
    if ctx.is_null() {
        return Err(Refusal::Argument("ctx is NULL".to_string()));
    }
    if have_q != over_q {
        let (field, poly) = if over_q {
            ("GF(p)", "an fmpq_mpoly")
        } else {
            ("Q", "an nmod_mpoly")
        };
        return Err(Refusal::Argument(format!(
            "{what} over {field} does not go into {poly}"
        )));
    }
    let n = count("the context's variables", nvars(ctx))?;
    if n != have_n {
        return Err(Refusal::Argument(format!(
            "{what} on {have_n} variables does not go into a context of {n}"
        )));
    }
    element
}

/// `n` as a count of `what`, or the refusal of a negative one.
fn count(what: &str, n: i64) -> Result<usize, Refusal> {
    usize::try_from(n).map_err(|_| Refusal::Argument(format!("{what} number {n}")))
}

/// Refuses a negative count `n` of the terms of the generator `g`.
fn terms_of(g: usize, n: i64) -> Result<(), Refusal> {
    match usize::try_from(n) {
        Ok(_) => Ok(()),
        Err(_) => Err(Refusal::Argument(format!("generator {g} has {n} terms"))),
    }
}

/// `Error::Overflow` in the generator `g`, which the bridge cannot read.
fn unread(g: usize) -> Refusal {
    Error::Overflow {
        at: Some(BadGenerator::new(g, UNREAD)),
    }
    .into()
}

/// `n` as FLINT's `slong`.
fn length_of(n: usize) -> Result<i64, Refusal> {
    i64::try_from(n).map_err(|_| Refusal::Argument(format!("{n} past FLINT's slong")))
}

/// The core's order of FLINT's `ordering_t` `ord`.
fn order_of(ord: c_int) -> Result<MonomialOrder, Refusal> {
    match ord {
        ORD_LEX => Ok(MonomialOrder::Lex),
        ORD_DEGLEX => Ok(MonomialOrder::Deglex),
        ORD_DEGREVLEX => Ok(MonomialOrder::Grevlex),
        other => Err(Refusal::Argument(format!(
            "the context's order {other}: ORD_LEX, ORD_DEGLEX, or ORD_DEGREVLEX"
        ))),
    }
}

/// `exponents` into FLINT's words.
fn widen(out: &mut [u64], exponents: &[u32]) {
    debug_assert_eq!(out.len(), exponents.len());
    for (o, &e) in out.iter_mut().zip(exponents) {
        *o = u64::from(e);
    }
}

/// The address `bytes` past `base`.
fn at(base: *const c_void, bytes: usize) -> *const c_void {
    base.cast::<u8>().wrapping_add(bytes).cast()
}

/// The address `bytes` past `base`.
fn at_mut(base: *mut c_void, bytes: usize) -> *mut c_void {
    base.cast::<u8>().wrapping_add(bytes).cast()
}
