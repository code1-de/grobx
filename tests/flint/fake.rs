//! A FLINT of the test's own: contexts and polynomials the bridge reaches
//! through functions of FLINT's signatures. A fake `fmpz` is 0 for zero or
//! the address of a boxed `BigInt`, which `fmpz_clear` frees, as FLINT's
//! is 0 or a tagged pointer; the bridge touches one through the table's
//! functions alone.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::mem::offset_of;

use grobx::bridge::flint::{Fmpz, grobx_fmpq_mpoly_fns, grobx_nmod_mpoly_fns};
use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

/// An `nmod_mpoly_ctx`.
#[repr(C)]
pub struct NmodCtx {
    pub nvars: i64,
    pub ord: c_int,
    pub modulus: u64,
}

/// An `nmod_mpoly`: its terms in order, and whether its exponents fit an
/// `slong`.
#[derive(Clone, Debug, Default)]
pub struct Nmod {
    pub terms: Vec<(Vec<u64>, u64)>,
    pub fits: bool,
}

impl Nmod {
    pub fn new(terms: Vec<(Vec<u64>, u64)>) -> Nmod {
        Nmod { terms, fits: true }
    }
}

unsafe fn nmod<'a>(a: *const c_void) -> &'a Nmod {
    unsafe { &*a.cast::<Nmod>() }
}

unsafe fn nmod_mut<'a>(a: *mut c_void) -> &'a mut Nmod {
    unsafe { &mut *a.cast::<Nmod>() }
}

unsafe fn nmod_ctx<'a>(ctx: *const c_void) -> &'a NmodCtx {
    unsafe { &*ctx.cast::<NmodCtx>() }
}

unsafe extern "C" fn nmod_ctx_nvars(ctx: *const c_void) -> i64 {
    unsafe { nmod_ctx(ctx).nvars }
}

unsafe extern "C" fn nmod_ctx_ord(ctx: *const c_void) -> c_int {
    unsafe { nmod_ctx(ctx).ord }
}

unsafe extern "C" fn nmod_ctx_modulus(ctx: *const c_void) -> u64 {
    unsafe { nmod_ctx(ctx).modulus }
}

unsafe extern "C" fn nmod_length(a: *const c_void, _: *const c_void) -> i64 {
    unsafe { nmod(a).terms.len() as i64 }
}

unsafe extern "C" fn nmod_degrees_fit_si(a: *const c_void, _: *const c_void) -> c_int {
    unsafe { c_int::from(nmod(a).fits) }
}

unsafe extern "C" fn nmod_get_term_exp_ui(
    exp: *mut u64,
    a: *const c_void,
    i: i64,
    ctx: *const c_void,
) {
    unsafe {
        let n = nmod_ctx(ctx).nvars as usize;
        let e = &nmod(a).terms[i as usize].0;
        std::slice::from_raw_parts_mut(exp, n).copy_from_slice(e);
    }
}

unsafe extern "C" fn nmod_get_term_coeff_ui(a: *const c_void, i: i64, _: *const c_void) -> u64 {
    unsafe { nmod(a).terms[i as usize].1 }
}

unsafe extern "C" fn nmod_zero(a: *mut c_void, _: *const c_void) {
    unsafe { nmod_mut(a).terms.clear() };
}

unsafe extern "C" fn nmod_fit_length(a: *mut c_void, len: i64, _: *const c_void) {
    unsafe { nmod_mut(a).terms.reserve(len as usize) };
}

unsafe extern "C" fn nmod_push_term_ui_ui(
    a: *mut c_void,
    c: u64,
    exp: *const u64,
    ctx: *const c_void,
) {
    unsafe {
        let n = nmod_ctx(ctx).nvars as usize;
        let e = std::slice::from_raw_parts(exp, n).to_vec();
        nmod_mut(a).terms.push((e, c));
    }
}

/// The table of the fake `nmod_mpoly`.
pub fn nmod_fns() -> grobx_nmod_mpoly_fns {
    grobx_nmod_mpoly_fns {
        ctx_nvars: Some(nmod_ctx_nvars),
        ctx_ord: Some(nmod_ctx_ord),
        ctx_modulus: Some(nmod_ctx_modulus),
        length: Some(nmod_length),
        degrees_fit_si: Some(nmod_degrees_fit_si),
        get_term_exp_ui: Some(nmod_get_term_exp_ui),
        get_term_coeff_ui: Some(nmod_get_term_coeff_ui),
        zero: Some(nmod_zero),
        fit_length: Some(nmod_fit_length),
        push_term_ui_ui: Some(nmod_push_term_ui_ui),
    }
}

thread_local! {
    /// The `fmpz` this thread holds that are not 0, which a test and the
    /// bridge it calls make and free on that thread alone.
    static LIVE: Cell<i64> = const { Cell::new(0) };
}

/// The count of this thread's `fmpz` not yet freed.
pub fn live_fmpz() -> i64 {
    LIVE.get()
}

/// An `fmpz` of the value `x`.
pub fn fmpz(x: BigInt) -> Fmpz {
    if x.is_zero() {
        0
    } else {
        LIVE.set(LIVE.get() + 1);
        Box::into_raw(Box::new(x)) as Fmpz
    }
}

/// The value of the `fmpz` at `f`.
pub unsafe fn value(f: *const Fmpz) -> BigInt {
    unsafe {
        match *f {
            0 => BigInt::ZERO,
            w => (*(w as *const BigInt)).clone(),
        }
    }
}

/// Frees the `fmpz` `w` holds.
fn free(w: Fmpz) {
    if w != 0 {
        LIVE.set(LIVE.get() - 1);
        drop(unsafe { Box::from_raw(w as *mut BigInt) });
    }
}

/// Sets the `fmpz` at `f` to `x`.
unsafe fn set(f: *mut Fmpz, x: BigInt) {
    unsafe {
        free(*f);
        *f = fmpz(x);
    }
}

/// An `fmpz_mpoly_ctx`, and the `fmpq_mpoly_ctx` that holds one alone.
#[repr(C)]
pub struct ZCtx {
    pub nvars: i64,
    pub ord: c_int,
}

#[repr(C)]
pub struct FmpqCtx {
    pub zctx: ZCtx,
}

/// An `fmpz_mpoly`: its terms in order, and whether its exponents fit an
/// `slong`.
#[derive(Debug, Default)]
pub struct Z {
    pub terms: Vec<(Vec<u64>, Fmpz)>,
    pub fits: bool,
}

impl Drop for Z {
    fn drop(&mut self) {
        for &(_, c) in &self.terms {
            free(c);
        }
    }
}

/// An `fmpq_mpoly`: its content, numerator and denominator, and its
/// integer polynomial, as FLINT lays them out.
#[repr(C)]
#[derive(Debug)]
pub struct Fmpq {
    pub content: [Fmpz; 2],
    pub zpoly: Z,
}

impl Drop for Fmpq {
    fn drop(&mut self) {
        free(self.content[0]);
        free(self.content[1]);
    }
}

impl Fmpq {
    /// The polynomial `content` times the integer terms `terms`.
    pub fn new(content: (BigInt, BigInt), terms: Vec<(Vec<u64>, BigInt)>) -> Fmpq {
        Fmpq {
            content: [fmpz(content.0), fmpz(content.1)],
            zpoly: Z {
                terms: terms.into_iter().map(|(e, c)| (e, fmpz(c))).collect(),
                fits: true,
            },
        }
    }

    /// The zero polynomial, as `fmpq_mpoly_init` makes it.
    pub fn zero() -> Fmpq {
        Fmpq::new((BigInt::ZERO, BigInt::one()), Vec::new())
    }

    /// The integer polynomial's terms.
    pub fn integers(&self) -> Vec<(Vec<u64>, BigInt)> {
        self.zpoly
            .terms
            .iter()
            .map(|(e, c)| (e.clone(), unsafe { value(c) }))
            .collect()
    }

    /// The content.
    pub fn content(&self) -> (BigInt, BigInt) {
        unsafe {
            (
                value(&raw const self.content[0]),
                value(&raw const self.content[1]),
            )
        }
    }
}

unsafe fn z<'a>(a: *const c_void) -> &'a Z {
    unsafe { &*a.cast::<Z>() }
}

unsafe fn z_mut<'a>(a: *mut c_void) -> &'a mut Z {
    unsafe { &mut *a.cast::<Z>() }
}

unsafe fn zctx<'a>(ctx: *const c_void) -> &'a ZCtx {
    unsafe { &*ctx.cast::<ZCtx>() }
}

unsafe extern "C" fn z_ctx_nvars(ctx: *const c_void) -> i64 {
    unsafe { zctx(ctx).nvars }
}

unsafe extern "C" fn z_ctx_ord(ctx: *const c_void) -> c_int {
    unsafe { zctx(ctx).ord }
}

unsafe extern "C" fn z_length(a: *const c_void, _: *const c_void) -> i64 {
    unsafe { z(a).terms.len() as i64 }
}

unsafe extern "C" fn z_degrees_fit_si(a: *const c_void, _: *const c_void) -> c_int {
    unsafe { c_int::from(z(a).fits) }
}

unsafe extern "C" fn z_get_term_exp_ui(
    exp: *mut u64,
    a: *const c_void,
    i: i64,
    ctx: *const c_void,
) {
    unsafe {
        let n = zctx(ctx).nvars as usize;
        std::slice::from_raw_parts_mut(exp, n).copy_from_slice(&z(a).terms[i as usize].0);
    }
}

unsafe extern "C" fn z_term_coeff_ref(a: *const c_void, i: i64, _: *const c_void) -> *const Fmpz {
    unsafe { &raw const z(a).terms[i as usize].1 }
}

unsafe extern "C" fn q_zero(a: *mut c_void, _: *const c_void) {
    unsafe {
        let q = &mut *a.cast::<Fmpq>();
        for &(_, c) in &q.zpoly.terms {
            free(c);
        }
        q.zpoly.terms.clear();
        set(&raw mut q.content[0], BigInt::ZERO);
        set(&raw mut q.content[1], BigInt::one());
    }
}

unsafe extern "C" fn z_fit_length(a: *mut c_void, len: i64, _: *const c_void) {
    unsafe { z_mut(a).terms.reserve(len as usize) };
}

unsafe extern "C" fn z_push_term_fmpz_ui(
    a: *mut c_void,
    c: *const Fmpz,
    exp: *const u64,
    ctx: *const c_void,
) {
    unsafe {
        let n = zctx(ctx).nvars as usize;
        let e = std::slice::from_raw_parts(exp, n).to_vec();
        let c = fmpz(value(c));
        z_mut(a).terms.push((e, c));
    }
}

unsafe extern "C" fn fmpz_bits(f: *const Fmpz) -> u64 {
    unsafe { value(f).magnitude().bits() }
}

unsafe extern "C" fn fmpz_sgn(f: *const Fmpz) -> c_int {
    unsafe {
        match value(f).sign() {
            Sign::Minus => -1,
            Sign::NoSign => 0,
            Sign::Plus => 1,
        }
    }
}

unsafe extern "C" fn fmpz_abs(out: *mut Fmpz, f: *const Fmpz) {
    unsafe {
        let x = value(f).abs();
        set(out, x);
    }
}

unsafe extern "C" fn fmpz_neg(out: *mut Fmpz, f: *const Fmpz) {
    unsafe {
        let x = -value(f);
        set(out, x);
    }
}

unsafe extern "C" fn fmpz_one(out: *mut Fmpz) {
    unsafe { set(out, BigInt::one()) };
}

unsafe extern "C" fn fmpz_clear(f: *mut Fmpz) {
    unsafe { set(f, BigInt::ZERO) };
}

/// As FLINT's: the nonnegative integer at `f` into `n` limbs.
unsafe extern "C" fn fmpz_get_ui_array(out: *mut u64, n: i64, f: *const Fmpz) {
    unsafe {
        let x = value(f);
        assert!(!x.is_negative(), "fmpz_get_ui_array of a negative integer");
        let out = std::slice::from_raw_parts_mut(out, n as usize);
        out.fill(0);
        for (o, d) in out.iter_mut().zip(x.magnitude().iter_u64_digits()) {
            *o = d;
        }
    }
}

unsafe extern "C" fn fmpz_set_ui_array(out: *mut Fmpz, limbs: *const u64, n: i64) {
    unsafe {
        let limbs = std::slice::from_raw_parts(limbs, n as usize);
        let x = limbs
            .iter()
            .rev()
            .fold(BigInt::ZERO, |acc, &l| (acc << 64u32) + BigInt::from(l));
        set(out, x);
    }
}

unsafe extern "C" fn fmpq_set_fmpz_frac(q: *mut c_void, num: *const Fmpz, den: *const Fmpz) {
    unsafe {
        let (n, d) = (value(num), value(den));
        assert!(!d.is_zero(), "fmpq_set_fmpz_frac of a denominator 0");
        let g = n.gcd(&d);
        let (mut n, mut d) = (n / &g, d / &g);
        if d.is_negative() {
            (n, d) = (-n, -d);
        }
        let q = q.cast::<Fmpz>();
        set(q, n);
        set(q.add(1), d);
    }
}

/// A polynomial's value: per monomial of a coefficient not 0, its numerator
/// and its positive denominator in lowest terms; over GF(p) the residue over
/// 1.
pub type Value = BTreeMap<Vec<u64>, (BigInt, BigInt)>;

pub fn nmod_value(poly: &Nmod) -> Value {
    poly.terms
        .iter()
        .map(|(e, c)| (e.clone(), (BigInt::from(*c), BigInt::one())))
        .collect()
}

pub fn fmpq_value(poly: &Fmpq) -> Value {
    let (num, den) = poly.content();
    poly.integers()
        .into_iter()
        .map(|(e, integer)| {
            let top = integer * &num;
            let divisor = top.gcd(&den);
            (e, (top / &divisor, &den / &divisor))
        })
        .collect()
}

/// Adds the product of `left` and `right` to `sum`, over GF(p), or over Q for
/// `p` 0.
pub fn add_product(sum: &mut Value, left: &Value, right: &Value, p: u64) {
    for (left_exponents, (left_num, left_den)) in left {
        for (right_exponents, (right_num, right_den)) in right {
            let exponents: Vec<u64> = left_exponents
                .iter()
                .zip(right_exponents)
                .map(|(l, r)| l + r)
                .collect();
            let (old_num, old_den) = sum
                .remove(&exponents)
                .unwrap_or((BigInt::ZERO, BigInt::one()));
            let (new_num, new_den) = (left_num * right_num, left_den * right_den);
            let mut num = old_num * &new_den + new_num * &old_den;
            let den = old_den * new_den;
            if p != 0 {
                num = num.mod_floor(&BigInt::from(p));
            }
            if !num.is_zero() {
                let divisor = num.gcd(&den);
                sum.insert(exponents, (num / &divisor, den / &divisor));
            }
        }
    }
}

/// The table of the fake `fmpq_mpoly`, with its offsets.
pub fn fmpq_fns() -> grobx_fmpq_mpoly_fns {
    grobx_fmpq_mpoly_fns {
        content_offset: offset_of!(Fmpq, content),
        zpoly_offset: offset_of!(Fmpq, zpoly),
        zctx_offset: offset_of!(FmpqCtx, zctx),
        ctx_nvars: Some(z_ctx_nvars),
        ctx_ord: Some(z_ctx_ord),
        length: Some(z_length),
        degrees_fit_si: Some(z_degrees_fit_si),
        get_term_exp_ui: Some(z_get_term_exp_ui),
        term_coeff_ref: Some(z_term_coeff_ref),
        zero: Some(q_zero),
        fit_length: Some(z_fit_length),
        push_term_fmpz_ui: Some(z_push_term_fmpz_ui),
        fmpz_bits: Some(fmpz_bits),
        fmpz_sgn: Some(fmpz_sgn),
        fmpz_abs: Some(fmpz_abs),
        fmpz_neg: Some(fmpz_neg),
        fmpz_one: Some(fmpz_one),
        fmpz_clear: Some(fmpz_clear),
        fmpz_get_ui_array: Some(fmpz_get_ui_array),
        fmpz_set_ui_array: Some(fmpz_set_ui_array),
        fmpq_set_fmpz_frac: Some(fmpq_set_fmpz_frac),
    }
}
