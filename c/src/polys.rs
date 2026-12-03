//! The C interface's call on polynomials as flat arrays (`grobx_polys`), for
//! a caller that holds polynomials of its own: their terms read into the
//! core's `Instance`, and the basis and the cofactors the core returns as
//! terms written into arrays the library owns until
//! `grobx_polys_result_free`. Each coefficient is an integer as GMP's mpz
//! holds it, a signed limb count and the limbs, so that a caller on GMP
//! copies its integers without a conversion.

use std::ffi::{CString, c_char, c_int};
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::slice;

use grobx::terms::{Basis, Coefficient, Cofactors, Element, Instance};

use crate::{
    GROBX_ARGUMENT, GROBX_ERROR, GROBX_KNOWN_FLAGS, GROBX_OK, GROBX_PANIC, GROBX_SIZE,
    GROBX_STOP_NONE, argument, error_text, free_texts, grobx_params, handed, missing, order_of,
    panicked, params_of, unfinished,
};

/// Polynomials as flat arrays, as `grobx.h` declares them.
#[allow(non_camel_case_types, reason = "the C name that grobx.h declares")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct grobx_polys {
    pub npolys: usize,
    pub nvars: usize,
    /// `npolys` ends, each one past its polynomial's last term.
    pub ends: *const usize,
    /// `nvars` a term.
    pub exponents: *const u32,
    /// A term's numerator's limb count, with its sign.
    pub sizes: *const i32,
    pub limbs: *const u64,
    /// NULL: every denominator 1.
    pub den_sizes: *const i32,
    pub den_limbs: *const u64,
}

impl grobx_polys {
    /// No polynomial, every pointer NULL.
    const NONE: grobx_polys = grobx_polys {
        npolys: 0,
        nvars: 0,
        ends: ptr::null(),
        exponents: ptr::null(),
        sizes: ptr::null(),
        limbs: ptr::null(),
        den_sizes: ptr::null(),
        den_limbs: ptr::null(),
    };
}

/// The arrays a `grobx_polys_result`'s polynomials point into.
#[allow(non_camel_case_types, reason = "the C name that grobx.h declares")]
pub struct grobx_polys_store {
    basis: Flat,
    cofactors: Flat,
}

/// What `grobx_groebner_polys` returns, as `grobx.h` declares it. Every
/// pointer is the library's, NULL where there is none.
#[allow(non_camel_case_types, reason = "the C name that grobx.h declares")]
#[repr(C)]
#[derive(Debug)]
pub struct grobx_polys_result {
    /// The basis; no polynomial where the status is not `GROBX_OK`.
    pub basis: grobx_polys,
    /// The cofactors, row after row, where asked for and the status is
    /// `GROBX_OK`; else no polynomial.
    pub cofactors: grobx_polys,
    /// As `grobx_result`'s fields of the same names.
    pub stopped: c_int,
    pub flaw: *mut c_char,
    pub error: *mut c_char,
    pub report: *mut c_char,
    /// `GROBX_KNOWN_FLAGS`.
    pub flags: u64,
    /// The arrays of `basis` and `cofactors`.
    pub store: *mut grobx_polys_store,
}

/// The reduced Gröbner basis of the polynomials `gens` over GF(p) for a
/// prime `characteristic`, or over Q for 0, under `params`, written to
/// `*result`, and the status: as `grobx_groebner`'s. A NULL `result` is
/// `GROBX_ARGUMENT`, and nothing is written.
///
/// # Safety
///
/// `gens` is NULL or points to a `grobx_polys` whose pointers each are
/// NULL or point to as many elements as `grobx.h` says. `params` is as
/// `grobx_groebner` takes it. `result` is NULL or points to storage for a
/// `grobx_polys_result`, whose old contents are neither read nor freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn grobx_groebner_polys(
    gens: *const grobx_polys,
    characteristic: u64,
    params: *const grobx_params,
    result: *mut grobx_polys_result,
) -> c_int {
    if result.is_null() {
        return GROBX_ARGUMENT;
    }
    // SAFETY: the arguments are as `call` takes them, this function's
    // condition.
    let called = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        call(gens, characteristic, params)
    }));
    let (status, filled) = match called {
        Ok(Ok(ended)) => ended,
        Ok(Err((status, message))) => (status, failed(message)),
        Err(payload) => (GROBX_PANIC, failed(panicked(&*payload))),
    };
    // SAFETY: `result` is not NULL and points to storage for a
    // grobx_polys_result, this function's condition; `write` reads or drops
    // nothing it held.
    unsafe { result.write(filled) };
    status
}

/// The call: `gens` read into an instance, the crate's `groebner_terms`,
/// and its status and C result.
///
/// # Safety
///
/// As `grobx_groebner_polys`'s `gens` and `params`.
unsafe fn call(
    gens: *const grobx_polys,
    characteristic: u64,
    params: *const grobx_params,
) -> Result<(c_int, grobx_polys_result), (c_int, String)> {
    // SAFETY: `params` is NULL or points to a grobx_params.
    let Some(given) = (unsafe { params.as_ref() }) else {
        return Err(argument("params is NULL".to_string()));
    };
    // SAFETY: `given`'s `cancel` and `blocks` are as `params_of` and
    // `order_of` take them, this function's condition.
    let params = unsafe { params_of(given, || order_of(given)) }?;
    // SAFETY: `gens` is NULL or points to a grobx_polys.
    let gens = unsafe { gens.as_ref() }.ok_or_else(|| argument("gens is NULL".to_string()))?;
    // SAFETY: `gens`'s pointers are as `instance_of` takes them.
    let instance = unsafe { instance_of(gens, characteristic) }?;
    let outcome = match grobx::groebner_terms(&instance, &params) {
        Ok(outcome) => outcome,
        Err(e) => {
            let (status, u) = unfinished(e)?;
            let filled = grobx_polys_result {
                basis: grobx_polys::NONE,
                cofactors: grobx_polys::NONE,
                stopped: u.stopped,
                flaw: u.flaw,
                error: u.error,
                report: u.report,
                flags: GROBX_KNOWN_FLAGS,
                store: ptr::null_mut(),
            };
            return Ok((status, filled));
        }
    };
    let cofactors = match outcome.cofactors {
        None if params.options.cofactors => return Err(missing("cofactors")),
        None => Flat::new(0, false),
        Some(c) => Flat::of_cofactors(&c)?,
    };
    let store = Box::new(grobx_polys_store {
        basis: Flat::of_basis(&outcome.basis)?,
        cofactors,
    });
    let report = outcome.report.map(|t| handed(t, "report")).transpose()?;
    let filled = grobx_polys_result {
        basis: store.basis.view(),
        cofactors: store.cofactors.view(),
        stopped: GROBX_STOP_NONE,
        flaw: ptr::null_mut(),
        error: ptr::null_mut(),
        report: report.map_or(ptr::null_mut(), CString::into_raw),
        flags: GROBX_KNOWN_FLAGS,
        store: Box::into_raw(store),
    };
    Ok((GROBX_OK, filled))
}

/// The C result of a call that returned no outcome: `message` alone.
fn failed(message: String) -> grobx_polys_result {
    grobx_polys_result {
        basis: grobx_polys::NONE,
        cofactors: grobx_polys::NONE,
        stopped: GROBX_STOP_NONE,
        flaw: ptr::null_mut(),
        error: error_text(message).into_raw(),
        report: ptr::null_mut(),
        flags: GROBX_KNOWN_FLAGS,
        store: ptr::null_mut(),
    }
}

/// The instance of the polynomials `gens` over `characteristic`, each a
/// generator, or `GROBX_ARGUMENT` for what `grobx.h` says the call refuses
/// of them. The core refuses the characteristic, a count of variables, and
/// a denominator 0, as it refuses them in a text.
///
/// # Safety
///
/// Each pointer of `gens` is NULL or points to as many elements as
/// `grobx.h` says.
unsafe fn instance_of(
    gens: &grobx_polys,
    characteristic: u64,
) -> Result<Instance, (c_int, String)> {
    let n = gens.nvars;
    // SAFETY: `ends` points to `npolys` ends, this function's condition.
    let ends = unsafe { elements(gens.ends, gens.npolys, "gens->ends") }?;
    let mut terms = 0;
    for (k, &end) in ends.iter().enumerate() {
        if end < terms {
            return Err(argument(format!(
                "gens->ends[{k}] {end} is below the end before it, {terms}"
            )));
        }
        terms = end;
    }
    let width = terms
        .checked_mul(n)
        .ok_or_else(|| argument(format!("{terms} terms of {n} exponents are past size_t")))?;
    // SAFETY: as `ends`.
    let exponents = unsafe { elements(gens.exponents, width, "gens->exponents") }?;
    // SAFETY: as `ends`.
    let sizes = unsafe { elements(gens.sizes, terms, "gens->sizes") }?;
    // SAFETY: as `ends`.
    let limbs = unsafe { elements(gens.limbs, limb_count(sizes, "gens->sizes")?, "gens->limbs") }?;
    let mut numerators = Integers {
        sizes,
        limbs,
        at: 0,
    };
    let mut denominators = if gens.den_sizes.is_null() {
        None
    } else {
        // SAFETY: as `ends`.
        let sizes = unsafe { elements(gens.den_sizes, terms, "gens->den_sizes") }?;
        if let Some(t) = sizes.iter().position(|&s| s < 0) {
            return Err(argument(format!(
                "gens->den_sizes[{t}] {s}: a denominator's sign is its numerator's",
                s = sizes[t]
            )));
        }
        let count = limb_count(sizes, "gens->den_sizes")?;
        // SAFETY: as `ends`.
        let limbs = unsafe { elements(gens.den_limbs, count, "gens->den_limbs") }?;
        Some(Integers {
            sizes,
            limbs,
            at: 0,
        })
    };
    let mut instance = Instance::new(n, characteristic);
    let mut t = 0;
    for &end in ends {
        for term in t..end {
            let powers = &exponents[term * n..(term + 1) * n];
            let (negative, numerator) = numerators.next(term)?;
            let slots = match &mut denominators {
                None if !negative && numerator.len() <= 1 => {
                    instance.push_integer(numerator.first().copied().unwrap_or(0))
                }
                None => instance.push_rational(negative, numerator, &[1]),
                Some(d) => {
                    let (_, denominator) = d.next(term)?;
                    instance.push_rational(negative, numerator, denominator)
                }
            };
            for (slot, &e) in slots.iter_mut().zip(powers) {
                *slot = u64::from(e);
            }
        }
        t = end;
        instance.end_generator();
    }
    Ok(instance)
}

/// The integers of one array of `grobx_polys`: a signed limb count a term,
/// and the limbs back to back, read from `at` on.
struct Integers<'a> {
    sizes: &'a [i32],
    limbs: &'a [u64],
    at: usize,
}

impl<'a> Integers<'a> {
    /// Term `t`'s sign and magnitude, the terms before it read.
    fn next(&mut self, t: usize) -> Result<(bool, &'a [u64]), (c_int, String)> {
        let size = self.sizes[t];
        let len = magnitude(size)?;
        let end = self.at + len;
        let limbs = self.limbs.get(self.at..end).ok_or_else(|| {
            (
                GROBX_ERROR,
                format!(
                    "term {t}'s limbs end at {end}, past {n}",
                    n = self.limbs.len()
                ),
            )
        })?;
        self.at = end;
        Ok((size < 0, limbs))
    }
}

/// The limbs the signed counts `sizes` hold in all, or `GROBX_ARGUMENT`
/// where they are past `size_t`.
fn limb_count(sizes: &[i32], what: &str) -> Result<usize, (c_int, String)> {
    sizes.iter().try_fold(0_usize, |sum, &s| {
        sum.checked_add(magnitude(s)?)
            .ok_or_else(|| argument(format!("the limbs of {what} are past size_t")))
    })
}

/// The limb count of the signed count `size`.
fn magnitude(size: i32) -> Result<usize, (c_int, String)> {
    usize::try_from(size.unsigned_abs())
        .map_err(|_| argument(format!("a size {size} is past size_t")))
}

/// The `len` elements at `ptr`, or `GROBX_ARGUMENT` naming `what` where
/// `ptr` is NULL and `len` is not 0, or where they are more bytes than a
/// slice holds.
///
/// # Safety
///
/// `ptr` is NULL or points to `len` elements that outlive the call.
unsafe fn elements<'a, T>(
    ptr: *const T,
    len: usize,
    what: &str,
) -> Result<&'a [T], (c_int, String)> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(argument(format!("{what} is NULL and holds {len} elements")));
    }
    if len
        .checked_mul(size_of::<T>())
        .is_none_or(|bytes| bytes > isize::MAX.unsigned_abs())
    {
        return Err(argument(format!(
            "{what} holds {len} elements, past what memory holds"
        )));
    }
    // SAFETY: `ptr` is not NULL and points to `len` elements, this
    // function's condition, of fewer than isize::MAX bytes.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Polynomials as the arrays of a `grobx_polys`, which the library owns.
#[derive(Debug, Default)]
struct Flat {
    nvars: usize,
    ends: Vec<usize>,
    exponents: Vec<u32>,
    sizes: Vec<i32>,
    limbs: Vec<u64>,
    /// None: every denominator 1.
    den_sizes: Option<Vec<i32>>,
    den_limbs: Vec<u64>,
}

impl Flat {
    /// No polynomial on `nvars` variables, with denominators where
    /// `rational`.
    fn new(nvars: usize, rational: bool) -> Flat {
        Flat {
            nvars,
            den_sizes: rational.then(Vec::new),
            ..Flat::default()
        }
    }

    /// The elements of `basis`.
    fn of_basis(basis: &Basis) -> Result<Flat, (c_int, String)> {
        let mut flat = Flat::new(basis.variables(), false);
        for element in basis.elements() {
            flat.push(element)?;
        }
        Ok(flat)
    }

    /// The entries of `cofactors`, row after row.
    fn of_cofactors(cofactors: &Cofactors) -> Result<Flat, (c_int, String)> {
        let mut flat = Flat::new(cofactors.variables(), cofactors.over_q());
        for i in 0..cofactors.rows() {
            for j in 0..cofactors.columns() {
                let entry = cofactors.entry(i, j).ok_or_else(|| {
                    (
                        GROBX_ERROR,
                        format!("the cofactors hold no entry ({i}, {j})"),
                    )
                })?;
                flat.push(entry)?;
            }
        }
        Ok(flat)
    }

    /// Appends `element`'s terms as a polynomial.
    fn push(&mut self, element: Element<'_>) -> Result<(), (c_int, String)> {
        for term in element.terms() {
            self.exponents.extend_from_slice(term.exponents);
            let (negative, numerator, denominator): (bool, &[u64], &[u64]) = match term.coefficient
            {
                Coefficient::Residue(value) => (false, &[value], &[1]),
                Coefficient::Integer {
                    negative,
                    magnitude,
                } => (negative, magnitude, &[1]),
                Coefficient::Rational {
                    negative,
                    numerator,
                    denominator,
                } => (negative, numerator, denominator),
            };
            self.sizes.push(size_of_limbs(negative, numerator)?);
            self.limbs.extend_from_slice(numerator);
            match &mut self.den_sizes {
                Some(sizes) => {
                    sizes.push(size_of_limbs(false, denominator)?);
                    self.den_limbs.extend_from_slice(denominator);
                }
                None if denominator == [1] => {}
                None => {
                    return Err((
                        GROBX_ERROR,
                        "the basis holds a coefficient that is no integer".to_string(),
                    ));
                }
            }
        }
        self.ends.push(self.sizes.len());
        Ok(())
    }

    /// The `grobx_polys` of the arrays, which point into them.
    fn view(&self) -> grobx_polys {
        grobx_polys {
            npolys: self.ends.len(),
            nvars: self.nvars,
            ends: array(&self.ends),
            exponents: array(&self.exponents),
            sizes: array(&self.sizes),
            limbs: array(&self.limbs),
            den_sizes: self.den_sizes.as_deref().map_or(ptr::null(), array),
            den_limbs: array(&self.den_limbs),
        }
    }
}

/// The signed limb count of `limbs`, or `GROBX_SIZE` past `INT32_MAX`.
fn size_of_limbs(negative: bool, limbs: &[u64]) -> Result<i32, (c_int, String)> {
    let len = i32::try_from(limbs.len()).map_err(|_| {
        (
            GROBX_SIZE,
            format!(
                "a coefficient of {n} limbs, past what an int32_t counts",
                n = limbs.len()
            ),
        )
    })?;
    Ok(if negative { -len } else { len })
}

/// The address of `items`, NULL for none.
fn array<T>(items: &[T]) -> *const T {
    if items.is_empty() {
        ptr::null()
    } else {
        items.as_ptr()
    }
}

/// Frees what `result` holds and sets each pointer NULL and each count 0,
/// so that a second call frees nothing. A NULL `result` frees nothing.
///
/// # Safety
///
/// `result` is NULL or points to a `grobx_polys_result` that
/// `grobx_groebner_polys` wrote, whose pointers are each the library's or
/// NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn grobx_polys_result_free(result: *mut grobx_polys_result) {
    // SAFETY: `result` is NULL or points to a grobx_polys_result.
    let Some(result) = (unsafe { result.as_mut() }) else {
        return;
    };
    result.basis = grobx_polys::NONE;
    result.cofactors = grobx_polys::NONE;
    if !result.store.is_null() {
        // SAFETY: a store that is not NULL came from `call`'s Box.
        drop(unsafe { Box::from_raw(result.store) });
        result.store = ptr::null_mut();
    }
    // SAFETY: each text is NULL or came from `handed` or `error_text`.
    unsafe { free_texts([&mut result.flaw, &mut result.error, &mut result.report]) };
}
