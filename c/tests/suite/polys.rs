//! The C interface's call on polynomials as flat arrays: the basis it
//! returns is the basis of the same generators as an instance text, its
//! cofactors give the basis from the generators, and it refuses what it
//! cannot take. `polys.c` calls it from C through the header.

use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::ptr;
use std::slice;

use grobx::{MonomialOrder, Params, Threads};
use grobxc::{
    GROBX_ARGUMENT, GROBX_BLOCK, GROBX_CHARACTERISTIC, GROBX_COFACTORS, GROBX_GREVLEX,
    GROBX_NO_INVERSE, GROBX_OK, GROBX_ORDER, GROBX_REPORT, GROBX_STOP_CANCEL, GROBX_STOP_NONE,
    GROBX_STOPPED, GROBX_UNSUPPORTED, grobx_cancel_free, grobx_cancel_new, grobx_cancel_set,
    grobx_groebner_polys, grobx_params, grobx_params_new, grobx_polys, grobx_polys_result,
    grobx_polys_result_free,
};
use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use num_traits::{One, Zero};

use crate::common::{program, run};
use crate::fake::{Value, add_product};
use crate::texts::{basis_text, instance_text, poly_text};

/// A term: its exponents, its numerator, and its denominator.
type Term = (Vec<u32>, BigInt, BigInt);

/// Polynomials and the arrays of their `grobx_polys`.
struct Owned {
    nvars: usize,
    ends: Vec<usize>,
    exponents: Vec<u32>,
    sizes: Vec<i32>,
    limbs: Vec<u64>,
    den: Option<(Vec<i32>, Vec<u64>)>,
}

impl Owned {
    /// The arrays of `polys`, with denominators where `rational`.
    fn new(nvars: usize, polys: &[Vec<Term>], rational: bool) -> Owned {
        let mut o = Owned {
            nvars,
            ends: Vec::new(),
            exponents: Vec::new(),
            sizes: Vec::new(),
            limbs: Vec::new(),
            den: rational.then(|| (Vec::new(), Vec::new())),
        };
        for poly in polys {
            for (e, num, den) in poly {
                o.exponents.extend_from_slice(e);
                push_integer(&mut o.sizes, &mut o.limbs, num);
                match &mut o.den {
                    Some((sizes, limbs)) => push_integer(sizes, limbs, den),
                    None => assert!(den.is_one(), "an integer polynomial"),
                }
            }
            o.ends.push(o.sizes.len());
        }
        o
    }

    fn view(&self) -> grobx_polys {
        grobx_polys {
            npolys: self.ends.len(),
            nvars: self.nvars,
            ends: self.ends.as_ptr(),
            exponents: self.exponents.as_ptr(),
            sizes: self.sizes.as_ptr(),
            limbs: self.limbs.as_ptr(),
            den_sizes: self.den.as_ref().map_or(ptr::null(), |d| d.0.as_ptr()),
            den_limbs: self.den.as_ref().map_or(ptr::null(), |d| d.1.as_ptr()),
        }
    }
}

fn push_integer(sizes: &mut Vec<i32>, limbs: &mut Vec<u64>, n: &BigInt) {
    let (sign, digits) = n.to_u64_digits();
    let len = digits.len() as i32;
    sizes.push(match sign {
        Sign::Minus => -len,
        Sign::NoSign | Sign::Plus => len,
    });
    limbs.extend_from_slice(&digits);
}

fn integer_of(size: i32, limbs: &[u64]) -> BigInt {
    let magnitude = limbs
        .iter()
        .rev()
        .fold(BigInt::zero(), |acc, &l| (acc << 64) + BigInt::from(l));
    if size < 0 { -magnitude } else { magnitude }
}

/// The polynomials a `grobx_polys` holds.
fn read(p: &grobx_polys) -> Vec<Vec<Term>> {
    let ends = if p.npolys == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(p.ends, p.npolys) }
    };
    let terms = ends.last().copied().unwrap_or(0);
    let exponents: &[u32] = part(p.exponents, terms * p.nvars);
    let sizes: &[i32] = part(p.sizes, terms);
    let limb_count = |s: &[i32]| s.iter().map(|x| x.unsigned_abs() as usize).sum();
    let limbs: &[u64] = part(p.limbs, limb_count(sizes));
    let den_sizes: &[i32] = if p.den_sizes.is_null() {
        &[]
    } else {
        part(p.den_sizes, terms)
    };
    let den_limbs: &[u64] = part(p.den_limbs, limb_count(den_sizes));
    let (mut at, mut den_at, mut t) = (0, 0, 0);
    let mut out = Vec::new();
    for &end in ends {
        let mut poly = Vec::new();
        while t < end {
            let len = sizes[t].unsigned_abs() as usize;
            let num = integer_of(sizes[t], &limbs[at..at + len]);
            at += len;
            let den = if p.den_sizes.is_null() {
                BigInt::one()
            } else {
                let len = den_sizes[t].unsigned_abs() as usize;
                let den = integer_of(den_sizes[t], &den_limbs[den_at..den_at + len]);
                den_at += len;
                den
            };
            poly.push((exponents[t * p.nvars..(t + 1) * p.nvars].to_vec(), num, den));
            t += 1;
        }
        out.push(poly);
    }
    out
}

/// The `len` elements at `ptr`, none for 0.
fn part<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

fn value(poly: &[Term], p: u64) -> Value {
    let mut v = Value::new();
    let one = vec![(
        vec![0; poly.first().map_or(0, |t| t.0.len())],
        (BigInt::one(), BigInt::one()),
    )]
    .into_iter()
    .collect();
    let terms: Value = poly
        .iter()
        .map(|(e, n, d)| {
            (
                e.iter().map(|&x| u64::from(x)).collect(),
                (n.clone(), d.clone()),
            )
        })
        .collect();
    add_product(&mut v, &terms, &one, p);
    v
}

/// The basis text of the integer polynomials `polys`, each term's
/// numerator over its denominator 1.
fn text_of(polys: &[Vec<Term>]) -> String {
    let elements: Vec<Vec<(Vec<u64>, BigInt)>> = polys
        .iter()
        .map(|poly| {
            poly.iter()
                .map(|(e, n, _)| (e.iter().map(|&x| u64::from(x)).collect(), n.clone()))
                .collect()
        })
        .collect();
    basis_text(&elements)
}

/// The basis text the core computes of `polys` over `p` in `order`, each
/// generator scaled to integers, which spans the ideal it does.
fn text_basis(nvars: usize, polys: &[Vec<Term>], p: u64, order: MonomialOrder) -> String {
    let texts: Vec<String> = polys
        .iter()
        .map(|poly| {
            let scale = poly.iter().fold(BigInt::one(), |l, (_, _, d)| l.lcm(d));
            let terms: Vec<(Vec<u64>, BigInt)> = poly
                .iter()
                .map(|(e, n, d)| {
                    let c = n * (&scale / d);
                    let c = if p == 0 {
                        c
                    } else {
                        c.mod_floor(&BigInt::from(p))
                    };
                    (e.iter().map(|&x| u64::from(x)).collect(), c)
                })
                .collect();
            poly_text(&terms)
        })
        .collect();
    let params = Params::new(order, Threads::Count(1.try_into().unwrap()), 3);
    grobx::groebner(&instance_text(nvars, p, &texts), &params)
        .unwrap()
        .basis
}

/// The cyclic system of four variables, each term's coefficient the one
/// `coefficient` gives of the generator and the term.
fn cyclic(coefficient: impl Fn(usize, usize) -> (BigInt, BigInt)) -> Vec<Vec<Term>> {
    let mut out = Vec::new();
    for k in 1..5 {
        let mut poly = Vec::new();
        if k == 4 {
            let (n, d) = coefficient(3, 0);
            poly.push((vec![1, 1, 1, 1], n.clone(), d.clone()));
            poly.push((vec![0, 0, 0, 0], -n, d));
        } else {
            for start in 0..4 {
                let mut e = vec![0; 4];
                for j in 0..k {
                    e[(start + j) % 4] = 1;
                }
                let (n, d) = coefficient(k - 1, start);
                poly.push((e, n, d));
            }
        }
        out.push(poly);
    }
    out
}

fn called(
    gens: *const grobx_polys,
    p: u64,
    params: *const grobx_params,
) -> (i32, grobx_polys_result) {
    let mut result = MaybeUninit::<grobx_polys_result>::uninit();
    let status = unsafe { grobx_groebner_polys(gens, p, params, result.as_mut_ptr()) };
    (status, unsafe { result.assume_init() })
}

fn message(result: &grobx_polys_result) -> String {
    if result.error.is_null() {
        return "no message".to_string();
    }
    unsafe { CStr::from_ptr(result.error) }
        .to_string_lossy()
        .into_owned()
}

/// The failures of the cofactors of `result`: entry (i, j) times generator
/// j summed over j is element i.
fn cofactor_failures(result: &grobx_polys_result, gens: &[Vec<Term>], p: u64) -> Vec<String> {
    let basis = read(&result.basis);
    let cofactors = read(&result.cofactors);
    if cofactors.len() != basis.len() * gens.len() {
        return vec![format!(
            "{n} cofactors of {b} elements and {g} generators",
            n = cofactors.len(),
            b = basis.len(),
            g = gens.len()
        )];
    }
    if p == 0 && result.cofactors.den_sizes.is_null() {
        return vec!["cofactors over Q without denominators".to_string()];
    }
    let mut failures = Vec::new();
    for (i, element) in basis.iter().enumerate() {
        let mut sum = Value::new();
        for (j, generator) in gens.iter().enumerate() {
            let entry = &cofactors[i * gens.len() + j];
            add_product(&mut sum, &value(entry, p), &value(generator, p), p);
        }
        if sum != value(element, p) {
            failures.push(format!("over {p}, element {i}: {sum:?}"));
        }
    }
    failures
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one test function holds every case of its function under test"
)]
fn a_polys_call_returns_the_basis_of_its_text() {
    let mut failures = Vec::new();
    let big: BigInt = BigInt::one() << 70_u32;

    // Over GF(65521), coefficients negative, past p, and of two limbs.
    let p = 65_521;
    let gens = cyclic(|k, start| {
        let c = match (k + start) % 3 {
            0 => BigInt::from(-1),
            1 => BigInt::from(p + 1),
            _ => (BigInt::one() << 64) + 1,
        };
        (c, BigInt::one())
    });
    let owned = Owned::new(4, &gens, false);
    let view = owned.view();
    let mut params = grobx_params_new(GROBX_GREVLEX, 1, 3);
    params.flags = GROBX_COFACTORS | GROBX_REPORT;
    let (status, mut result) = called(&raw const view, p, &raw const params);
    if status == GROBX_OK {
        let got = text_of(&read(&result.basis));
        let want = text_basis(4, &gens, p, MonomialOrder::Grevlex);
        if got != want {
            failures.push(format!("over GF(p): {got} is not {want}"));
        }
        if !result.basis.den_sizes.is_null() || result.report.is_null() {
            failures.push("over GF(p): denominators, or no report".to_string());
        }
        failures.extend(cofactor_failures(&result, &gens, p));
    } else {
        failures.push(format!("over GF(p): {status}: {m}", m = message(&result)));
    }
    unsafe { grobx_polys_result_free(&raw mut result) };

    // Over Q, fractions and integers of two limbs, in two blocks of two,
    // giac's double revlex, a zero generator among them.
    let mut gens = cyclic(|k, start| match (k + start) % 3 {
        0 => (BigInt::from(-2), BigInt::from(7)),
        1 => (big.clone(), BigInt::one()),
        _ => (BigInt::from(5), BigInt::from(3)),
    });
    gens.insert(1, Vec::new());
    let owned = Owned::new(4, &gens, true);
    let view = owned.view();
    let blocks = [2_usize];
    let mut params = grobx_params_new(GROBX_BLOCK, 1, 3);
    params.blocks = blocks.as_ptr();
    params.nblocks = 1;
    params.flags = GROBX_COFACTORS;
    let (status, mut result) = called(&raw const view, 0, &raw const params);
    if status == GROBX_OK {
        let got = text_of(&read(&result.basis));
        let want = text_basis(4, &gens, 0, MonomialOrder::Block(vec![2]));
        if got != want {
            failures.push(format!("over Q: {got} is not {want}"));
        }
        if !result.basis.den_sizes.is_null() || !result.report.is_null() {
            failures.push("over Q: basis denominators, or a report not asked".to_string());
        }
        failures.extend(cofactor_failures(&result, &gens, 0));
    } else {
        failures.push(format!("over Q: {status}: {m}", m = message(&result)));
    }
    unsafe { grobx_polys_result_free(&raw mut result) };

    // No cofactors asked: none.
    let owned = Owned::new(4, &gens, true);
    let view = owned.view();
    let params = grobx_params_new(GROBX_GREVLEX, 1, 3);
    let (status, mut result) = called(&raw const view, 0, &raw const params);
    if status != GROBX_OK
        || result.cofactors.npolys != 0
        || !result.cofactors.ends.is_null()
        || result.basis.nvars != 4
    {
        failures.push(format!(
            "no cofactors asked: {status}: {m}",
            m = message(&result)
        ));
    }
    unsafe { grobx_polys_result_free(&raw mut result) };

    // A raised cancel flag stops the call.
    let cancel = grobx_cancel_new();
    unsafe { grobx_cancel_set(cancel) };
    let mut stopping = grobx_params_new(GROBX_GREVLEX, 1, 3);
    stopping.cancel = cancel;
    let (status, mut result) = called(&raw const view, 0, &raw const stopping);
    if status != GROBX_STOPPED
        || result.stopped != GROBX_STOP_CANCEL
        || result.basis.npolys != 0
        || !result.store.is_null()
    {
        failures.push(format!(
            "a cancelled call: {status}, {s}",
            s = result.stopped
        ));
    }
    unsafe { grobx_polys_result_free(&raw mut result) };
    unsafe { grobx_cancel_free(cancel) };

    // What the call refuses.
    let x = |e: Vec<u32>, n: i64, d: i64| (e, BigInt::from(n), BigInt::from(d));
    let line = vec![vec![x(vec![1, 0], 1, 1), x(vec![0, 1], -1, 1)]];
    let fine = Owned::new(2, &line, true);
    let with = |change: &dyn Fn(&mut grobx_polys)| {
        let mut v = fine.view();
        change(&mut v);
        v
    };
    let zero_den = [0_i32, 1];
    let negative_den = [-1_i32, 1];
    let decreasing = [2_usize, 1];
    let bad_order = grobx_params_new(99, 1, 3);
    let mut bad_blocks = grobx_params_new(GROBX_BLOCK, 1, 3);
    let past = [5_usize];
    bad_blocks.blocks = past.as_ptr();
    bad_blocks.nblocks = 1;
    let constant = Owned::new(0, &[vec![x(vec![], 1, 1)]], true);
    let p0 = &raw const params;
    let cases: Vec<(&str, grobx_polys, u64, *const grobx_params, i32)> = vec![
        (
            "NULL ends",
            with(&|v| v.ends = ptr::null()),
            0,
            p0,
            GROBX_ARGUMENT,
        ),
        (
            "decreasing ends",
            with(&|v| {
                v.npolys = 2;
                v.ends = decreasing.as_ptr();
            }),
            0,
            p0,
            GROBX_ARGUMENT,
        ),
        (
            "NULL exponents",
            with(&|v| v.exponents = ptr::null()),
            0,
            p0,
            GROBX_ARGUMENT,
        ),
        (
            "NULL sizes",
            with(&|v| v.sizes = ptr::null()),
            0,
            p0,
            GROBX_ARGUMENT,
        ),
        (
            "NULL limbs",
            with(&|v| v.limbs = ptr::null()),
            0,
            p0,
            GROBX_ARGUMENT,
        ),
        (
            "NULL den_limbs",
            with(&|v| v.den_limbs = ptr::null()),
            0,
            p0,
            GROBX_ARGUMENT,
        ),
        (
            "a negative denominator size",
            with(&|v| v.den_sizes = negative_den.as_ptr()),
            0,
            p0,
            GROBX_ARGUMENT,
        ),
        (
            "a denominator 0",
            with(&|v| v.den_sizes = zero_den.as_ptr()),
            0,
            p0,
            GROBX_NO_INVERSE,
        ),
        (
            "characteristic 4",
            with(&|_| {}),
            4,
            p0,
            GROBX_CHARACTERISTIC,
        ),
        ("no variable", constant.view(), 0, p0, GROBX_UNSUPPORTED),
        ("NULL params", with(&|_| {}), 0, ptr::null(), GROBX_ARGUMENT),
        (
            "an unknown order",
            with(&|_| {}),
            0,
            &raw const bad_order,
            GROBX_ARGUMENT,
        ),
        (
            "blocks past the variables",
            with(&|_| {}),
            0,
            &raw const bad_blocks,
            GROBX_ORDER,
        ),
    ];
    for (what, view, p, params, want) in cases {
        let (status, mut result) = called(&raw const view, p, params);
        if status != want
            || result.error.is_null()
            || result.basis.npolys != 0
            || !result.store.is_null()
            || result.stopped != GROBX_STOP_NONE
        {
            failures.push(format!(
                "{what}: {status}, not {want}: {m}",
                m = message(&result)
            ));
        }
        unsafe { grobx_polys_result_free(&raw mut result) };
    }
    let (status, mut result) = called(ptr::null(), 0, &raw const params);
    if status != GROBX_ARGUMENT || !message(&result).contains("gens") {
        failures.push(format!("NULL gens: {status}"));
    }
    unsafe { grobx_polys_result_free(&raw mut result) };
    let view = fine.view();
    let status =
        unsafe { grobx_groebner_polys(&raw const view, 0, &raw const params, ptr::null_mut()) };
    if status != GROBX_ARGUMENT {
        failures.push(format!("NULL result: {status}"));
    }

    // No generator: the zero ideal, whose basis has no element.
    let none = Owned::new(3, &[], false);
    let view = none.view();
    let (status, mut result) = called(&raw const view, 7, &raw const params);
    if status != GROBX_OK || result.basis.npolys != 0 {
        failures.push(format!("no generator: {status}: {m}", m = message(&result)));
    }
    unsafe { grobx_polys_result_free(&raw mut result) };

    // From C, through the header.
    let out = run(&program("polys.c"), &[]);
    let line = vec![
        vec![x(vec![2, 0], 1, 1), x(vec![0, 0], -2, 1)],
        vec![x(vec![1, 1], 1, 1), x(vec![0, 0], -1, 1)],
    ];
    let want = text_basis(2, &line, 0, MonomialOrder::Grevlex);
    let got = String::from_utf8(out.stdout).unwrap();
    if got != want {
        failures.push(format!("from C: {got} is not {want}"));
    }

    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn a_freed_polys_result_holds_nothing() {
    let gens = vec![vec![(vec![1_u32], BigInt::from(1), BigInt::one())]];
    let owned = Owned::new(1, &gens, false);
    let view = owned.view();
    let mut params = grobx_params_new(GROBX_GREVLEX, 1, 3);
    params.flags = GROBX_COFACTORS | GROBX_REPORT;
    let (status, mut result) = called(&raw const view, 0, &raw const params);
    assert_eq!(status, GROBX_OK, "{m}", m = message(&result));
    assert!(!result.store.is_null() && result.basis.npolys == 1);
    unsafe { grobx_polys_result_free(&raw mut result) };
    let mut failures = Vec::new();
    if !result.store.is_null()
        || !result.report.is_null()
        || result.basis.npolys != 0
        || !result.basis.ends.is_null()
        || result.cofactors.npolys != 0
        || !result.cofactors.limbs.is_null()
    {
        failures.push("a pointer or count left after the free".to_string());
    }
    // A second free and a free of NULL free nothing.
    unsafe { grobx_polys_result_free(&raw mut result) };
    unsafe { grobx_polys_result_free(ptr::null_mut()) };
    // A failed call's result frees its message.
    let (status, mut result) = called(ptr::null(), 0, &raw const params);
    if status != GROBX_ARGUMENT || result.error.is_null() {
        failures.push(format!("a failed call: {status}"));
    }
    unsafe { grobx_polys_result_free(&raw mut result) };
    if !result.error.is_null() {
        failures.push("the message left after the free".to_string());
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}
