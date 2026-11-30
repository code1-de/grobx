//! `Gf8` against `Gf31` at the same primes: its arithmetic, its row and
//! band operations past the steps an unfolded `u32` entry holds, its
//! reductions with bands and without, and the bases of whole calls.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::num::NonZeroUsize;

use crate::Threads;
use crate::band_tests::Random;
use crate::budget::Budget;
use crate::cofactors::NoCofactors;
use crate::entry::Imaged;
use crate::field::{BAND, Field, Gf8, Gf31};
use crate::gf2_field_tests::{outcome, plain};
use crate::learn_pair_tests::run_in;
use crate::matrix;
use crate::monomial::Dense16;
use crate::shared_tests::{params, what};
use crate::signature_zero_tests::Round;
use crate::systems::{Rng, dense, random_sparse, random_system};
use crate::text::{Header, Prime};
use crate::trace::NoLearner;

/// The primes of every test: the smallest `Gf8` takes, two between, one
/// past 2^7, and the largest below 2^8.
const PRIMES: [u64; 5] = [3, 7, 101, 131, 251];

/// The row operations on one entry: past 2^32 / 250², the products of the
/// largest multiplier an entry over 251 holds unfolded, several times.
const FOLD_STEPS: u64 = 300_000;

/// The band operations of the band test, on `BAND_WIDTH` columns.
const BAND_STEPS: u64 = 100_000;
const BAND_WIDTH: usize = 6;

/// `Gf8::new` takes exactly the primes below 2^8; its arithmetic, `coef`,
/// and `decimal` give `Gf31`'s values; `sub_mul` on one entry and the band
/// operations on a band, each past the steps an unfolded entry holds, give
/// `Gf31`'s entries.
#[test]
fn gf8_computes_as_gf31() {
    let mut failures = Vec::new();
    for p in [0u64, 1, 2, 3, 4, 9, 127, 251, 255, 256, 257, 65521] {
        let want = p < 256 && Gf31::new(p).is_some();
        if Gf8::new(p).is_some() != want {
            failures.push(format!("Gf8::new({p}) is_some != {want}"));
        }
    }
    for p in PRIMES {
        let f8 = Gf8::new(p).unwrap();
        let f31 = Gf31::new(p).unwrap();
        for a in 0..p {
            let (a8, a31) = (f8.coef(a), f31.coef(a));
            if f8.value(f8.neg(a8)) != f31.value(f31.neg(a31)) {
                failures.push(format!("p {p}: neg({a})"));
            }
            if f8.inv(a8).map(|c| f8.value(c)) != f31.inv(a31).map(|c| f31.value(c)) {
                failures.push(format!("p {p}: inv({a})"));
            }
            for b in 0..p {
                let (b8, b31) = (f8.coef(b), f31.coef(b));
                let got = [f8.add(a8, b8), f8.sub(a8, b8), f8.mul(a8, b8)].map(|c| f8.value(c));
                let want =
                    [f31.add(a31, b31), f31.sub(a31, b31), f31.mul(a31, b31)].map(|c| f31.value(c));
                if got != want {
                    failures.push(format!(
                        "p {p}: add, sub, mul of {a}, {b}: {got:?} != {want:?}"
                    ));
                }
            }
        }
        for v in [p, p + 1, u64::MAX, u64::MAX - 1] {
            if f8.value(f8.coef(v)) != f31.value(f31.coef(v)) {
                failures.push(format!("p {p}: coef({v})"));
            }
        }
        let digits = "1234567890123456789012345678901234567891";
        if f8.value(f8.decimal(digits)) != f31.value(f31.decimal(digits)) {
            failures.push(format!("p {p}: decimal"));
        }
        failures.extend(one_entry(f8, f31, p));
        failures.extend(bands(f8, f31, p));
    }
    assert!(failures.is_empty(), "{all}", all = failures.join("\n"));
}

/// `FOLD_STEPS` row operations on a dense row of one entry, half of them
/// by the multiplier 1 on p − 1, whose product over `Gf8` is the largest,
/// taken at every 50,000th step: each take the same as `Gf31`'s.
fn one_entry(f8: Gf8, f31: Gf31, p: u64) -> Vec<String> {
    let mut failures = Vec::new();
    let mut rng = Rng::new(0x6f8 ^ p);
    let mut d8 = [0u32; 1];
    let mut d31 = [0i64; 1];
    let cols = [0u16];
    for step in 0..FOLD_STEPS {
        let (c, v) = if rng.below(2) == 0 {
            (1, p - 1)
        } else {
            (rng.below(p), rng.below(p))
        };
        // SAFETY: column 0 lies in the one-entry rows, and `cols` and the
        // coefficients have one length.
        unsafe {
            f8.sub_mul(&mut d8, &cols, &[f8.coef(v)], f8.coef(c));
            f31.sub_mul(&mut d31, &cols, &[f31.coef(v)], f31.coef(c));
        }
        if step % 50_000 == 49_999 {
            let (got, want) = (
                f8.value(f8.take(&mut d8[0])),
                f31.value(f31.take(&mut d31[0])),
            );
            if got != want {
                failures.push(format!("p {p}: entry at step {step}: {got} != {want}"));
            }
        }
    }
    failures
}

/// A band of `BAND_WIDTH` columns, every row loaded with a random row, then
/// `BAND_STEPS` operations, each `sub_mul_band` or `sub_mul_band_row` by a
/// random dense row: every entry the same as `Gf31`'s.
fn bands(f8: Gf8, f31: Gf31, p: u64) -> Vec<String> {
    let mut rng = Rng::new(0xba8 ^ p);
    let mut b8 = vec![[0u32; BAND]; BAND_WIDTH];
    let mut b31 = vec![[0i64; BAND]; BAND_WIDTH];
    let cols: Vec<u16> = (0..BAND_WIDTH as u16).collect();
    let draw = |rng: &mut Rng| -> Vec<u64> { (0..BAND_WIDTH).map(|_| rng.below(p)).collect() };
    for k in 0..BAND {
        let row = draw(&mut rng);
        let (r8, r31): (Vec<u8>, Vec<u32>) = row.iter().map(|&v| (f8.coef(v), f31.coef(v))).unzip();
        // SAFETY: every column lies below the band's width, the rows have
        // its length, and k < BAND.
        unsafe {
            f8.load_band(&mut b8, k, &cols, &r8);
            f31.load_band(&mut b31, k, &cols, &r31);
        }
    }
    for _ in 0..BAND_STEPS {
        let row = draw(&mut rng);
        let (r8, r31): (Vec<u8>, Vec<u32>) = row.iter().map(|&v| (f8.coef(v), f31.coef(v))).unzip();
        let c: [u64; BAND] = std::array::from_fn(|_| rng.below(p));
        // SAFETY: as above.
        unsafe {
            if rng.below(2) == 0 {
                f8.sub_mul_band(&mut b8, &cols, &r8, &c.map(|c| f8.coef(c)));
                f31.sub_mul_band(&mut b31, &cols, &r31, &c.map(|c| f31.coef(c)));
            } else {
                let k = rng.below(BAND as u64) as usize;
                f8.sub_mul_band_row(&mut b8, k, &cols, &r8, f8.coef(c[0]));
                f31.sub_mul_band_row(&mut b31, k, &cols, &r31, f31.coef(c[0]));
            }
        }
    }
    let mut failures = Vec::new();
    for (col, (e8, e31)) in b8.iter_mut().zip(&mut b31).enumerate() {
        for k in 0..BAND {
            let (got, want) = (
                f8.value(f8.take(&mut e8[k])),
                f31.value(f31.take(&mut e31[k])),
            );
            if got != want {
                failures.push(format!(
                    "p {p}: band row {k}, column {col}: {got} != {want}"
                ));
            }
        }
    }
    failures
}

/// `matrix::reduce` of random matrices and the reduction of random
/// signature rounds over `Gf8` against the same over `Gf31`: one outcome.
/// Some of the rounds take bands and some do not.
#[test]
fn gf8_reduces_as_gf31() {
    let mut failures = Vec::new();
    // The signature rounds that took bands, and those that did not.
    let mut banded = [0usize; 2];
    for p in PRIMES {
        let (f8, f31) = (Gf8::new(p).unwrap(), Gf31::new(p).unwrap());
        for seed in 0..8u64 {
            for shape in [
                ((6, 20, 0), (3, 4)),
                ((12, 60, 3), (7, 6)),
                ((20, 120, 5), (7, 6)),
            ] {
                let a = Random::of(f8, 0x8f80 + seed, shape.0, shape.1);
                let b = Random::of(f31, 0x8f80 + seed, shape.0, shape.1);
                for full in [false, true] {
                    if plain(&a, full) != plain(&b, full) {
                        failures.push(format!("p {p}, seed {seed}, shape {shape:?}, full {full}"));
                    }
                }
            }
            for long in [false, true] {
                let a = Round::random(f8, 0x8f90 + seed, 12, 24, 16, 6, long);
                let b = Round::random(f31, 0x8f90 + seed, 12, 24, 16, 6, long);
                let bands = matrix::takes_bands::<Gf8, Dense16, NoCofactors>(&a.matrix);
                if bands != matrix::takes_bands::<Gf31, Dense16, NoCofactors>(&b.matrix) {
                    failures.push(format!("p {p}, seed {seed}, long {long}: bands"));
                }
                banded[usize::from(bands)] += 1;
                if outcome(&a.field, &a.reduce(None)) != outcome(&b.field, &b.reduce(None)) {
                    failures.push(format!("p {p}, seed {seed}, long {long}"));
                }
            }
        }
    }
    assert!(
        banded[0] > 0 && banded[1] > 0,
        "{banded:?} signature rounds without bands and with"
    );
    assert!(failures.is_empty(), "{all}", all = failures.join("\n"));
}

/// The entry point picks `Gf8` for the primes from 3 to 251, `Gf2` for 2,
/// and `Gf31` from 257; and a call over `Gf8` on random systems, sparse
/// systems, and dense cubics, on one thread and on four, returns
/// `Gf31`'s leads and basis.
#[test]
fn gf8_bases_as_gf31() {
    let mut failures = Vec::new();
    for (p, want) in [(2u64, "gf2"), (3, "gf8"), (251, "gf8"), (257, "gf31")] {
        let text = format!("x\n{p}\nx\n");
        let header = Header::read(&text, &mut Budget::unbounded()).unwrap();
        let got = match header.field().unwrap() {
            Prime::Gf2(_) => "gf2",
            Prime::Gf8(_) => "gf8",
            Prime::Gf31(_) => "gf31",
            Prime::Gf64(_) => "gf64",
        };
        if got != want {
            failures.push(format!("characteristic {p}: {got} != {want}"));
        }
    }
    let mut compared = 0;
    for p in PRIMES {
        let mut texts: Vec<(String, String)> = (0..6u64)
            .map(|seed| (format!("random {seed}"), random_system(p, seed)))
            .collect();
        texts.extend((0..3u64).map(|seed| (format!("sparse {seed}"), random_sparse(5, p, seed))));
        texts.push(("cubic-3".to_string(), dense(3, 3, p, 1)));
        texts.push(("cubic-4".to_string(), dense(4, 3, p, 1)));
        for threads in [1, 4] {
            let mut params = params(0x8f8);
            params.options.threads = Threads::Count(NonZeroUsize::new(threads).unwrap());
            for (name, text) in &texts {
                let got = run_in(Gf8::new(p).unwrap(), text, &params, &mut NoLearner);
                let want = run_in(Gf31::new(p).unwrap(), text, &params, &mut NoLearner);
                let (Ok(Imaged::Image(got)), Ok(Imaged::Image(want))) = (&got, &want) else {
                    failures.push(format!(
                        "p {p}, {name}, threads {threads}: {g} and {w}",
                        g = what(&got),
                        w = what(&want)
                    ));
                    continue;
                };
                if got.leads != want.leads || got.basis != want.basis {
                    failures.push(format!("p {p}, {name}, threads {threads}: the basis"));
                }
                compared += 1;
            }
        }
    }
    assert!(compared > 0, "no basis compared");
    assert!(failures.is_empty(), "{all}", all = failures.join("\n"));
}
