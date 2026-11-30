//! q-combine-threads, sub-item 1's test code: the lift's attempts go in groups, an attempt's first
//! open element alone and then windows of open elements, each element's guess from the element
//! before its group and every element's result standing, and a call on one thread returns the basis
//! written out, from no more primes than its rationals ask for
//! (`iterations/0190-q-combine-threads/plan.md`, _Test code_, sub-item 1, 1 to 4). The oracle is the
//! basis written out, the lift of Wang's reconstruction alone (`chain_tests::both_reports`), and the
//! checker. The systems are linear, of no family of the instance corpus (`WORKFLOW.md`, step 5),
//! their rationals of a few hundred bits, each call in milliseconds. Every test sets the window to
//! `TEST_WINDOW` open elements (`lift::WINDOW_FORCED`), so that the systems hold several windows.

use std::fmt::Write;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Signed, Zero};
use rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::call::built;
use crate::chain_tests::{EDGE, assert_accepted, both_reports};
use crate::checker::Order;
use crate::lift::{Report, WINDOW_FORCED};
use crate::lift_growth_tests::primes_for;
use crate::shared_tests::{basis, drawn_coprime, lift_params, with_cofactors};
use crate::{MonomialOrder, groebner};

/// The open elements a window of the test code holds, in place of `lift::WINDOW`.
pub(crate) const TEST_WINDOW: usize = 8;

/// The variables of the linear systems: one element, a window of `TEST_WINDOW` and the first element
/// alone, one more, two windows and one, and windows past the threads a call has.
pub(crate) const SIZES: [usize; 5] = [2, 9, 10, 17, 30];

/// How a linear system's denominators relate.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Dens {
    /// dᵢ = d·eᵢ, d of the bits asked for and eᵢ of 31 bits: each element's denominator a multiple
    /// of one d.
    Nested,
    /// dᵢ = d for every element.
    Shared,
    /// Each dᵢ prime to every other.
    Coprime,
}

/// The three relations, each with its name.
pub(crate) const DENS: [(&str, Dens); 3] = [
    ("nested", Dens::Nested),
    ("shared", Dens::Shared),
    ("coprime", Dens::Coprime),
];

/// `n` denominators of `bits` bits related as `dens` says, drawn from `rng`.
pub(crate) fn denominators(
    rng: &mut Xoshiro256PlusPlus,
    n: usize,
    bits: u64,
    dens: Dens,
) -> Vec<BigUint> {
    match dens {
        Dens::Nested => {
            let d = drawn_coprime(rng, bits, &[]);
            (0..n).map(|_| &d * drawn_coprime(rng, 31, &[&d])).collect()
        }
        Dens::Shared => vec![drawn_coprime(rng, bits, &[]); n],
        Dens::Coprime => {
            let mut out: Vec<BigUint> = Vec::with_capacity(n);
            for _ in 0..n {
                let others: Vec<&BigUint> = out.iter().collect();
                let d = drawn_coprime(rng, bits, &others);
                out.push(d);
            }
            out
        }
    }
}

/// Per denominator a numerator of `bits` bits prime to it, of a drawn sign; `bits[i]` for the
/// element of denominator i.
pub(crate) fn numerators(
    rng: &mut Xoshiro256PlusPlus,
    dens: &[BigUint],
    bits: &[u64],
) -> Vec<BigInt> {
    dens.iter()
        .zip(bits)
        .map(|(d, &b)| {
            let a = BigInt::from(drawn_coprime(rng, b, &[d]));
            if rng.next_u64() % 2 == 1 { -a } else { a }
        })
        .collect()
}

/// The linear system over ℚ in x1, …, xn, n the numerators', whose reduced basis is
/// xᵢ − aᵢ/dᵢ: with gᵢ = dᵢ·xᵢ − aᵢ, the generators fᵢ = gᵢ + … + gₙ for i < n, each led by xᵢ,
/// and fₙ = f₁ + gₙ, led by x1 as f₁ is, so that the generators are no Gröbner basis and their
/// matrix over the gᵢ has determinant 1. The instance text, and the basis text: dᵢ·xᵢ − aᵢ in
/// increasing order of the leading monomials, xn's first.
pub(crate) fn system(nums: &[BigInt], dens: &[BigUint]) -> (String, String) {
    let n = nums.len();
    assert!(n > 0 && dens.len() == n, "a numerator per denominator");
    let generator = |coefs: &[BigInt], constant: &BigInt| {
        let mut terms = Vec::new();
        for (i, c) in coefs.iter().enumerate() {
            if !c.is_zero() {
                let index = i + 1;
                terms.push(format!("{c}*x{index}"));
            }
        }
        let mut text = terms.join("+");
        let c = -constant;
        let sign = if c.is_negative() { "" } else { "+" };
        write!(text, "{sign}{c}").expect("a String takes any text");
        text
    };
    let mut generators = Vec::with_capacity(n);
    for i in 0..n {
        let mut coefs = vec![BigInt::from(0); n];
        let mut constant = BigInt::from(0);
        for j in i..n {
            coefs[j] += BigInt::from(dens[j].clone());
            constant += &nums[j];
        }
        if i == n - 1 && n > 1 {
            for j in 0..n {
                coefs[j] += BigInt::from(dens[j].clone());
                constant += &nums[j];
            }
        }
        generators.push(generator(&coefs, &constant));
    }
    let names: Vec<String> = (1..=n).map(|i| format!("x{i}")).collect();
    let text = format!(
        "{names}\n0\n{gens}\n",
        names = names.join(","),
        gens = generators.join(",\n")
    );
    let elements: Vec<String> = (0..n)
        .rev()
        .map(|i| {
            let (d, a, index) = (&dens[i], &nums[i], i + 1);
            let lead = if d.is_one() {
                String::new()
            } else {
                format!("{d}*")
            };
            let tail = -a;
            let sign = if tail.is_negative() { "" } else { "+" };
            format!("{lead}x{index}{sign}{tail}")
        })
        .collect();
    (text, format!("[{basis}]:\n", basis = elements.join(",\n")))
}

/// The most primes the lift may combine for rationals of `bits` bits, numerator and denominator
/// summed: two past the most MQRR asks for (`primes_for`), as `attempt_tests` bounds them.
fn most_primes(bits: u64) -> usize {
    primes_for(bits).1 + 2
}

/// The lift of `text` on one thread under `seed`, through both lifts: the basis, and the chain's
/// report.
fn lifted(case: &str, text: &str, seed: u64) -> (String, Report) {
    let (outcome, chain, _) = both_reports(case, text, &lift_params(seed), &[]);
    (basis(&outcome).to_owned(), chain)
}

/// Test 1, q-combine-threads.2 to .4: the linear systems of every size of `SIZES` and every
/// relation of `DENS`, numerators and denominators of 200 bits, on one thread, seeds 1 to 3: the
/// basis written out, from no more primes than `most_primes` allows.
#[test]
fn windows_on_one_thread() {
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    for seed in 1..=3u64 {
        for n in SIZES {
            for (name, dens) in DENS {
                let case = format!("{n} variables, {name}, seed {seed}");
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x3c0b + seed);
                let ds = denominators(&mut rng, n, 200, dens);
                let nums = numerators(&mut rng, &ds, &vec![200; n]);
                let (text, want) = system(&nums, &ds);
                let (got, chain) = lifted(&case, &text, seed);
                assert_eq!(got, want, "{case}");
                let bits = ds.iter().map(BigUint::bits).max().expect("a denominator") + 200;
                assert!(
                    chain.combined.len() <= most_primes(bits),
                    "{case}: {chain:?}"
                );
            }
        }
    }
}

/// Test 2, q-combine-threads.2: 17 variables, the element fifth in the basis, x13's, with a
/// numerator of 2,000 bits and every other of 100, the denominators of 100 bits prime to each other:
/// every element after it in its window fits long before it, and the call returns the basis
/// written out, from no more primes than x13's rational asks for.
#[test]
fn a_failing_element_mid_window() {
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    let n = 17;
    let late = n - 1 - 4;
    for seed in 1..=3u64 {
        let case = format!("x13 of 2,000 bits, seed {seed}");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x7f13 + seed);
        let ds = denominators(&mut rng, n, 100, Dens::Coprime);
        let mut bits = vec![100; n];
        bits[late] = 2_000;
        let nums = numerators(&mut rng, &ds, &bits);
        let (text, want) = system(&nums, &ds);
        let (got, chain) = lifted(&case, &text, seed);
        assert_eq!(got, want, "{case}");
        assert!(
            chain.combined.len() <= most_primes(2_100),
            "{case}: {chain:?}"
        );
    }
}

/// Test 3, q-combine-threads.2: test 1's nested system of 17 variables with cofactors, through
/// both lifts, accepted by the checker in the exact mode; and in lex, whose basis of a linear
/// system is grevlex's, the basis written out.
#[test]
#[cfg_attr(
    not(feature = "cofactors"),
    ignore = "the build leaves out the cofactors"
)]
fn cofactors_and_lex_in_windows() {
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    for seed in 1..=2u64 {
        let case = format!("17 variables, nested, seed {seed}");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x3c0b + seed);
        let ds = denominators(&mut rng, 17, 200, Dens::Nested);
        let nums = numerators(&mut rng, &ds, &[200; 17]);
        let (text, want) = system(&nums, &ds);
        let params = with_cofactors(seed);
        if built(&params).is_ok() {
            let (outcome, _, _) = both_reports(&case, &text, &params, &[]);
            assert_eq!(basis(&outcome), want, "{case}, cofactors");
            assert_accepted(&case, &text, &outcome, &Order::Grevlex);
        }
        let mut lex = lift_params(seed);
        lex.order = MonomialOrder::Lex;
        let got = groebner(&text, &lex).unwrap_or_else(|e| panic!("{case}, lex: {e:?}"));
        assert_eq!(got.basis, want, "{case}, lex");
    }
}

/// Test 4, q-combine-threads.2: `OBJECTIVES.md`'s edge cases over ℚ (`chain_tests::EDGE`) on one
/// thread with cofactors, through both lifts: the same outcome, accepted by the checker in the
/// exact mode.
#[test]
#[cfg_attr(
    not(feature = "cofactors"),
    ignore = "the build leaves out the cofactors"
)]
fn the_edge_cases_on_one_thread() {
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    for (case, text) in EDGE {
        let (outcome, _, _) = both_reports(case, text, &with_cofactors(5), &[]);
        assert_accepted(case, text, &outcome, &Order::Grevlex);
    }
}
