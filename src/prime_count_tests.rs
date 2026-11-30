//! q-prime-count-time, the item: the lift that reconstructs over each
//! part's chain denominator returns what the lift of Wang's reconstruction
//! alone returns, where the rationals' numerators and denominators differ
//! in size, where an element's denominator is a multiple of the one
//! before, and where an element's coefficients share their denominator
//! (plan.md, _Test code_). How many primes a lift takes is no test's
//! concern, only its result.

use num_bigint::{BigInt, BigUint};
use rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::call::built;
use crate::chain_tests::{EDGE, assert_accepted, both_reports_as, generated};
use crate::checker::Order;
use crate::lift::{Replays, Report};
use crate::mqrr_tests::of_bits;
use crate::shared_tests::{
    L1, basis, drawn_coprime, image, lift_params, prime_from, product, with_cofactors,
};
use crate::{Ended, Params};

/// As `chain_tests::both_reports`, the replays alone: an attempt follows
/// every prime, where the replays in pairs attempt once a pair
/// (q-lift-rest-time.2).
fn both(case: &str, text: &str, params: &Params, forced: &[u64]) -> (Ended, Report, Report) {
    both_reports_as(case, text, params, forced, Replays::Alone)
}

/// q-prime-count-time.1, .5 to .7: one coefficient n/d whose numerator
/// has 600 bits and denominator 31, and the other way round: both lifts
/// return the basis.
#[test]
fn lopsided_rationals() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x10b5);
    for (bn, bd) in [(600, 31), (31, 600)] {
        let d = drawn_coprime(&mut rng, bd, &[]);
        let n = drawn_coprime(&mut rng, bn, &[&d]);
        let text = format!("x\n0\n{d}*x-{n}\n");
        let case = format!("n of {bn} bits, d of {bd}");
        let (outcome, _, _) = both(&case, &text, &lift_params(1), &[]);
        assert_eq!(basis(&outcome), format!("[{d}*x-{n}]:\n"), "{case}");
    }
}

/// q-prime-count-time.2: d·x + a·y + b·z with a, b, and d of 400 bits.
/// Once a/d is reconstructed, b over the chain's d is an integer of 400
/// bits: both lifts return the basis.
#[test]
fn the_chain_carries_an_elements_other_coefficients() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xc4a2);
    let d = drawn_coprime(&mut rng, 400, &[]);
    let a = drawn_coprime(&mut rng, 400, &[&d]);
    let b = drawn_coprime(&mut rng, 400, &[&d]);
    let text = format!("x,y,z\n0\n{d}*x+{a}*y+{b}*z\n");
    let (outcome, _, _) = both("the chain", &text, &lift_params(2), &[]);
    assert_eq!(basis(&outcome), format!("[{d}*x+{a}*y+{b}*z]:\n"));
}

/// q-prime-count-time.8: y + n₁/d₁ and x + n₂/(d₁·d₂), n₁ and d₁ of 200
/// bits, n₂ of 400, d₂ of 200. y's element comes first, and its d₁ is the
/// guess for x's.
///
/// Beside it, y + n₁/d₁ and x + n₃/d₃ with d₃ of 31 bits prime to d₁ and
/// n₃ of 600: the guess d₁ is no multiple of x's denominator. Both lifts
/// return the basis.
#[test]
fn the_previous_elements_denominator() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x9e55);
    let d1 = drawn_coprime(&mut rng, 200, &[]);
    let n1 = drawn_coprime(&mut rng, 200, &[&d1]);
    let d2 = drawn_coprime(&mut rng, 200, &[&d1]);
    let dd = &d1 * &d2;
    let n2 = drawn_coprime(&mut rng, 400, &[&dd]);
    let text = format!("x,y\n0\n{dd}*x+{n2},\n{d1}*y+{n1}\n");
    let (outcome, _, _) = both("the guess", &text, &lift_params(3), &[]);
    assert_eq!(basis(&outcome), format!("[{d1}*y+{n1},\n{dd}*x+{n2}]:\n"));

    let d3 = drawn_coprime(&mut rng, 31, &[&d1]);
    let n3 = drawn_coprime(&mut rng, 600, &[&d3]);
    let text = format!("x,y\n0\n{d3}*x+{n3},\n{d1}*y+{n1}\n");
    let (outcome, _, _) = both("an unrelated guess", &text, &lift_params(3), &[]);
    assert_eq!(basis(&outcome), format!("[{d1}*y+{n1},\n{d3}*x+{n3}]:\n"));
}

/// q-prime-count-time.1, .2; `OBJECTIVES.md`'s input already a Gröbner
/// basis: x + y/d + z/(d·e), d of 160 bits and e of 60, prime to each
/// other. The chain's last, d·e, has 220 bits, more limbs than the three
/// primes of M that reconstruct 1/d. Both lifts return the basis, with
/// cofactors too.
#[test]
fn a_chain_denominator_past_the_modulus() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xde1e);
    let d = drawn_coprime(&mut rng, 160, &[]);
    let e = drawn_coprime(&mut rng, 60, &[&d]);
    let de = &d * &e;
    let text = format!("x,y,z\n0\n{de}*x+{e}*y+z\n");
    for params in [lift_params(4), with_cofactors(4)] {
        if built(&params).is_err() {
            continue;
        }
        let (outcome, _, _) = both("past the modulus", &text, &params, &[]);
        assert_eq!(basis(&outcome), format!("[{de}*x+{e}*y+z]:\n"));
        if params.options.cofactors {
            assert_accepted("past the modulus", &text, &outcome, &Order::Grevlex);
        }
    }
}

/// q-prime-count-time.1, .2, q-rational-time.10: a chain's last that p
/// divides, and one that is no unit modulo M. In y + cz + ew, c is the
/// integer below p₁·p₂·p₃ that is n/p₄ modulo it, n of 16 bits, and the
/// primes of M are p₁ to p₅, p₄ of 21 bits and the rest of 41. The
/// attempt at p₃ takes the wrong n/p₄ for c from p₁·p₂, which fits c at
/// p₃, and fails on e, so the chain's last is p₄.
///
/// The primes are forced in this order, and e has 70 bits, and 110: at
/// p₄ the last's residue is 0, and at p₅ the last is no unit modulo M.
/// Both lifts return the basis.
#[test]
fn a_chain_denominator_that_a_prime_of_m_divides() {
    let wide = |offset: u64| prime_from((1 << 40) + offset);
    let (p1, p2, p3, p4, p5) = (
        wide(1000),
        wide(5000),
        wide(9000),
        prime_from((1 << 20) + 100),
        wide(13_000),
    );
    let n = BigInt::from((1u32 << 15) + 3);
    let d = BigUint::from(p4);
    let c = image(&n, &d, &product(&[p1, p2, p3])).unwrap();
    assert_ne!(
        image(&n, &d, &BigUint::from(p5)),
        Some(&c % p5),
        "n/p₄ fits c at p₅"
    );
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xd1f);
    for bits in [70, 110] {
        let e = of_bits(&mut rng, bits);
        let text = format!("y,z,w\n0\ny+{c}*z+{e}*w\n");
        let case = format!("e of {bits} bits");
        let (outcome, chain, _) = both(&case, &text, &lift_params(6), &[L1, p1, p2, p3, p4, p5]);
        assert_eq!(basis(&outcome), format!("[y+{c}*z+{e}*w]:\n"), "{case}");
        assert_eq!(
            chain.combined[..5],
            [p1, p2, p3, p4, p5],
            "{case}: {chain:?}"
        );
    }
}

/// q-prime-count-time.3, .4: an integer coefficient just below 2^44 and
/// one just past 2^46, around the threshold at which the lift takes a
/// scaled residue at a prime of [2^61, 2^62). Both lifts return the basis.
#[test]
fn the_threshold_at_one_prime() {
    for c in [(1u64 << 44) - 1, (1u64 << 46) + 1] {
        let text = format!("x\n0\nx-{c}\n");
        let case = format!("x − {c}");
        let (outcome, _, _) = both(&case, &text, &lift_params(5), &[]);
        assert_eq!(basis(&outcome), format!("[x-{c}]:\n"), "{case}");
    }
}

/// q-prime-count-time.1 to .8 on the generated systems over Q, dense cubic
/// ones of 2 and 3 variables and random square ones: one outcome, without
/// cofactors and with, where the checker accepts in the exact mode.
#[test]
fn generated_systems_through_both_lifts() {
    for (case, text) in generated() {
        for (params, cofactors) in [(lift_params(7), false), (with_cofactors(7), true)] {
            if built(&params).is_err() {
                continue;
            }
            let (outcome, _, _) = both(&case, &text, &params, &[]);
            if cofactors {
                assert_accepted(&case, &text, &outcome, &Order::Grevlex);
            }
        }
    }
}

/// `OBJECTIVES.md`'s edge cases over Q with cofactors, through both
/// lifts: one outcome, and the checker accepts in the exact mode.
#[test]
#[cfg_attr(
    not(feature = "cofactors"),
    ignore = "the build leaves out the cofactors"
)]
fn the_edge_cases() {
    for (case, text) in EDGE {
        let (outcome, _, _) = both(case, text, &with_cofactors(8), &[]);
        assert_accepted(case, text, &outcome, &Order::Grevlex);
    }
}
