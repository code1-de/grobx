//! run-generators-time, the item's integration tests: calls whose runs
//! read the generators once and whose replays take their echelon from the
//! record return what calls with the checker return, which take the
//! generators as read and which the exact checker certifies; and the errors
//! of a text in their generators
//! (`iterations/0087-run-generators-time/plan.md`, _Test code_, 7 to 12).

use grobx::{BadGenerator, Error, Place};

use crate::common::{EDGE_GENERATORS, P, P31, checked, params, run, run_certified};
use crate::input_redundancy::{redundant, text};
use crate::q::accepted_q;

/// Over GF(p): the call without the checker returns the basis text of the
/// call with the exact checker, which certifies it.
fn same_over_gfp(case: &str, instance: &str) {
    let with = run_certified(instance, &checked(1));
    let without = run(instance, &params(1));
    assert_eq!(without.basis, with.basis, "{case}\n{instance}");
}

/// Over ℚ: the call without the checker returns the basis text of the call
/// with it, which `accepted_q` checks.
fn same_over_q(case: &str, instance: &str) {
    let with = accepted_q(case, instance, "grevlex");
    let without = run(instance, &params(1));
    assert_eq!(without.basis, with.basis, "{case}\n{instance}");
}

/// Test 7: the edge cases over GF(65521) and over ℚ.
#[test]
fn the_edge_cases() {
    for (case, gens) in EDGE_GENERATORS {
        same_over_gfp(case, &format!("x,y,z\n{P}\n{gens}\n"));
        same_over_q(case, &format!("x,y,z\n0\n{gens}\n"));
    }
}

/// Test 8, run-generators-time.1, .5, and .6: systems with linear
/// redundancy over ℚ, whose lifts replay their records at several pairs of
/// primes and whose records leave zero rows.
#[test]
fn redundant_systems_over_q() {
    for seed in 1..=6 {
        let (names, gens) = redundant(0, seed);
        same_over_q(&format!("seed {seed}"), &text(0, &names, &gens));
    }
}

/// Test 9, run-generators-time.1 and .2: coefficients written as fractions,
/// products of literals, and integers of 20 to 100 digits, over ℚ, two of
/// the generators dependent.
#[test]
fn literals_and_fractions_over_q() {
    let big = "1234567890".repeat(10);
    let instance = format!(
        "x,y,z\n0\n\
         2/3*x+5*y*7-123456789012345678901234567890*z,\n\
         x*y-11/13*z^2+1,\n\
         y^2-z*99999999999999999999+x*{big},\n\
         x+18446744073709551616*y,\n\
         2*x+36893488147419103232*y,\n\
         3 * x^2 * 4/5 - y\n"
    );
    same_over_q("literals and fractions", &instance);
}

/// The error of a call that must fail.
fn error(instance: &str) -> Error {
    match grobx::groebner(instance, &params(1)) {
        Ok(outcome) => panic!("no error but {outcome:?}\n{instance}"),
        Err(e) => e,
    }
}

/// Test 10, run-generators-time.3: errors in their generators, the first in
/// the text's order.
#[test]
fn errors_in_their_generators() {
    let no_inverse = |index, generator| Error::NoInverse {
        at: BadGenerator::new(index, generator),
    };
    let syntax = |index, generator| Error::Syntax {
        place: Place::Generator(BadGenerator::new(index, generator)),
        expected: "a term",
    };
    // Over GF(65521) a denominator 65521 in generator 2 before a syntax
    // error in 4.
    let instance = format!("x,y\n{P}\nx+y,\nx-y,\n1/65521*x,\ny,\nx+*y\n");
    assert_eq!(error(&instance), no_inverse(2, "1/65521*x"));
    // The syntax error in generator 1 before the denominator in 3.
    let instance = format!("x,y\n{P}\nx+y,\nx+*y,\ny,\n1/65521*x\n");
    assert_eq!(error(&instance), syntax(1, "x+*y"));
    // An unknown variable before a denominator 65521 in one term.
    let instance = format!("x,y\n{P}\nx+y,\nq*1/65521*x\n");
    assert_eq!(
        error(&instance),
        Error::UnknownVariable {
            at: BadGenerator::new(1, "q*1/65521*x"),
            name: "q".to_string(),
        }
    );
    // Over ℚ a denominator 0 in generator 1 before a syntax error in 2.
    let instance = "x,y\n0\nx+y,\n1/0*x,\nx+*y\n";
    assert_eq!(error(instance), no_inverse(1, "1/0*x"));
    // Over ℚ the syntax error in generator 1 before the denominator 0 in 2.
    let instance = "x,y\n0\nx+y,\nx+*y,\n1/0*x\n";
    assert_eq!(error(instance), syntax(1, "x+*y"));
}

/// Test 11, run-generators-time.1: systems with linear redundancy over
/// GF(65521) and GF(2^31 − 1), whose signature runs hand over to the plain
/// run, which reads the generators again, on some of them.
#[test]
fn dependent_generators_over_gfp() {
    for p in [P, P31] {
        for seed in 1..=6 {
            let (names, gens) = redundant(p, seed);
            same_over_gfp(&format!("p {p}, seed {seed}"), &text(p, &names, &gens));
        }
    }
}

/// Test 12: test 8's systems under seeds 1 to 4 give one basis text each.
#[test]
fn the_seeds_agree() {
    for seed in 1..=3 {
        let (names, gens) = redundant(0, seed);
        let instance = text(0, &names, &gens);
        let first = run(&instance, &params(1)).basis;
        for s in 2..=4 {
            assert_eq!(
                run(&instance, &params(s)).basis,
                first,
                "system {seed} under seed {s}"
            );
        }
    }
}
