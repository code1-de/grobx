//! signature-pruning, the item's test code: the run with signatures against
//! the run without, the checker on the run with signatures, and the trace
//! of the run with signatures (plan.md, _Test code_).

use grobx::{CheckerMode, Outcome, Params};

use crate::common::{
    P, PRIMES, Recorder, assert_well_formed, bounded, dense, dense_systems, params, random_system,
    run, run_certified, with,
};

/// The parameters of a call with signatures under `seed` and the checker
/// `checker`.
fn with_checker(seed: u64, checker: CheckerMode) -> Params {
    let mut p = with(seed, true, false);
    p.options.checker = Some(checker);
    p
}

/// The bases with signatures and without, which must be equal.
fn same_basis(name: &str, text: &str) -> String {
    let on = run(text, &with(1, true, false)).basis;
    let off = run(text, &with(1, false, false)).basis;
    assert_eq!(
        on, off,
        "{name}: the bases with and without signatures\n{text}"
    );
    on
}

/// The edge cases of plan.md and the hand cases of `engine.rs`: name,
/// instance, and the basis text where it is written here.
const EDGE: &[(&str, &str, Option<&str>)] = &[
    ("zero", "x,y\n65521\n0\n", Some("[]:\n")),
    ("zeros", "x,y\n7\n0,\n0\n", Some("[]:\n")),
    ("none", "x,y\n65521\n", Some("[]:\n")),
    ("x-plus-x", "x\n2\nx+x\n", Some("[]:\n")),
    ("unit", "x,y\n65521\nx*y-1,\nx\n", Some("[1]:\n")),
    ("unit-p2", "x\n2\nx,\nx+1\n", Some("[1]:\n")),
    ("unit-constant", "x,y\n65521\n5\n", Some("[1]:\n")),
    (
        "unit-from-a-round",
        "x,y,z\n65521\nx*y-1,\nx*z,\ny*z-1,\nz^2\n",
        Some("[1]:\n"),
    ),
    ("gb", "x,y\n65521\nx+y,\ny^2+1\n", Some("[x+y,\ny^2+1]:\n")),
    (
        "gb-swapped",
        "x,y\n65521\ny^2+1,\nx+y\n",
        Some("[x+y,\ny^2+1]:\n"),
    ),
    ("zero-generator", "x,y,z\n65521\nx*y-z,\n0,\ny^2-x\n", None),
    (
        "eliminable-first",
        "x,y,z\n65521\nx-y^2-z,\ny*z-1,\nz^2-y\n",
        None,
    ),
    (
        "eliminable-last",
        "y,z,x\n65521\nx-y^2-z,\ny*z-1,\nz^2-y\n",
        None,
    ),
    (
        "eliminable-linear",
        "x,y,z\n65521\nx-2*y+3*z-5,\nx*y-z^2,\ny^3-x*z+1\n",
        None,
    ),
    (
        "tiny",
        "x,y\n65521\nx^2+y,\nx*y+1\n",
        Some("[y^2+65520*x,\nx*y+1,\nx^2+y]:\n"),
    ),
    (
        "duplicates",
        "x,y\n65521\nx^2+y,\nx^2+y,\nx*y+1\n",
        Some("[y^2+65520*x,\nx*y+1,\nx^2+y]:\n"),
    ),
    (
        "multiples",
        "x,y\n65521\n2*x^2+2*y,\nx*y+1,\n3*x*y+3\n",
        Some("[y^2+65520*x,\nx*y+1,\nx^2+y]:\n"),
    ),
    // The second input's leading monomial x^2·y is a multiple of the
    // first's, x·y: the second is its own S-pair's reductant.
    (
        "input-divides-input",
        "x,y,z\n65521\nx*y-z,\nx^2*y-y^2+1,\nz^2-x\n",
        None,
    ),
    ("gcd", "x\n65521\nx^3-1,\nx^2-1\n", Some("[x+65520]:\n")),
    ("gcd-p7", "x\n7\nx^4-1,\nx^6-1\n", Some("[x^2+6]:\n")),
    ("monic-power", "x\n65521\nx^5+x+1\n", Some("[x^5+x+1]:\n")),
    ("p2", "x,y,z\n2\nx*y+z,\nx*z+y,\ny*z+x\n", None),
    ("p3", "x,y,z\n3\nx^2+y*z+1,\ny^2+x*z,\nz^2+x*y+2\n", None),
    ("p7", "x,y,z\n7\nx^3-y*z,\ny^3-x*z,\nz^3-x*y\n", None),
    (
        "p31",
        "x,y,z\n2147483647\nx^2+123456789*y*z+1,\ny^2-x*z,\nz^2+x*y+2\n",
        None,
    ),
];

#[test]
fn the_edge_cases_give_one_basis_both_ways() {
    for &(name, text, want) in EDGE {
        let basis = same_basis(name, text);
        if let Some(want) = want {
            assert_eq!(basis, want, "{name}");
        }
    }
}

#[test]
fn a_reduced_basis_is_its_own_reduced_basis_both_ways() {
    let first = same_basis("cubic-3", &dense(3, 3, P, 1));
    let elements = first
        .trim_end()
        .trim_start_matches('[')
        .trim_end_matches("]:");
    let again = format!("x1,x2,x3\n65521\n{elements}\n");
    assert_eq!(same_basis("gb-cubic-3", &again), first);
}

/// The first six seeds of `engine.rs`'s random systems, over its five
/// primes.
#[test]
fn random_systems_give_one_basis_both_ways() {
    for p in PRIMES {
        for seed in 0..6 {
            same_basis(&format!("sig-random-p{p}-{seed}"), &random_system(p, seed));
        }
    }
}

#[test]
fn dense_systems_give_one_basis_both_ways() {
    for (name, text) in dense_systems() {
        same_basis(&name, &text);
    }
}

/// The run with signatures and the exact checker, certified by it.
fn accepted_exactly(text: &str) {
    run_certified(text, &with_checker(0x5197, CheckerMode::Exact));
}

#[test]
fn the_checker_accepts_the_edge_cases_with_signatures() {
    for &(_, text, _) in EDGE {
        accepted_exactly(text);
    }
}

#[test]
fn the_checker_accepts_random_systems_with_signatures() {
    for p in PRIMES {
        for seed in 0..8 {
            accepted_exactly(&random_system(p, seed));
        }
    }
}

/// Dense systems computed with signatures and the checker at an error
/// bound, certified by it.
#[test]
fn the_checker_accepts_dense_systems_with_signatures() {
    for (_, text) in dense_systems() {
        run_certified(&text, &with_checker(0x5197, bounded()));
    }
}

#[test]
fn signatures_are_on_by_default() {
    assert!(params(1).options.signatures);
}

#[test]
fn the_same_seed_gives_the_same_outcome_with_signatures() {
    let text = dense(4, 3, P, 1);
    let p = with(9, true, true);
    let first: Outcome = run(&text, &p);
    assert_eq!(first, run(&text, &p));
}

#[test]
fn the_trace_hears_the_signature_run() {
    for text in [
        "x,y\n65521\nx^2+y,\nx*y+1\n".to_string(),
        dense(3, 3, P, 1),
        dense(4, 3, P, 2),
        random_system(7, 3),
    ] {
        let mut recorder = Recorder::default();
        let outcome = grobx::groebner_with(&text, &with(1, true, false), &mut recorder)
            .expect("the call runs");
        assert_eq!(outcome.basis, run(&text, &with(1, true, false)).basis);
        let events = recorder.0;
        assert!(events.len() >= 2, "{events:?}");
        assert_well_formed(&text, &events);
    }
}
