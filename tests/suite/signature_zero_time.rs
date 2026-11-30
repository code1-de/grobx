//! signature-zero-time, the item's test code: the edge cases of
//! `OBJECTIVES.md`, other primes, cofactors, and a deadline
//! (`iterations/0049-signature-zero-time/plan.md`, _Test code_, 4, 6, 8, and 9). A
//! call that rules rows zero by random combinations must return the basis
//! of the same call whose trace listens, which takes no test.

use std::time::Duration;

use grobx::{CheckerMode, Error, Outcome, Params, Stop};

use crate::common::{
    EDGE_BASES, Listening, P, dense, params, random_square, random_system, run, with_cofactors,
};

/// The outcome of `text` under `params` with a trace that listens, which
/// must not fail, stop, or be rejected.
fn listened(text: &str, params: &Params) -> Outcome {
    grobx::groebner_with(text, params, &mut Listening)
        .unwrap_or_else(|e| panic!("groebner_with failed or stopped: {e:?}\non\n{text}"))
}

/// The primes of the unit tests, 2, and 3: s from 1 to 16 where a test
/// runs.
const PRIMES: [u64; 13] = [
    2,
    3,
    5,
    7,
    251,
    1297,
    46337,
    46349,
    65521,
    2_147_483_647,
    2_147_483_659,
    2_305_843_009_213_693_951,
    18_446_744_073_709_551_557,
];

/// The basis of `text` with signatures, which must be that of the same
/// call with a trace that listens and that of the plain run.
fn same_basis(name: &str, text: &str, seed: u64) -> String {
    let p = params(seed);
    let on = run(text, &p).basis;
    let heard = listened(text, &p).basis;
    assert_eq!(on, heard, "{name}: with a trace that listens");
    let mut plain = params(seed);
    plain.options.signatures = false;
    let off = run(text, &plain).basis;
    assert_eq!(on, off, "{name}: the plain run");
    on
}

/// Test 4: the edge cases over every prime of `PRIMES`, signatures on,
/// and two texts that `Dense16` and `Dense32` read: each basis as with a
/// trace that listens and as the plain run's, and over 65521 as written.
#[test]
fn the_edge_cases() {
    for (case, generators, want) in EDGE_BASES {
        for p in PRIMES {
            let text = format!("x,y,z\n{p}\n{generators}\n");
            let basis = same_basis(&format!("{case} over {p}"), &text, 0x5e70);
            if p == P {
                assert_eq!(basis, want, "{case} over {p}");
            }
        }
    }
    for (format, generators) in [
        ("Dense16", "x^200-y*z,\ny^2-z,\nx*z-y"),
        ("Dense32", "x^40000-y,\ny^2-z"),
    ] {
        for p in PRIMES {
            let text = format!("x,y,z\n{p}\n{generators}\n");
            same_basis(&format!("{format} over {p}"), &text, 0x5e76);
        }
    }
}

/// `text`, an instance's text, with its characteristic replaced by `p`.
fn at(text: &str, p: u64) -> String {
    let mut lines: Vec<&str> = text.lines().collect();
    let p = p.to_string();
    lines[1] = &p;
    lines.join("\n") + "\n"
}

/// Test 6: a dense cubic system's and a random square system's generators, and
/// random systems, read at every prime of `PRIMES`: each basis as with a
/// trace that listens and as the plain run's.
#[test]
fn other_primes() {
    for (name, text) in [
        ("cubic-3", dense(3, 3, P, 1)),
        ("square", random_square(P, 1)),
    ] {
        for p in PRIMES {
            same_basis(&format!("{name} at {p}"), &at(&text, p), 0x5e72);
        }
    }
    for p in PRIMES {
        for seed in 0..4 {
            let text = random_system(p, seed);
            same_basis(&format!("random system {seed} over {p}"), &text, seed);
        }
    }
}

/// Test 8: a dense cubic system over GF(65521) with cofactors and the exact
/// checker: certified, and the cofactor text of the same call with a trace
/// that listens.
#[test]
fn cofactors() {
    let stem = "cubic-3-p65521";
    let text = dense(3, 3, P, 1);
    let mut p = with_cofactors(0x5e74);
    p.options.checker = Some(CheckerMode::Exact);
    // Both certified: `run` and `listened` panic on `Error::Rejected`.
    let outcome = run(&text, &p);
    let heard = listened(&text, &p);
    assert_eq!(outcome.cofactors, heard.cofactors, "{stem}");
}

/// Test 9: a long dense cubic system over GF(65521) with a deadline of 30 ms
/// stops at a check of the budget.
#[test]
fn a_deadline() {
    let mut p = params(0x5e75);
    p.options.deadline = Some(Duration::from_millis(30));
    let got = grobx::groebner(&dense(8, 3, P, 1), &p);
    assert!(
        matches!(
            got,
            Err(Error::Stopped {
                stop: Stop::Deadline,
                ..
            })
        ),
        "{got:?}"
    );
}
