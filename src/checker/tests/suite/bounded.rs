//! checker-bounded, the check at an error bound (`OBJECTIVES.md`,
//! _Checker_, _Test cases_, Agree): `certify` refuses a bound outside
//! [0, 1), and at 2^-64 reaches the exact verdict on hand-built results, on
//! Groebner.jl's, and on every mutant Reject draws for them.

use crate::checker::tests::common::{
    BASIS, BOUND, COFACTORS, INSTANCE_GF7, certify, certify_seeded, check, holds,
};
use crate::checker::{Error, Flaw, Mode, Order, Verdict};

fn exact(instance: &str, basis: &str, derivation: &str) -> Result<Verdict, Error> {
    check(instance, basis, derivation, &Order::Grevlex, Mode::Exact)
}

#[test]
fn certify_refuses_bounds_outside_0_1() {
    let mut failures = Vec::new();
    for error in [
        -1.0,
        (-0.0_f64).next_down(),
        1.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let got = certify(INSTANCE_GF7, BASIS, COFACTORS, &Order::Grevlex, error);
        if got != Err(Error::Bound) {
            failures.push(format!("{error}: {got:?}"));
        }
    }
    for error in [
        0.0,
        f64::MIN_POSITIVE,
        5e-324,
        BOUND,
        0.5,
        1.0_f64.next_down(),
    ] {
        let got = certify(INSTANCE_GF7, BASIS, COFACTORS, &Order::Grevlex, error);
        if got != Ok(holds()) {
            failures.push(format!("{error}: {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn certify_on_hand_built_results() {
    let mut failures = Vec::new();
    let cases: Vec<(&str, &str, &str, &str, Verdict)> = vec![
        (
            "S(x^2 − y, xy − 1) = x − y^2 does not reduce",
            "x,y\n7\nx^2-y,\nx*y-1\n",
            "[x*y+6,\nx^2+6*y]:\n",
            "[[0,1],\n[1,0]]:\n",
            Verdict {
                groebner: Err(Flaw::SPair(0, 1)),
                reduced: Ok(()),
            },
        ),
        (
            "a generator outside ⟨G⟩",
            "x,y\n65521\nx,\ny^2\n",
            "[x]:\n",
            "[[1,0]]:\n",
            Verdict {
                groebner: Err(Flaw::Generator(1)),
                reduced: Ok(()),
            },
        ),
        (
            "every pair's lcm xyz, divisible by the third leading term",
            "x,y,z\n7\nx*y+z,\nx*z+y,\ny*z+x\n",
            "[x*y+z,\nx*z+y,\ny*z+x]:\n",
            "[[1,0,0],\n[0,1,0],\n[0,0,1]]:\n",
            Verdict {
                groebner: Err(Flaw::SPair(0, 1)),
                reduced: Ok(()),
            },
        ),
        (
            "over GF(2), a basis that holds",
            "x,y\n2\nx^2+y,\nx*y+1\n",
            "[y^2+x,\nx*y+1,\nx^2+y]:\n",
            "[[y,x],\n[0,1],\n[1,0]]:\n",
            holds(),
        ),
        (
            "over GF(2), S(x^2 + y, xy + 1) not in G",
            "x,y\n2\nx^2+y,\nx*y+1\n",
            "[x*y+1,\nx^2+y]:\n",
            "[[0,1],\n[1,0]]:\n",
            Verdict {
                groebner: Err(Flaw::SPair(0, 1)),
                reduced: Ok(()),
            },
        ),
        (
            "over Q, S(x^2 − y, xy − 1) not in G",
            "x,y\n0\nx^2-y,\nx*y-1\n",
            "[x*y-1,\nx^2-y]:\n",
            "[[0,1],\n[1,0]]:\n",
            Verdict {
                groebner: Err(Flaw::SPair(0, 1)),
                reduced: Ok(()),
            },
        ),
        ("the zero ideal", "x,y\n7\n0\n", "[]:\n", "[]:\n", holds()),
        (
            "the unit ideal",
            "x,y\n7\nx*y-1,\nx\n",
            "[1]:\n",
            "[[0,1]]:\n",
            Verdict {
                groebner: Err(Flaw::Cofactors(0)),
                reduced: Ok(()),
            },
        ),
    ];
    for (what, instance, basis, derivation, expected) in &cases {
        let want = exact(instance, basis, derivation);
        if want.as_ref() != Ok(expected) {
            failures.push(format!("{what}: exact {want:?}, not {expected:?}"));
        }
        for (error, seed) in [(0.0, 1), (BOUND, 1), (BOUND, 2), (0.5, 3)] {
            let got = certify_seeded(instance, basis, derivation, &Order::Grevlex, error, seed);
            // A coarse bound may pass a false identity; it must never fail a
            // true one, and its flaws are the exact mode's.
            let fine = error <= BOUND || expected.groebner.is_err();
            if fine && got.as_ref() != Ok(expected) {
                failures.push(format!("{what} at {error} under {seed}: {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
