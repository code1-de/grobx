//! checker-derivation, the steps form of a derivation (`OBJECTIVES.md`,
//! _Derivation_): hand-built derivations whose verdicts and errors are known,
//! and Groebner.jl's cofactor matrices written as steps, which reach the
//! verdict of the matrix they are written from.

use crate::checker::tests::common::{
    BASIS, BOUND, INSTANCE_GF7 as GF7, INSTANCE_Q as Q, basis, holds, instance, parts, seeded,
};
use crate::checker::{Error, Flaw, Mode, Order, Part, Verdict, check_polled};
use crate::terms::{Basis, Derivation, Instance};

/// How a case is ruled on: in a mode, or at `BOUND` under a seed.
#[derive(Clone, Copy, Debug)]
enum How {
    Mode(Mode),
    Bounded(u64),
}

/// The ways each hand-built case is ruled on.
fn hows() -> [How; 3] {
    [How::Mode(Mode::Exact), How::Bounded(1), How::Bounded(2)]
}

fn ruled(instance: &str, basis: &str, derivation: &str, how: How) -> Result<Verdict, Error> {
    let (f, g, d) = parts(instance, basis, derivation);
    ruled_parts(&f, &g, &d, how)
}

fn ruled_parts(f: &Instance, g: &Basis, d: &Derivation, how: How) -> Result<Verdict, Error> {
    match how {
        How::Mode(mode) => check_polled(f, g, d, &Order::Grevlex, mode, &mut || false)
            .map(|v| v.expect("a poll that never stops lets the check end")),
        How::Bounded(seed) => seeded(f, g, d, &Order::Grevlex, BOUND, seed),
    }
}

/// The test an error must pass.
type Expected = Box<dyn Fn(&Error) -> bool>;

/// The verdict on a result whose elements hold save the derivation's row i.
fn rows_flaw(i: usize) -> Verdict {
    Verdict {
        groebner: Err(Flaw::Cofactors(i)),
        reduced: Ok(()),
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one test function holds every case of the steps form"
)]
fn steps_form() {
    let mut failures = Vec::new();
    let verdicts: Vec<(&str, &str, &str, &str, Verdict)> = vec![
        (
            "a chain of scaled steps, 8 = 1 mod 7",
            GF7,
            BASIS,
            "e[0] = 2*f[0]\ne[1] = 4*e[0]\ne[2] = f[1]\nbasis: e[1], e[2]\n",
            holds(),
        ),
        (
            "multipliers that are polynomials, and a step that cancels",
            GF7,
            BASIS,
            "e[0] = (x - y)*f[0]\ne[1] = (y - x)*f[0] + e[0] + f[1]\ne[2] = f[0]\nbasis: e[2], e[1]\n",
            holds(),
        ),
        (
            "comments, no line breaks, and a leading sign",
            GF7,
            BASIS,
            "# a derivation\n# of two steps\n  e[0]=+f[0] e[1] =-6*f[1] basis:e[0],e[1]",
            holds(),
        ),
        (
            "a step that is twice its element",
            GF7,
            BASIS,
            "e[0] = 2*f[0]\ne[1] = f[1]\nbasis: e[0], e[1]\n",
            rows_flaw(0),
        ),
        (
            "a basis line one short",
            GF7,
            BASIS,
            "e[0] = f[0]\nbasis: e[0]\n",
            Verdict {
                groebner: Err(Flaw::Shape),
                reduced: Ok(()),
            },
        ),
        (
            "a zero element, left out of the Gröbner checks",
            GF7,
            "[x+y,\n0,\ny^2+1]:\n",
            "e[0] = f[0]\ne[1] = f[1]\nbasis: e[0], e[0], e[1]\n",
            Verdict {
                groebner: Ok(()),
                reduced: Err(Flaw::Scale(1)),
            },
        ),
        (
            "no generators, no elements, no steps",
            "x\n7\n",
            "[]:\n",
            "basis:\n",
            holds(),
        ),
        (
            "fractions over Q, halved and doubled",
            Q,
            BASIS,
            "e[0] = 1/2*f[0]\ne[1] = 2*e[0]\ne[2] = (1/3*x)*f[1]\ne[3] = f[1] + 0*e[2]\nbasis: e[1], e[3]\n",
            holds(),
        ),
        (
            "a step over Q that is half its element",
            Q,
            BASIS,
            "e[0] = 1/2*f[0]\ne[1] = f[1]\nbasis: e[0], e[1]\n",
            rows_flaw(0),
        ),
        (
            "over Q, a sum whose common denominator cancels",
            Q,
            BASIS,
            "e[0] = 1/3*f[0] + 2/3*f[0]\ne[1] = (y - 1/2)*f[1] + (1/2 - y)*f[1] + f[1]\nbasis: e[0], e[1]\n",
            holds(),
        ),
    ];
    for (what, instance, basis, derivation, expected) in &verdicts {
        for how in hows() {
            let got = ruled(instance, basis, derivation, how);
            if got.as_ref() != Ok(expected) {
                failures.push(format!("{what}, {how:?}: {got:?}, not {expected:?}"));
            }
        }
    }

    // A step is numbered by its place in the derivation, and a reference
    // names a step or a generator by number: the steps text's numbering and
    // spelling errors are the engine reader's, and what is left of them is a
    // reference the structure holds that names no step or generator.
    let structure = |at, expected| {
        let want = Error::Structure {
            part: Part::Derivation,
            at,
            expected,
        };
        move |e: &Error| *e == want
    };
    let errors: Vec<(&str, &str, &str, Expected)> = vec![
        (
            "a step that names itself",
            GF7,
            "e[0] = e[0]\nbasis: e[0]\n",
            Box::new(structure(1, "an earlier step")),
        ),
        (
            "a step that names a later one",
            GF7,
            "e[0] = f[0]\ne[1] = e[2]\nbasis: e[0]\n",
            Box::new(structure(2, "an earlier step")),
        ),
        (
            "a generator past the instance's",
            GF7,
            "e[0] = f[2]\nbasis: e[0]\n",
            Box::new(structure(1, "a generator of the instance")),
        ),
        (
            // `at` is the element whose step is missing.
            "a basis line naming no step",
            GF7,
            "e[0] = f[0]\nbasis: e[1]\n",
            Box::new(structure(1, "a step of the derivation for each element")),
        ),
    ];
    for (what, instance, derivation, expected) in &errors {
        for how in hows() {
            match ruled(instance, BASIS, derivation, how) {
                Err(e) if expected(&e) => {}
                Err(e) => failures.push(format!("{what}, {how:?}: {e:?}")),
                Ok(v) => failures.push(format!("{what}, {how:?}: ruled {v:?}")),
            }
        }
    }

    // The engine's reader takes no denominator 0 and no degree past 2^31 − 1
    // in a text, so these steps, each one summand q·f[j], are built by hand.
    let one_step = |text: &str, q: &Instance, j: u64| {
        Derivation::of_steps(&instance(text), &[vec![(j << 1, q, 0)]], vec![0, 0])
    };
    let mut zero = Instance::new(2, 0);
    zero.push_rational(false, &[1], &[0]);
    zero.end_generator();
    // x^(2^32 − 1) over GF(7) times f[0] = x + y, y^(2^32 − 1) over Q times
    // f[1] = y^2 + 1.
    let (mut x_max, mut y_max) = (Instance::new(2, 7), Instance::new(2, 0));
    x_max.push_rational(false, &[1], &[1])[0] = u64::from(u32::MAX);
    x_max.end_generator();
    y_max.push_rational(false, &[1], &[1])[1] = u64::from(u32::MAX);
    y_max.end_generator();
    let built = [
        (
            "a denominator 0 over Q",
            Q,
            one_step(Q, &zero, 0),
            Error::NoInverse {
                part: Part::Derivation,
                at: 1,
            },
        ),
        (
            "a product past u32",
            GF7,
            one_step(GF7, &x_max, 0),
            Error::Overflow {
                part: Part::Derivation,
                at: 1,
            },
        ),
        (
            "a product past u32 over Q",
            Q,
            one_step(Q, &y_max, 1),
            Error::Overflow {
                part: Part::Derivation,
                at: 1,
            },
        ),
    ];
    for (what, text, d, want) in &built {
        for how in hows() {
            let got = ruled_parts(&instance(text), &basis(text, BASIS), d, how);
            if got.as_ref() != Err(want) {
                failures.push(format!("{what}, {how:?}: {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
