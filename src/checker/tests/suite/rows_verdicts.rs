//! Hand-built results over GF(p) and Q and the rows stage's verdict on
//! them: false rows of a degree at or past p, degrees and exponents past a
//! `u32` and the power table, zero denominators, and malformed or
//! misshapen rows.

use crate::checker::tests::common::{basis, check, check_cofactors, instance, rows_stage};
use crate::checker::{Error, Flaw, Mode, Order, Part, Verdict};
use crate::terms::{Derivation, Instance};

/// The rows stage's result.
pub(crate) fn rows(
    instance: &str,
    basis: &str,
    cofactors: &str,
) -> Result<Result<(), Flaw>, Error> {
    check_cofactors(instance, basis, cofactors, &Order::Grevlex, Mode::Exact)
}

/// A term of a hand-built cofactor: numerator, denominator, and the
/// exponent of the first variable.
pub(crate) type Term = (u64, u64, u64);

/// A hand-built cofactor matrix: its rows, each its entries, each its terms.
pub(crate) type Matrix<'a> = &'a [&'a [&'a [Term]]];

/// The rows stage on the instance and basis texts with the cofactor matrix
/// built by hand, each row its entries, each entry its terms: for what the
/// engine's reader does not take in a text, a denominator 0 or a degree
/// past 2^31 − 1.
pub(crate) fn rows_built(
    instance_text: &str,
    basis_text: &str,
    matrix: Matrix<'_>,
) -> Result<Result<(), Flaw>, Error> {
    let f = instance(instance_text);
    let rows: Vec<Instance> = matrix
        .iter()
        .map(|entries| {
            let mut row = Instance::new(f.variables(), f.characteristic());
            for terms in *entries {
                for &(numerator, denominator, e) in *terms {
                    row.push_rational(false, &[numerator], &[denominator])[0] = e;
                }
                row.end_generator();
            }
            row
        })
        .collect();
    let d = Derivation::of_rows(&f, &rows);
    rows_stage(
        &f,
        &basis(instance_text, basis_text),
        &d,
        &Order::Grevlex,
        Mode::Exact,
    )
}

/// Over GF(2), g = f = x with the row x: the difference x² − x vanishes at
/// both points of GF(2).
#[test]
fn degree_reaches_p_gf2() {
    let rows = rows("x\n2\nx\n", "[x]:\n", "[[x]]:\n");
    assert_eq!(rows, Ok(Err(Flaw::Cofactors(0))));
}

/// Over GF(7), the row x^6: the difference x^7 − x vanishes on GF(7).
#[test]
fn degree_reaches_p_gf7() {
    let rows = rows("x\n7\nx\n", "[x]:\n", "[[x^6]]:\n");
    assert_eq!(rows, Ok(Err(Flaw::Cofactors(0))));
}

/// Over GF(7), F = {x}, G = {1}, the row x^5: the difference x^6 − 1, of
/// degree 6 < 7, vanishes at 6 of the 7 points.
#[test]
fn many_roots_gf7() {
    let rows = rows("x\n7\nx\n", "[1]:\n", "[[x^5]]:\n");
    assert_eq!(rows, Ok(Err(Flaw::Cofactors(0))));
}

/// F = {x^2147483647}, of the largest degree an instance's term may have,
/// G that element twice or once, and the row x^2147483649 as G's last: the
/// product passes `u32`, an `Overflow` at the row's step, 2 or 1. The engine's
/// reader takes no degree past 2^31 − 1, so the rows are built by hand.
#[test]
fn degree_past_u32() {
    let big: &[Term] = &[(1, 1, 2_147_483_649)];
    for p in [65521, 0] {
        let instance = format!("x\n{p}\nx^2147483647\n");
        let basis = "[x^2147483647]:\n";
        let expected = Err(Error::Overflow {
            part: Part::Derivation,
            at: 2,
        });
        let got = rows_built(
            &instance,
            "[x^2147483647,\nx^2147483647]:\n",
            &[&[&[(1, 1, 0)]], &[big]],
        );
        assert_eq!(got, expected, "p = {p}");
        let got = rows_built(&instance, basis, &[&[big]]);
        assert_eq!(
            got,
            Err(Error::Overflow {
                part: Part::Derivation,
                at: 1
            }),
            "p = {p}"
        );
    }
}

/// F = G = {x^5000 − 1}. The row 1 holds; the row 1 + x^3000 leaves
/// x^8000 − x^3000, of degree 8000.
#[test]
fn exponents_past_the_table() {
    for p in [65521, 0] {
        let instance = format!("x\n{p}\nx^5000-1\n");
        let basis = "[x^5000-1]:\n";
        assert_eq!(rows(&instance, basis, "[[1]]:\n"), Ok(Ok(())), "p = {p}");
        assert_eq!(
            rows(&instance, basis, "[[1+x^3000]]:\n"),
            Ok(Err(Flaw::Cofactors(0))),
            "p = {p}"
        );
    }
}

/// A zero denominator in a row is `NoInverse`, `0/0`, the entry of a zero
/// generator, and a row past the last element included. The engine's reader
/// takes no denominator 0 in a text, so the rows are built by hand; `at` is
/// the row's step, no longer the line of the text.
#[test]
fn zero_denominators() {
    let no_inverse = |at| {
        Err(Error::NoInverse {
            part: Part::Derivation,
            at,
        })
    };
    let cases: [(&str, Matrix<'_>, usize); 5] = [
        ("x\n0\nx\n", &[&[&[(1, 0, 0)]]], 1),
        ("x\n0\nx\n", &[&[&[(0, 0, 0)]]], 1),
        ("x\n0\nx\n", &[&[&[(1, 1, 0), (1, 0, 1)]]], 1),
        ("x,y\n0\nx,\n0\n", &[&[&[(1, 1, 0)], &[(1, 0, 0)]]], 1),
        (
            "x,y\n0\nx,\n0\n",
            &[&[&[(1, 1, 0)], &[]], &[&[], &[(0, 0, 0)]]],
            2,
        ),
    ];
    for (instance, matrix, at) in cases {
        let got = rows_built(instance, "[x]:\n", matrix);
        assert_eq!(got, no_inverse(at), "{instance:?} {matrix:?}");
    }
}

/// A false row before a malformed one. A malformed text has no structure, so
/// the second row names a generator F does not hold.
#[test]
fn false_row_before_a_malformed_one() {
    for p in [7, 0] {
        let instance = format!("x\n{p}\nx\n");
        let got = rows(&instance, "[x]:\n", "[[2],\n[0,1]]:\n");
        // An element may name any step, so every step is read before an
        // element is compared with its own: the malformed step comes first.
        let want = Err(Error::Structure {
            part: Part::Derivation,
            at: 2,
            expected: "a generator of the instance",
        });
        assert_eq!(got, want, "p = {p}");
    }
}

/// Spellings of the rows that denote the same matrix: like terms that cancel,
/// a coefficient that is 0 mod p or a fraction equal to 1, and zeros past
/// 2^64.
#[test]
fn row_spellings() {
    let instance = "x,y\n7\nx+y,\ny^2+1\n";
    let basis = "[x+y,\ny^2+1]:\n";
    for cofactors in [
        "[[1,x-x],[0,1]]:",
        "[[-6,0],[0,1+7*x^9*y^9]]:",
        "[[8,7],[0,1]]:",
        "[[1,0],[0,3/3]]:",
    ] {
        assert_eq!(
            rows(instance, basis, cofactors),
            Ok(Ok(())),
            "{cofactors:?}"
        );
    }
    let instance = "x,y\n0\nx+y,\ny^2+1\n";
    for cofactors in [
        "[[1,x-x],[0,1]]:",
        "[[1/1,0/5],[0,2/2]]:",
        "[[3/3,0],[0,1+0*x^9*y^9]]:",
        "[[1,100000000000000000000000000-100000000000000000000000000],[0,1]]:",
        "[[-1/2+3/2,0],[0,1]]:",
    ] {
        assert_eq!(
            rows(instance, basis, cofactors),
            Ok(Ok(())),
            "{cofactors:?}"
        );
    }
}

/// A row of the wrong length, a row too many, and a row too few.
#[test]
fn shape() {
    for p in [7, 0] {
        let instance = format!("x\n{p}\nx\n");
        for cofactors in ["[[1],\n[0]]:\n", "[]:\n"] {
            let got = rows(&instance, "[x]:\n", cofactors);
            assert_eq!(got, Ok(Err(Flaw::Shape)), "p = {p}, {cofactors:?}");
        }
        // A row of no cofactor is a step of no summand, 0, which is not x.
        let got = rows(&instance, "[x]:\n", "[[]]:\n");
        assert_eq!(got, Ok(Err(Flaw::Cofactors(0))), "p = {p}");
        // A cofactor of a second generator the instance does not hold is a
        // summand of a generator that is not there.
        assert_eq!(
            rows(&instance, "[x]:\n", "[[1,0]]:\n"),
            Err(Error::Structure {
                part: Part::Derivation,
                at: 1,
                expected: "a generator of the instance",
            }),
            "p = {p}"
        );
    }
}

/// A zero element's row is read and not checked.
#[test]
fn zero_element() {
    for p in [7, 0] {
        let instance = format!("x\n{p}\nx\n");
        let got = rows(&instance, "[0,\nx]:\n", "[[x^9+1],\n[1]]:\n");
        assert_eq!(got, Ok(Ok(())), "p = {p}");
    }
}

/// F with no generators: the empty row expresses 0, not x.
#[test]
fn no_generators() {
    for p in [7, 0] {
        let instance = format!("x\n{p}\n");
        let got = rows(&instance, "[x]:\n", "[[]]:\n");
        assert_eq!(got, Ok(Err(Flaw::Cofactors(0))), "p = {p}");
        assert_eq!(rows(&instance, "[]:\n", "[]:\n"), Ok(Ok(())), "p = {p}");
    }
}

/// 2^64 − 59, the largest prime below 2^64, which Groebner.jl does not
/// take. The second matrix leaves x·(y − 3) in row 1.
#[test]
fn largest_prime_below_2_64() {
    let instance = "x,y\n18446744073709551557\nx-2,\ny-3\n";
    let basis = "[y-3,\nx-2]:\n";
    assert_eq!(
        check(
            instance,
            basis,
            "[[0,1],\n[1,0]]:\n",
            &Order::Grevlex,
            Mode::Exact
        ),
        Ok(Verdict {
            groebner: Ok(()),
            reduced: Ok(())
        })
    );
    assert_eq!(rows(instance, basis, "[[0,1],\n[1,0]]:\n"), Ok(Ok(())));
    assert_eq!(
        rows(instance, basis, "[[0,1],\n[1,x]]:\n"),
        Ok(Err(Flaw::Cofactors(1)))
    );
}
