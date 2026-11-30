//! instance-grammar-agreement, the checker's test code: an instance term
//! past degree 2^31 − 1 is refused, and a basis keeps the bound of `u32`
//! (instance-grammar-agreement.5, .6; plan.md, _Test code_, 2), on
//! instances and bases built by hand, which the engine's reader would refuse
//! in a text. The reader's own grammar is `reader_grammar_tests`.

use crate::checker::tests::common::derivation;
use crate::checker::{Error, Mode, Order, Part, check_polled};
use crate::terms::{Basis, Derivation, Instance};

/// One generator of the terms `terms`, each its coefficient, 0 or 1, and its
/// exponents, over the characteristic `p` in `exponents.len()` variables.
fn one<const N: usize>(p: u64, terms: &[(u64, [u64; N])]) -> Instance {
    let mut f = Instance::new(N, p);
    for &(c, exponents) in terms {
        f.push_rational(false, &[c], &[1])
            .copy_from_slice(&exponents);
    }
    f.end_generator();
    f
}

/// The check of `f` with the basis `g` and the derivation `d`.
fn ruled(f: &Instance, g: &Basis, d: &Derivation) -> Result<(), Error> {
    check_polled(f, g, d, &Order::Grevlex, Mode::Exact, &mut || false).map(|_| ())
}

/// The empty basis and derivation over `p` in `n` variables.
fn empty(p: u64, n: usize) -> (Basis, Derivation) {
    let header = format!("{names}\n{p}\n", names = ["x", "y"][..n].join(","));
    (
        Basis::of_generators(&Instance::new(n, p)),
        derivation(&header, "[]:\n"),
    )
}

/// The terms of the text cases as built: x^99999999999999999999 has no
/// u64 exponent, and `x^2147483647\n*x` is x^2147483648 broken over a line.
#[test]
fn an_instance_term_past_2_31_is_refused() {
    const N: u64 = (1 << 31) - 1;
    let (g1, d1) = empty(7, 1);
    let (g2, d2) = empty(7, 2);
    assert_eq!(ruled(&one(7, &[(1, [N])]), &g1, &d1), Ok(()));
    assert_eq!(ruled(&one(7, &[(1, [N - 1, 1])]), &g2, &d2), Ok(()));
    let overflow = Err(Error::Overflow {
        part: Part::Instance,
        at: 1,
    });
    for terms in [
        &[(1, [N + 1])][..],
        &[(1, [u64::from(u32::MAX)])],
        &[(1, [1 << 32])],
        &[(0, [N + 1])],
    ] {
        assert_eq!(ruled(&one(7, terms), &g1, &d1), overflow, "{terms:?}");
    }
    let half = 1 << 30;
    assert_eq!(ruled(&one(7, &[(1, [half, half])]), &g2, &d2), overflow);
    let (g0, d0) = empty(0, 1);
    assert_eq!(ruled(&one(0, &[(1, [N + 1])]), &g0, &d0), overflow);
}

/// An instance on no variable, a basis or a derivation on other variables than the instance's,
/// and a basis over the other field than the instance's are refused.
#[test]
fn parts_that_do_not_fit_are_refused() {
    let refused = |part, expected| {
        Err(Error::Structure {
            part,
            at: 0,
            expected,
        })
    };
    let (g1, d1) = empty(7, 1);
    let (g2, d2) = empty(7, 2);
    let (q1, _) = empty(0, 1);
    // No generator, so that nothing is ruled before the derivation is read.
    let (f, f_q) = (Instance::new(1, 7), Instance::new(1, 0));
    let field = "coefficients of the instance's field";
    let variables = "the instance's variables";
    assert_eq!(
        ruled(&Instance::new(0, 7), &g1, &d1),
        refused(Part::Instance, "a variable")
    );
    assert_eq!(ruled(&f, &g2, &d1), refused(Part::Basis, variables));
    assert_eq!(ruled(&f, &q1, &d1), refused(Part::Basis, field));
    assert_eq!(ruled(&f_q, &g1, &d1), refused(Part::Basis, field));
    assert_eq!(ruled(&f, &g1, &d2), refused(Part::Derivation, variables));
    assert_eq!(ruled(&f, &g1, &d1), Ok(()));
}

/// A basis text keeps the bound of `u32` (instance-grammar-agreement.5):
/// x^2147483648 is read and the check rules. x does not reduce modulo it,
/// so the cofactor text is not reached. The engine's reader takes no
/// x^2147483648 in a text, so the basis is built by hand.
#[test]
fn a_basis_text_past_2_31_is_read() {
    let f = one(7, &[(1, [1])]);
    let g = Basis::of_generators(&one(7, &[(1, [1 << 31])]));
    let d = Derivation::of_rows(&f, &[one(7, &[(1, [(1 << 31) - 1])])]);
    let got = ruled(&f, &g, &d);
    assert!(got.is_ok(), "{got:?}");
}
