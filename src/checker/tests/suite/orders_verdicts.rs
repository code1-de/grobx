//! Cases of `checker-orders` (its plan, _Edge cases_), hand-built and from
//! Groebner.jl: matrices
//! that are refused and matrices that are taken, the same texts ruled in two
//! orders, the leading coefficient in the order, products past `u32` in an
//! order that is not degree compatible, a row that vanishes on the whole
//! field, and matrices of grevlex and lex giving those orders' verdicts.

use crate::checker::tests::common::{
    BOUND, basis as basis_of, certify_seeded, check, check_cofactors, check_polled, derivation,
    instance as instance_of, parts, rows_stage, seeded,
};
use crate::checker::tests::orders::{grevlex_matrix, lex_matrix};
use crate::checker::{Error, Flaw, Mode, Order, Part, Verdict, check_polled as check_parts};
use crate::terms::{Basis, Derivation, Instance};

/// One polynomial in x and y over the characteristic `p`, its terms each a
/// sign, negative where true, and the exponents of x and y, every
/// coefficient ±1: for a degree past 2^31 − 1, which the engine's reader
/// does not take in a text.
fn poly(p: u64, terms: &[(bool, [u64; 2])]) -> Instance {
    let mut f = Instance::new(2, p);
    for &(negative, exponents) in terms {
        f.push_rational(negative, &[1], &[1])
            .copy_from_slice(&exponents);
    }
    f.end_generator();
    f
}

/// A true case on x and y over GF(65521) and over Q: F = G = {x}, the row 1.
const TRUE: [(&str, &str, &str); 2] = [
    ("x,y\n65521\nx\n", "[x]:\n", "[[1]]:\n"),
    ("x,y\n0\nx\n", "[x]:\n", "[[1]]:\n"),
];

/// The same on x, y, and z.
const TRUE3: [(&str, &str, &str); 2] = [
    ("x,y,z\n65521\nx\n", "[x]:\n", "[[1]]:\n"),
    ("x,y,z\n0\nx\n", "[x]:\n", "[[1]]:\n"),
];

/// The exact verdict; an error fails the test.
fn verdict(instance: &str, basis: &str, cofactors: &str, order: &Order) -> Verdict {
    check(instance, basis, cofactors, order, Mode::Exact)
        .unwrap_or_else(|e| panic!("{order:?} refused {instance:?}, {basis:?}: {e:?}"))
}

fn accepted(v: &Verdict) -> bool {
    v.groebner.is_ok() && v.reduced.is_ok()
}

/// `order` is refused with `Error::Order` by all three functions on each of
/// `cases`.
fn refused(order: &Order, cases: &[(&str, &str, &str)]) {
    let mode = Mode::Exact;
    for &(instance, basis, cofactors) in cases {
        assert_eq!(
            check(instance, basis, cofactors, order, mode),
            Err(Error::Order),
            "check, {order:?}, {instance:?}"
        );
        assert_eq!(
            check_cofactors(instance, basis, cofactors, order, mode),
            Err(Error::Order),
            "check_cofactors, {order:?}, {instance:?}"
        );
        let mut never = || false;
        assert_eq!(
            check_polled(instance, basis, cofactors, order, mode, &mut never),
            Err(Error::Order),
            "check_polled, {order:?}, {instance:?}"
        );
    }
}

/// `order` is taken, and the true cases are accepted in it.
fn taken(order: &Order, cases: &[(&str, &str, &str)]) {
    for &(instance, basis, cofactors) in cases {
        let v = verdict(instance, basis, cofactors, order);
        assert!(accepted(&v), "{order:?}, {instance:?}: {v:?}");
    }
}

#[test]
fn a_matrix_of_the_wrong_size_is_refused() {
    refused(&Order::Matrix(vec![vec![1, 0, 0], vec![0, 1, 0]]), &TRUE);
    refused(&Order::Matrix(vec![vec![1, 0]]), &TRUE);
    refused(&Order::Matrix(vec![]), &TRUE);
    refused(
        &Order::Matrix(vec![vec![1, 0], vec![0, 1], vec![1, 1]]),
        &TRUE,
    );
    refused(&Order::Matrix(vec![vec![1, 0], vec![0]]), &TRUE);
    refused(&Order::Matrix(vec![vec![1, 0], vec![0, 1]]), &TRUE3);
}

#[test]
fn a_singular_matrix_is_refused() {
    refused(&Order::Matrix(vec![vec![1, 1], vec![2, 2]]), &TRUE);
    // The second column is zero.
    refused(&Order::Matrix(vec![vec![1, 0], vec![1, 0]]), &TRUE);
    // The third row is the sum of the first two, and every column's first
    // nonzero entry is positive.
    refused(
        &Order::Matrix(vec![vec![1, 1, 0], vec![0, 1, 1], vec![1, 2, 1]]),
        &TRUE3,
    );
}

#[test]
fn a_negative_first_entry_is_refused() {
    // Each is nonsingular.
    refused(&Order::Matrix(vec![vec![1, -1], vec![0, 1]]), &TRUE);
    refused(&Order::Matrix(vec![vec![-1, 0], vec![0, 1]]), &TRUE);
    refused(&Order::Matrix(vec![vec![0, 1], vec![-1, 0]]), &TRUE);
}

#[test]
fn matrices_that_fit_are_taken() {
    // Lex with y > x, grevlex, a weighted order, lex with a weight of
    // i64::MAX, grevlex with y > x with a weight of i64::MIN, and lex with
    // z > x > y on three variables.
    taken(&Order::Matrix(vec![vec![0, 1], vec![1, 0]]), &TRUE);
    taken(&Order::Matrix(vec![vec![1, 1], vec![0, -1]]), &TRUE);
    taken(&Order::Matrix(vec![vec![2, 1], vec![0, 1]]), &TRUE);
    taken(&Order::Matrix(vec![vec![i64::MAX, 1], vec![0, 1]]), &TRUE);
    taken(&Order::Matrix(vec![vec![1, 1], vec![i64::MIN, 0]]), &TRUE);
    taken(
        &Order::Matrix(vec![vec![0, 0, 1], vec![1, 0, 0], vec![0, 1, 0]]),
        &TRUE3,
    );
}

#[test]
fn one_variable() {
    let cases = [
        ("x\n65521\nx^2-1\n", "[x^2-1]:\n", "[[1]]:\n"),
        ("x\n0\nx^2-1\n", "[x^2-1]:\n", "[[1]]:\n"),
    ];
    taken(&Order::Matrix(vec![vec![1]]), &cases);
    taken(&Order::Matrix(vec![vec![2]]), &cases);
    taken(&Order::Lex, &cases);
    refused(&Order::Matrix(vec![vec![0]]), &cases);
    refused(&Order::Matrix(vec![vec![-1]]), &cases);
}

/// F = {x − y², y³ − 1}, with its reduced bases in lex and in grevlex as
/// Groebner.jl 0.10.10 wrote them, and their cofactors: over GF(65521),
/// then over Q.
const TWO_BASES: [(&str, &str, &str, &str, &str); 2] = [
    (
        "x,y\n65521\nx-y^2,\ny^3-1\n",
        "[y^3+65520,\n65520*y^2+x]:\n",
        "[[0,1],\n[1,0]]:\n",
        "[y^2+65520*x,\nx*y+65520,\nx^2+65520*y]:\n",
        "[[65520,0],\n[y,1],\n[y^2+x,y]]:\n",
    ),
    (
        "x,y\n0\nx-y^2,\ny^3-1\n",
        "[y^3-1,\n-y^2+x]:\n",
        "[[0,1],\n[1,0]]:\n",
        "[y^2-x,\nx*y-1,\nx^2-y]:\n",
        "[[-1,0],\n[y,1],\n[y^2+x,y]]:\n",
    ),
];

#[test]
fn the_order_decides_the_verdict() {
    let rejected = |v: &Verdict| v.groebner.is_err() && v.reduced.is_err();
    for (instance, lex, lex_rows, grevlex, grevlex_rows) in TWO_BASES {
        for order in [Order::Lex, Order::Matrix(lex_matrix(2))] {
            let v = verdict(instance, lex, lex_rows, &order);
            assert!(accepted(&v), "the lex basis in {order:?}: {v:?}");
            let v = verdict(instance, grevlex, grevlex_rows, &order);
            assert!(rejected(&v), "the grevlex basis in {order:?}: {v:?}");
        }
        for order in [Order::Grevlex, Order::Matrix(grevlex_matrix(2))] {
            let v = verdict(instance, grevlex, grevlex_rows, &order);
            assert!(accepted(&v), "the grevlex basis in {order:?}: {v:?}");
            let v = verdict(instance, lex, lex_rows, &order);
            assert!(rejected(&v), "the lex basis in {order:?}: {v:?}");
        }
    }
}

#[test]
fn the_leading_coefficient_follows_the_order() {
    // Over GF(65521), x + 2y² is monic in lex, and its leading coefficient
    // in grevlex is 2. Over Q, x − y² has the leading coefficient 1 in lex
    // and −1 in grevlex.
    for (instance, basis) in [
        ("x,y\n65521\nx+2*y^2\n", "[x+2*y^2]:\n"),
        ("x,y\n0\nx-y^2\n", "[x-y^2]:\n"),
    ] {
        let v = verdict(instance, basis, "[[1]]:\n", &Order::Lex);
        assert!(accepted(&v), "{instance:?} in lex: {v:?}");
        let v = verdict(instance, basis, "[[1]]:\n", &Order::Grevlex);
        assert_eq!(v.groebner, Ok(()), "{instance:?} in grevlex");
        assert_eq!(v.reduced, Err(Flaw::Scale(0)), "{instance:?} in grevlex");
    }
}

#[test]
fn a_reduction_step_past_u32_is_refused() {
    // In lex, x² reduces by x − y^2147483648 to x·y^2147483648, and that to
    // y^4294967296.
    for p in [65521, 0] {
        let instance = format!("x,y\n{p}\nx^2\n");
        let (f, _, d) = parts(&instance, "[x]:\n", "[[0]]:\n");
        let g = Basis::of_generators(&poly(p, &[(false, [1, 0]), (true, [0, 2_147_483_648])]));
        let rule = |order: &Order| {
            check_parts(&f, &g, &d, order, Mode::Exact, &mut || false)
                .map(|v| v.expect("a poll that never stops lets the check end"))
        };
        assert_eq!(
            rule(&Order::Lex),
            Err(Error::Overflow {
                part: Part::Basis,
                at: 1
            }),
            "over {p}"
        );
        // In grevlex the leading term is y^2147483648, which x² is not
        // divisible by.
        let v = rule(&Order::Grevlex).unwrap_or_else(|e| panic!("over {p}: {e:?}"));
        assert_eq!(v.groebner, Err(Flaw::Generator(0)), "over {p}");
    }
}

#[test]
fn an_s_polynomial_past_u32_is_refused() {
    // N = 2^31 − 1, the largest degree of an instance's term
    // (instance-grammar-agreement.5). In lex, the S-polynomial of
    // x²·z² − x·y^(N−1) and x − y^N leads with x·y^N·z², of degree 2^31 + 2.
    // Whichever element reduces it or the first generator, a multiple of
    // the second holds y^(2N)·z², of degree 2^32, and the second starts on
    // line 2.
    let (first, second) = ("x^2*z^2-x*y^2147483646", "x-y^2147483647");
    for p in ["65521", "0"] {
        let instance = format!("x,y,z\n{p}\n{first},\n{second}\n");
        let basis = format!("[{first},\n{second}]:\n");
        let rows = "[[1,0],\n[0,1]]:\n";
        assert_eq!(
            check(&instance, &basis, rows, &Order::Lex, Mode::Exact),
            Err(Error::Overflow {
                part: Part::Basis,
                at: 2
            }),
            "over {p}"
        );
        // In grevlex the leading terms are x·y^(N−1) and y^N, and every
        // product stays within u32: the check rules.
        assert!(
            check(&instance, &basis, rows, &Order::Grevlex, Mode::Exact).is_ok(),
            "over {p}"
        );
        // At an error bound the random combinations meet the same products.
        let bounded = certify_seeded(&instance, &basis, rows, &Order::Lex, BOUND, 1);
        assert_eq!(
            bounded,
            Err(Error::Overflow {
                part: Part::Basis,
                at: 2
            }),
            "over {p}, bounded"
        );
    }
}

#[test]
fn a_least_common_multiple_past_u32_is_refused() {
    // M = 3·10^9, past the degree of an instance's term, which the rows' multipliers x^(M − N)
    // and y^(M − N), N = 2·10^9, make of the generators x^N·z and y^N·z. G holds both products
    // and both generators; the least common multiple of the products' leading terms has degree
    // 2M + 1, past u32, and they share z, so no criterion excuses the pair before it is formed.
    for p in [65521, 0] {
        let instance = format!("x,y,z\n{p}\nx^2000000000*z,\ny^2000000000*z\n");
        let rows = "[[x^1000000000,0],\n[0,y^1000000000],\n[1,0],\n[0,1]]:\n";
        let mut g = Instance::new(3, p);
        for (x, y) in [(3, 0), (0, 3), (2, 0), (0, 2)] {
            g.push_rational(false, &[1], &[1]).copy_from_slice(&[
                x * 1_000_000_000,
                y * 1_000_000_000,
                1,
            ]);
            g.end_generator();
        }
        let f = instance_of(&instance);
        let (g, d) = (Basis::of_generators(&g), derivation(&instance, rows));
        for error in [0.0, BOUND] {
            assert_eq!(
                seeded(&f, &g, &d, &Order::Grevlex, error, 1),
                Err(Error::Overflow {
                    part: Part::Basis,
                    at: 2
                }),
                "over {p} at {error}"
            );
        }
    }
}

#[test]
fn a_later_term_of_a_row_past_u32_is_refused() {
    // In lex the entry x + y^2147483649 stands x first. Its first product
    // with the generator y^2147483647, of the largest degree an instance's
    // term takes (instance-grammar-agreement.5), has degree 2^31, its
    // second 2^32. The engine's reader takes no y^2147483649 in a text, so
    // the row is built by hand.
    for p in [65521, 0] {
        let instance = format!("x,y\n{p}\ny^2147483647\n");
        let f = instance_of(&instance);
        let row = poly(p, &[(false, [1, 0]), (false, [0, 2_147_483_649])]);
        // G holds F's generator too, which its row 1 makes, so that the
        // generator reduces to zero and the check reaches the rows.
        let one = poly(p, &[(false, [0, 0])]);
        let d = Derivation::of_rows(&f, &[row, one]);
        let g = basis_of(&instance, "[x,\ny^2147483647]:\n");
        assert_eq!(
            rows_stage(&f, &g, &d, &Order::Lex, Mode::Exact),
            Err(Error::Overflow {
                part: Part::Derivation,
                at: 1
            }),
            "over {p}"
        );
    }
}

#[test]
fn a_row_that_vanishes_on_the_whole_field() {
    // Over GF(7) in lex, x + y⁷ − y has the leading term x, and its degree 7
    // is a tail term's. The difference of each row, y − y⁷ or y⁷ − y,
    // vanishes on all of GF(7)², so only an exact check finds it. F and G
    // hold y⁷ − y too, so that every generator reduces to zero and the check
    // reaches the rows.
    let cases = [
        (
            "x,y\n7\nx,\ny^7-y\n",
            "[x+y^7-y,\ny^7-y]:\n",
            "[[1,0],\n[0,1]]:\n",
        ),
        (
            "x,y\n7\nx+y^7-y,\ny^7-y\n",
            "[x,\ny^7-y]:\n",
            "[[1,0],\n[0,1]]:\n",
        ),
    ];
    for (instance, basis, rows) in cases {
        for order in [Order::Lex, Order::Matrix(lex_matrix(2))] {
            assert_eq!(
                check_cofactors(instance, basis, rows, &order, Mode::Exact),
                Ok(Err(Flaw::Cofactors(0))),
                "{instance:?}, {basis:?}, {order:?}"
            );
        }
    }
}

#[test]
fn check_polled_stops_in_a_matrix_order() {
    let (instance, _, _, grevlex, grevlex_rows) = TWO_BASES[0];
    let mut calls = 0;
    let mut stop = || {
        calls += 1;
        true
    };
    let order = Order::Matrix(grevlex_matrix(2));
    let got = check_polled(
        instance,
        grevlex,
        grevlex_rows,
        &order,
        Mode::Exact,
        &mut stop,
    );
    assert_eq!(got, Ok(None));
    assert_eq!(calls, 1, "the poll is not called again once it said stop");
}
