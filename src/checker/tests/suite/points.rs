//! The rows stage at points, at an error bound, where no result of the engine leads it: powers
//! past the points' table, a degree read past the first estimate, a point whose prime divides a
//! denominator, a zero generator, and denominators in a hand-built derivation.

use crate::checker::cheap::wide_prime;
use crate::checker::random::{self, Stream};
use crate::checker::tests::common::{
    BOUND, certify_seeded, holds, instance, parts, seed_of, seeded,
};
use crate::checker::{Error, Flaw, Order, Part, Verdict};
use crate::terms::{Derivation, Instance};

/// The verdict at the error bound 2^-64 in grevlex, drawn from `seed`.
fn bounded(instance: &str, basis: &str, rows: &str, seed: u64) -> Result<Verdict, Error> {
    certify_seeded(instance, basis, rows, &Order::Grevlex, BOUND, seed)
}

/// The verdict whose derivation does not make element i.
fn unmade(i: usize) -> Verdict {
    Verdict {
        groebner: Err(Flaw::Cofactors(i)),
        reduced: Ok(()),
    }
}

/// y^1100 − 1 = (x^1100 − 1) − (x − y)·Σ x^(1099−k)·y^k: F's exponent 1100 and the multiplier's
/// exponents past 1024 lie past the points' power table, and without the sum's first term the
/// second element is not made.
#[test]
fn powers_past_the_table() {
    let instance = "x,y\n65521\nx+65520*y,\nx^1100+65520\n";
    let basis = "[x+65520*y,\ny^1100+65520]:\n";
    let sum = |from: u32| {
        (from..1100)
            .map(|k| format!("65520*x^{x}*y^{k}", x = 1099 - k))
            .collect::<Vec<_>>()
            .join("+")
    };
    let rows = |from| format!("[[1,0],\n[{sum},1]]:\n", sum = sum(from));
    assert_eq!(bounded(instance, basis, &rows(0), 1), Ok(holds()));
    assert_eq!(bounded(instance, basis, &rows(1), 1), Ok(unmade(1)));
}

/// x = (x^6 + 1)·x − x^6·x over GF(101): the rows' degree 7 lies past the first estimate, 2, so
/// more points are drawn; over GF(7) the degree reaches the field, and the rows stage rules
/// exactly.
#[test]
fn a_degree_past_the_first_estimate() {
    let instance = "x\n101\nx,\nx\n";
    assert_eq!(
        bounded(instance, "[x]:\n", "[[x^6+1,100*x^6]]:\n", 1),
        Ok(holds())
    );
    assert_eq!(
        bounded(instance, "[x]:\n", "[[x^6+2,100*x^6]]:\n", 1),
        Ok(unmade(0))
    );
    assert_eq!(
        bounded("x\n7\nx\n", "[x]:\n", "[[x^6]]:\n", 1),
        Ok(unmade(0))
    );
}

/// Over Q, the first point's prime P, which the seed decides, as a denominator of the
/// derivation, x = (1/P)·(P·x), and as one of F, x = P·(x/P): the point is drawn again, and the
/// result holds.
#[test]
fn a_point_whose_prime_divides_a_denominator() {
    let seed = 7;
    let p = wide_prime(&mut random::generator(seed_of(seed), Stream::Points));
    for (generator, row) in [
        (format!("{p}*x"), format!("1/{p}")),
        (format!("1/{p}*x"), format!("{p}")),
    ] {
        let instance = format!("x\n0\n{generator}\n");
        let got = bounded(&instance, "[x]:\n", &format!("[[{row}]]:\n"), seed);
        assert_eq!(got, Ok(holds()), "{generator}");
    }
}

/// Over Q, the first prime P of the random combinations, which the seed decides, as the leading
/// coefficient of P·x + 1: the prime is drawn again, and the result holds.
#[test]
fn a_combination_prime_divides_a_leading_coefficient() {
    let seed = 11;
    let p = wide_prime(&mut random::generator(seed_of(seed), Stream::Combinations));
    let instance = format!("x\n0\n{p}*x+1\n");
    let got = bounded(&instance, &format!("[{p}*x+1]:\n"), "[[1]]:\n", seed);
    assert_eq!(got, Ok(holds()));
}

/// A zero generator as a summand's reference: x − 1 = 1·0 + 1·(x − 1).
#[test]
fn a_zero_generator_in_a_row() {
    for p in [7, 0] {
        let instance = format!("x\n{p}\n0,\nx-1\n");
        let basis = "[x-1]:\n";
        let got = bounded(&instance, basis, "[[1,1]]:\n", 1);
        assert_eq!(got, Ok(holds()), "over {p}");
    }
}

/// A derivation's fractions at points: one built over Q and checked over GF(7) and GF(2) is read
/// mod p, so that x = (1/3)·(3·x) holds, and a denominator the characteristic divides has no
/// inverse; over Q a denominator 0 has none.
#[test]
fn denominators_at_points() {
    // The check over GF(p), or Q, of F = {c·x}, G = {x}, and the row 1/d built over Q.
    let ruled = |p: u64, c: u64, d: u64| {
        let generator = format!("x\n{p}\n{c}*x\n");
        let (_, g, _) = parts(&generator, "[x]:\n", "[[1]]:\n");
        let f = instance(&generator);
        let mut row = Instance::new(1, 0);
        row.push_rational(false, &[1], &[d])[0] = 0;
        row.end_generator();
        let derivation = Derivation::of_rows(&instance(&format!("x\n0\n{c}*x\n")), &[row]);
        seeded(&f, &g, &derivation, &Order::Grevlex, BOUND, 1)
    };
    let none = Err(Error::NoInverse {
        part: Part::Derivation,
        at: 1,
    });
    for p in [7, 2] {
        assert_eq!(ruled(p, 3, 3), Ok(holds()), "over {p}");
        assert_eq!(ruled(p, 1, p), none, "over {p}");
    }
    assert_eq!(ruled(0, 1, 0), none, "over Q");
}
