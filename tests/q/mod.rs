//! Test code for the call over Q (`q-lift`): a basis text over Q read into
//! its terms, the canonical form over Q in an order, random systems over Q,
//! their generators with the denominators cleared, and a call that the
//! call's checker certifies. Nothing here leans on the engine's arithmetic.

use std::cmp::Ordering;
use std::fmt::Write;
use std::time::Duration;

use grobx::{Error, Outcome, Stop};

use crate::common::{Rng, checked_in, run_certified};
use crate::orders::{Family, names};

/// A polynomial of a basis text over Q: its terms as written, each its
/// exponent vector and its coefficient as a signed decimal integer, `1`
/// and `-1` spelled out.
pub type TermsQ = Vec<(Vec<u64>, String)>;

/// The terms of a polynomial over Q as the canonical text writes it:
/// terms joined by `+` or `-`, each an optional coefficient, then the
/// variables joined by `*`.
fn read_poly_q(poly: &str, names: &[String]) -> TermsQ {
    let mut terms = Vec::new();
    let mut start = 0;
    let bytes = poly.as_bytes();
    for i in 1..=bytes.len() {
        if i < bytes.len() && bytes[i] != b'+' && bytes[i] != b'-' {
            continue;
        }
        let term = &poly[start..i];
        start = i;
        let (sign, body) = match term.as_bytes()[0] {
            b'-' => ("-", &term[1..]),
            b'+' => ("", &term[1..]),
            _ => ("", term),
        };
        let mut coef = "1".to_string();
        let mut exponents = vec![0u64; names.len()];
        for factor in body.split('*') {
            if factor.starts_with(|c: char| c.is_ascii_digit()) {
                assert!(
                    factor.bytes().all(|b| b.is_ascii_digit()),
                    "a coefficient over Q is an integer: {term} in {poly}"
                );
                coef = factor.to_string();
                continue;
            }
            let (name, e) = factor.split_once('^').unwrap_or((factor, "1"));
            let i = names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("{name} in {term}"));
            exponents[i] += e.parse::<u64>().unwrap();
        }
        terms.push((exponents, format!("{sign}{coef}")));
    }
    terms
}

/// The polynomials of a basis text over Q, each as its terms in the order
/// written.
pub fn read_basis_q(text: &str, names: &[String]) -> Vec<TermsQ> {
    let inner = text
        .strip_prefix('[')
        .and_then(|t| t.strip_suffix("]:\n"))
        .unwrap_or_else(|| panic!("no basis text: {text:?}"));
    if inner.is_empty() {
        return Vec::new();
    }
    inner.split(",\n").map(|p| read_poly_q(p, names)).collect()
}

/// The basis text over Q is canonical in `name`'s order: each
/// polynomial's terms in decreasing order, its first coefficient positive,
/// and the polynomials in increasing order of their leading monomials
/// (`OBJECTIVES.md`, _Measurement_). The checker rules on the coefficients
/// having no common factor.
pub fn assert_canonical_q(case: &str, instance: &str, text: &str, name: &str) {
    let family = Family::named(name);
    let polys = read_basis_q(text, &names(instance));
    for poly in &polys {
        assert!(
            !poly.is_empty(),
            "{case} in {name}: an empty polynomial\n{text}"
        );
        assert!(
            !poly[0].1.starts_with('-'),
            "{case} in {name}: a negative leading coefficient\n{text}"
        );
        for w in poly.windows(2) {
            assert_eq!(
                family.cmp(&w[0].0, &w[1].0),
                Ordering::Greater,
                "{case} in {name}: terms not decreasing\n{text}"
            );
        }
    }
    for w in polys.windows(2) {
        assert_eq!(
            family.cmp(&w[0][0].0, &w[1][0].0),
            Ordering::Less,
            "{case} in {name}: leading monomials not increasing\n{text}"
        );
    }
}

/// The outcome of a call over Q in the order `name` with the exact
/// checker, its basis text canonical in the order and certified.
pub fn accepted_q(case: &str, instance: &str, name: &str) -> Outcome {
    let outcome = run_certified(instance, &checked_in(name, 0x0de7));
    assert_canonical_q(case, instance, &outcome.basis, name);
    outcome
}

/// As `accepted_q`, with a deadline: None where the deadline stopped the
/// call (order-family.19).
pub fn finished_q(case: &str, instance: &str, name: &str, deadline: Duration) -> Option<Outcome> {
    let mut params = checked_in(name, 0x0de7);
    params.options.deadline = Some(deadline);
    let outcome = match grobx::groebner(instance, &params) {
        Ok(outcome) => outcome,
        Err(Error::Stopped {
            stop: Stop::Deadline,
            ..
        }) => {
            eprintln!("{case} in {name}: stopped by the deadline");
            return None;
        }
        Err(e) => panic!("{case} in {name}: {e:?}\n{instance}"),
    };
    assert_canonical_q(case, instance, &outcome.basis, name);
    Some(outcome)
}

// q-lift.39 design-checked -- the random systems over Q have random_system's shapes, coefficients up to 10^6 with a random sign, one term in three with a denominator up to 1000, and each monomial once in a generator (not measured)
/// A random instance over Q: two to four of the variables x, y, z, w, one
/// generator up to one more than the variables, each of one to five terms
/// of degree four or less with a coefficient in [1, 10^6], a random sign,
/// and on one term in three a denominator in [2, 1000]. A generator spells
/// each monomial once: msolve keeps the last coefficient of a monomial
/// spelled twice over Q (`LEARNINGS.md`, _msolve as an oracle: terms that
/// are 0 mod p_).
pub fn random_q_system(seed: u64) -> String {
    let mut rng = Rng::new(seed ^ 0x0051_7a11);
    let names = ["x", "y", "z", "w"];
    let n = 2 + rng.below(3) as usize;
    let generators: Vec<String> = (0..=rng.below(n as u64 + 1))
        .map(|_| {
            let mut poly = String::new();
            let mut used: Vec<Vec<u64>> = Vec::new();
            for _ in 0..=rng.below(5) {
                let negative = rng.below(2) == 1;
                let mut coef = (1 + rng.below(1_000_000)).to_string();
                if rng.below(3) == 0 {
                    write!(coef, "/{denominator}", denominator = 2 + rng.below(999)).unwrap();
                }
                let mut degree = rng.below(5);
                let mut exponents = vec![0u64; n];
                for e in &mut exponents {
                    *e = rng.below(degree + 1);
                    degree -= *e;
                }
                if used.contains(&exponents) {
                    continue;
                }
                if negative {
                    poly.push('-');
                } else if !poly.is_empty() {
                    poly.push('+');
                }
                poly.push_str(&coef);
                for (name, &e) in names.iter().zip(&exponents) {
                    if e > 0 {
                        poly.push('*');
                        poly.push_str(name);
                        if e > 1 {
                            write!(poly, "^{e}").unwrap();
                        }
                    }
                }
                used.push(exponents);
            }
            poly
        })
        .collect();
    format!(
        "{variables}\n0\n{generators}\n",
        variables = names[..n].join(","),
        generators = generators.join(",\n")
    )
}
