//! The texts the fakes' polynomials are compared by: the instance text of
//! generators and the canonical basis text of a basis, on the names `x0`,
//! `x1`, …, as the core writes and reads them. The C interface's suite
//! takes this file as well.

use std::fmt::Write as _;

use num_bigint::BigInt;
use num_traits::{One, Signed};

/// The monomial's text: `1` for none.
pub fn monomial(e: &[u64]) -> String {
    let factors: Vec<String> = e
        .iter()
        .enumerate()
        .filter(|&(_, &x)| x > 0)
        .map(|(i, &x)| {
            if x == 1 {
                format!("x{i}")
            } else {
                format!("x{i}^{x}")
            }
        })
        .collect();
    if factors.is_empty() {
        "1".to_string()
    } else {
        factors.join("*")
    }
}

/// A polynomial's text: `(coefficient)*monomial` joined by `+`.
pub fn poly_text<C: std::fmt::Display>(terms: &[(Vec<u64>, C)]) -> String {
    if terms.is_empty() {
        return "0".to_string();
    }
    let mut s = String::new();
    for (e, c) in terms {
        let c = c.to_string();
        let c = c
            .strip_prefix('-')
            .map_or(format!("+{c}"), |abs| format!("-{abs}"));
        write!(s, "{c}*{m}", m = monomial(e)).unwrap();
    }
    s
}

/// The instance text of the generators `polys` over `p` on `n` variables.
pub fn instance_text(n: usize, p: u64, polys: &[String]) -> String {
    let names: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
    format!(
        "{names}\n{p}\n{polys}\n",
        names = names.join(","),
        polys = polys.join(",\n")
    )
}

/// A basis text in the canonical spelling, of each element's terms.
pub fn basis_text(elements: &[Vec<(Vec<u64>, BigInt)>]) -> String {
    let polys: Vec<String> = elements
        .iter()
        .map(|terms| {
            let mut s = String::new();
            for (k, (e, c)) in terms.iter().enumerate() {
                let m = monomial(e);
                if c.is_negative() {
                    s.push('-');
                } else if k > 0 {
                    s.push('+');
                }
                let a = c.abs();
                if m == "1" {
                    write!(s, "{a}").unwrap();
                } else if a.is_one() {
                    s.push_str(&m);
                } else {
                    write!(s, "{a}*{m}").unwrap();
                }
            }
            if s.is_empty() { "0".to_string() } else { s }
        })
        .collect();
    format!("[{polys}]:\n", polys = polys.join(",\n"))
}
