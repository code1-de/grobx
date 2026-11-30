//! q-text-threads, sub-item 1's test code: the basis text over ℚ is cut into pieces of consecutive
//! terms by their estimated work, the same pieces on every thread count, a piece crossing elements
//! and ending inside one, and a call on one thread writes them in order into the text written out
//! (`iterations/0191-q-text-threads/plan.md`, _Test code_, sub-item 1, 1 to 5). The oracle is the
//! basis text written out, the call with its pieces unforced, and the checker. The systems are
//! linear, of no family of the instance corpus (`WORKFLOW.md`, step 5), their rationals of a few
//! hundred bits, each call in milliseconds. `TEXT_PIECE_FORCED` at 1 unit makes each term a piece
//! of its own.

use std::collections::HashMap;
use std::fmt::Write;

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::attempt_windows_tests::{DENS, denominators, numerators, system};
use crate::budget::{STOP_SKIPS, Site};
use crate::call::built;
use crate::call_stop_sites_tests::{Case, forced};
use crate::chain_tests::EDGE;
use crate::lift::TEXT_PIECE_FORCED;
use crate::report_tests::lines;
use crate::shared_tests::{drawn_coprime, lift_params, stop_of, with_cofactors};
use crate::{CheckerMode, Stop, groebner};

/// A coefficient of a test basis: its numerator and its positive denominator, in lowest terms.
pub(crate) type Coef = (BigInt, BigUint);

/// The piece works of test 1: a piece per term, pieces of a few terms, and the call's own.
pub(crate) const WORKS: [Option<u64>; 3] = [Some(1), Some(1 << 10), None];

/// The sizes of `wide_linear`'s systems in test 1: elements k and coefficients m past the leading
/// one, the constant among them.
pub(crate) const SHAPES: [(usize, usize); 4] = [(1, 1), (3, 5), (9, 40), (3, 40)];

/// `a` written as a term of the canonical text: `-` before a negative coefficient, `+` before a
/// positive one but the polynomial's first, the absolute value, and `*` before the variable,
/// the absolute value 1 and its `*` left out where a variable follows; nothing for 0.
fn term(out: &mut String, a: &BigInt, var: Option<&str>) {
    if a.is_zero() {
        return;
    }
    let sign = match a.sign() {
        Sign::Minus => "-",
        Sign::Plus if out.is_empty() => "",
        Sign::Plus | Sign::NoSign => "+",
    };
    let abs = a.abs();
    let text = match var {
        Some(v) if abs.is_one() => v.to_owned(),
        Some(v) => format!("{abs}*{v}"),
        None => abs.to_string(),
    };
    write!(out, "{sign}{text}").expect("a String takes any text");
}

/// The polynomial of these integers at these variables, the last at none, as `term` writes each.
fn polynomial(ints: &[BigInt], vars: &[String]) -> String {
    let mut out = String::new();
    for (i, a) in ints.iter().enumerate() {
        term(&mut out, a, vars.get(i).map(String::as_str));
    }
    out
}

/// The linear system over ℚ in x1, …, xk, y1, …, ym, k the elements of `coefs` and m + 1 the
/// coefficients of each, whose reduced basis is gᵢ = xᵢ − Σⱼ cᵢⱼ·yⱼ − cᵢ,ₘ₊₁, `coefs[i]` the cᵢⱼ
/// and last the constant: the instance text, and the basis text written out, each gᵢ times the lcm
/// Lᵢ of its denominators, Gᵢ, its integers then with no common factor and its leading one
/// positive, the elements in increasing order of their leading monomials, xk's first. The
/// generators are fᵢ = Gᵢ + … + Gk for i < k and fk = f1 + Gk, as `system` combines its own, of
/// determinant 1 over the Gᵢ and no Gröbner basis where k > 1.
pub(crate) fn wide_linear_text(coefs: &[Vec<Coef>]) -> (String, String) {
    let k = coefs.len();
    assert!(k > 0, "an element at least");
    let m = coefs[0].len() - 1;
    assert!(
        coefs.iter().all(|c| c.len() == m + 1),
        "m + 1 coefficients an element"
    );
    let names: Vec<String> = (1..=k)
        .map(|i| format!("x{i}"))
        .chain((1..=m).map(|j| format!("y{j}")))
        .collect();
    // Gᵢ's integers at x1, …, xk, y1, …, ym, and the constant.
    let rows: Vec<Vec<BigInt>> = coefs
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let l = c.iter().fold(BigUint::one(), |l, (_, d)| l.lcm(d));
            let mut row = vec![BigInt::zero(); k + m + 1];
            row[i] = BigInt::from(l.clone());
            for (j, (n, d)) in c.iter().enumerate() {
                row[k + j] = -(n * BigInt::from(&l / d));
            }
            row
        })
        .collect();
    let sum = |from: usize| {
        let mut f = vec![BigInt::zero(); k + m + 1];
        for row in &rows[from..] {
            for (a, b) in f.iter_mut().zip(row) {
                *a += b;
            }
        }
        f
    };
    let mut generators: Vec<Vec<BigInt>> = (0..k).map(sum).collect();
    if k > 1 {
        let first = generators[0].clone();
        for (a, b) in generators[k - 1].iter_mut().zip(first) {
            *a += b;
        }
    }
    let text = format!(
        "{names}\n0\n{gens}\n",
        names = names.join(","),
        gens = generators
            .iter()
            .map(|f| polynomial(f, &names))
            .collect::<Vec<_>>()
            .join(",\n")
    );
    let elements: Vec<String> = (0..k)
        .rev()
        .map(|i| {
            let ints: Vec<BigInt> = std::iter::once(rows[i][i].clone())
                .chain(rows[i][k..].iter().cloned())
                .collect();
            let vars: Vec<String> = std::iter::once(names[i].clone())
                .chain(names[k..].iter().cloned())
                .collect();
            polynomial(&ints, &vars)
        })
        .collect();
    (text, format!("[{basis}]:\n", basis = elements.join(",\n")))
}

/// The terms of a basis text of `wide_linear_text`: per element its leading one and its
/// coefficients that are not 0.
pub(crate) fn terms_of(coefs: &[Vec<Coef>]) -> usize {
    coefs
        .iter()
        .map(|c| 1 + c.iter().filter(|(n, _)| !n.is_zero()).count())
        .sum()
}

/// The coefficients of `wide_linear_text`'s system of `k` elements and `m` coefficients past the
/// leading one, the constant among them, under `seed`: numerators of a drawn sign and of up to
/// `bits` bits over denominators of `bits` bits, each prime to its denominator, and one coefficient
/// in eight 0.
pub(crate) fn drawn_coefs(k: usize, m: usize, bits: u64, seed: u64) -> Vec<Vec<Coef>> {
    assert!(m > 0, "the constant at least");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x7e47 + seed);
    (0..k)
        .map(|_| {
            (0..m)
                .map(|_| {
                    if rng.next_u64() % 8 == 0 {
                        return (BigInt::zero(), BigUint::one());
                    }
                    let d = drawn_coprime(&mut rng, bits, &[]);
                    let n = BigInt::from(drawn_coprime(&mut rng, bits, &[&d]));
                    (if rng.next_u64() % 2 == 1 { -n } else { n }, d)
                })
                .collect()
        })
        .collect()
}

/// `wide_linear_text` of `drawn_coefs(k, m, 200, seed)`, with its coefficients.
pub(crate) fn wide_linear(k: usize, m: usize, seed: u64) -> (String, String, Vec<Vec<Coef>>) {
    let coefs = drawn_coefs(k, m, 200, seed);
    let (text, want) = wide_linear_text(&coefs);
    (text, want, coefs)
}

/// The `pieces` field of the call report's line of the basis text over ℚ.
pub(crate) fn pieces_of(case: &str, report: &str) -> usize {
    let found: Vec<usize> = lines(report)
        .into_iter()
        .filter(|l| l.kind == "text" && l.get("kind") == Some("basis"))
        .map(|l| {
            l.get("pieces")
                .unwrap_or_else(|| panic!("{case}: the basis text's pieces"))
                .parse()
                .expect("a count")
        })
        .collect();
    assert_eq!(found.len(), 1, "{case}: one basis text");
    found[0]
}

/// The basis text and the call report of `text` on one thread under `seed`, the pieces' work
/// forced to `work` where Some.
fn written(case: &str, text: &str, work: Option<u64>, seed: u64) -> (String, String) {
    TEXT_PIECE_FORCED.set(work);
    let mut p = lift_params(seed);
    p.options.report = true;
    let got = groebner(text, &p).unwrap_or_else(|e| panic!("{case}: {e:?}"));
    TEXT_PIECE_FORCED.set(None);
    (
        got.basis,
        got.report
            .unwrap_or_else(|| panic!("{case}: the report on")),
    )
}

/// Test 1, q-text-threads.2 to .4: `wide_linear`'s systems of every shape of `SHAPES` and
/// `attempt_windows_tests::system`'s of 2, 10, and 30 variables, under every work of `WORKS`, on
/// one thread, seeds 1 and 2: the basis text written out; at 1 unit as many pieces as the text has
/// terms, and unforced no more pieces than at 2^10.
#[test]
fn pieces_on_one_thread() {
    for seed in 1..=2u64 {
        let mut cases: Vec<(String, String, String, usize)> = Vec::new();
        for (k, m) in SHAPES {
            let (text, want, coefs) = wide_linear(k, m, seed);
            let terms = terms_of(&coefs);
            cases.push((format!("wide_linear({k}, {m}, {seed})"), text, want, terms));
        }
        for n in [2, 10, 30] {
            for (name, dens) in DENS {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5e9a + seed);
                let ds = denominators(&mut rng, n, 200, dens);
                let nums = numerators(&mut rng, &ds, &vec![200; n]);
                let (text, want) = system(&nums, &ds);
                cases.push((format!("system({n}, {name}, {seed})"), text, want, 2 * n));
            }
        }
        for (name, text, want, terms) in cases {
            let mut counts = Vec::new();
            for work in WORKS {
                let case = format!("{name}, work {work:?}");
                let (got, report) = written(&case, &text, work, seed);
                assert_eq!(got, want, "{case}");
                counts.push(pieces_of(&case, &report));
            }
            assert_eq!(counts[0], terms, "{name}: a piece per term at 1 unit");
            assert!(counts[2] <= counts[1], "{name}: {counts:?}");
            assert!(counts[1] <= counts[0], "{name}: {counts:?}");
        }
    }
}

/// Test 2, q-text-threads.2 and .15: a `wide_linear_text` system whose elements hold
/// coefficients 1, −1, 0, small integers, and large rationals of either sign, and an element of
/// integer coefficients alone, whose leading integer is 1, under a piece per term on one thread:
/// the text written out, each piece's first term with its sign or `+` where it starts inside an
/// element.
#[test]
fn signs_and_ones_at_piece_starts() {
    let int = |a: i64| (BigInt::from(a), BigUint::one());
    let big = |n: &str, d: &str| -> Coef {
        (
            n.parse().expect("an integer"),
            d.parse().expect("a positive integer"),
        )
    };
    let coefs = vec![
        vec![int(1), int(-1), int(0), int(7), int(-12), int(1)],
        vec![
            big(
                "-123456789012345678901234567890123",
                "98765432109876543210987",
            ),
            int(1),
            big("314159265358979323846264338327950288419", "2"),
            int(0),
            int(-1),
            big("-1", "3"),
        ],
        vec![int(0), int(0), int(0), int(0), int(0), int(-5)],
        vec![
            big("5", "7"),
            big("-5", "7"),
            big("1", "49"),
            int(2),
            big("-271828182845904523536028747135266249775724709369995", "11"),
            int(0),
        ],
    ];
    let (text, want) = wide_linear_text(&coefs);
    for work in [Some(1), Some(2), Some(3), None] {
        let case = format!("signs, work {work:?}");
        let (got, report) = written(&case, &text, work, 1);
        assert_eq!(got, want, "{case}");
        if work == Some(1) {
            assert_eq!(pieces_of(&case, &report), terms_of(&coefs), "{case}");
        }
    }
}

/// Test 3, q-text-threads.11: `wide_linear(3, 5)` with cofactors and the exact checker, a piece
/// per term on one thread: certified, the basis text written out, and the call report's line of
/// the basis text before that of the cofactor text, the derivation text's last.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn cofactors_after_the_basis() {
    for seed in 1..=2u64 {
        let case = format!("wide_linear(3, 5, {seed}), cofactors");
        let (text, want, _) = wide_linear(3, 5, seed);
        let mut p = with_cofactors(seed);
        p.options.checker = Some(CheckerMode::Exact);
        p.options.derivation = true;
        p.options.report = true;
        if built(&p).is_err() {
            continue;
        }
        TEXT_PIECE_FORCED.set(Some(1));
        let got = groebner(&text, &p).unwrap_or_else(|e| panic!("{case}: {e:?}"));
        TEXT_PIECE_FORCED.set(None);
        // An outcome of a call with the checker is certified.
        assert_eq!(got.basis, want, "{case}");
        let report = got.report.as_deref().expect("the report on");
        let kinds: Vec<String> = lines(report)
            .into_iter()
            .filter(|l| l.kind == "text")
            .map(|l| l.get("kind").expect("a text's kind").to_owned())
            .collect();
        assert_eq!(kinds, ["basis", "cofactors", "derivation"], "{case}");
    }
}

/// Test 4, q-text-threads.2: `OBJECTIVES.md`'s edge cases over ℚ (`chain_tests::EDGE`) under a
/// piece per term on one thread: the basis text of the call with its pieces unforced.
#[test]
fn the_edge_cases_in_pieces() {
    for (case, text) in EDGE {
        let (plain, _) = written(case, text, None, 3);
        let (got, _) = written(case, text, Some(1), 3);
        assert_eq!(got, plain, "{case}");
    }
}

/// Test 5, q-text-threads.15 and .18: `wide_linear(3, 5)` under a piece per term on one thread,
/// every spend checking: a stop forced at `Site::Text` past its first k full checks, for every k
/// below the checks the call makes there, returns `Deadline`; past them all, the basis.
#[test]
fn stops_in_pieces() {
    let (text, want, coefs) = wide_linear(3, 5, 4);
    let case = Case {
        text,
        params: lift_params(4),
    };
    TEXT_PIECE_FORCED.set(Some(1));
    let (got, sites) = forced(&case, None);
    assert_eq!(
        got.ok().map(|o| o.basis).as_deref(),
        Some(want.as_str()),
        "every spend checking"
    );
    let mut by_site: HashMap<Site, usize> = HashMap::new();
    for site in sites {
        *by_site.entry(site).or_default() += 1;
    }
    let checks = by_site.get(&Site::Text).copied().unwrap_or(0);
    assert!(
        checks > terms_of(&coefs),
        "{checks} checks at Site::Text, the one before the text and a spend a term at least"
    );
    let checks = u64::try_from(checks).expect("a count of checks");
    for k in 0..=checks {
        STOP_SKIPS.set(k);
        let (got, _) = forced(&case, Some(Site::Text));
        if k < checks {
            let stop = got.as_ref().err().and_then(stop_of).map(|s| s.0);
            assert_eq!(stop, Some(Stop::Deadline), "past {k}: {got:?}");
        } else {
            let got = got.unwrap_or_else(|e| panic!("past {k}: {e:?}"));
            assert_eq!(got.basis, want, "past every check");
        }
    }
    STOP_SKIPS.set(0);
    TEXT_PIECE_FORCED.set(None);
}
