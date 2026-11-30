//! echelon-full-rank, the crate's test code: the input echelon's shortcut
//! where a prefix of many rows spans every column (`echelon::echelon`,
//! echelon-full-rank.1 to .3), and the replay's where its record pivots
//! every column (`echelon::replay`, .4), each against itself with the
//! shortcuts off (`echelon::FULL_RANK`, .5).

use std::fmt::Write;

use crate::echelon::{Echelon, FULL_RANK, FULL_RANK_PREFIX, echelon, replay};
use crate::echelon_replay_tests::{agrees, leads};
use crate::field::{Field, Gf31, Gf31Pair};
use crate::id::MonoId;
use crate::input_redundancy_tests::{Q31, check_rows, read, table};
use crate::module::Rank1;
use crate::order::Grevlex;
use crate::poly::Poly;
use crate::shared_tests::{P, P31, budget};
use crate::systems::Rng;

/// The systems' variables.
const NAMES: &str = "x,y";
/// The degree of their monomials, the matrices' columns, at most.
const COLUMN_DEGREE: u32 = 3;
/// Rows per column of a system past the echelon's threshold.
const MANY: usize = 16;
/// Rows per column of a system below it.
const FEW: usize = 3;

/// The monomials x^a y^b of degree at most `COLUMN_DEGREE`.
fn monomials() -> Vec<(u32, u32)> {
    (0..=COLUMN_DEGREE)
        .flat_map(|d| (0..=d).map(move |a| (a, d - a)))
        .collect()
}

/// The generators `rows`, coefficient vectors over `monomials()`, as text.
fn text_of(rows: &[Vec<u64>]) -> String {
    let m = monomials();
    let mut text = String::new();
    for (k, row) in rows.iter().enumerate() {
        if k > 0 {
            text.push_str(",\n");
        }
        let mut terms = String::new();
        for (&c, &(a, b)) in row.iter().zip(&m) {
            if c == 0 {
                continue;
            }
            write!(terms, "+{c}").unwrap();
            if a > 0 {
                write!(terms, "*x^{a}").unwrap();
            }
            if b > 0 {
                write!(terms, "*y^{b}").unwrap();
            }
        }
        text.push_str(if terms.is_empty() { "0" } else { &terms[1..] });
    }
    text
}

/// `n` rows of residues mod p drawn over every column.
fn drawn(rng: &mut Rng, p: u64, n: usize) -> Vec<Vec<u64>> {
    let c = monomials().len();
    (0..n)
        .map(|_| (0..c).map(|_| rng.below(p)).collect())
        .collect()
}

/// `n` drawn combinations mod p of `basis`.
fn combinations(rng: &mut Rng, p: u64, n: usize, basis: &[Vec<u64>]) -> Vec<Vec<u64>> {
    (0..n)
        .map(|_| {
            let mut row = vec![0u64; basis[0].len()];
            for b in basis {
                let s = rng.below(p);
                for (v, &w) in row.iter_mut().zip(b) {
                    *v = (*v + s * w) % p;
                }
            }
            row
        })
        .collect()
}

/// Generators, and their echelon with the shortcuts on and off, each with
/// the entries it subtracted.
type Both<F> = (Vec<Poly<F, Rank1>>, [(Echelon<F, Rank1>, u64); 2]);

/// The generators `text` over `field` in grevlex, and their echelon with
/// the shortcuts on and off, on one table.
fn both<F: Field>(field: &F, text: &str) -> Both<F> {
    let mut t = table(NAMES);
    let g = read(field, &mut t, &Grevlex, NAMES, text);
    let mut run = |on: bool| {
        FULL_RANK.set(on);
        let mut b = budget();
        let e = echelon(field, &mut t, &Grevlex, g.clone(), &mut b);
        FULL_RANK.set(true);
        (
            e.unwrap_or_else(|h| panic!("the echelon halted: {h:?}")),
            b.counts().0,
        )
    };
    let on = run(true);
    let off = run(false);
    (g, [on, off])
}

/// Whether two echelons hold the same rows at the same positions.
fn same<F: Field>(a: &Echelon<F, Rank1>, b: &Echelon<F, Rank1>) -> bool {
    a.columns == b.columns
        && a.rows.len() == b.rows.len()
        && a.rows
            .iter()
            .zip(&b.rows)
            .all(|(x, y)| x.monomials == y.monomials && x.coefs == y.coefs)
}

/// The nonzero rows of `e`, by their leads, which are distinct.
fn nonzero<F: Field>(e: &Echelon<F, Rank1>) -> Vec<(Vec<MonoId>, Vec<F::Coef>)> {
    let mut rows: Vec<(Vec<MonoId>, Vec<F::Coef>)> = e
        .rows
        .iter()
        .filter(|r| !r.is_zero())
        .map(|r| (r.monomials.clone(), r.coefs.clone()))
        .collect();
    rows.sort_unstable_by_key(|(m, _)| m[0]);
    rows
}

#[test]
fn the_full_rank_prefix() {
    let c = monomials().len();
    let mut rng = Rng::new(0xf11);
    let mut failures = Vec::new();
    for p in [P, 7, P31] {
        let field = Gf31::prime(p);
        let one = field.coef(1);

        let (g, [(on, son), (off, soff)]) = both(&field, &text_of(&drawn(&mut rng, p, MANY * c)));
        check_rows(&format!("many spanning rows over {p}"), &field, p, &g, &on);
        if on.rows.iter().filter(|r| !r.is_zero()).count() != c
            || !on
                .rows
                .iter()
                .filter(|r| !r.is_zero())
                .all(|r| r.len() == 1 && r.coefs[0] == one)
        {
            failures.push(format!("many spanning rows over {p}: no identity"));
        }
        if nonzero(&on) != nonzero(&off) {
            failures.push(format!(
                "many spanning rows over {p}: other rows than without"
            ));
        }
        if son >= soff {
            failures.push(format!(
                "many spanning rows over {p}: {son} entries subtracted, {soff} without"
            ));
        }

        let lead = drawn(&mut rng, p, 1).remove(0);
        let mut rows: Vec<Vec<u64>> = (0..2 * c as u64)
            .map(|k| lead.iter().map(|&v| v * (k % (p - 1) + 1) % p).collect())
            .collect();
        rows.extend(drawn(&mut rng, p, (MANY - 2) * c));
        let (g, [(on, _), (off, _)]) = both(&field, &text_of(&rows));
        check_rows(
            &format!("a prefix of one row's span over {p}"),
            &field,
            p,
            &g,
            &on,
        );
        if !same(&on, &off) {
            failures.push(format!(
                "a prefix of one row's span over {p}: other rows than without"
            ));
        }

        let basis = drawn(&mut rng, p, c - 3);
        let rows = combinations(&mut rng, p, MANY * c, &basis);
        let (g, [(on, _), (off, _)]) = both(&field, &text_of(&rows));
        check_rows(
            &format!("rows short of the span over {p}"),
            &field,
            p,
            &g,
            &on,
        );
        if !same(&on, &off) {
            failures.push(format!(
                "rows short of the span over {p}: other rows than without"
            ));
        }

        let (g, [(on, son), (off, soff)]) = both(&field, &text_of(&drawn(&mut rng, p, FEW * c)));
        check_rows(&format!("few rows over {p}"), &field, p, &g, &on);
        if !same(&on, &off) || son != soff {
            failures.push(format!(
                "few rows over {p}: other rows or entries than without, {son} against {soff}"
            ));
        }
    }

    let pair = Gf31Pair::primes(P31, Q31);
    let one = pair.coef(1);
    let (_, [(on, _), (off, _)]) = both(&pair, &text_of(&drawn(&mut rng, P, MANY * c)));
    let rows = nonzero(&on);
    if rows.len() != c || !rows.iter().all(|(m, k)| m.len() == 1 && k[0] == one) {
        failures.push("many spanning rows over a pair of primes: no identity".to_string());
    }
    if rows != nonzero(&off) {
        failures
            .push("many spanning rows over a pair of primes: other rows than without".to_string());
    }

    // The prefix's sparsest row at x^3 leads with 0 at one lane, and a
    // sparser row past the prefix leads there too.
    let mut rows = drawn(&mut rng, P, MANY * c);
    let mut zero_lane = vec![0; c];
    (zero_lane[0], zero_lane[c - 1]) = (1, P31);
    rows[0] = zero_lane;
    let mut alone = vec![0; c];
    alone[c - 1] = 1;
    rows[FULL_RANK_PREFIX * c] = alone;
    let (_, [(on, _), (off, _)]) = both(&pair, &text_of(&rows));
    if !same(&on, &off) || nonzero(&on).len() != c {
        failures.push("a lead zero at one lane in the prefix: other rows".to_string());
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn a_replay_of_full_rank() {
    let c = monomials().len();
    let mut rng = Rng::new(0xf12);
    let mut failures = Vec::new();
    let spanning = text_of(&drawn(&mut rng, P, MANY * c));
    if !agrees(
        "many spanning rows",
        &Gf31::prime(P31),
        &Gf31::prime(P),
        &Grevlex,
        NAMES,
        &spanning,
    ) {
        failures
            .push("many spanning rows: the echelons over two primes chose other leads".to_string());
    }
    let basis = drawn(&mut rng, P, c - 3);
    let short = text_of(&combinations(&mut rng, P, MANY * c, &basis));
    for (case, text, fewer) in [
        ("many spanning rows", &spanning, true),
        ("rows short of the span", &short, false),
    ] {
        let field = Gf31::prime(P);
        let mut t = table(NAMES);
        let g = read(&field, &mut t, &Grevlex, NAMES, text);
        let e = echelon(&field, &mut t, &Grevlex, g.clone(), &mut budget())
            .unwrap_or_else(|h| panic!("{case}: the echelon halted: {h:?}"));
        let record = leads(&t, &e);
        let mut run = |on: bool| {
            FULL_RANK.set(on);
            let mut b = budget();
            let r = replay(&field, &mut t, &Grevlex, g.clone(), &record, &mut b);
            FULL_RANK.set(true);
            (
                r.unwrap_or_else(|h| panic!("{case}: the replay halted: {h:?}")),
                b.counts().0,
            )
        };
        let (on, son) = run(true);
        let (off, soff) = run(false);
        if !same(&on, &off) || !same(&on, &e) {
            failures.push(format!(
                "{case}: the replay's rows differ from the echelon's or the replay's without"
            ));
        }
        if fewer && son >= soff {
            failures.push(format!("{case}: {son} entries subtracted, {soff} without"));
        }
        if !fewer && son != soff {
            failures.push(format!("{case}: {son} entries subtracted, {soff} without"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
