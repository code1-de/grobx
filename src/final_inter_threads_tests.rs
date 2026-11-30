//! final-inter-threads, the item's test code: on more than one thread the last inter-reduction
//! runs its bands in batches of band jobs over the call's crew, and an inter-reduction and a call
//! return what they return on one thread, with the call's bounds kept
//! (`iterations/0226-final-inter-threads/plan.md`, _Test code_, 1 to 6). The oracle is the
//! inter-reduction and the call on one thread: each given row's result is unique, and the reduced
//! Gröbner basis is. The matrices are those of `back_substitution_tests::inter_matrix` over
//! `band_tests::Random`'s bases and over bases whose leads are every monomial of one degree
//! (`antichain`), and the systems `systems::dense` and `reduce_threads_tests::edge`, of no family
//! of the instance corpus (`WORKFLOW.md`, step 5), each reduced or computed in milliseconds. Every test but test 6's last part sets `BACK_FORCED`, so that every last
//! inter-reduction that may spread does.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use crate::back_substitution_tests::inter_matrix;
use crate::band_tests::Random;
use crate::budget::{Budget, STOP_SKIPS, Site};
use crate::cofactors::NoCofactors;
use crate::field::{BAND, Field, Gf31};
use crate::halt::Halt;
use crate::id::{MonoId, RowId};
use crate::matrix::{self, BACK_FORCED, BACK_ROWS, Buffers, Inter, Matrix};
use crate::module::Rank1;
use crate::monomial::Dense16;
use crate::order::Grevlex;
use crate::poly::{Basis, Poly};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{edge, params, report_of};
use crate::report_tests::lines;
use crate::shared_round_setup_tests::BANDLESS;
use crate::shared_tests::{COMBINING, GF31_PRIMES, budget};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::{Rng, dense};
use crate::unshared_reduce_threads_tests::banded_path;
use crate::{CheckerMode, Stop, groebner};

/// A given row's result: its row, columns, and coefficients.
type Given = (RowId, Vec<MonoId>, Vec<u32>);

/// The inter-reduction of `matrix` over `m`'s basis by `matrix::inter_reduce`, no cofactors,
/// `spread` on, on the budget `b` from `bufs`.
fn inter_on(
    m: &Random,
    matrix: &Matrix,
    b: &mut Budget,
    bufs: &mut Buffers<Gf31>,
) -> Result<Inter<Gf31>, Halt> {
    matrix::inter_reduce::<Gf31, Dense16, Rank1, NoCofactors>(
        &m.field,
        &m.basis,
        matrix,
        &mut NoCofactors,
        b,
        bufs,
        true,
    )
}

/// Every given row's result of `inter`, by row.
fn by_row(inter: &Inter<Gf31>) -> Vec<Given> {
    let mut out: Vec<Given> = inter
        .made
        .iter()
        .map(|r| (r.row, r.cols.clone(), r.coefs.clone()))
        .collect();
    out.sort_by_key(|r| r.0);
    out
}

/// The given rows of `matrix` whose tails hold a pivot's column, the rows that need reduction.
fn needing(matrix: &Matrix) -> usize {
    let mut lead = vec![false; matrix.columns()];
    for q in (0..matrix.rows.len()).map(RowId::at) {
        lead[matrix.row(q).lead().index()] = true;
    }
    (0..matrix.given)
        .map(RowId::at)
        .filter(|&r| {
            matrix
                .row(r)
                .tail()
                .to_wide()
                .iter()
                .any(|c| lead[c.index()])
        })
        .count()
}

/// The random basis of test 1 over p under seed, and its inter-reduction's matrix: a basis of 6 to
/// 69 elements of 8, 30, or 80 terms, dense where its terms are many and wide where they are few.
fn case(p: u64, seed: u64) -> (String, Random, Matrix) {
    let shape = (6 + (seed % 64) as usize, 0, 0);
    let terms = [8, 30, 80][(seed % 3) as usize];
    let mut m = Random::new(p, 0x0226_1000 + seed, shape, (terms, 6));
    let matrix = inter_matrix(&mut m);
    (format!("p {p}, seed {seed}"), m, matrix)
}

/// The degree of the leads of `antichain`'s bases: 84 monomials in 4 variables.
const LEAD_DEGREE: u32 = 6;

/// The exponent vectors of 4 variables of total degree `d`.
fn of_degree(d: u32) -> Vec<[u32; 4]> {
    let mut out = Vec::new();
    for a in 0..=d {
        for b in 0..=d - a {
            for c in 0..=d - a - b {
                out.push([a, b, c, d - a - b - c]);
            }
        }
    }
    out
}

/// A basis of test 1 and test 5 over p under seed whose inter-reduction holds many rows that need
/// reduction, and its inter-reduction's matrix: an element for every monomial of degree
/// `LEAD_DEGREE` in 4 variables, which leads it with coefficient 1, its tail 1 to 6 of the
/// monomials of that degree below its lead and 2 of lower degree, each coefficient drawn at
/// random. No lead divides another, and every element but the least holds another's lead in its
/// tail, whose reduction runs down the leads below its own, so that the counts choose the dense
/// scan and the bands follow each other in batches. `case`'s bases hold too few such rows.
fn antichain(p: u64, seed: u64) -> (String, Random, Matrix) {
    let mut m = Random::new(p, 0x0226_2000 + seed, (1, 0, 0), (2, 1));
    let mut rng = Rng::new(0x0226_2100 ^ seed ^ p.rotate_left(17));
    let table = &mut m.table;
    let mut intern = |e: &[u32; 4]| {
        table
            .intern(e, &mut Budget::unbounded())
            .expect("a table of 4 variables holds every monomial of degree 6")
    };
    let mut leads: Vec<MonoId> = of_degree(LEAD_DEGREE).iter().map(&mut intern).collect();
    let lower: Vec<MonoId> = (1..LEAD_DEGREE)
        .flat_map(of_degree)
        .map(|e| intern(&e))
        .collect();
    leads.sort_by(|&a, &b| m.table.cmp(&Grevlex, a, b));
    let coef = |rng: &mut Rng| m.field.coef(1 + rng.below(p - 1));
    let mut basis: Basis<Gf31, Rank1> = Basis::new();
    for (k, &lead) in leads.iter().enumerate() {
        let mut terms = vec![(lead, m.field.coef(1))];
        if k > 0 {
            for _ in 0..=rng.below(6) {
                let below = leads[rng.below(k as u64) as usize];
                terms.push((below, coef(&mut rng)));
            }
        }
        for _ in 0..2 {
            let low = lower[rng.below(lower.len() as u64) as usize];
            terms.push((low, coef(&mut rng)));
        }
        let g = Poly::from_terms(&mut terms, &m.field, &m.table, &Grevlex, ());
        basis
            .push_min(&m.table, g, &mut Budget::unbounded())
            .expect("a budget without bounds never stops");
    }
    m.basis = basis;
    let matrix = inter_matrix(&mut m);
    (format!("antichain over {p}, seed {seed}"), m, matrix)
}

/// Test 1, final-inter-threads.1, .2, and .5: the matrices of `case` over each of `GF31_PRIMES`,
/// seeds 0 to 59, and of `antichain`, seeds 0 to 3, reduced by `matrix::inter_reduce` with
/// `spread` on budgets of the thread counts of `COUNTS` with a crew and on a budget of one thread: the
/// same
/// rows, entry for entry; on one thread no job on a helper; over every case some inter-reduction
/// on more than one thread ran a job on a helper, and some ran two jobs or more a helper on its
/// helpers, more than one batch.
#[test]
fn inter_reductions_on_threads() {
    BACK_FORCED.set(true);
    let (mut spread, mut batches) = (0, 0);
    for p in GF31_PRIMES {
        let cases = (0..60)
            .map(|seed| case(p, seed))
            .chain((0..4).map(|seed| antichain(p, seed)));
        for (name, m, matrix) in cases {
            let one = inter_on(&m, &matrix, &mut budget(), &mut Buffers::new())
                .unwrap_or_else(|h| panic!("{name}: {h:?}"));
            assert_eq!(one.fanned, 0, "{name}: a job on a helper on one thread");
            for n in COUNTS {
                let got = inter_on(
                    &m,
                    &matrix,
                    &mut on_threads(n, false, None),
                    &mut Buffers::new(),
                )
                .unwrap_or_else(|h| panic!("{name}, {n} threads: {h:?}"));
                assert_eq!(by_row(&got), by_row(&one), "{name}, {n} threads");
                if got.fanned > 0 {
                    spread += 1;
                }
                let helpers = u64::try_from(n - 1).expect("a thread count fits a u64");
                if got.fanned >= 2 * helpers {
                    batches += 1;
                }
            }
        }
    }
    assert!(spread > 0, "no inter-reduction ran a job on a helper");
    assert!(
        batches > 0,
        "no inter-reduction on threads ran more than one batch"
    );
    BACK_FORCED.set(false);
}

/// Test 2, final-inter-threads.2 and .5: matrices of `case` whose rows that need reduction number
/// 1, 2, 3, 5, and 9, the first such seed over 65521 for each, on 8 threads with `spread`: one
/// thread's rows; no job on a helper where the rows that need reduction make fewer than two groups
/// of two rows or more, fewer than `BAND` + 2 rows. A matrix whose given rows all stand reduced is
/// test 4's input already a Gröbner basis.
#[test]
fn few_rows_to_reduce() {
    BACK_FORCED.set(true);
    for want in [1, 2, 3, 5, 9] {
        let (name, m, matrix) = (0..10_000)
            .map(|seed| case(65521, seed))
            .find(|(_, _, matrix)| needing(matrix) == want)
            .unwrap_or_else(|| panic!("no matrix of {want} rows that need reduction"));
        let one = inter_on(&m, &matrix, &mut budget(), &mut Buffers::new())
            .unwrap_or_else(|h| panic!("{name}: {h:?}"));
        let got = inter_on(
            &m,
            &matrix,
            &mut on_threads(8, false, None),
            &mut Buffers::new(),
        )
        .unwrap_or_else(|h| panic!("{name}, 8 threads: {h:?}"));
        assert_eq!(
            by_row(&got),
            by_row(&one),
            "{name}: {want} rows that need reduction"
        );
        if want < BAND + 2 {
            assert_eq!(got.fanned, 0, "{name}: {want} rows that need reduction");
        }
    }
    BACK_FORCED.set(false);
}

/// The `fanned` fields of a report's `inter` lines, None for an `inter` line without one.
fn inter_fanned(report: &str) -> Vec<Option<u64>> {
    lines(report)
        .into_iter()
        .filter(|l| l.kind == "inter")
        .map(|l| l.get("fanned").map(|s| s.parse().expect("a count")))
        .collect()
}

/// Test 3, final-inter-threads.1, .6, and .7: `dense(6, 3, p, seed)` and `dense(5, 4, p, seed)`
/// over each of `COMBINING`, the seeds of `SEEDS`, signatures on and off, on the thread counts of
/// `COUNTS`:
/// the
/// basis of the call on one thread and its call report's path but for the fields of a banded
/// round that fans out (`unshared_reduce_threads_tests::banded_path`), the `inter` line whole; on
/// more than one thread every `inter` line names `fanned`, and some call's is past 0; on one thread
/// no `inter` line names it.
#[test]
fn calls_on_threads() {
    BACK_FORCED.set(true);
    let mut spread = 0;
    for p in COMBINING {
        for seed in SEEDS {
            for (name, text) in [
                (format!("dense(6, 3, {p}, {seed})"), dense(6, 3, p, seed)),
                (format!("dense(5, 4, {p}, {seed})"), dense(5, 4, p, seed)),
            ] {
                for signatures in [true, false] {
                    let name = format!("{name}, signatures {signatures}");
                    let one = groebner(&text, &params(count(1), seed, signatures));
                    let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
                    assert!(
                        inter_fanned(r1).iter().all(Option::is_none),
                        "{name}: fanned on an inter line on one thread"
                    );
                    for n in COUNTS {
                        let case = format!("{name}, {n} threads");
                        let got = groebner(&text, &params(count(n), seed, signatures));
                        assert_eq!(basis(&case, &got), b1, "{case}");
                        let r = report_of(&case, &got);
                        assert_eq!(banded_path(r), banded_path(r1), "{case}");
                        let fanned = inter_fanned(r);
                        assert!(
                            !fanned.is_empty() && fanned.iter().all(Option::is_some),
                            "{case}: an inter line without fanned"
                        );
                        if fanned.iter().any(|&f| f > Some(0)) {
                            spread += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(spread > 0, "no last inter-reduction spread");
    BACK_FORCED.set(false);
}

/// Test 4, final-inter-threads.1: the edge cases over 65521, 2^31 − 1, 2^61 − 1, 2, and ℚ on 2, 3,
/// and 8 threads, signatures on and off: the basis of the call on one thread.
#[test]
fn edge_cases_spread() {
    BACK_FORCED.set(true);
    for p in [65521, 2_147_483_647, BANDLESS, 2, 0] {
        for (name, text) in edge(p) {
            for signatures in [true, false] {
                let case = format!("{name} over {p}, signatures {signatures}");
                let one = basis(&case, &groebner(&text, &params(count(1), 1, signatures)));
                for n in COUNTS {
                    let got = basis(&case, &groebner(&text, &params(count(n), 1, signatures)));
                    assert_eq!(got, one, "{case}, {n} threads");
                }
            }
        }
    }
    BACK_FORCED.set(false);
}

/// The full checks at `Site::Inter` of `matrix`'s inter-reduction over `m` on 3 threads with every
/// check forced and no stop.
fn inter_checks(m: &Random, matrix: &Matrix) -> u64 {
    STOP_SKIPS.set(u64::MAX);
    let mut b = on_threads(3, false, Some(Site::Inter));
    let got = inter_on(m, matrix, &mut b, &mut Buffers::new());
    STOP_SKIPS.set(0);
    let err = got.err();
    assert!(err.is_none(), "an inter-reduction with no stop: {err:?}");
    b.checked_at(Site::Inter)
}

/// Test 5, final-inter-threads.8: on 3 threads, the first matrix of `case`, then of `antichain`,
/// over 65521 whose inter-reduction runs more than one batch: under a forced stop at `Site::Inter` past k of its
/// full checks there, k spread over all of them, and under a raised cancel read at a first full
/// check halfway through the units of the inter-reduction on one thread, `inter_reduce` returns
/// the stop; the next inter-reduction on the same buffers on a fresh budget returns one thread's
/// rows.
#[test]
fn stops_in_batches() {
    BACK_FORCED.set(true);
    let (name, m, matrix) = (0..200)
        .map(|seed| case(65521, seed))
        .chain((0..8).map(|seed| antichain(65521, seed)))
        .find(|(_, m, matrix)| {
            let got = inter_on(
                m,
                matrix,
                &mut on_threads(3, false, None),
                &mut Buffers::new(),
            );
            got.is_ok_and(|inter| inter.fanned >= 4)
        })
        .expect("a matrix whose inter-reduction runs more than one batch on 3 threads");
    let mut whole = budget();
    let one = by_row(
        &inter_on(&m, &matrix, &mut whole, &mut Buffers::new())
            .unwrap_or_else(|h| panic!("{name}: {h:?}")),
    );
    let checks = inter_checks(&m, &matrix);
    let mut bufs = Buffers::new();
    for k in (0..checks).step_by((checks / 8).max(1) as usize) {
        STOP_SKIPS.set(k);
        let got = inter_on(
            &m,
            &matrix,
            &mut on_threads(3, false, Some(Site::Inter)),
            &mut bufs,
        );
        STOP_SKIPS.set(0);
        assert!(
            matches!(got, Err(Halt::Stop(Stop::Deadline))),
            "{name}: a stop past {k} of {checks} checks returned {made:?}",
            made = got.map(|inter| inter.made.len())
        );
        let again = inter_on(&m, &matrix, &mut on_threads(3, false, None), &mut bufs)
            .unwrap_or_else(|h| panic!("{name}, after {k}: {h:?}"));
        assert_eq!(by_row(&again), one, "{name}: after a stop past {k}");
    }
    // A raised cancel is read at a full check, which a matrix of a few dozen rows reaches by
    // neither the ticks nor the units of a budget's default.
    let mut cancelled = on_threads(3, true, None);
    cancelled.set_work(whole.spent() / 2);
    let got = inter_on(&m, &matrix, &mut cancelled, &mut bufs);
    assert!(
        matches!(got, Err(Halt::Stop(Stop::Cancel))),
        "{name}: a raised cancel returned {made:?}",
        made = got.map(|inter| inter.made.len())
    );
    let again = inter_on(&m, &matrix, &mut on_threads(3, false, None), &mut bufs)
        .unwrap_or_else(|h| panic!("{name}, after the cancel: {h:?}"));
    assert_eq!(by_row(&again), one, "{name}: after the cancel");
    BACK_FORCED.set(false);
}

/// Test 6, final-inter-threads.4 and .6: `dense(3, 3, p, 1)` over 65521 and over ℚ with cofactors
/// and the exact checker on 8 threads: certified, the basis of the call on one thread, and every
/// `inter` line's `fanned` 0, as a reduction that tracks cofactors takes no bands. Then, without
/// `BACK_FORCED`, `dense(6, 3, 65521, 1)` on 8 threads: the basis of the call on one thread, and
/// every `inter` line of fewer given rows than `BACK_ROWS` names `fanned=0`.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn cofactors_and_the_bound() {
    BACK_FORCED.set(true);
    for p in [65521, 0] {
        let text = dense(3, 3, p, 1);
        let with = |n| {
            let mut params = params(count(n), 1, true);
            params.options.cofactors = true;
            params.options.checker = Some(CheckerMode::Exact);
            groebner(&text, &params)
        };
        let (a, b) = (with(1), with(8));
        let case = format!("cofactors over {p}");
        // `basis` panics on an error, so `b` is an outcome the exact checker certified.
        assert_eq!(basis(&case, &b), basis(&case, &a), "{case}");
        assert!(
            inter_fanned(report_of(&case, &b))
                .iter()
                .all(|&f| f == Some(0)),
            "{case}: an inter-reduction spread"
        );
    }
    BACK_FORCED.set(false);
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let got = groebner(&text, &params(count(8), 1, false));
    assert_eq!(basis("8 threads", &got), one);
    for l in lines(report_of("8 threads", &got))
        .iter()
        .filter(|l| l.kind == "inter")
    {
        let given: usize = l
            .get("given")
            .expect("an inter line's given")
            .parse()
            .expect("a count");
        if given < BACK_ROWS {
            assert_eq!(l.get("fanned"), Some("0"), "{l:?}");
        }
    }
}
