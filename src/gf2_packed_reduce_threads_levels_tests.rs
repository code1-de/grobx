//! gf2-packed-reduce-threads, the first sub-item's test code: the early pivots' reduced rows that a
//! round in packed rows computes over the call's crew, a row reduced in an accumulator of a job's
//! own by the round's tables, the packed rows' units a helper counts, and a stop in the reach
//! (`iterations/0193-gf2-packed-reduce-threads/plan.md`, _Test code_, sub-item 1, 1 to 4). The
//! reach was the levels, and is the flow since gf2-packed-reach-threads (`Rows::reach_flow`). The
//! oracles are the pivot rows reduced in dense bits by decreasing column, and the round's
//! reduction on one thread. The matrices are `packed_reduction_tests::Plain`'s, of no family of the
//! instance corpus (`WORKFLOW.md`, step 5), each in milliseconds.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::Stop;
use crate::budget::{Budget, Site, Spend, Spent, Units};
use crate::id::{MonoId, RowId};
use crate::packed::{BATCH_FORCED, Rows};
use crate::packed_reduction_tests::{K, Plain};
use crate::q_replays_threads_tests::COUNTS;
use crate::shared_tests::{budget, passed_after};
use crate::symbolic_threads_crew_tests::on_threads;

/// A matrix of the tests, with its name.
pub(crate) type Case = (String, Plain);

/// The matrices of tests 1 and 2: `Plain`'s of each K of `K`, seeds 0 to 5, sparse and dense
/// tails, 40 + 7·seed early pivots and 24 rows to reduce, as `packed_reduction_tests`' test 7
/// draws them; and a chain, 120 early pivots each of whose tails holds the column right of its
/// lead, so that each pivot needs the next. `gf2_packed_reach_threads_flow_tests.rs` takes it too.
pub(crate) fn matrices() -> Vec<Case> {
    let mut out = Vec::new();
    for (i, &k) in K.iter().enumerate() {
        for seed in 0..6u64 {
            for density in [1, 4] {
                out.push((
                    format!("k {k}, seed {seed}, density {density}"),
                    Plain::new(
                        0xa930 + 16 * i as u64 + seed,
                        40 + 7 * seed as usize,
                        k,
                        24,
                        density,
                    ),
                ));
            }
        }
    }
    out.push(("a chain".to_string(), Plain::chain(0xa9f0, 120, 70, 24)));
    out
}

/// Per column of `m`'s matrix, the row that leads it among the rows past the given ones, each of
/// which leads a column of its own: the early pivots as a round sets them before its first row.
pub(crate) fn pivots(m: &Plain) -> Vec<Option<RowId>> {
    let matrix = &m.matrix;
    let mut pivot = vec![None; matrix.columns()];
    for r in (matrix.given..matrix.rows.len()).map(RowId::at) {
        pivot[matrix.row(r).lead().index()] = Some(r);
    }
    pivot
}

/// The packed rows of `m`'s round as `pivots` sets them.
pub(crate) fn packed(m: &Plain) -> Rows {
    Rows::new(pivots(m).into_iter()).expect("no ceiling refuses a test's room")
}

/// The given rows of `m`, by decreasing leading column and, at one column, by decreasing row, the
/// order a round reduces them in (cyclic-gap.1).
pub(crate) fn to_reduce(m: &Plain) -> Vec<RowId> {
    let matrix = &m.matrix;
    let mut rows: Vec<RowId> = (0..matrix.given).map(RowId::at).collect();
    rows.sort_by_key(|&r| std::cmp::Reverse((matrix.row(r).lead(), r)));
    rows
}

/// The reduced row of each early pivot over the K columns, the columns no pivot leads, as words
/// of 64 K columns, K column 64w + b at bit b of word w: by decreasing column, the pivot row's
/// tail with each A column's reduced row added in place of its entry. None at a K column.
pub(crate) fn oracle(m: &Plain) -> Vec<Option<Vec<u64>>> {
    let pivot = pivots(m);
    let mut k_of = vec![0; pivot.len()];
    let mut k: usize = 0;
    for (c, p) in pivot.iter().enumerate() {
        if p.is_none() {
            k_of[c] = k;
            k += 1;
        }
    }
    let words = k.div_ceil(64);
    let mut out: Vec<Option<Vec<u64>>> = vec![None; pivot.len()];
    for c in (0..pivot.len()).rev() {
        let Some(q) = pivot[c] else {
            continue;
        };
        let mut bits = vec![0u64; words];
        for d in m.matrix.row(q).tail().to_wide() {
            let d = d.index();
            match pivot[d] {
                Some(_) => {
                    let reduced = out[d].as_ref().expect("a tail lies right of its lead");
                    for (a, &x) in bits.iter_mut().zip(reduced) {
                        *a ^= x;
                    }
                }
                None => bits[k_of[d] / 64] ^= 1 << (k_of[d] % 64),
            }
        }
        out[c] = Some(bits);
    }
    out
}

/// A budget of no bound on `n` threads.
pub(crate) fn on(n: usize) -> Budget {
    on_threads(n, false, None)
}

/// `rows`' reduced rows after `Rows::reach_flow` of `m` on `b`, over the call's crew where `b`
/// counts more than one thread, per column of the matrix.
pub(crate) fn reached(m: &Plain, rows: &mut Rows, b: &mut Budget) -> Vec<Option<Vec<u64>>> {
    let crew = (b.threads().get() > 1).then(|| b.crew().expect("a crew of the budget's threads"));
    let matrix = &m.matrix;
    rows.reach_flow(crew.as_deref(), &|q| matrix.row(q), b)
        .expect("an unbounded budget");
    (0..matrix.columns()).map(|c| rows.reduced(c)).collect()
}

/// Test 1, gf2-packed-reach-threads.1, .7, and .8: `Rows::reach_flow` of every matrix of
/// `matrices`, on one thread without a crew and on every count of `COUNTS` with the call's crew,
/// each with `BATCH_FORCED` off, where a listing of `REACH_CHUNK` pivots or fewer runs on the
/// call's thread, and on, where every listing of more than one pivot goes over the crew: each A
/// column the oracle's reduced row and each K column none; and with `BATCH_FORCED` on, a helper
/// ran a part of some matrix's reach.
#[test]
fn the_reach_gives_the_reduced_rows() {
    let mut ran = 0;
    for (name, m) in matrices() {
        let want = oracle(&m);
        for n in std::iter::once(1).chain(COUNTS) {
            for forced in [false, true] {
                BATCH_FORCED.set(forced.then_some(1));
                let mut rows = packed(&m);
                let got = reached(&m, &mut rows, &mut on(n));
                BATCH_FORCED.set(None);
                assert_eq!(got, want, "{name}, {n} threads, forced {forced}");
                if forced {
                    ran += rows.jobs();
                }
            }
        }
    }
    assert!(ran > 0, "no helper ran a part of the reach");
}

/// What a reduction spent on a budget: its entries subtracted and its row work.
pub(crate) fn spent(b: &Budget, before: (u64, u64)) -> (u64, u64) {
    (b.counts().0 - before.0, b.row_work() - before.1)
}

/// Test 2, gf2-packed-reduce-threads.12 and .13: after `reach_flow` on eight threads, each row to
/// reduce of every matrix of `matrices`, in the round's order, reduced in a fresh accumulator by
/// the round's tables with a `Units` spend and its columns read off gives the columns
/// `Rows::reduce` gives of it at the same point of the round, each row kept where it is not zero;
/// the `Units` count as packed rows the entries and words the budget counts over `Rows::reduce`,
/// and nothing else.
#[test]
fn a_job_reduces_as_the_round_does() {
    for (name, m) in matrices() {
        let matrix = &m.matrix;
        let mut b = on(8);
        let mut rows = packed(&m);
        reached(&m, &mut rows, &mut b);
        let abort = AtomicBool::new(false);
        for r in to_reduce(&m) {
            let case = format!("{name}, row {r}");
            let mut acc = rows.acc();
            let mut units = Units::new(&abort);
            rows.reduce_in(&mut acc, matrix.row(r), &mut units)
                .expect("no abort");
            let mut job = Vec::new();
            rows.read_off(&acc, &mut job)
                .expect("no ceiling refuses a test's room");
            acc.clear();
            let before = (b.counts().0, b.row_work());
            let mut own: Vec<MonoId> = Vec::new();
            rows.reduce(matrix.row(r), |q| matrix.row(q), &mut own, &mut b)
                .expect("an unbounded budget");
            assert_eq!(job, own, "{case}: the columns");
            let counted = units.spent();
            assert_eq!(
                (counted.packed, counted.words),
                spent(&b, before),
                "{case}: the units"
            );
            assert_eq!(
                (
                    counted.added,
                    counted.subtracted,
                    counted.rest,
                    counted.ticks
                ),
                (0, 0, 0, 0),
                "{case}: no other unit"
            );
            if !own.is_empty() {
                rows.keep(&own);
            }
        }
    }
}

/// Test 3, gf2-packed-reduce-threads.12: `Units::spend_packed` counts its entries and words as a
/// packed row's and nothing else; `Spent::spend` raises a budget's entries subtracted by the
/// entries and its row work by the words, as `Budget::spend_packed` does; and once the abort flag
/// is raised the spend returns `Stop::Cancel`.
#[test]
fn the_packed_units() {
    let abort = AtomicBool::new(false);
    let mut units = Units::new(&abort);
    for (entries, words) in [(0, 0), (1, 1), (17, 3), (4096, 64)] {
        units.spend_packed(entries, words).expect("no abort");
    }
    let counted = units.spent();
    assert_eq!(
        counted,
        Spent {
            packed: 4114,
            words: 68,
            ..Spent::default()
        }
    );
    let (mut by_spent, mut by_budget) = (budget(), budget());
    counted
        .spend(Site::Row, &mut by_spent)
        .expect("an unbounded budget");
    by_budget
        .spend_packed(4114, 68)
        .expect("an unbounded budget");
    assert_eq!(
        (by_spent.counts(), by_spent.row_work()),
        (by_budget.counts(), by_budget.row_work())
    );
    assert_eq!((by_spent.counts().0, by_spent.row_work()), (4114, 68));
    abort.store(true, Ordering::Relaxed);
    assert_eq!(units.spend_packed(1, 1), Err(Stop::Cancel));
}

/// The units after which test 4's budgets check their passed deadline.
pub(crate) const AFTER: [u64; 6] = [1, 16, 256, 4096, 16384, 65536];

/// Test 4, gf2-packed-reduce-threads.11: `reach_flow` of a matrix of many early pivots under a
/// budget whose deadline has passed and which checks after each count of units of `AFTER`, on one
/// thread and on eight, every listing over the crew (`BATCH_FORCED`): `Stop::Deadline`, where the
/// units the whole computation spends on one thread pass the count; and on eight threads the
/// budget's crew then computes the same matrix's reduced rows on a budget of no bound, the
/// oracle's.
#[test]
fn a_stop_in_the_reach() {
    let m = Plain::new(0xa9e0, 180, 130, 24, 4);
    let matrix = &m.matrix;
    let mut whole = on(1);
    let before = whole.spent();
    reached(&m, &mut packed(&m), &mut whole);
    let spends = whole.spent() - before;
    assert!(
        spends > AFTER[AFTER.len() - 1],
        "the reach spends {spends} units"
    );
    BATCH_FORCED.set(Some(1));
    for n in [1, 8] {
        for after in AFTER {
            let mut b = passed_after(after);
            b.set_threads(NonZeroUsize::new(n).expect("a count of 1 or more"));
            let crew = (n > 1).then(|| b.crew().expect("a crew of the budget's threads"));
            let mut rows = packed(&m);
            let got = rows.reach_flow(crew.as_deref(), &|q| matrix.row(q), &mut b);
            assert_eq!(got, Err(Stop::Deadline), "{n} threads, after {after} units");
            if let Some(crew) = crew {
                let mut free = on(8);
                let mut rows = packed(&m);
                rows.reach_flow(Some(&*crew), &|q| matrix.row(q), &mut free)
                    .expect("a budget of no bound");
                let got: Vec<Option<Vec<u64>>> =
                    (0..matrix.columns()).map(|c| rows.reduced(c)).collect();
                assert_eq!(got, oracle(&m), "after a stop at {after} units");
            }
        }
    }
    BATCH_FORCED.set(None);
}
