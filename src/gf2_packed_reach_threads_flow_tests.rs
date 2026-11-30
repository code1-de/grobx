//! gf2-packed-reach-threads, the first sub-item's test code: the early pivots' reduced rows that a
//! round in packed rows computes by the flow over the call's crew, each job waiting for the reduced
//! rows its pivots' tails need, a row reduced in an accumulator of a job's own by the round's tables
//! after it, a stop in the flow, and a flow that finds no reduced row missing
//! (`iterations/0208-gf2-packed-reach-threads/plan.md`, _Test code_, sub-item 1, 1 to 5). The
//! oracle is the pivot rows reduced in dense bits by decreasing column
//! (`gf2_packed_reduce_threads_levels_tests::oracle`). The matrices are
//! `packed_reduction_tests::Plain`'s, of no family of the instance corpus (`WORKFLOW.md`, step 5),
//! each in milliseconds.

use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;

use crate::Stop;
use crate::budget::Units;
use crate::gf2_packed_reduce_threads_levels_tests::{
    AFTER, matrices, on, oracle, packed, reached, spent, to_reduce,
};
use crate::id::MonoId;
use crate::packed::BATCH_FORCED;
use crate::packed_reduction_tests::Plain;
use crate::q_replays_threads_tests::COUNTS;
use crate::shared_tests::passed_after;

/// Test 1, gf2-packed-reach-threads.1, .2, .4 to .6, .8, and .11: `Rows::reach_flow` of every
/// matrix of `matrices`, on one thread without a crew and on every count of `COUNTS` with the
/// budget's crew, with `BATCH_FORCED` off, at 1, and at 4: each A column the oracle's reduced row,
/// and each K column none; with `BATCH_FORCED` on, a helper ran a part of some matrix's flow.
#[test]
fn the_flow_gives_the_reduced_rows() {
    let mut ran = 0;
    for (name, m) in matrices() {
        let want = oracle(&m);
        for n in std::iter::once(1).chain(COUNTS) {
            for forced in [None, Some(1), Some(4)] {
                BATCH_FORCED.set(forced);
                let mut rows = packed(&m);
                let got = reached(&m, &mut rows, &mut on(n));
                BATCH_FORCED.set(None);
                assert_eq!(got, want, "{name}, {n} threads, forced {forced:?}");
                if forced.is_some() {
                    ran += rows.jobs();
                }
            }
        }
    }
    assert!(ran > 0, "no helper ran a part of the flow");
}

/// Test 2, gf2-packed-reach-threads.1, .3, and .10: chains (`Plain::chain`) of 120 and 400 early
/// pivots, each early pivot's reduced row needing the next one's, on 8 threads and on 64, more
/// than the machine's CPUs, with `BATCH_FORCED` at 1 and at 2, so that every job waits for the
/// rows another computes: each A column the oracle's reduced row.
#[test]
fn chains_wait_for_each_row() {
    for (early, seed) in [(120, 0xb210), (400, 0xb220)] {
        let m = Plain::chain(seed, early, 70, 24);
        let want = oracle(&m);
        for n in [8, 64] {
            for forced in [1, 2] {
                BATCH_FORCED.set(Some(forced));
                let got = reached(&m, &mut packed(&m), &mut on(n));
                BATCH_FORCED.set(None);
                assert_eq!(
                    got, want,
                    "a chain of {early}, {n} threads, chunks of {forced}"
                );
            }
        }
    }
}

/// Test 3, gf2-packed-reach-threads.4 to .6 and .9: after `reach_flow` on eight threads, each row
/// to reduce of every matrix of `matrices`, in the round's order, reduced in a fresh accumulator by
/// the round's tables with a `Units` spend and its columns read off gives the columns
/// `Rows::reduce` gives of it at the same point of the round, each row kept where it is not zero;
/// the `Units` count as packed rows the entries and words the budget counts over `Rows::reduce`.
#[test]
fn a_job_reduces_after_the_flow() {
    for (name, m) in matrices() {
        let matrix = &m.matrix;
        let mut b = on(8);
        let mut rows = packed(&m);
        BATCH_FORCED.set(Some(1));
        reached(&m, &mut rows, &mut b);
        BATCH_FORCED.set(None);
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
            if !own.is_empty() {
                rows.keep(&own);
            }
        }
    }
}

/// Test 4, gf2-packed-reach-threads.9 and .10: `reach_flow` of a matrix of many early pivots under
/// a budget whose deadline has passed and which checks after each count of `AFTER` units, on one
/// thread and on eight, chunks of one pivot (`BATCH_FORCED`): `Stop::Deadline`, where the units the
/// whole flow spends on one thread pass the count; and on eight threads the budget's crew, every
/// helper having left its waits, then computes the same matrix's reduced rows on a budget of no
/// bound, the oracle's.
#[test]
fn a_stop_in_the_flow() {
    let m = Plain::new(0xb230, 180, 130, 24, 4);
    let matrix = &m.matrix;
    let mut whole = on(1);
    let before = whole.spent();
    reached(&m, &mut packed(&m), &mut whole);
    let spends = whole.spent() - before;
    assert!(
        spends > AFTER[AFTER.len() - 1],
        "the flow spends {spends} units"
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

/// Test 5, gf2-packed-reach-threads.2 and .8: every matrix of `matrices` whose first half of rows
/// to reduce the round reduces on the call's thread, its walks computing some reduced rows, before
/// `reach_flow` on eight threads with chunks of one pivot: each A column the oracle's reduced row;
/// and a second `reach_flow`, which finds no reduced row missing, leaves every reduced row and the
/// helpers' parts as they were.
#[test]
fn a_flow_after_the_walks() {
    for (name, m) in matrices() {
        let matrix = &m.matrix;
        let want = oracle(&m);
        let mut b = on(8);
        let mut rows = packed(&m);
        let order = to_reduce(&m);
        for &r in &order[..order.len() / 2] {
            let mut own: Vec<MonoId> = Vec::new();
            rows.reduce(matrix.row(r), |q| matrix.row(q), &mut own, &mut b)
                .expect("an unbounded budget");
            if !own.is_empty() {
                rows.keep(&own);
            }
        }
        BATCH_FORCED.set(Some(1));
        let got = reached(&m, &mut rows, &mut b);
        assert_eq!(got, want, "{name}: after the walks");
        let jobs = rows.jobs();
        let again = reached(&m, &mut rows, &mut b);
        BATCH_FORCED.set(None);
        assert_eq!(again, want, "{name}: a second flow");
        assert_eq!(rows.jobs(), jobs, "{name}: a second flow runs no task");
    }
}
