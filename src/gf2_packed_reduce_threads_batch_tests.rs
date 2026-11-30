//! gf2-packed-reduce-threads, the second sub-item's test code: on more than one thread a plain
//! round in packed rows reduces its rows in batches over the call's crew, finished in order on the
//! call's thread with the sketch at each row's turn, and makes the rows, the zeros, and the draws
//! of the round on one thread; a stop in a batch returns the stop
//! (`iterations/0193-gf2-packed-reduce-threads/plan.md`, _Test code_, sub-item 2, 5 and 6). The
//! oracle is the round's reduction on one thread. The matrices are
//! `packed_reduction_tests::Plain`'s, of no family of the instance corpus (`WORKFLOW.md`, step 5),
//! each in milliseconds. Every test sets `PACK_FORCED`, `SKETCH_FORCED`, and `BATCH_FORCED`, so
//! that every round packs, takes the sketches, and batches on more than one thread.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::num::NonZeroUsize;

use crate::Stop;
use crate::budget::Budget;
use crate::field::Gf2;
use crate::halt::Halt;
use crate::id::RowId;
use crate::matrix::{Buffers, Combine, ECHELON_FORCED, Reduction, SKETCH_FORCED, STREAK};
use crate::packed::{BATCH_FORCED, PACK_FORCED};
use crate::packed_reduction_tests::{K, Outcome, Plain, outcome};
use crate::q_replays_threads_tests::COUNTS;
use crate::shared_tests::passed_after;
use crate::sketch;
use crate::symbolic_threads_crew_tests::on_threads;

/// The rows a batch holds under `BATCH_FORCED` in tests 5 and 6: one, a few, and
/// `PACKED_BATCH`'s 64, more than a round of `matrices` reduces.
/// `unshared_rounds_eight_threads_packed_tests.rs` takes it too.
pub(crate) const BATCHES: [usize; 3] = [1, 3, 64];

/// The matrices of test 5, each with its name: `Plain`'s of each K of `K`, seeds 0 to 3, sparse
/// and dense tails, 30 + 9·seed early pivots and 40 + 8·seed rows to reduce, so that the rounds of
/// few K columns reduce runs of rows to zero and draw their sketches.
fn matrices() -> Vec<(String, Plain)> {
    let mut out = Vec::new();
    for (i, &k) in K.iter().enumerate() {
        for seed in 0..4u64 {
            for density in [1, 4] {
                out.push((
                    format!("k {k}, seed {seed}, density {density}"),
                    Plain::new(
                        0xab10 + 16 * i as u64 + seed,
                        30 + 9 * seed as usize,
                        k,
                        40 + 8 * seed as usize,
                        density,
                    ),
                ));
            }
        }
    }
    out
}

/// What test 5 compares of a reduction: its outcome, its rows ruled zero, and its sketches' draws.
type Compared = (Outcome, Vec<RowId>, Option<u32>);

/// `m`'s round reduced with the draws of a `Combine` of seed `seed`, full where `full` holds, on
/// `b`, with the round packed, the sketches taken, the echelon's cap at `cap`, and batches of
/// `batch` rows: what test 5 compares, and the parts the round's helpers ran.
fn reduced(
    m: &Plain,
    (seed, full, cap, batch): (u64, bool, Option<usize>, usize),
    b: &mut Budget,
) -> (Compared, u64) {
    PACK_FORCED.set(Some(true));
    SKETCH_FORCED.set(Some(true));
    ECHELON_FORCED.set(cap);
    BATCH_FORCED.set(Some(batch));
    let mut combine = Combine::new(seed);
    let got = m.reduce_drawn(full, Some(&mut combine), b, &mut Buffers::new());
    PACK_FORCED.set(None);
    SKETCH_FORCED.set(None);
    ECHELON_FORCED.set(None);
    BATCH_FORCED.set(None);
    let reduction: Reduction<Gf2> = got.unwrap_or_else(|h| panic!("an unbounded budget: {h:?}"));
    let compared = (
        outcome(&reduction),
        reduction.zero.clone(),
        reduction.sketches,
    );
    (compared, reduction.fanned)
}

/// Test 5, gf2-packed-reduce-threads.1, .7, .8, .18: every matrix of `matrices`, seeds 1 and 2 of
/// the draws, full and not full, the echelon's cap at 1 and at `SKETCH_ECHELON`, each count of rows
/// of `BATCHES`: on every count of `COUNTS` the made rows entry for entry, the pivots, the
/// reductions, the zeros, the rows ruled zero, and the sketches' draws of the round on one thread;
/// a round drew its sketch, and on more than one thread a helper ran a part. The same on rounds
/// of many made rows with the echelon's cap at `sketch::BITS`.
#[test]
fn a_round_in_batches() {
    let (mut ran, mut drawn) = (0, 0);
    for (name, m) in matrices() {
        for seed in 1..=2 {
            for full in [false, true] {
                for cap in [Some(1), None] {
                    for batch in BATCHES {
                        let how = (seed, full, cap, batch);
                        let case = format!("{name}, {how:?}");
                        let (one, none) = reduced(&m, how, &mut on_threads(1, false, None));
                        assert_eq!(none, 0, "{case}: one thread ran a helper");
                        drawn += usize::from(one.2.is_some_and(|d| d > 0));
                        for n in COUNTS {
                            let (got, parts) = reduced(&m, how, &mut on_threads(n, false, None));
                            assert_eq!(got, one, "{case}, {n} threads");
                            ran += parts;
                        }
                    }
                }
            }
        }
    }
    assert!(drawn > 0, "no round drew its sketch");
    assert!(ran > 0, "no helper ran a part");

    // The cap at `sketch::BITS`: a nearly full echelon rules rows zero that
    // are not, so that a row the sketch ruled at a cut passes at its turn,
    // after a draw in between, and is reduced on the call's thread (.8).
    let cap = Some(sketch::BITS as usize);
    for seed in 0..4u64 {
        let m = Plain::repeated(0xab90 + seed, 60, 300, 400, 4, STREAK);
        for batch in BATCHES {
            let how = (seed, false, cap, batch);
            let case = format!("repeated rows, {how:?}");
            let (one, _) = reduced(&m, how, &mut on_threads(1, false, None));
            assert!(one.2.is_some_and(|d| d > 1), "{case}: no second draw");
            for n in COUNTS {
                let (got, _) = reduced(&m, how, &mut on_threads(n, false, None));
                assert_eq!(got, one, "{case}, {n} threads");
            }
        }
    }
}

/// The units after which test 6's budgets check their passed deadline.
/// `unshared_rounds_eight_threads_sparse_tests.rs` and
/// `unshared_rounds_eight_threads_packed_tests.rs` take them too.
pub(crate) const AFTER: [u64; 6] = [1, 16, 256, 1024, 4096, 16384];

/// Test 6, gf2-packed-reduce-threads.11: a round of many rows reduced in batches of 3 rows on eight
/// threads, under a budget whose deadline has passed and which checks after each count of units
/// of `AFTER`: `Halt::Stop(Stop::Deadline)`, where the round on one thread spends more units than
/// the count; and the same buffers then reduce the round on eight threads under a budget of no
/// bound to what the round on one thread makes.
#[test]
fn a_stop_in_a_batch() {
    let m = Plain::new(0xab90, 60, 130, 96, 4);
    let how = (1, true, None, 3);
    let mut one = on_threads(1, false, None);
    let before = one.spent();
    let (want, _) = reduced(&m, how, &mut one);
    let spends = one.spent() - before;
    assert!(
        spends > AFTER[AFTER.len() - 1],
        "the round spends {spends} units"
    );
    for after in AFTER {
        let mut bufs = Buffers::new();
        let mut b = passed_after(after);
        b.set_threads(NonZeroUsize::new(8).expect("eight threads"));
        PACK_FORCED.set(Some(true));
        SKETCH_FORCED.set(Some(true));
        BATCH_FORCED.set(Some(3));
        let mut combine = Combine::new(1);
        let got = m.reduce_drawn(true, Some(&mut combine), &mut b, &mut bufs);
        assert!(
            matches!(got, Err(Halt::Stop(Stop::Deadline))),
            "after {after} units: {made:?}",
            made = got.map(|r| r.made.len())
        );
        let mut combine = Combine::new(1);
        let again = m
            .reduce_drawn(
                true,
                Some(&mut combine),
                &mut on_threads(8, false, None),
                &mut bufs,
            )
            .unwrap_or_else(|h| panic!("after {after} units, again: {h:?}"));
        PACK_FORCED.set(None);
        SKETCH_FORCED.set(None);
        BATCH_FORCED.set(None);
        assert_eq!(
            (outcome(&again), again.zero.clone(), again.sketches),
            want,
            "after {after} units, again"
        );
    }
}
