//! unshared-rounds-eight-threads, the second sub-item's test code: on more than one thread a
//! signature round in packed rows over GF(2) reduces its runs' reductants in batches over the
//! call's crew, every early pivot's reduced row computed by levels at its first batch, the reducer
//! rows set later between the runs, and makes the rows, the zeros, and the order of the round on
//! one thread; a stop in a batch returns the stop
//! (`iterations/0195-unshared-rounds-eight-threads/plan.md`, _Test code_, sub-item 2, 4 and 5).
//! The oracle is the round's reduction on one thread. The rounds are
//! `signature_zero_tests::Round`'s random signature rounds over GF(2), of no family of the instance
//! corpus (`WORKFLOW.md`, step 5), each in milliseconds. Every test sets `PACK_FORCED` and
//! `BATCH_FORCED`, so that every signature round packs and batches on more than one thread.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::num::NonZeroUsize;

use crate::Stop;
use crate::budget::Budget;
use crate::field::Gf2;
use crate::gf2_packed_reduce_threads_batch_tests::{AFTER, BATCHES};
use crate::halt::Halt;
use crate::matrix::{Buffers, Reduction};
use crate::packed::{BATCH_FORCED, PACK_FORCED};
use crate::packed_reduction_tests::{Outcome, SHAPES, cases, outcome};
use crate::q_replays_threads_tests::COUNTS;
use crate::shared_tests::passed_after;
use crate::signature_zero_tests::Round;
use crate::symbolic_threads_crew_tests::on_threads;

/// `round` reduced on `b` from `bufs`, packed and in batches of `batch` rows: the reduction, or the
/// halt where the budget stops it.
fn reduced(
    round: &Round<Gf2>,
    batch: usize,
    bufs: &mut Buffers<Gf2>,
    b: &mut Budget,
) -> Result<Reduction<Gf2>, Halt> {
    PACK_FORCED.set(Some(true));
    BATCH_FORCED.set(Some(batch));
    let got = round.reduce_on(None, bufs, b);
    PACK_FORCED.set(None);
    BATCH_FORCED.set(None);
    got
}

/// Test 4, unshared-rounds-eight-threads.10 and .12: `Round::random` over GF(2), seeds 0 to 23, of
/// every shape of `packed_reduction_tests::SHAPES`, short and long elements, each count of rows of
/// `gf2_packed_reduce_threads_batch_tests::BATCHES`: on every count of `COUNTS` the outcome of
/// the round on one thread (`packed_reduction_tests::outcome`), the round packed; among the rounds a
/// reducer row set after the first reductant, a reducer row reduced as a reductant, and a reducer
/// row dropped for its signature, each present; on one thread no helper ran a part, and on more
/// than one some did.
#[test]
fn packed_rounds_in_batches() {
    let mut seen = [false; 3];
    let mut ran = 0;
    for seed in 0..24u64 {
        for &(elements, reducers, reductants, tail) in &SHAPES {
            for long in [false, true] {
                let round = Round::random(
                    Gf2::new(),
                    0xb610 + seed,
                    elements,
                    reducers,
                    reductants,
                    tail,
                    long,
                );
                for batch in BATCHES {
                    let case = format!("seed {seed}, {elements} elements, long {long}, {batch}");
                    let reduce = |n| {
                        let mut b = on_threads(n, false, None);
                        reduced(&round, batch, &mut Buffers::new(), &mut b)
                            .unwrap_or_else(|h| panic!("{case}, {n} threads: {h:?}"))
                    };
                    let one = reduce(1);
                    assert!(one.packed.is_some(), "{case}: the round packs");
                    assert_eq!(one.fanned, 0, "{case}: one thread ran a helper");
                    for (s, c) in seen.iter_mut().zip(cases(&one, round.matrix.given)) {
                        *s |= c;
                    }
                    let want: Outcome = outcome(&one);
                    for n in COUNTS {
                        let got = reduce(n);
                        assert_eq!(outcome(&got), want, "{case}, {n} threads");
                        ran += got.fanned;
                    }
                }
            }
        }
    }
    assert_eq!(seen, [true; 3], "the cases the rounds show");
    assert!(ran > 0, "no helper ran a part");
}

/// Test 5, unshared-rounds-eight-threads.6 and .10: a round of many reductants over GF(2), long
/// elements, reduced in batches of 3 rows on eight threads, under a budget whose deadline has passed
/// and which checks after each count of units of `AFTER` that the round on one thread spends more
/// than: `Halt::Stop(Stop::Deadline)`; and the same buffers then reduce the round on eight threads
/// under a budget of no bound to the outcome of the round on one thread.
#[test]
fn a_stop_in_a_packed_batch() {
    let round = Round::random(Gf2::new(), 0xb690, 20, 48, 96, 12, true);
    let mut one = on_threads(1, false, None);
    let before = one.spent();
    let want = outcome(
        &reduced(&round, 3, &mut Buffers::new(), &mut one)
            .unwrap_or_else(|h| panic!("an unbounded budget: {h:?}")),
    );
    let spends = one.spent() - before;
    let mut stopped = 0;
    for after in AFTER.into_iter().filter(|&a| a < spends) {
        let mut bufs = Buffers::new();
        let mut b = passed_after(after);
        b.set_threads(NonZeroUsize::new(8).expect("eight threads"));
        let got = reduced(&round, 3, &mut bufs, &mut b);
        assert!(
            matches!(got, Err(Halt::Stop(Stop::Deadline))),
            "after {after} units: {made:?}",
            made = got.map(|r| r.made.len())
        );
        let again = reduced(&round, 3, &mut bufs, &mut on_threads(8, false, None))
            .unwrap_or_else(|h| panic!("after {after} units, again: {h:?}"));
        assert_eq!(outcome(&again), want, "after {after} units, again");
        stopped += 1;
    }
    assert!(stopped >= 4, "the round spends {spends} units");
}
