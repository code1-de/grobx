//! blocks-at-once-threads, sub-item 2's test code: a round's rows to reduce reduced in blocks at
//! once, each thread taking its blocks from the cursor and publishing its remainders on the board,
//! make the reduced row echelon form one thread makes, where the threads' blocks claim the same
//! columns, where every row lies in the span of the pivots, where one block holds every row, and
//! under a stop (`iterations/0224-blocks-at-once-threads/plan.md`, _Test code_, sub-item 2, 1 to
//! 5). The oracle is the full reduction on one thread: the reduced row echelon form is unique. The
//! matrices are `cyclic_gap_tests::Random`'s and `fanned_blocks_eight_threads_tests::matrices`, of
//! no family of the instance corpus (`WORKFLOW.md`, step 5), each reduced in milliseconds. Every
//! test sets `FANOUT_FORCED` and `AT_ONCE_FORCED`, so that every round whose blocks may fan out
//! takes blocks at once on more than one thread.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use crate::Stop;
use crate::budget::Budget;
use crate::cyclic_gap_tests::{Random, Shape, short};
use crate::fanned_blocks_eight_threads_tests::matrices;
use crate::fanout::FANOUT_FORCED;
use crate::halt::Halt;
use crate::id::RowSource;
use crate::matrix::{AT_ONCE_FORCED, AT_ONCE_ROWS, Combine};
use crate::q_replays_threads_tests::COUNTS;
use crate::shared_tests::{COMBINING, budget, passed, rows};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::unshared_reduce_threads_tests::{pivoted, reduced};

/// Sets both switches of the tests. `blocks_at_once_threads_tests.rs` takes it too.
pub(crate) fn forced(on: bool) {
    FANOUT_FORCED.set(on);
    AT_ONCE_FORCED.set(on);
}

/// The short shape of test 1 under `seed`, of about `pairs` given rows, whose rows take no bands.
fn brief(seed: u64, pairs: usize) -> Shape {
    short(30 + (seed % 10) as usize, pairs, 4, 20)
}

/// The cases of test 1 over p under seed, each with its name: `matrices`' three, whose rows take
/// bands, and two of short rows, of 300 and 500 given rows.
fn cases(p: u64, seed: u64) -> Vec<(String, Random)> {
    let mut out = matrices(p, seed);
    for pairs in [300, 500] {
        out.push((
            format!("short rows, {pairs} pairs, p {p}, seed {seed}"),
            Random::new(p, 0x0224_1000 + seed, &brief(seed, pairs)),
        ));
    }
    out
}

/// Test 1, blocks-at-once-threads.1, .2, .5, .6, and .9: each case of `cases` over each of
/// `COMBINING`, seeds 1 to 4, reduced full by `matrix::reduce` with a `Combine` of the same seed on
/// budgets of the thread counts of `COUNTS` with a crew and on a budget of one thread: the same made
/// rows,
/// entry for entry, after the back-substitution, sorted by their leads, and the same columns with
/// a pivot; on each count of more than one thread some helper took a block, in one matrix at
/// least. The cursor hands a block to whichever thread asks first, so a helper that starts after
/// the call's thread has taken a small round's every row takes none (log 0224-3, attempt b).
#[test]
fn reductions_at_once() {
    forced(true);
    let mut seen = 0;
    // Per count of `COUNTS`, the matrices in which some helper took a block.
    let mut helped = [0; COUNTS.len()];
    for p in COMBINING {
        for seed in 1..=4 {
            for (name, m) in cases(p, seed) {
                let (one, _) = reduced(&m, 0x0224_1100 ^ seed, &mut budget());
                for (t, n) in COUNTS.into_iter().enumerate() {
                    let case = format!("{name}, {n} threads");
                    let (got, _) = reduced(&m, 0x0224_1100 ^ seed, &mut on_threads(n, false, None));
                    assert_eq!(rows(&got), rows(&one), "{case}: the made rows");
                    assert_eq!(pivoted(&got), pivoted(&one), "{case}: the pivots");
                    if got.fanned > 0 {
                        helped[t] += 1;
                    }
                }
                seen += 1;
            }
        }
    }
    assert_eq!(seen, 40, "{seen} matrices");
    for (n, helped) in COUNTS.into_iter().zip(helped) {
        assert!(
            helped > 0,
            "{n} threads: no helper took a block in {seen} matrices"
        );
    }
    forced(false);
}

/// Test 2, blocks-at-once-threads.2: a matrix whose rows to reduce are each given four times, so
/// that the threads' blocks claim the same columns, on 8 threads, seeds 1 to 8 over each of
/// `COMBINING`: the made rows and the pivots of one thread's reduction.
#[test]
fn claims_that_lose() {
    forced(true);
    for p in COMBINING {
        for seed in 1..=8 {
            let name = format!("rows four times, p {p}, seed {seed}");
            let m = Random::with_rows(p, 0x0224_1200 + seed, &brief(seed, 300), |_, _, rows| {
                let given: Vec<RowSource> = rows.clone();
                let mut out = Vec::with_capacity(4 * given.len());
                for _ in 0..4 {
                    out.extend(given.iter().copied());
                }
                out
            });
            let (one, _) = reduced(&m, 0x0224_1210 ^ seed, &mut budget());
            let (got, _) = reduced(&m, 0x0224_1210 ^ seed, &mut on_threads(8, false, None));
            assert_eq!(rows(&got), rows(&one), "{name}: the made rows");
            assert_eq!(pivoted(&got), pivoted(&one), "{name}: the pivots");
        }
    }
    forced(false);
}

/// Test 3, blocks-at-once-threads.6: a matrix whose rows to reduce are copies of the first element
/// of `G_min` times the monomial 1, each in the span of the pivots, on 8 threads over each of
/// `COMBINING`: no made row, and every combination reduced to zero.
#[test]
fn rows_in_the_span() {
    forced(true);
    for p in COMBINING {
        let name = format!("copies alone, p {p}");
        let m = Random::with_rows(p, 0x0224_1300, &brief(1, 300), |table, basis, _| {
            let one = table
                .intern(&[0; 4], &mut Budget::unbounded())
                .expect("the monomial 1");
            let g = basis.min()[0];
            (0..4 * AT_ONCE_ROWS)
                .map(|_| RowSource {
                    element: g,
                    multiplier: one,
                })
                .collect()
        });
        let (one, _) = reduced(&m, 0x0224_1310, &mut budget());
        let (got, _) = reduced(&m, 0x0224_1310, &mut on_threads(8, false, None));
        assert_eq!(rows(&got), rows(&one), "{name}: the made rows");
        assert!(got.made.is_empty(), "{name}: a made row");
        assert_eq!(
            got.reductions, got.zeros,
            "{name}: a combination that made a pivot"
        );
    }
    forced(false);
}

/// Test 4, blocks-at-once-threads.5: a matrix of fewer rows to reduce than one block of
/// `AT_ONCE_ROWS`, on 8 threads over each of `COMBINING`, seeds 1 to 4: one thread's made rows and
/// pivots, the cursor spent at the first take of every thread but one.
#[test]
fn fewer_rows_than_a_block() {
    forced(true);
    for p in COMBINING {
        for seed in 1..=4 {
            let name = format!("few rows, p {p}, seed {seed}");
            let m = Random::new(p, 0x0224_1400 + seed, &brief(seed, 20));
            assert!(
                m.split().1.len() < AT_ONCE_ROWS,
                "{name}: {n} rows to reduce",
                n = m.split().1.len()
            );
            let (one, _) = reduced(&m, 0x0224_1410 ^ seed, &mut budget());
            let (got, _) = reduced(&m, 0x0224_1410 ^ seed, &mut on_threads(8, false, None));
            assert_eq!(rows(&got), rows(&one), "{name}: the made rows");
            assert_eq!(pivoted(&got), pivoted(&one), "{name}: the pivots");
        }
    }
    forced(false);
}

/// Test 5, blocks-at-once-threads.10: on 8 threads, test 1's first case over 65521 under a budget
/// whose deadline has passed, and under one whose cancel is raised: the reduction returns
/// `Deadline` and `Cancel`; a reduction of the same matrix after each returns one thread's rows.
#[test]
fn stops_at_once() {
    forced(true);
    let (name, m) = cases(65521, 1).swap_remove(0);
    let (one, _) = reduced(&m, 0x0224_1500, &mut budget());
    let mut late = passed();
    late.set_threads(std::num::NonZeroUsize::new(8).expect("8"));
    let got = m.reduce_in(Some(&mut Combine::new(0x0224_1500)), &mut late);
    assert!(
        matches!(got, Err(Halt::Stop(Stop::Deadline))),
        "{name}: a passed deadline returned {made:?}",
        made = got.map(|r| r.made.len())
    );
    let (got, _) = reduced(&m, 0x0224_1500, &mut on_threads(8, false, None));
    assert_eq!(rows(&got), rows(&one), "{name}: after the deadline");
    let got = m.reduce_in(
        Some(&mut Combine::new(0x0224_1500)),
        &mut on_threads(8, true, None),
    );
    assert!(
        matches!(got, Err(Halt::Stop(Stop::Cancel))),
        "{name}: a raised cancel returned {made:?}",
        made = got.map(|r| r.made.len())
    );
    let (got, _) = reduced(&m, 0x0224_1500, &mut on_threads(8, false, None));
    assert_eq!(rows(&got), rows(&one), "{name}: after the cancel");
    forced(false);
}
