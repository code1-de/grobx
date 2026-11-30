//! fanned-blocks-eight-threads, the item's test code: on more than one thread a plain round whose
//! blocks fan out and whose matrix takes bands cuts its blocks at `FAN_BLOCK` rows and finishes a
//! band job's results together in its band, and a reduction and a call return what they return on
//! one thread, along the one-thread path where the rounds take no bands, with the call's bounds
//! kept (`iterations/0204-fanned-blocks-eight-threads/plan.md`, _Test code_, the item's, 1 to 5).
//! The oracle is the reduction and the call on one thread and the call report's path. The systems
//! are `systems::dense`, `reduce_threads_tests::edge`, and `cyclic_gap_tests::Random`'s matrices,
//! of no family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Every
//! test sets `FANOUT_FORCED`, so that every round that may fan out does.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::time::Duration;

use crate::budget::Budget;
use crate::cyclic_gap_tests::{Random, Shape, long, short};
use crate::fanout::FANOUT_FORCED;
use crate::id::RowSource;
use crate::matrix::{FAN_BLOCK, MODE_FORCED};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, edge, params, path, report_of};
use crate::report::RoundMode;
use crate::report_tests::lines;
use crate::shared_round_setup_tests::BANDLESS;
use crate::shared_tests::{COMBINING, budget, rows, stop_of};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::dense;
use crate::unshared_reduce_threads_tests::{banded_path, fanned, pivoted, reduced};
use crate::{Cancel, ReportSink, Stop, groebner};

/// The long shape of test 1 under `seed`, of about `pairs` given rows, whose rows take bands.
fn lengthy(seed: u64, pairs: usize) -> Shape {
    long(12 + (seed % 6) as usize, pairs, 3, 12)
}

/// The matrices of test 1 over p under seed, each with its name: the long shape of 300 and of 500
/// given rows, some 680 and 1,180 rows to reduce, and the first with 4·`FAN_BLOCK` copies of the
/// first element of `G_min` given beside its rows, each a row to reduce in the span of the pivots,
/// so that blocks make no pivot and grow past `FAN_BLOCK` rows. `blocks_at_once_lanes_tests.rs`
/// takes them too.
pub(crate) fn matrices(p: u64, seed: u64) -> Vec<(String, Random)> {
    let copies = Random::with_rows(
        p,
        0x7d10 + seed,
        &lengthy(seed, 300),
        |table, basis, mut rows| {
            let one = table
                .intern(&[0; 4], &mut Budget::unbounded())
                .expect("the monomial 1");
            let g = basis.min()[0];
            for _ in 0..4 * FAN_BLOCK {
                rows.push(RowSource {
                    element: g,
                    multiplier: one,
                });
            }
            rows
        },
    );
    vec![
        (
            format!("300 pairs, p {p}, seed {seed}"),
            Random::new(p, 0x7d10 + seed, &lengthy(seed, 300)),
        ),
        (
            format!("500 pairs, p {p}, seed {seed}"),
            Random::new(p, 0x7d20 + seed, &lengthy(seed, 500)),
        ),
        (format!("copies, p {p}, seed {seed}"), copies),
    ]
}

/// Test 1, fanned-blocks-eight-threads.1, .3, .4, .6, and .7: the matrices of `matrices` over each
/// of `COMBINING`, seeds 1 to 4, reduced by `matrix::reduce` with a `Combine` of the same seed,
/// full, on a budget of eight threads with a crew and on a budget of one thread: the same made
/// rows, entry for entry, after the back-substitution, and the same columns with a pivot; on eight
/// threads some job fanned out; each matrix holds more rows to reduce than `FAN_BLOCK`.
#[test]
fn reductions_on_eight_threads() {
    FANOUT_FORCED.set(true);
    let mut cases = 0;
    for p in COMBINING {
        for seed in 1..=4 {
            for (name, m) in matrices(p, seed) {
                assert!(
                    m.split().1.len() > FAN_BLOCK,
                    "{name}: {n} rows to reduce",
                    n = m.split().1.len()
                );
                let (one, _) = reduced(&m, 0x7d31 ^ seed, &mut budget());
                let (eight, _) = reduced(&m, 0x7d31 ^ seed, &mut on_threads(8, false, None));
                assert_eq!(rows(&eight), rows(&one), "{name}: the made rows");
                assert_eq!(pivoted(&eight), pivoted(&one), "{name}: the pivots");
                assert!(eight.fanned > 0, "{name}: no job fanned out");
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 24, "{cases} matrices");
    FANOUT_FORCED.set(false);
}

/// Whether some round line of `report` takes bands and fanned out. `blocks_at_once_threads_tests.rs`
/// takes it too.
pub(crate) fn banded_fanned(report: &str) -> bool {
    lines(report).iter().any(|l| {
        l.kind == "round"
            && l.get("bands") == Some("yes")
            && l.get("fanned").is_some_and(|f| f != "0")
    })
}

/// Test 2, fanned-blocks-eight-threads.1 and .4: `dense(6, 3, p, seed)` and `dense(5, 4, p, seed)`
/// over each of `COMBINING`, the seeds of `SEEDS`, signatures off, on the thread counts of `COUNTS`:
/// the
/// basis of
/// the call on one thread and its call report's path but for the fields of a banded round that
/// fans out (`banded_path`); some round with bands fans out.
#[test]
fn calls_on_threads() {
    FANOUT_FORCED.set(true);
    for p in COMBINING {
        for seed in SEEDS {
            for (name, text) in [
                (format!("dense(6, 3, {p}, {seed})"), dense(6, 3, p, seed)),
                (format!("dense(5, 4, {p}, {seed})"), dense(5, 4, p, seed)),
            ] {
                let one = groebner(&text, &params(count(1), seed, false));
                let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
                for n in COUNTS {
                    let case = format!("{name}, {n} threads");
                    let got = groebner(&text, &params(count(n), seed, false));
                    assert_eq!(basis(&case, &got), b1, "{case}");
                    let r = report_of(&case, &got);
                    assert_eq!(banded_path(r), banded_path(r1), "{case}");
                    assert!(banded_fanned(r), "{case}: no round with bands fans out");
                }
            }
        }
    }
    FANOUT_FORCED.set(false);
}

/// Test 3, fanned-blocks-eight-threads.2: `Random` matrices of short rows, which take no bands, of
/// 300 and 500 given rows, more rows to reduce than `FAN_BLOCK`, over each of `COMBINING`, seeds 1
/// to 4, reduced as test 1 reduces them: on eight threads the made rows, the pivots, the
/// reductions, the zeros, and the counts of the reduction on one thread, and some job fanned out.
/// And `dense(6, 3, 2^61 − 1, seed)`, the seeds of `SEEDS`, signatures off, whose matrices take no
/// bands,
/// on 3 and 8 threads: the basis of the call on one thread and its whole call report's path
/// (`path`), every call under `MODE_FORCED` in the blocks' mode, as on more than one thread a round
/// whose blocks fan out runs no probe and one that shares its sweeps probes
/// (short-rows-eight-threads.2); some round fans out.
#[test]
fn bandless_rounds_keep_the_path() {
    FANOUT_FORCED.set(true);
    for p in COMBINING {
        for seed in 1..=4u64 {
            for pairs in [300, 500] {
                let name = format!("short rows, {pairs} pairs, p {p}, seed {seed}");
                let shape = short(30 + (seed % 10) as usize, pairs, 4, 20);
                let m = Random::new(p, 0x7d40 + seed, &shape);
                assert!(
                    m.split().1.len() > FAN_BLOCK,
                    "{name}: too few rows to reduce"
                );
                let (one, c1) = reduced(&m, 0x7d51 ^ seed, &mut budget());
                let (eight, c8) = reduced(&m, 0x7d51 ^ seed, &mut on_threads(8, false, None));
                assert_eq!(rows(&eight), rows(&one), "{name}: the made rows");
                assert_eq!(pivoted(&eight), pivoted(&one), "{name}: the pivots");
                assert_eq!(
                    (eight.reductions, eight.zeros, c8),
                    (one.reductions, one.zeros, c1),
                    "{name}: the reductions, the zeros, and the counts"
                );
                assert!(eight.fanned > 0, "{name}: no job fanned out");
            }
        }
    }
    MODE_FORCED.set(Some(RoundMode::Blocks));
    for seed in SEEDS {
        let name = format!("dense(6, 3, 2^61 - 1, {seed})");
        let text = dense(6, 3, BANDLESS, seed);
        let one = groebner(&text, &params(count(1), seed, false));
        let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
        for n in [3, 8] {
            let case = format!("{name}, {n} threads");
            let got = groebner(&text, &params(count(n), seed, false));
            assert_eq!(basis(&case, &got), b1, "{case}");
            let r = report_of(&case, &got);
            assert_eq!(path(r), path(r1), "{case}");
            assert!(
                fanned(r).iter().any(|&f| f > Some(0)),
                "{case}: no round fans out"
            );
        }
    }
    MODE_FORCED.set(None);
    FANOUT_FORCED.set(false);
}

/// Test 4, fanned-blocks-eight-threads.1: the edge cases over 65521, 2^31 − 1, 2^61 − 1, 2, and ℚ
/// on the thread counts of `COUNTS`, signatures on and off: the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    FANOUT_FORCED.set(true);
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
    FANOUT_FORCED.set(false);
}

/// Test 5, fanned-blocks-eight-threads.4: on 3 threads, signatures off, `dense(6, 3, 65521, 1)`,
/// whose rounds with bands fan out: a cancel the report's sink raises at the first `round` line
/// returns `Cancel`, a deadline of 1 ms `Deadline`, and a memory ceiling of one page `Memory`; a
/// call after each returns the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    FANOUT_FORCED.set(true);
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let again = || basis("again", &groebner(&text, &params(count(3), 1, false)));
    let cancel = Cancel::new();
    let mut p = params(count(3), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    FANOUT_FORCED.set(false);
}
