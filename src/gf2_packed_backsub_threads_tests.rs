//! gf2-packed-backsub-threads, the item's test code: on more than one thread a round's
//! back-substitution in packed rows runs split over the call's crew by ranges of the K columns'
//! words, and a reduction and a call return what they return on one thread, along the one-thread
//! path, with the call's bounds kept (`iterations/0207-gf2-packed-backsub-threads/plan.md`, _Test
//! code_, the item's, 1 to 4). The oracle is the reduction and the call on one thread, the call
//! report's path, and the checker. The systems are `packed_reduction_tests::Plain`'s matrices,
//! `gf2_bound_losses_tests::systems`, `systems::cubics`, `systems::dense`, and
//! `reduce_threads_tests::edge`, of no family of the instance corpus (`WORKFLOW.md`, step 5), each
//! call in milliseconds. Every test but test 4's last part sets `SPLIT_FORCED`, so that every
//! back-substitution in packed rows on more than one thread splits.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::time::Duration;

use crate::gf2_bound_losses_tests::{certified, systems};
use crate::gf2_packed_reduce_threads_tests::batched_path;
use crate::packed::PACK_FORCED;
use crate::packed::split::{SPLIT_FORCED, SPLIT_ROWS};
use crate::packed_reduction_tests::{Plain, forced, outcome};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, edge, params, report_of};
use crate::report_tests::lines;
use crate::shared_tests::{budget, stop_of};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::{cubics, dense};
use crate::{Cancel, ReportSink, Stop, groebner};

/// The K columns, the reducer rows, and the given rows of test 1's matrices: rows of one word,
/// of about three, of ten, and of nineteen words.
const SHAPES: [(usize, usize, usize); 4] = [
    (64, 30, 72),
    (200, 40, 208),
    (640, 60, 600),
    (1200, 80, 600),
];

/// Test 1, gf2-packed-backsub-threads.1 and .10: `Plain` matrices over GF(2) of `SHAPES`, sparse
/// and dense tails, seeds 1 to 4, reduced by `matrix::reduce`, full, in packed rows
/// (`PACK_FORCED`), on a budget of eight threads with a crew and on one of one thread: the same
/// outcome and the same subtracted entries; on eight threads a matrix of more than one word ran a
/// part of the split on a helper (`Reduction::backsub_fanned`), and on one thread none did.
#[test]
fn reductions_on_eight_threads() {
    SPLIT_FORCED.set(true);
    let mut cases = 0;
    for (i, &(k, early, given)) in SHAPES.iter().enumerate() {
        for density in [1, 4] {
            for seed in 1..=4u64 {
                let case = format!("{k} K columns, density {density}, seed {seed}");
                let m = Plain::new(0x5b40 + 16 * i as u64 + seed, early, k, given, density);
                let mut b1 = budget();
                let one = forced(true, || m.reduce(true, &mut b1))
                    .unwrap_or_else(|h| panic!("{case}: {h:?}"));
                let mut b8 = on_threads(8, false, None);
                let eight = forced(true, || m.reduce(true, &mut b8))
                    .unwrap_or_else(|h| panic!("{case}: {h:?}"));
                assert!(eight.packed.is_some(), "{case}: the round packs");
                assert_eq!(outcome(&eight), outcome(&one), "{case}");
                assert_eq!(
                    b8.counts().0,
                    b1.counts().0,
                    "{case}: the subtracted entries"
                );
                assert_eq!(one.backsub_fanned, 0, "{case}: a part on one thread");
                if k > 64 {
                    assert!(eight.backsub_fanned > 0, "{case}: no part on a helper");
                }
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 32, "{cases} reductions");
    SPLIT_FORCED.set(false);
}

/// The `backsub-fanned` fields of a report's round lines in packed rows, None for such a line
/// without one.
fn packed_fanned(report: &str) -> Vec<Option<u64>> {
    lines(report)
        .into_iter()
        .filter(|l| l.kind == "round" && l.get("packed").is_some_and(|p| p != "no"))
        .map(|l| l.get("backsub-fanned").map(|s| s.parse().expect("a count")))
        .collect()
}

/// The systems of test 2 over GF(2), each with its name: `systems(false)`, `cubics(n, n, seed)`
/// for n = 8 and 9, seeds 0 and 1, and `dense(6, 3, 2, seed)` and `dense(5, 4, 2, seed)`, the
/// seeds of `SEEDS`.
fn texts() -> Vec<(String, String)> {
    let mut texts = systems(false);
    for n in 8..=9usize {
        for seed in 0..2u64 {
            texts.push((format!("cubics({n}, {n}, {seed})"), cubics(n, n, seed)));
        }
    }
    for seed in SEEDS {
        texts.push((format!("dense(6, 3, 2, {seed})"), dense(6, 3, 2, seed)));
        texts.push((format!("dense(5, 4, 2, {seed})"), dense(5, 4, 2, seed)));
    }
    texts
}

/// Test 2, gf2-packed-backsub-threads.1 and .11: the systems of `texts`, `PACK_FORCED` on,
/// signatures on and off, on the thread counts of `COUNTS`: the basis of the call on one thread and its
/// call
/// report's path but the round lines' `subtracted` (`gf2_packed_reduce_threads_tests`'
/// `batched_path`), which a round in packed rows whose rows to reduce run in batches over the crew
/// changes (gf2-packed-reduce-threads.1); on more than one thread every round line in packed rows
/// names `backsub-fanned`, and with signatures off some such line's is past 0; on one thread no
/// round line in packed rows names it. Test 1 holds the split's `subtracted` to one thread's.
#[test]
fn calls_on_threads() {
    SPLIT_FORCED.set(true);
    PACK_FORCED.set(Some(true));
    let mut spread = false;
    for (name, text) in texts() {
        for signatures in [true, false] {
            let seed = 0x5b51;
            let name = format!("{name}, signatures {signatures}");
            let one = groebner(&text, &params(count(1), seed, signatures));
            let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
            assert!(
                packed_fanned(r1).iter().all(Option::is_none),
                "{name}: backsub-fanned on one thread"
            );
            for n in COUNTS {
                let case = format!("{name}, {n} threads");
                let got = groebner(&text, &params(count(n), seed, signatures));
                assert_eq!(basis(&case, &got), b1, "{case}");
                let r = report_of(&case, &got);
                assert_eq!(batched_path(r), batched_path(r1), "{case}");
                let fanned = packed_fanned(r);
                assert!(
                    fanned.iter().all(Option::is_some),
                    "{case}: a round line in packed rows without backsub-fanned"
                );
                spread |= !signatures && fanned.iter().any(|&f| f > Some(0));
            }
        }
    }
    assert!(spread, "no back-substitution in packed rows split");
    PACK_FORCED.set(None);
    SPLIT_FORCED.set(false);
}

/// Test 3, gf2-packed-backsub-threads.1: the edge cases over GF(2) (`reduce_threads_tests::edge`),
/// `PACK_FORCED` on and off, signatures on and off, on the thread counts of `COUNTS`: the basis of the
/// call
/// on one thread, which the exact checker certifies.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn edge_cases_on_threads() {
    SPLIT_FORCED.set(true);
    for (name, text) in edge(2) {
        let want = certified(name, &text, 1);
        for pack in [Some(true), Some(false)] {
            PACK_FORCED.set(pack);
            for signatures in [true, false] {
                let case = format!("{name}, packed {pack:?}, signatures {signatures}");
                let one = basis(&case, &groebner(&text, &params(count(1), 1, signatures)));
                assert_eq!(one, want, "{case}: one thread");
                for n in COUNTS {
                    let got = basis(&case, &groebner(&text, &params(count(n), 1, signatures)));
                    assert_eq!(got, one, "{case}, {n} threads");
                }
            }
        }
    }
    PACK_FORCED.set(None);
    SPLIT_FORCED.set(false);
}

/// Test 4, gf2-packed-backsub-threads.8: on 3 threads, signatures off, `PACK_FORCED` on,
/// `cubics(9, 9, 0)`, whose back-substitutions in packed rows split: a cancel the report's sink
/// raises at the first `round` line returns `Cancel`, a deadline of 1 ms `Deadline`, and a memory
/// ceiling of one page `Memory`; a call after each returns the basis of the call on one thread.
/// Then, without `SPLIT_FORCED`, the same system on 8 threads: every round line in packed rows
/// that made fewer than `SPLIT_ROWS` rows names `backsub-fanned=0` (gf2-packed-backsub-threads.5).
#[test]
fn bounds_on_threads() {
    SPLIT_FORCED.set(true);
    PACK_FORCED.set(Some(true));
    let text = cubics(9, 9, 0);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let again = || basis("again", &groebner(&text, &params(count(3), 1, false)));
    let cancel = Cancel::new();
    let mut p = params(count(3), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    SPLIT_FORCED.set(false);
    let got = groebner(&text, &params(count(8), 1, false));
    assert_eq!(basis("8 threads", &got), one);
    for l in lines(report_of("8 threads", &got))
        .iter()
        .filter(|l| l.kind == "round" && l.get("packed").is_some_and(|p| p != "no"))
    {
        let made: usize = l
            .get("pivots")
            .expect("a round line's pivots")
            .parse()
            .expect("a count");
        if made < SPLIT_ROWS {
            assert_eq!(l.get("backsub-fanned"), Some("0"), "{l:?}");
        }
    }
    PACK_FORCED.set(None);
}
