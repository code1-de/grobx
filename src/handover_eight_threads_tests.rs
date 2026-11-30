//! handover-eight-threads, the item's test code: the early round of a signature run that no
//! learner records hands over where it reduced fewer rows to zero than `EARLY_ZEROS`, a third, of
//! the elements it made, and the early round of a learn run where it reduced fewer than
//! `LEARN_ZEROS`, a half (`iterations/0242-handover-eight-threads/plan.md`, _Test code_, 1 to 5).
//! The oracle is the call without signatures. The systems are `systems::dense` of degree 3,
//! `systems::random_system`, and `reduce_threads_tests::edge`'s cases, of no family of the
//! instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Tests 4 and 5 set
//! `EARLY_LEAST`, so that the early rounds of these small systems reach the share tests.

use std::cell::Cell;

use crate::early_handover_tests::after;
use crate::f4::{
    DIVISIBLE, EARLY_LEAST, EARLY_ROUND, EARLY_ROUND_ALONE, EARLY_ZEROS, Handover, LEARN_ZEROS,
    Share, early_zeros,
};
use crate::groebner;
use crate::q_replays_threads_tests::{basis, count};
use crate::reduce_threads_tests::{edge, params};
use crate::systems::{dense, random_system};
use crate::trace::{NoLearner, Recording};

/// The characteristics of tests 4 and 5: a prime below 2^16 whose plain run combines rows, a
/// prime whose plain run reduces each row alone, and 0, ℚ, whose signature runs are learn runs.
const FIELDS: [u64; 3] = [65521, 7, 0];

/// The thread counts of tests 4 and 5.
const THREADS: [usize; 2] = [1, 2];

/// The seeds of test 4's systems.
const SEEDS: std::ops::Range<u64> = 0..12;

/// The fewest of `whole` that do not lie below `share` of it: ⌈n·whole/d⌉.
fn least_kept(share: Share, whole: usize) -> usize {
    (share.n * whole).div_ceil(share.d)
}

/// Test 1, handover-eight-threads.1 and .3: the early round's zero share is a third where no
/// learner records the run, and a half in a learn run.
#[test]
fn the_shares() {
    assert_eq!((EARLY_ZEROS.n, EARLY_ZEROS.d), (1, 3));
    assert_eq!((LEARN_ZEROS.n, LEARN_ZEROS.d), (1, 2));
    assert_ne!(EARLY_ZEROS, LEARN_ZEROS);
}

/// Test 2, handover-eight-threads.1, .3, and .5: a `Handover` reads its early round by the share
/// it was made with, at its least of either mode: the fewest zeros not below the share, with 6 in
/// 10 divisible exactly, keep the run and read the count once; one zero fewer hands over before
/// the count. And the early rounds of session 0242-1's call reports, by their elements, zeros,
/// and divisible elements, take the verdicts of the screen: the rounds that gained hand over,
/// those that lost stay.
#[test]
fn the_early_round_by_its_share() {
    assert_eq!((EARLY_ROUND, EARLY_ROUND_ALONE), (25, 100));
    let calls = Cell::new(0);
    for (combines, least) in [(true, EARLY_ROUND), (false, EARLY_ROUND_ALONE)] {
        for (run, share) in [("no learner", EARLY_ZEROS), ("a learner", LEARN_ZEROS)] {
            let mode = format!("combines {combines}, {run}");
            let kept = least_kept(share, least);
            let divisible = DIVISIBLE.n * least / DIVISIBLE.d;

            calls.set(0);
            let mut h = Handover::new(combines, share);
            assert!(
                !after(&mut h, true, false, (least, kept, divisible), &calls),
                "{mode}: {kept} zeros of {least} keep the run"
            );
            assert_eq!(h.tests().early, Some(false), "{mode}");
            assert_eq!(calls.get(), 1, "{mode}: one count a round");

            calls.set(0);
            let mut h = Handover::new(combines, share);
            assert!(
                after(&mut h, true, false, (least, kept - 1, divisible), &calls),
                "{mode}: {fewer} zeros of {least} hand over",
                fewer = kept - 1
            );
            assert_eq!(h.tests().early, Some(true), "{mode}");
            assert_eq!(
                calls.get(),
                0,
                "{mode}: the zero test hands over before the count"
            );
        }
    }

    // The early rounds that session 0242-1's screen read, (elements, zeros, divisible): a run no
    // learner records combines its rows at 65521, and a learn run reduces each row alone.
    for (stem, round, hands) in [
        ("powerflow-meshy8c4v2s1", (281, 86, 45), true),
        ("rur-ch6sq", (76, 20, 18), true),
        ("chy-n10s1m9", (50, 19, 6), false),
        ("rabl-biomd-315", (193, 87, 72), false),
    ] {
        let mut h = Handover::new(true, EARLY_ZEROS);
        assert_eq!(after(&mut h, true, false, round, &calls), hands, "{stem}");
    }
    for (stem, round, hands) in [
        ("biomd-315", (156, 74, 59), true),
        ("biomdcl-315", (150, 72, 35), true),
        ("distgeo-loop6r-s2", (120, 49, 49), true),
        ("biomd-147", (401, 223, 209), false),
    ] {
        let mut h = Handover::new(false, LEARN_ZEROS);
        assert_eq!(after(&mut h, true, false, round, &calls), hands, "{stem}");
    }
}

/// Test 3, handover-eight-threads.2 and .4: a signature run takes `LEARN_ZEROS` where its learner
/// listens and `EARLY_ZEROS` where it does not.
#[test]
fn the_share_by_the_learner() {
    assert_eq!(early_zeros::<NoLearner>(), EARLY_ZEROS);
    assert_eq!(early_zeros::<Recording>(), LEARN_ZEROS);
}

/// `groebner`'s basis of `text` with the signatures as `signatures` says on `threads` threads,
/// seed 1, the early round's least at 1.
fn early(case: &str, text: &str, threads: usize, signatures: bool) -> String {
    EARLY_LEAST.set(Some(1));
    let got = groebner(text, &params(count(threads), 1, signatures));
    EARLY_LEAST.set(None);
    basis(case, &got)
}

/// Test 4, handover-eight-threads.1 to .3 and .6: with the early round's least at 1, a call with
/// signatures over each field of `FIELDS`, on one thread and on two, returns the basis of the
/// call without signatures on random systems and dense ones of degree 3.
#[test]
fn the_early_handovers_return_the_basis() {
    for p in FIELDS {
        for seed in SEEDS {
            let mut cases = vec![(
                format!("random_system({p}, {seed})"),
                random_system(p, seed),
            )];
            if seed < 2 {
                cases.push((format!("dense(3, 3, {p}, {seed})"), dense(3, 3, p, seed)));
            }
            for (name, text) in cases {
                let oracle = early(&name, &text, 1, false);
                for n in THREADS {
                    let case = format!("{name} on {n} threads");
                    assert_eq!(early(&case, &text, n, true), oracle, "{case}");
                }
            }
        }
    }
}

/// Test 5, the edge cases of `OBJECTIVES.md`: the zero ideal, F = (0), the unit ideal, a Gröbner
/// basis already, the zero polynomial among the generators, and an eliminable variable, over each
/// field of `FIELDS` with the early round's least at 1, on one thread and on two, return the basis
/// of the call without signatures.
#[test]
fn the_edge_cases() {
    for p in FIELDS {
        for (name, text) in edge(p) {
            let oracle = early(name, &text, 1, false);
            for n in THREADS {
                let case = format!("{name} over {p} on {n} threads");
                assert_eq!(early(&case, &text, n, true), oracle, "{case}");
            }
        }
    }
}
