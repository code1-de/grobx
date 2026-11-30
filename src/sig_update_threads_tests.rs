//! sig-update-threads, the item's test code: on more than one thread the signature run's loop over
//! a new element's S-pairs runs its assessment over the call's crew where it reaches
//! `SIG_SPREAD_LEAST`, and a call returns what the call on one thread returns, along its path, with
//! the call's bounds kept on every thread (`iterations/0214-sig-update-threads/plan.md`, _Test
//! code_, 5 to 7). The oracle is the call on one thread, the call report's path, and the checker.
//! The systems are sub-item 1's (`sig_update_spread_tests::systems`) and the edge cases over x, y,
//! z (`split_piece_time_tests::EDGE`), of no family of the instance corpus (`WORKFLOW.md`, step
//! 5), each call in milliseconds. Tests 5 and 7 force the spread (`forced_spread`), so that every
//! loop of an element with an earlier one spreads in pieces of two earlier elements.

use std::collections::HashSet;
use std::time::Duration;

use crate::call_stop_sites_tests::{Case, forced};
use crate::gf2_bound_losses_tests::certified;
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, path, report_of};
use crate::shared_tests::stop_of;
use crate::sig_update_spread_tests::{forced_spread, signature_update_fanned, systems, with};
use crate::split_piece_time_tests::EDGE;
use crate::systems::dense;
use crate::{Cancel, ReportSink, Stop, groebner};

/// Test 5, sig-update-threads.1 to .8 and .10: the systems of `systems`, the seeds of `SEEDS`, and
/// the edge cases of `OBJECTIVES.md` on x, y, z over GF(2), GF(65521), and ℚ, the spread forced: on
/// every count of `COUNTS` the basis of the call on one thread, which for the systems the exact
/// checker certifies, and the path of the one-thread report but the round lines' `update-fanned`.
/// On one thread no signature round line names `update-fanned`; on more, some signature round line
/// of some call names it above 0.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn calls_on_every_thread_count() {
    let mut cases: Vec<(String, String, bool, u64, bool)> = Vec::new();
    for seed in SEEDS {
        for (name, text, cofactors) in systems(seed) {
            cases.push((name, text, cofactors, seed, true));
        }
    }
    for p in [2, 65521, 0] {
        for (k, gens) in EDGE.iter().enumerate() {
            cases.push((
                format!("edge case {k} over {p}"),
                format!("x,y,z\n{p}\n{gens}\n"),
                p == 2,
                1,
                false,
            ));
        }
    }
    let mut ran = 0;
    for (name, text, cofactors, seed, check) in cases {
        let one = forced_spread(|| groebner(&text, &with(1, seed, cofactors)));
        let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
        if check {
            assert_eq!(b1, certified(&name, &text, seed), "{name}: one thread");
        }
        assert!(
            signature_update_fanned(r1).iter().all(Option::is_none),
            "{name}: one thread"
        );
        for n in COUNTS {
            let got = forced_spread(|| groebner(&text, &with(n, seed, cofactors)));
            let case = format!("{name}, {n} threads");
            assert_eq!(basis(&case, &got), b1, "{case}");
            let r = report_of(&case, &got);
            assert_eq!(path(r), path(r1), "{case}");
            ran += signature_update_fanned(r).iter().flatten().sum::<u64>();
        }
    }
    assert!(ran > 0, "no helper ran a part of a loop's assessment");
}

/// Test 6, sig-update-threads.8: without `SPREAD_FORCED`, `dense(3, 3, p, seed)` over 65521 and
/// over ℚ, seeds 1 to 3, whose signature runs hold fewer elements than `SIG_SPREAD_LEAST`: on
/// eight threads the basis and the report's path of the call on one thread, and every signature
/// round line `update-fanned=0`.
#[test]
fn loops_below_the_least() {
    for p in [65521, 0] {
        for seed in 1..=3 {
            let case = format!("dense(3, 3, {p}, {seed})");
            let text = dense(3, 3, p, seed);
            let one = groebner(&text, &with(1, seed, false));
            let got = groebner(&text, &with(8, seed, false));
            let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
            assert_eq!(basis(&case, &got), b1, "{case}");
            let r = report_of(&case, &got);
            assert_eq!(path(r), path(r1), "{case}");
            let fanned = signature_update_fanned(r);
            assert!(!fanned.is_empty(), "{case}: no signature round");
            assert!(fanned.iter().all(|&f| f == Some(0)), "{case}: {r}");
        }
    }
}

/// Test 7, sig-update-threads.7: `dense(4, 3, 65521, 1)` on eight threads, signatures on, the
/// spread forced: a cancel the report's sink raises at the first `round` line returns `Cancel`; a
/// deadline of 1 ms returns `Deadline`; a memory ceiling of one page returns `Memory`; a call
/// after each returns the basis of the call on one thread. A stop forced at each site the call on
/// one thread checks, every spend checking, stops the call on four threads there, as `Deadline`,
/// and the sites a call on four threads checks are those of the call on one.
#[test]
fn bounds_on_threads() {
    let text = dense(4, 3, 65521, 1);
    let one = basis(
        "one thread",
        &forced_spread(|| groebner(&text, &with(1, 1, false))),
    );
    let again = || {
        basis(
            "again",
            &forced_spread(|| groebner(&text, &with(8, 1, false))),
        )
    };
    let cancel = Cancel::new();
    let mut p = with(8, 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = forced_spread(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = with(8, 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = forced_spread(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = with(8, 1, false);
    p.options.memory = Some(4096);
    let got = forced_spread(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    let on_one = Case::new(text.clone(), "grevlex", false);
    let mut on_four = Case::new(text, "grevlex", false);
    on_four.params.options.threads = count(4);
    let (got, sites1) = forced_spread(|| forced(&on_one, None));
    assert!(got.is_ok(), "one thread, forced checks");
    let (got, sites4) = forced_spread(|| forced(&on_four, None));
    assert!(got.is_ok(), "four threads, forced checks");
    let (sites1, sites4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(sites4, sites1);
    for &site in &sites1 {
        let (got, _) = forced_spread(|| forced(&on_four, Some(site)));
        let stop = got.as_ref().err().and_then(stop_of).map(|s| s.0);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
}
