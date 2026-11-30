//! symbolic-threads, the item's test code: a call on several threads, its builds' waves in batches
//! spread over its threads, returns what the call on one thread returns, along the same path, with
//! the call's bounds kept on every thread (`iterations/0186-symbolic-threads/plan.md`, _Test code_,
//! 1 to 5). The oracle is the call on one thread, its call report, and the checker. The systems
//! are `systems::dense` and `systems::random_sparse`, of no family of the instance corpus
//! (`WORKFLOW.md`, step 5), each call in milliseconds, and the edge cases written out. Every test
//! but test 5 sets `SYMBOLIC_FORCED`, so that every wave runs in batches and every batch spreads.

use std::collections::HashSet;
use std::time::Duration;

use crate::call_stop_sites_tests::{Case, forced};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{
    CHARACTERISTICS, CancelAtRound, edge, params, path, report_of, systems,
};
use crate::shared_tests::stop_of;
use crate::systems::dense;
use crate::waves::{SPREAD, SYMBOLIC_FORCED};
use crate::{Cancel, ReportSink, Stop, groebner};

/// The batches spread on this thread since the last call: `SPREAD`'s count, set back to 0.
fn spread() -> usize {
    SPREAD.replace(0)
}

/// Test 1, symbolic-threads.2 to .9, .17, and .20: the systems over every characteristic,
/// signatures on and off, the seeds of `SEEDS`, on every thread count: the basis of the call on
/// one thread, and the call report's path of the one-thread report. On one thread no batch spreads;
/// on more some batch of every call spreads.
#[test]
fn results_and_reports_on_every_thread_count() {
    SYMBOLIC_FORCED.set(true);
    for p in CHARACTERISTICS {
        for seed in SEEDS {
            for (name, text) in systems(p, seed) {
                for signatures in [true, false] {
                    let case = format!("{name}, signatures {signatures}");
                    spread();
                    let one = groebner(&text, &params(count(1), seed, signatures));
                    assert_eq!(spread(), 0, "{case}: one thread spreads no batch");
                    let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
                    for n in COUNTS {
                        let got = groebner(&text, &params(count(n), seed, signatures));
                        let case = format!("{case}, {n} threads");
                        assert_eq!(basis(&case, &got), b1, "{case}");
                        assert_eq!(path(report_of(&case, &got)), path(r1), "{case}");
                        assert!(spread() > 0, "{case}: no batch spread");
                    }
                }
            }
        }
    }
    SYMBOLIC_FORCED.set(false);
}

/// Test 2, symbolic-threads.2 and .4: the edge cases over 65521, 2, and ℚ on two, three, and
/// eight threads return the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    SYMBOLIC_FORCED.set(true);
    for p in [65521, 2, 0] {
        for (name, text) in edge(p) {
            let case = format!("{name} over {p}");
            let one = basis(&case, &groebner(&text, &params(count(1), 1, true)));
            for n in [2, 3, 8] {
                let got = basis(&case, &groebner(&text, &params(count(n), 1, true)));
                assert_eq!(got, one, "{case}, {n} threads");
            }
        }
    }
    SYMBOLIC_FORCED.set(false);
}

/// Test 3, symbolic-threads.18: on eight threads, `dense(5, 3, 65521, 1)`: a cancel the report's
/// sink raises at the first `round` line returns `Cancel`; a deadline of 1 ms returns `Deadline`;
/// a memory ceiling of one page returns `Memory`; and a call after each returns the basis of the
/// call on one thread.
#[test]
fn bounds_on_threads() {
    SYMBOLIC_FORCED.set(true);
    let text = dense(5, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, true)));
    let again = || basis("again", &groebner(&text, &params(count(8), 1, true)));
    let cancel = Cancel::new();
    let mut p = params(count(8), 1, true);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, true);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, true);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    SYMBOLIC_FORCED.set(false);
}

/// Test 4, symbolic-threads.18: a stop forced at each site the call of `dense(4, 4, 65521, 1)` on
/// one thread checks, every spend checking, stops the call on four threads there, as `Deadline`;
/// the sites a call on four threads checks are those of the call on one.
#[test]
fn forced_stops_on_threads() {
    SYMBOLIC_FORCED.set(true);
    let text = dense(4, 4, 65521, 1);
    let one = Case::new(text.clone(), "grevlex", false);
    let mut four = Case::new(text, "grevlex", false);
    four.params.options.threads = count(4);
    let (got, sites1) = forced(&one, None);
    assert!(got.is_ok(), "one thread, forced checks");
    let (got, sites4) = forced(&four, None);
    assert!(got.is_ok(), "four threads, forced checks");
    let (sites1, sites4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(sites4, sites1);
    for &site in &sites1 {
        let (got, _) = forced(&four, Some(site));
        let stop = got.as_ref().err().and_then(stop_of).map(|(s, _)| s);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
    SYMBOLIC_FORCED.set(false);
}

/// Test 5, symbolic-threads.17: without `SYMBOLIC_FORCED`, `dense(3, 3, 65521, seed)` on eight
/// threads, seeds 1 to 3, whose builds stay below the bounds: the basis of the call on one
/// thread, and no batch spread.
#[test]
fn a_call_of_small_builds() {
    for seed in 1..=3 {
        let text = dense(3, 3, 65521, seed);
        let one = basis(
            "one thread",
            &groebner(&text, &params(count(1), seed, true)),
        );
        spread();
        let got = groebner(&text, &params(count(8), seed, true));
        assert_eq!(basis("eight threads", &got), one, "seed {seed}");
        assert_eq!(spread(), 0, "seed {seed}");
    }
}
