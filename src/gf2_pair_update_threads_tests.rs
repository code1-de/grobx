//! gf2-pair-update-threads, the item's test code: on more than one thread an enter's pair updates
//! run as a batch over the call's crew, and a call returns what the call on one thread returns,
//! along its path, with the call's bounds kept on every thread
//! (`iterations/0194-gf2-pair-update-threads/plan.md`, _Test code_, 6 to 9). The oracle is the
//! call on one thread, the call report, and the checker. The systems are `systems::boolean`,
//! `systems::cubics`, `systems::dense`, a boolean system placed on 70 variables
//! (`systems::placed`), and the edge cases over x, y, z (`split_piece_time_tests::EDGE`), of no
//! family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Tests 6 to 8
//! set `ENTER_FORCED`, so that every enter of two elements or more batches on more than one
//! thread, in chunks of a few elements.

use std::collections::HashSet;
use std::time::Duration;

use crate::call_stop_sites_tests::{Case, forced};
use crate::gf2_bound_losses_tests::certified;
use crate::pairs::{BATCH_LEAST, ENTER_FORCED};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, params, path, report_of};
use crate::report_tests::lines;
use crate::shared_tests::stop_of;
use crate::split_piece_time_tests::EDGE;
use crate::systems::{boolean, cubics, dense, placed};
use crate::{Cancel, ReportSink, Stop, groebner};

/// The least enter and the chunk of tests 6 to 8: two elements and three, so that the small
/// systems' enters batch in several chunks. `crew_tasks_at_once_tests.rs` takes it too.
pub(crate) const FORCED: (usize, usize) = (2, 3);

/// `f` with `ENTER_FORCED` at `FORCED` on this thread, back to None after.
fn batched<T>(f: impl FnOnce() -> T) -> T {
    ENTER_FORCED.set(Some(FORCED));
    let out = f();
    ENTER_FORCED.set(None);
    out
}

/// The `update-fanned` fields of a report's round lines, None for a round line without one.
fn update_fanned(report: &str) -> Vec<Option<u64>> {
    lines(report)
        .into_iter()
        .filter(|l| l.kind == "round")
        .map(|l| l.get("update-fanned").map(|s| s.parse().expect("a count")))
        .collect()
}

/// The systems of test 6 for `seed`, with their names: over GF(2) `boolean(n, 2n, 0xab80 + seed)`
/// for n = 9 to 11, `cubics(n, n + 1, 0xab88 + seed)` for n = 8 and 9, and
/// `boolean(9, 18, 0xab8c + seed)` placed on 70 variables, where the pair set indexes;
/// `dense(3, 5, p, seed)` over 65521 and 0, and `dense(4, 4, 65521, seed)`.
fn systems(seed: u64) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for n in 9..=11usize {
        let s = 0xab80 + seed;
        out.push((
            format!("boolean({n}, {m}, {s:#x})", m = 2 * n),
            boolean(n, 2 * n, s),
        ));
    }
    for n in 8..=9usize {
        let s = 0xab88 + seed;
        out.push((
            format!("cubics({n}, {m}, {s:#x})", m = n + 1),
            cubics(n, n + 1, s),
        ));
    }
    let s = 0xab8c + seed;
    let places: Vec<usize> = (0..9).map(|v| 7 * v + 3).collect();
    out.push((
        format!("boolean(9, 18, {s:#x}) on 70 variables"),
        placed(&boolean(9, 18, s), &places, 70),
    ));
    for p in [65521, 0] {
        out.push((format!("dense(3, 5, {p}, {seed})"), dense(3, 5, p, seed)));
    }
    out.push((
        format!("dense(4, 4, 65521, {seed})"),
        dense(4, 4, 65521, seed),
    ));
    out
}

/// Test 6, gf2-pair-update-threads.1 and .16: the systems of `systems`, the seeds of `SEEDS`,
/// signatures off and on, the batches forced: on every count of `COUNTS` the basis of the call on
/// one thread, which the exact checker certifies, and the path of the one-thread report but the
/// round lines' `update-fanned`, which `reduce_threads_tests::varies` leaves out. On one thread no
/// round line names `update-fanned`; on more, some round line of some call names it above 0.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn calls_on_every_thread_count() {
    let mut ran = 0;
    for seed in SEEDS {
        for (name, text) in systems(seed) {
            let want = certified(&name, &text, seed);
            for signatures in [false, true] {
                let case = format!("{name}, signatures {signatures}");
                let one = batched(|| groebner(&text, &params(count(1), seed, signatures)));
                let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
                assert_eq!(b1, want, "{case}: one thread");
                assert!(
                    update_fanned(r1).iter().all(Option::is_none),
                    "{case}: one thread"
                );
                for n in COUNTS {
                    let got = batched(|| groebner(&text, &params(count(n), seed, signatures)));
                    let case = format!("{case}, {n} threads");
                    assert_eq!(basis(&case, &got), b1, "{case}");
                    let r = report_of(&case, &got);
                    assert_eq!(path(r), path(r1), "{case}");
                    ran += update_fanned(r).iter().flatten().sum::<u64>();
                }
            }
        }
    }
    assert!(ran > 0, "no helper ran a part of a batch");
}

/// Test 7, gf2-pair-update-threads.1: the edge cases of `OBJECTIVES.md` on x, y, z over GF(2),
/// GF(65521), and ℚ, signatures on and off, the batches forced: on every count of `COUNTS` the
/// basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    for p in [2, 65521, 0] {
        for (k, gens) in EDGE.iter().enumerate() {
            let text = format!("x,y,z\n{p}\n{gens}\n");
            for signatures in [false, true] {
                let case = format!("edge case {k} over {p}, signatures {signatures}");
                let one = basis(
                    &case,
                    &batched(|| groebner(&text, &params(count(1), 1, signatures))),
                );
                for n in COUNTS {
                    let got = batched(|| groebner(&text, &params(count(n), 1, signatures)));
                    assert_eq!(basis(&case, &got), one, "{case}, {n} threads");
                }
            }
        }
    }
}

/// Test 8, gf2-pair-update-threads.11: `boolean(11, 22, 0xab90)` on eight threads, signatures off,
/// the batches forced: a cancel the report's sink raises at the first `round` line returns
/// `Cancel`; a deadline of 1 ms returns `Deadline`; a memory ceiling of one page returns `Memory`;
/// a call after each returns the basis of the call on one thread. A stop forced at each site the
/// call on one thread checks, every spend checking, stops the call on four threads there, as
/// `Deadline`, and the sites a call on four threads checks are those of the call on one.
#[test]
fn bounds_on_threads() {
    let text = boolean(11, 22, 0xab90);
    let one = basis(
        "one thread",
        &batched(|| groebner(&text, &params(count(1), 1, false))),
    );
    let again = || {
        basis(
            "again",
            &batched(|| groebner(&text, &params(count(8), 1, false))),
        )
    };
    let cancel = Cancel::new();
    let mut p = params(count(8), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.memory = Some(4096);
    let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    let mut on_one = Case::new(text.clone(), "grevlex", false);
    on_one.params.options.signatures = false;
    let mut on_four = Case::new(text, "grevlex", false);
    on_four.params.options.signatures = false;
    on_four.params.options.threads = count(4);
    let (got, sites1) = batched(|| forced(&on_one, None));
    assert!(got.is_ok(), "one thread, forced checks");
    let (got, sites4) = batched(|| forced(&on_four, None));
    assert!(got.is_ok(), "four threads, forced checks");
    let (sites1, sites4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(sites4, sites1);
    for &site in &sites1 {
        let (got, _) = batched(|| forced(&on_four, Some(site)));
        let stop = got.as_ref().err().and_then(stop_of).map(|(s, _)| s);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
}

/// Test 9, gf2-pair-update-threads.14: without `ENTER_FORCED`, `boolean(n, 2n, 0xaba0 + seed)` for
/// n = 6 and 7, seeds 1 to 3, signatures off, whose inputs' enter and rounds' pivots, the elements
/// of each enter, number fewer than `BATCH_LEAST` in the call on one thread: on eight threads the
/// basis and the report's path of the call on one thread, and every round line `update-fanned=0`.
#[test]
fn a_call_below_the_bound() {
    for n in 6..=7usize {
        for seed in 1..=3 {
            let s = 0xaba0 + seed;
            let case = format!("boolean({n}, {m}, {s:#x})", m = 2 * n);
            let text = boolean(n, 2 * n, s);
            let one = groebner(&text, &params(count(1), seed, false));
            let got = groebner(&text, &params(count(8), seed, false));
            let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
            for (kind, field) in [("enter", "elements"), ("round", "pivots")] {
                for line in lines(r1).iter().filter(|l| l.kind == kind) {
                    let elements: usize = line
                        .get(field)
                        .unwrap_or_else(|| panic!("{case}: an {kind} line's {field}"))
                        .parse()
                        .expect("a count");
                    assert!(elements < BATCH_LEAST, "{case}: {line:?} past the bound");
                }
            }
            assert_eq!(basis(&case, &got), b1, "{case}");
            let r = report_of(&case, &got);
            assert_eq!(path(r), path(r1), "{case}");
            assert!(
                update_fanned(r).iter().all(|&f| f == Some(0)),
                "{case}: {r}"
            );
        }
    }
}
