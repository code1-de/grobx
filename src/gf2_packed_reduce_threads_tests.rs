//! gf2-packed-reduce-threads, the item's test code: on more than one thread the plain rounds over
//! GF(2) in packed rows reduce in batches over the call's crew, and a call returns what the call
//! on one thread returns, along its path, with the call's bounds kept on every thread
//! (`iterations/0193-gf2-packed-reduce-threads/plan.md`, _Test code_, 7 to 10). The oracle is the
//! call on one thread, the call report, and the checker. The systems are `systems::boolean`,
//! `systems::cubics`, and the edge cases over x, y, z (`split_piece_time_tests::EDGE`), of no
//! family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Tests 7 to 9
//! set `PACK_FORCED` and `BATCH_FORCED`, so that every round packs and every round in packed rows
//! on the plain run's path batches on more than one thread.

use std::collections::HashSet;
use std::time::Duration;

use crate::call_stop_sites_tests::{Case, forced};
use crate::gf2_bound_losses_tests::certified;
use crate::packed::{BATCH_FORCED, BATCH_ROWS, PACK_FORCED};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, params, path, report_of};
use crate::report_tests::lines;
use crate::shared_tests::stop_of;
use crate::split_piece_time_tests::EDGE;
use crate::systems::{boolean, cubics};
use crate::unshared_reduce_threads_tests::fanned;
use crate::{Cancel, ReportSink, Stop, groebner};

/// The rows a batch holds in tests 7 to 9: a few, so that the rounds of the small systems cut into
/// many batches. `unshared_rounds_eight_threads_tests.rs` takes it too.
pub(crate) const FORCED: usize = 3;

/// A call report's path, `reduce_threads_tests::path`, its round lines without `subtracted`, the
/// entries the crew's rows subtract in another order than one thread's
/// (gf2-packed-reduce-threads.1). `gf2_packed_backsub_threads_tests.rs` takes it too.
pub(crate) fn batched_path(report: &str) -> Vec<(String, Vec<(String, String)>)> {
    path(report)
        .into_iter()
        .map(|(kind, fields)| {
            let fields = fields
                .into_iter()
                .filter(|(k, _)| kind != "round" || k != "subtracted")
                .collect();
            (kind, fields)
        })
        .collect()
}

/// `f` with `PACK_FORCED` on and `BATCH_FORCED` at `FORCED` rows on this thread, both back to
/// None after.
fn batched<T>(f: impl FnOnce() -> T) -> T {
    batched_at(FORCED, f)
}

/// `f` with `PACK_FORCED` on and `BATCH_FORCED` at `rows` rows on this thread, both back to None
/// after. `gf2_packed_reach_threads_tests.rs` takes it too.
pub(crate) fn batched_at<T>(rows: usize, f: impl FnOnce() -> T) -> T {
    PACK_FORCED.set(Some(true));
    BATCH_FORCED.set(Some(rows));
    let out = f();
    PACK_FORCED.set(None);
    BATCH_FORCED.set(None);
    out
}

/// The systems of test 7 over GF(2) for `seed`, with their names: `boolean(n, 2n, 0xab40 + seed)`
/// for n = 9 to 11, and `cubics(n, n + 1, 0xab50 + seed)` for n = 8 and 9, whose rounds hold rows of
/// 16 entries or more in the mean and take the sketches. `gf2_packed_reach_threads_tests.rs` takes
/// it too.
pub(crate) fn systems(seed: u64) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for n in 9..=11usize {
        let s = 0xab40 + seed;
        out.push((
            format!("boolean({n}, {m}, {s:#x})", m = 2 * n),
            boolean(n, 2 * n, s),
        ));
    }
    for n in 8..=9usize {
        let s = 0xab50 + seed;
        out.push((
            format!("cubics({n}, {m}, {s:#x})", m = n + 1),
            cubics(n, n + 1, s),
        ));
    }
    out
}

/// Test 7, gf2-packed-reduce-threads.1, .2, and .16: the systems of `systems`, the seeds of
/// `SEEDS`,
/// signatures on and off, with the batches forced: on every count of `COUNTS` the basis of the
/// call on one thread, which the exact checker certifies, and the path of the one-thread report
/// but the round lines' `subtracted`. On one thread no round line names `fanned` above 0; on more,
/// some round line of some call does.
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
                    fanned(r1).iter().all(|f| f.is_none_or(|k| k == 0)),
                    "{case}: one thread"
                );
                for n in COUNTS {
                    let got = batched(|| groebner(&text, &params(count(n), seed, signatures)));
                    let case = format!("{case}, {n} threads");
                    assert_eq!(basis(&case, &got), b1, "{case}");
                    let r = report_of(&case, &got);
                    assert_eq!(batched_path(r), batched_path(r1), "{case}");
                    ran += fanned(r).iter().flatten().sum::<u64>();
                }
            }
        }
    }
    assert!(ran > 0, "no helper ran a part of a batch or a level");
}

/// Test 8, gf2-packed-reduce-threads.1: the edge cases of `OBJECTIVES.md` over GF(2) on x, y, z,
/// signatures on and off, the batches forced: on every count of `COUNTS` the basis of the call on
/// one thread.
#[test]
fn edge_cases_on_threads() {
    for (k, gens) in EDGE.iter().enumerate() {
        let text = format!("x,y,z\n2\n{gens}\n");
        for signatures in [false, true] {
            let case = format!("edge case {k}, signatures {signatures}");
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

/// Test 9, gf2-packed-reduce-threads.11: `boolean(11, 22, 0xab60)` on eight threads, signatures
/// off, the batches forced: a cancel the report's sink raises at the first `round` line returns
/// `Cancel`; a deadline of 1 ms returns `Deadline`; a memory ceiling of one page returns `Memory`;
/// a call after each returns the basis of the call on one thread. A stop forced at each site the
/// call on one thread checks, every spend checking, stops the call on four threads there, as
/// `Deadline`, and the sites a call on four threads checks are those of the call on one.
#[test]
fn bounds_on_threads() {
    let text = boolean(11, 22, 0xab60);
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
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.memory = Some(4096);
    let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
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
        let stop = got.as_ref().err().and_then(stop_of).map(|s| s.0);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
}

/// Test 10, gf2-packed-reduce-threads.15: without `BATCH_FORCED`, `boolean(n, 2n, 0xab70 + seed)`
/// for n = 6 and 7, seeds 1 to 3, signatures off, every round packed, each round line of the call on one
/// thread holding fewer than `BATCH_ROWS` given rows: on eight threads the basis and the report's
/// path of the call on one thread, and every round line `fanned=0`.
#[test]
fn a_call_below_the_bound() {
    for n in 6..=7usize {
        for seed in 1..=3 {
            let s = 0xab70 + seed;
            let case = format!("boolean({n}, {m}, {s:#x})", m = 2 * n);
            let text = boolean(n, 2 * n, s);
            PACK_FORCED.set(Some(true));
            let one = groebner(&text, &params(count(1), seed, false));
            let got = groebner(&text, &params(count(8), seed, false));
            PACK_FORCED.set(None);
            let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
            for line in lines(r1).iter().filter(|l| l.kind == "round") {
                let given: usize = line
                    .get("given")
                    .expect("a round line's given rows")
                    .parse()
                    .expect("a count");
                assert!(given < BATCH_ROWS, "{case}: {line:?} past the bound");
            }
            assert_eq!(basis(&case, &got), b1, "{case}");
            let r = report_of(&case, &got);
            assert_eq!(path(r), path(r1), "{case}");
            assert!(fanned(r).iter().all(|&f| f == Some(0)), "{case}: {r}");
        }
    }
}
