//! unshared-rounds-eight-threads, the item's test code: on more than one thread the signature
//! run's rounds reduce their runs' reductants in batches over the call's crew, in sparse rows and
//! in packed rows over GF(2), and a call returns what the call on one thread returns, along its
//! path, with the call's bounds kept on every thread
//! (`iterations/0195-unshared-rounds-eight-threads/plan.md`, _Test code_, 6 to 10). The oracle is
//! the call on one thread, the call report, and the checker. The systems are `systems::dense`,
//! `systems::boolean`, `systems::cubics`, and the edge cases (`reduce_threads_tests::edge`), of no
//! family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Tests 6 to 8
//! and 10 set `FANOUT_FORCED`, `PACK_FORCED`, and `BATCH_FORCED`, so that every signature round
//! that may batch does.

use std::collections::HashSet;
use std::time::Duration;

use crate::budget::WORK_FORCED;
use crate::call_stop_sites_tests::{Case, forced};
use crate::fanout::FANOUT_FORCED;
use crate::gf2_packed_reduce_threads_tests::FORCED;
use crate::matrix::SIG_WORK;
use crate::packed::{BATCH_FORCED, PACK_FORCED};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CHARACTERISTICS, CancelAtRound, edge, params, path, report_of};
use crate::report_tests::{Line, lines};
use crate::shared_tests::stop_of;
use crate::systems::{boolean, cubics, dense};
use crate::{Cancel, CheckerMode, ReportSink, Stop, Threads, groebner};

/// `f` with `FANOUT_FORCED`, `PACK_FORCED`, and `BATCH_FORCED` at `FORCED` rows on this thread,
/// each back to off after: every signature round that may batch does, in sparse rows and in
/// packed rows (unshared-rounds-eight-threads.12). `WORK_FORCED` at Some(0) beside them makes a
/// call over GF(2) pass the bounded run's bound at its first round and start over in the
/// signature run, which a small system's call would not reach.
fn batched<T>(f: impl FnOnce() -> T) -> T {
    FANOUT_FORCED.set(true);
    PACK_FORCED.set(Some(true));
    BATCH_FORCED.set(Some(FORCED));
    WORK_FORCED.set(Some(0));
    let out = f();
    FANOUT_FORCED.set(false);
    PACK_FORCED.set(None);
    BATCH_FORCED.set(None);
    WORK_FORCED.set(None);
    out
}

/// The round lines of a report's runs whose `run` line `admits`, in order: the lines after such a
/// `run` line up to the next `run` line.
fn rounds_of(report: &str, admits: impl Fn(&Line) -> bool) -> Vec<Line> {
    let mut taken = false;
    let mut out = Vec::new();
    for line in lines(report) {
        match line.kind.as_str() {
            "run" => taken = admits(&line),
            "round" if taken => out.push(line),
            _ => {}
        }
    }
    out
}

/// The round lines of a report's signature runs, `engine=signature` on their `run` line, in order.
pub(crate) fn signature_rounds(report: &str) -> Vec<Line> {
    rounds_of(report, |l| l.get("engine") == Some("signature"))
}

/// The `fanned` counts of the round lines of `rounds`, in order, 0 where a line names none: a
/// call on one thread names none.
fn fanned(rounds: &[Line]) -> Vec<u64> {
    rounds
        .iter()
        .map(|l| l.get("fanned").map_or(0, |f| f.parse().expect("a count")))
        .collect()
}

/// The `fanned` counts of a report's signature round lines, in order (`fanned`).
fn signature_fanned(report: &str) -> Vec<u64> {
    fanned(&signature_rounds(report))
}

/// A call report's path, `reduce_threads_tests::path`, its round lines without `subtracted` and
/// `added`, the entries a batch's finish subtracts and adds in another order than one thread's
/// (unshared-rounds-eight-threads.5), and its `ran` lines without `work`, the bounded run's row
/// work, which counts those entries.
fn batched_path(report: &str) -> Vec<(String, Vec<(String, String)>)> {
    path(report)
        .into_iter()
        .map(|(kind, fields)| {
            let fields = fields
                .into_iter()
                .filter(|(k, _)| match kind.as_str() {
                    "round" => k != "subtracted" && k != "added",
                    "ran" => k != "work",
                    _ => true,
                })
                .collect();
            (kind, fields)
        })
        .collect()
}

/// The systems of test 6 over characteristic `p` for `seed`, with their names: `dense(3, 5)` and
/// `dense(4, 4)` over a prime p > 2; `boolean(n, 2n)` for n = 9 and 10 and `cubics(8, 9)` over
/// GF(2); `dense(3, 3)` and `dense(3, 5)` over ℚ.
fn systems(p: u64, seed: u64) -> Vec<(String, String)> {
    match p {
        2 => {
            let s = 0xb740 + seed;
            let mut out: Vec<(String, String)> = (9..=10usize)
                .map(|n| {
                    (
                        format!("boolean({n}, {m}, {s:#x})", m = 2 * n),
                        boolean(n, 2 * n, s),
                    )
                })
                .collect();
            out.push((format!("cubics(8, 9, {s:#x})"), cubics(8, 9, s)));
            out
        }
        0 => vec![
            (format!("dense(3, 3, 0, {seed})"), dense(3, 3, 0, seed)),
            (format!("dense(3, 5, 0, {seed})"), dense(3, 5, 0, seed)),
        ],
        _ => vec![
            (format!("dense(3, 5, {p}, {seed})"), dense(3, 5, p, seed)),
            (format!("dense(4, 4, {p}, {seed})"), dense(4, 4, p, seed)),
        ],
    }
}

/// Test 6, unshared-rounds-eight-threads.1, .8, .10, and .11: the systems of `systems` over every
/// characteristic of `reduce_threads_tests::CHARACTERISTICS`, 65521, 2^31 − 1, 2^61 − 1, whose
/// `Gf64` takes no bands, 2, whose rounds pack, and ℚ, whose learn runs take pair fields of two
/// lanes, the seeds of `SEEDS`, signatures on, the batches forced: on every count of `COUNTS` the
/// basis of the call on one thread, and the path of the one-thread report but the round lines'
/// `subtracted` and `added`. On one thread no signature round line names `fanned` above 0; on
/// more, some signature round line of some call over each characteristic does.
#[test]
fn calls_on_every_thread_count() {
    for p in CHARACTERISTICS {
        let mut ran = 0;
        for seed in SEEDS {
            for (name, text) in systems(p, seed) {
                let one = batched(|| groebner(&text, &params(count(1), seed, true)));
                let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
                assert!(
                    signature_fanned(r1).iter().all(|&f| f == 0),
                    "{name}: one thread"
                );
                for n in COUNTS {
                    let case = format!("{name}, {n} threads");
                    let got = batched(|| groebner(&text, &params(count(n), seed, true)));
                    assert_eq!(basis(&case, &got), b1, "{case}");
                    let r = report_of(&case, &got);
                    assert_eq!(batched_path(r), batched_path(r1), "{case}");
                    ran += signature_fanned(r).iter().sum::<u64>();
                }
            }
        }
        assert!(
            ran > 0,
            "over {p}: no helper ran a job of a signature round"
        );
    }
}

/// Test 7, unshared-rounds-eight-threads.1: the edge cases of `OBJECTIVES.md` over every
/// characteristic of `reduce_threads_tests::CHARACTERISTICS`, signatures on, the batches forced: on
/// every count of `COUNTS` the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    for p in CHARACTERISTICS {
        for (name, text) in edge(p) {
            let case = format!("{name} over {p}");
            let one = basis(
                &case,
                &batched(|| groebner(&text, &params(count(1), 1, true))),
            );
            for n in COUNTS {
                let got = batched(|| groebner(&text, &params(count(n), 1, true)));
                assert_eq!(basis(&case, &got), one, "{case}, {n} threads");
            }
        }
    }
}

/// Test 8, unshared-rounds-eight-threads.6: `dense(5, 3, 65521, 1)` and `boolean(11, 22, 0xb760)`
/// on eight threads, signatures on, the batches forced: a cancel the report's sink raises at the
/// first `round` line returns `Cancel`; a deadline of 1 ms returns `Deadline`; a memory ceiling of
/// one page returns `Memory`; a call after each returns the basis of the call on one thread. A stop
/// forced at each site the call on one thread checks, every spend checking, stops the call on four
/// threads there, as `Deadline`, and the sites a call on four threads checks are those of the call
/// on one.
#[test]
fn bounds_on_threads() {
    for text in [dense(5, 3, 65521, 1), boolean(11, 22, 0xb760)] {
        let one = basis(
            "one thread",
            &batched(|| groebner(&text, &params(count(1), 1, true))),
        );
        let again = || {
            basis(
                "again",
                &batched(|| groebner(&text, &params(count(8), 1, true))),
            )
        };
        let cancel = Cancel::new();
        let mut p = params(count(8), 1, true);
        p.options.cancel = Some(cancel.clone());
        p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
        let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
        assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
        assert_eq!(again(), one);
        let mut p = params(count(8), 1, true);
        p.options.deadline = Some(Duration::from_millis(1));
        let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
        assert_eq!(
            stop_of(&got).map(|(s, _)| s),
            Some(Stop::Deadline),
            "{got:?}"
        );
        assert_eq!(again(), one);
        let mut p = params(count(8), 1, true);
        p.options.memory = Some(4096);
        let got = batched(|| groebner(&text, &p)).expect_err("a stopped call");
        assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
        assert_eq!(again(), one);
        let on_one = Case::new(text.clone(), "grevlex", false);
        let mut on_four = Case::new(text.clone(), "grevlex", false);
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
}

/// Test 9, unshared-rounds-eight-threads.8: without the switches, `dense(3, 3, 65521, seed)`,
/// seeds 1 to 3, signatures on, each signature round line of the call on one thread holding fewer
/// given rows times entries than `SIG_WORK`, a bound on the round's estimate: on eight threads the
/// basis and the report's path of the call on one thread, and `fanned=0` on every signature round
/// line.
#[test]
fn a_call_below_the_bound() {
    for seed in 1..=3 {
        let case = format!("dense(3, 3, 65521, {seed})");
        let text = dense(3, 3, 65521, seed);
        let one = groebner(&text, &params(count(1), seed, true));
        let got = groebner(&text, &params(count(8), seed, true));
        let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
        let rounds = signature_rounds(r1);
        assert!(!rounds.is_empty(), "{case}: no signature round");
        for line in &rounds {
            let field = |k: &str| -> u64 {
                line.get(k)
                    .expect("a round line's field")
                    .parse()
                    .expect("a count")
            };
            assert!(
                field("given") * field("entries") < SIG_WORK,
                "{case}: {line:?} past the bound"
            );
        }
        assert_eq!(basis(&case, &got), b1, "{case}");
        let r = report_of(&case, &got);
        assert_eq!(path(r), path(r1), "{case}");
        assert!(signature_fanned(r).iter().all(|&f| f == 0), "{case}: {r}");
    }
}

/// Test 10, unshared-rounds-eight-threads.8: the batches forced, with cofactors and the exact
/// checker on eight threads, signatures on, over 65521 and over ℚ: certified, the basis and the
/// cofactor text of the call on one thread, and `fanned=0` on every round line of a run that
/// tracks cofactors, its `run` line's `cofactors=on`, as a round that tracks cofactors takes no
/// batch. Over 65521 the signature run tracks them. Over ℚ the replays track them, and the learn
/// runs' signature rounds, which track none, may batch.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn no_batches_with_cofactors() {
    for seed in SEEDS {
        for (p, text) in [(65521, dense(4, 4, 65521, seed)), (0, dense(3, 3, 0, seed))] {
            let with = |threads: Threads| {
                let mut params = params(threads, seed, true);
                params.options.cofactors = true;
                params.options.checker = Some(CheckerMode::Exact);
                batched(|| groebner(&text, &params))
                    .unwrap_or_else(|e| panic!("over {p}, seed {seed}: {e:?}"))
            };
            // Both are outcomes under the exact checker: it certified them.
            let (a, b) = (with(count(1)), with(count(8)));
            assert_eq!(
                (&b.basis, &b.cofactors),
                (&a.basis, &a.cofactors),
                "over {p}, seed {seed}"
            );
            let r = b.report.as_deref().expect("the report on");
            let tracked = rounds_of(r, |l| l.get("cofactors") == Some("on"));
            assert!(
                !tracked.is_empty(),
                "over {p}, seed {seed}: no run tracks cofactors"
            );
            let engine = if p == 0 { "replay" } else { "signature" };
            assert!(
                !rounds_of(r, |l| l.get("cofactors") == Some("on")
                    && l.get("engine") == Some(engine))
                .is_empty(),
                "over {p}, seed {seed}: no {engine} run tracks cofactors"
            );
            assert!(
                fanned(&tracked).iter().all(|&f| f == 0),
                "over {p}, seed {seed}: {r}"
            );
        }
    }
}
