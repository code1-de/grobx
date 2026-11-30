//! columns-eight-threads, the item's test code: on more than one thread the numbering of a round's
//! columns spreads its sort and its map over the call's crew, and a call returns what the call on
//! one thread returns, with the call's bounds kept on every thread
//! (`iterations/0196-columns-eight-threads/plan.md`, _Test code_, 8 to 12). The oracle is the call
//! on one thread, the call that spreads no numbering, the call report, and the checker. The systems
//! are `systems::dense`, `systems::boolean`, `systems::cubics`, and the edge cases
//! (`reduce_threads_tests::edge`), of no family of the instance corpus (`WORKFLOW.md`, step 5), each
//! call in milliseconds.

use std::collections::HashSet;
use std::time::Duration;

use crate::call_stop_sites_tests::{Case, forced};
use crate::matrix::MAP_MIN;
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CHARACTERISTICS, CancelAtRound, edge, params, path, report_of};
use crate::report_tests::lines;
use crate::shared_tests::stop_of;
use crate::sort::SORT_MIN;
use crate::systems::{boolean, cubics, dense};
use crate::tasks::{SPREAD_FORCED, SPREAD_TASKS};
use crate::{Cancel, CheckerMode, ReportSink, Stop, Threads, groebner};

/// `f` with `SPREAD_FORCED` on this thread, back to off after: every numbering of a budget of more
/// than one thread spreads its sort and its map over the call's crew (columns-eight-threads.13).
fn spread<T>(f: impl FnOnce() -> T) -> T {
    SPREAD_FORCED.set(true);
    let out = f();
    SPREAD_FORCED.set(false);
    out
}

/// The systems of test 8 over characteristic `p` for `seed`, with their names: `dense(3, 5)` and
/// `dense(4, 4)` over a prime p > 2; `boolean(n, 2n)` for n = 9 and 10 and `cubics(8, 9)` over
/// GF(2); `dense(3, 3)` and `dense(3, 5)` over ℚ.
fn item_systems(p: u64, seed: u64) -> Vec<(String, String)> {
    match p {
        2 => {
            let s = 0xc700 + seed;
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

/// Test 8, columns-eight-threads.1 and .11: the systems of `item_systems` over every characteristic
/// of `CHARACTERISTICS`, the seeds of `SEEDS`, signatures on and off, the numberings spread, on
/// every count of `COUNTS`: the basis of the call on one thread, and the report path of the call on
/// the same count without the switch; over each characteristic some call ran a task over the crew.
#[test]
fn calls_on_every_thread_count() {
    for p in CHARACTERISTICS {
        let mut ran = 0;
        for seed in SEEDS {
            for (name, text) in item_systems(p, seed) {
                for signatures in [true, false] {
                    let case = format!("{name}, signatures {signatures}");
                    let one = groebner(&text, &params(count(1), seed, signatures));
                    for n in COUNTS {
                        let case = format!("{case}, {n} threads");
                        let plain = groebner(&text, &params(count(n), seed, signatures));
                        SPREAD_TASKS.set(0);
                        let got = spread(|| groebner(&text, &params(count(n), seed, signatures)));
                        ran += SPREAD_TASKS.get();
                        assert_eq!(basis(&case, &got), basis(&case, &one), "{case}");
                        assert_eq!(
                            path(report_of(&case, &got)),
                            path(report_of(&case, &plain)),
                            "{case}"
                        );
                    }
                }
            }
        }
        assert!(ran > 0, "over {p}: no call ran a task over the crew");
    }
}

/// Test 9: the edge cases of `OBJECTIVES.md` over every characteristic of `CHARACTERISTICS`, the
/// numberings spread, on every count of `COUNTS`: the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    for p in CHARACTERISTICS {
        for (name, text) in edge(p) {
            let case = format!("{name} over {p}");
            let one = basis(&case, &groebner(&text, &params(count(1), 1, true)));
            for n in COUNTS {
                let got = spread(|| groebner(&text, &params(count(n), 1, true)));
                assert_eq!(basis(&case, &got), one, "{case}, {n} threads");
            }
        }
    }
}

/// Test 10, columns-eight-threads.3: `dense(5, 3, 65521, 1)` and `boolean(11, 22, 0xb760)` on eight
/// threads, the numberings spread: a cancel the report's sink raises at the first `round` line
/// returns `Cancel`; a deadline of 1 ms returns `Deadline`; a memory ceiling of one page returns
/// `Memory`; a call after each returns the basis of the call on one thread. A stop forced at each
/// site the call on one thread checks, every spend checking, stops the call on four threads there,
/// as `Deadline`, and the sites a call on four threads checks are those of the call on one.
#[test]
fn bounds_on_threads() {
    for text in [dense(5, 3, 65521, 1), boolean(11, 22, 0xb760)] {
        let one = basis("one thread", &groebner(&text, &params(count(1), 1, true)));
        let again = || {
            basis(
                "again",
                &spread(|| groebner(&text, &params(count(8), 1, true))),
            )
        };
        let cancel = Cancel::new();
        let mut p = params(count(8), 1, true);
        p.options.cancel = Some(cancel.clone());
        p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
        let got = spread(|| groebner(&text, &p)).expect_err("a stopped call");
        assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
        assert_eq!(again(), one);
        let mut p = params(count(8), 1, true);
        p.options.deadline = Some(Duration::from_millis(1));
        let got = spread(|| groebner(&text, &p)).expect_err("a stopped call");
        assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
        assert_eq!(again(), one);
        let mut p = params(count(8), 1, true);
        p.options.memory = Some(4096);
        let got = spread(|| groebner(&text, &p)).expect_err("a stopped call");
        assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
        assert_eq!(again(), one);
        let on_one = Case::new(text.clone(), "grevlex", false);
        let mut on_four = Case::new(text.clone(), "grevlex", false);
        on_four.params.options.threads = count(4);
        let (got, sites1) = spread(|| forced(&on_one, None));
        assert!(got.is_ok(), "one thread, forced checks");
        let (got, sites4) = spread(|| forced(&on_four, None));
        assert!(got.is_ok(), "four threads, forced checks");
        let (sites1, sites4): (HashSet<_>, HashSet<_>) =
            (sites1.into_iter().collect(), sites4.into_iter().collect());
        assert_eq!(sites4, sites1);
        for &site in &sites1 {
            let (got, _) = spread(|| forced(&on_four, Some(site)));
            let stop = got.as_ref().err().and_then(stop_of).map(|s| s.0);
            assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
        }
    }
}

/// Test 11, columns-eight-threads.11: without the switch, `dense(3, 3, 65521, seed)`, seeds 1 to 3,
/// each round line of the call on one thread of fewer columns than `SORT_MIN` and fewer entries
/// than `MAP_MIN`: on eight threads no task runs over the crew, and the call returns the basis and
/// the report path of the call on one thread.
#[test]
fn a_call_below_the_bounds() {
    for seed in 1..=3 {
        let case = format!("dense(3, 3, 65521, {seed})");
        let text = dense(3, 3, 65521, seed);
        let one = groebner(&text, &params(count(1), seed, true));
        let r1 = report_of(&case, &one);
        let rounds: Vec<_> = lines(r1)
            .into_iter()
            .filter(|l| l.kind == "round")
            .collect();
        assert!(!rounds.is_empty(), "{case}: no round");
        for line in &rounds {
            let field = |k: &str| -> usize {
                line.get(k)
                    .expect("a round line's field")
                    .parse()
                    .expect("a count")
            };
            assert!(
                field("columns") < SORT_MIN && field("entries") < MAP_MIN,
                "{case}: {line:?} past the bounds"
            );
        }
        SPREAD_TASKS.set(0);
        let got = groebner(&text, &params(count(8), seed, true));
        assert_eq!(SPREAD_TASKS.get(), 0, "{case}: a task over the crew");
        assert_eq!(basis(&case, &got), basis(&case, &one), "{case}");
        assert_eq!(path(report_of(&case, &got)), path(r1), "{case}");
    }
}

/// Test 12: the numberings spread, with cofactors and the exact checker on eight threads, over
/// 65521 and over ℚ, `dense(3, 3, p, 1)`: certified, and the basis of the call on one thread.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn cofactors_on_threads() {
    for p in [65521, 0] {
        let text = dense(3, 3, p, 1);
        let with = |threads: Threads| {
            let mut params = params(threads, 1, true);
            params.options.cofactors = true;
            params.options.checker = Some(CheckerMode::Exact);
            spread(|| groebner(&text, &params)).unwrap_or_else(|e| panic!("over {p}: {e:?}"))
        };
        let (a, b) = (with(count(1)), with(count(8)));
        assert_eq!(b.basis, a.basis, "over {p}");
    }
}
