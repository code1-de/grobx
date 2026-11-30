//! q-combine-threads, the item's test code: on more than one thread a window of the lift's
//! attempts spreads its elements over the call's crew, and a call over ℚ returns what the call on
//! one thread returns, along the same path under any schedule, with the call's bounds kept on
//! every thread (`iterations/0190-q-combine-threads/plan.md`, _Test code_, the item's, 1 to 7). The
//! oracle is the call on one thread, the lift's report, the call report, and the checker. The
//! systems are `attempt_windows_tests::system`'s linear ones and `q_replays_threads_tests::wide`'s,
//! of no family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Every
//! test but test 6 sets `ATTEMPT_FORCED`, so that every window that may spread does, and the
//! window to `TEST_WINDOW` open elements (`WINDOW_FORCED`), so that the systems hold several
//! windows. The test code takes `lifted`, `params`, and `timeless` of `q_replays_threads_tests`,
//! which sub-item 2 makes the crate's.

use std::collections::HashSet;
use std::io::{self, Write};
use std::time::Duration;

use rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::attempt_windows_tests::{
    DENS, Dens, SIZES, TEST_WINDOW, denominators, numerators, system,
};
use crate::budget::Site;
use crate::call_stop_sites_tests::{Case, forced};
use crate::chain_tests::EDGE;
use crate::lift::{ATTEMPT_FORCED, Report, WINDOW_FORCED};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count, lifted, params, timeless, wide};
use crate::report_tests::lines;
use crate::shared_tests::{LIFT_DEADLINE, stop_of};
use crate::{Cancel, CheckerMode, MonomialOrder, Params, ReportSink, Stop, groebner};

/// The linear system of `n` variables of test 1, its denominators related as `dens` says, under
/// `seed`: numerators and denominators of 200 bits.
pub(crate) fn linear(n: usize, dens: Dens, seed: u64) -> String {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x9c0b + seed);
    let ds = denominators(&mut rng, n, 200, dens);
    let nums = numerators(&mut rng, &ds, &vec![200; n]);
    system(&nums, &ds).0
}

/// The systems of test 1 under `seed`, with their names: the linear ones of every size and every
/// relation, and `wide(2, 40, seed)` and `wide(3, 10, seed)`.
pub(crate) fn systems(seed: u64) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for n in SIZES {
        for (name, dens) in DENS {
            out.push((
                format!("linear({n}, {name}, {seed})"),
                linear(n, dens, seed),
            ));
        }
    }
    out.push((format!("wide(2, 40, {seed})"), wide(2, 40, seed)));
    out.push((format!("wide(3, 10, {seed})"), wide(3, 10, seed)));
    out
}

/// The `key` fields of a call report's `combine` lines, None for a line without one.
pub(crate) fn combine_counts(report: &str, key: &str) -> Vec<Option<u64>> {
    lines(report)
        .into_iter()
        .filter(|l| l.kind == "combine")
        .map(|l| l.get(key).map(|s| s.parse().expect("a count")))
        .collect()
}

/// `report` with its replays from a shape and its shapes taken summed in `shaped`: each worker
/// takes a shape of its own (q-replays-threads.5), so the two counts part on more than one thread
/// while their sum stays the call's on one.
fn shapeless(report: &Report) -> Report {
    Report {
        shaped: report.shaped + report.reshaped,
        reshaped: 0,
        ..report.clone()
    }
}

/// The call report of `text` under `p` with the report on.
pub(crate) fn report_of(case: &str, text: &str, mut p: Params) -> String {
    p.options.report = true;
    let got = groebner(text, &p).unwrap_or_else(|e| panic!("{case}: {e:?}"));
    got.report
        .unwrap_or_else(|| panic!("{case}: the report on"))
}

/// Test 1, q-combine-threads.1 to .5 and .12: the systems of `systems`, seeds 1 to 3, on one
/// thread and on every count of `COUNTS`: the basis of the call on one thread and its lift's report
/// whole, primes and counts, the replays from a shape and the shapes taken summed (`shapeless`).
/// On one thread no `combine` line names `fanned`; on more every one names it, and some window
/// spread.
#[test]
fn calls_on_every_thread_count() {
    ATTEMPT_FORCED.set(true);
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    for seed in 1..=3 {
        for (name, text) in systems(seed) {
            let (one, report1) = lifted(&text, &params(count(1), seed), &[]);
            let b1 = basis(&name, &one);
            let r1 = report_of(&name, &text, params(count(1), seed));
            assert!(
                combine_counts(&r1, "fanned").iter().all(Option::is_none),
                "{name}: one thread"
            );
            for n in COUNTS {
                let case = format!("{name}, {n} threads");
                let (got, report) = lifted(&text, &params(count(n), seed), &[]);
                assert_eq!(basis(&case, &got), b1, "{case}");
                assert_eq!(shapeless(&report), shapeless(&report1), "{case}");
                let f = combine_counts(&report_of(&case, &text, params(count(n), seed)), "fanned");
                assert!(f.iter().all(Option::is_some), "{case}: {f:?}");
                if name.starts_with("linear(") && !name.starts_with("linear(2,") {
                    assert!(f.iter().any(|&k| k > Some(0)), "{case}: {f:?}");
                }
            }
        }
    }
    ATTEMPT_FORCED.set(false);
    WINDOW_FORCED.set(None);
}

/// Test 2, q-combine-threads.5 and .10: the linear system of 30 variables with nested denominators
/// on four and eight threads, five calls each under one seed: the same basis, the same lift report,
/// and the same call report but for what varies from run to run (`timeless`).
#[test]
fn the_same_path_under_any_schedule() {
    ATTEMPT_FORCED.set(true);
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    let text = linear(30, Dens::Nested, 1);
    for n in [4, 8] {
        let case = format!("{n} threads");
        let (first, report1) = lifted(&text, &params(count(n), 1), &[]);
        let b1 = basis(&case, &first);
        let r1 = timeless(&report_of(&case, &text, params(count(n), 1)));
        for call in 1..5 {
            let case = format!("{n} threads, call {call}");
            let (got, report) = lifted(&text, &params(count(n), 1), &[]);
            assert_eq!(basis(&case, &got), b1, "{case}");
            assert_eq!(report, report1, "{case}");
            assert_eq!(
                timeless(&report_of(&case, &text, params(count(n), 1))),
                r1,
                "{case}"
            );
        }
    }
    ATTEMPT_FORCED.set(false);
    WINDOW_FORCED.set(None);
}

/// A report sink that raises `cancel` at the first `combine` line whose `kept` is not 0, so that
/// the cancel falls where an attempt keeps elements and its windows spread.
struct CancelAtKeep(Cancel);

impl Write for CancelAtKeep {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let text = String::from_utf8_lossy(buf);
        let keeps = text.lines().any(|l| {
            l.contains(" combine ")
                && l.split(' ')
                    .any(|f| f.strip_prefix("kept=").is_some_and(|k| k != "0"))
        });
        if keeps {
            self.0.set();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Test 3, q-combine-threads.10 and .11: on eight threads, the linear system of 30 variables: a
/// cancel raised at the first `combine` line that keeps an element returns `Cancel`; a deadline of
/// 1 ms returns `Deadline`; a memory ceiling of one page returns `Memory`; and a call after each
/// returns the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    ATTEMPT_FORCED.set(true);
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    let text = linear(30, Dens::Coprime, 2);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1)));
    let again = || basis("again", &groebner(&text, &params(count(8), 1)));
    let cancel = Cancel::new();
    let mut p = params(count(8), 1);
    p.options.cancel = Some(cancel.clone());
    p.options.report = true;
    p.options.report_sink = Some(ReportSink::new(CancelAtKeep(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    ATTEMPT_FORCED.set(false);
    WINDOW_FORCED.set(None);
}

/// Test 4, q-combine-threads.10 and .11: a stop forced at each site the call of the linear system
/// of 17 variables on one thread checks, every spend checking, stops the call on four threads
/// there, as `Deadline`, `Site::Reconstruct` among them; the sites a call on four threads checks are
/// those of the call on one.
#[test]
fn forced_stops_on_threads() {
    ATTEMPT_FORCED.set(true);
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    let text = linear(17, Dens::Shared, 3);
    let mut one = Case::new(text.clone(), "grevlex", false);
    one.params.options.deadline = Some(LIFT_DEADLINE);
    let mut four = Case::new(text, "grevlex", false);
    four.params.options.deadline = Some(LIFT_DEADLINE);
    four.params.options.threads = count(4);
    let (got, sites1) = forced(&one, None);
    assert!(got.is_ok(), "one thread, forced checks");
    let (got, sites4) = forced(&four, None);
    assert!(got.is_ok(), "four threads, forced checks");
    let (sites1, sites4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(sites4, sites1);
    assert!(sites1.contains(&Site::Reconstruct), "{sites1:?}");
    for &site in &sites1 {
        let (got, _) = forced(&four, Some(site));
        let stop = got.as_ref().err().and_then(stop_of).map(|s| s.0);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
    ATTEMPT_FORCED.set(false);
    WINDOW_FORCED.set(None);
}

/// Test 5, q-combine-threads.2: `OBJECTIVES.md`'s edge cases over ℚ (`chain_tests::EDGE`) on the
/// thread counts of `COUNTS`, the seeds of `SEEDS`: the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    ATTEMPT_FORCED.set(true);
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    for seed in SEEDS {
        for (name, text) in EDGE {
            let one = basis(name, &groebner(text, &params(count(1), seed)));
            for n in COUNTS {
                let case = format!("{name}, {n} threads, seed {seed}");
                assert_eq!(
                    basis(&case, &groebner(text, &params(count(n), seed))),
                    one,
                    "{case}"
                );
            }
        }
    }
    ATTEMPT_FORCED.set(false);
    WINDOW_FORCED.set(None);
}

/// Test 6, q-combine-threads.6: without `ATTEMPT_FORCED`, the edge cases and `wide(2, 40, 1)` on
/// eight threads spread no window: every `combine` line names `fanned=0`.
#[test]
fn no_spread_below_the_bound() {
    ATTEMPT_FORCED.set(false);
    let mut texts: Vec<(String, String)> = EDGE
        .iter()
        .map(|&(name, text)| (name.to_owned(), text.to_owned()))
        .collect();
    texts.push(("wide(2, 40, 1)".to_owned(), wide(2, 40, 1)));
    for (name, text) in texts {
        let f = combine_counts(&report_of(&name, &text, params(count(8), 1)), "fanned");
        assert!(f.iter().all(|&k| k == Some(0)), "{name}: {f:?}");
    }
}

/// Test 7, q-combine-threads.1 and .2: with cofactors and the exact checker the linear system of
/// 17 variables with nested denominators on four threads is certified, its basis and cofactor text
/// those of one thread; in lex its basis that of one thread.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn cofactors_and_lex_on_threads() {
    ATTEMPT_FORCED.set(true);
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    for seed in SEEDS {
        let text = linear(17, Dens::Nested, seed);
        let mut one = params(count(1), seed);
        one.options.cofactors = true;
        one.options.checker = Some(CheckerMode::Exact);
        let mut four = one.clone();
        four.options.threads = count(4);
        let a = groebner(&text, &one).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let b = groebner(&text, &four).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        assert_eq!(
            (b.basis, b.cofactors),
            (a.basis, a.cofactors),
            "seed {seed}"
        );
        let mut lex = params(count(1), seed);
        lex.order = MonomialOrder::Lex;
        let mut lex4 = lex.clone();
        lex4.options.threads = count(4);
        let a = groebner(&text, &lex).unwrap_or_else(|e| panic!("lex, seed {seed}: {e:?}"));
        let b = groebner(&text, &lex4).unwrap_or_else(|e| panic!("lex, seed {seed}: {e:?}"));
        assert_eq!(b.basis, a.basis, "lex, seed {seed}");
    }
    ATTEMPT_FORCED.set(false);
    WINDOW_FORCED.set(None);
}
