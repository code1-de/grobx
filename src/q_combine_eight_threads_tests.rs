//! q-combine-eight-threads, the item's test code: on more than one thread an absorb defers its
//! attempt where the call's thread is behind its replays, and a call over ℚ returns the basis of
//! the call on one thread, with the call's bounds kept on every thread
//! (`iterations/0201-q-combine-eight-threads/plan.md`, _Test code_, 1 to 8). The oracle is the call
//! on one thread, the lift's report, the call report, and the checker. The systems are
//! `q_combine_threads_tests::systems`' linear ones and `q_replays_threads_tests::wide`'s, of no
//! family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Each test sets
//! `BEHIND_FORCED` and sets it back to `Behind::Never` at its end: `Worker` defers on a path that
//! the thread count alone sets, and `Ready` reads the workers' channels as a call outside the test
//! profile does.

use std::collections::HashSet;
use std::io::{self, Write};
use std::time::Duration;

use crate::attempt_windows_tests::{Dens, TEST_WINDOW};
use crate::call_stop_sites_tests::{Case, forced};
use crate::chain_tests::EDGE;
use crate::lift::{ATTEMPT_FORCED, BEHIND_FORCED, Behind, WINDOW_FORCED};
use crate::misfit_loop_tests::{L, U, W, product, span};
use crate::q_combine_threads_tests::{combine_counts, linear, report_of, systems};
use crate::q_replays_threads_tests::{
    COUNTS, SEEDS, basis, count, lifted, misfit_rounds, params, wide,
};
use crate::shared_tests::{LIFT_DEADLINE, stop_of};
use crate::{Cancel, CheckerMode, Error, MonomialOrder, ReportSink, Stop, groebner};

/// Test 1, q-combine-eight-threads.1 to .3: `systems(seed)`, seeds 1 to 3, under `Worker` with
/// every window that may spread spread: on one thread no attempt deferred and the lift's report
/// that of `Never` whole; on every count of `COUNTS` the basis of one thread and some attempt
/// deferred.
#[test]
fn deferred_on_every_thread_count() {
    ATTEMPT_FORCED.set(true);
    WINDOW_FORCED.set(Some(TEST_WINDOW));
    for seed in 1..=3 {
        for (name, text) in systems(seed) {
            BEHIND_FORCED.set(Behind::Never);
            let (never, report_never) = lifted(&text, &params(count(1), seed), &[]);
            BEHIND_FORCED.set(Behind::Worker);
            let (one, report1) = lifted(&text, &params(count(1), seed), &[]);
            let b1 = basis(&name, &one);
            assert_eq!(b1, basis(&name, &never), "{name}: one thread");
            assert_eq!(report1.deferred, 0, "{name}: one thread");
            assert_eq!(report1, report_never, "{name}: one thread");
            for n in COUNTS {
                let case = format!("{name}, {n} threads");
                let (got, report) = lifted(&text, &params(count(n), seed), &[]);
                assert_eq!(basis(&case, &got), b1, "{case}");
                assert!(report.deferred > 0, "{case}: {report:?}");
            }
        }
    }
    BEHIND_FORCED.set(Behind::Never);
    ATTEMPT_FORCED.set(false);
    WINDOW_FORCED.set(None);
}

/// Test 2, q-combine-eight-threads.1 and .2: `systems(1)` under `Ready`, the workers' channels read
/// as a call outside the test profile reads them, on the thread counts of `COUNTS`, three calls
/// each: the basis of one thread.
#[test]
fn the_readiness_on_threads() {
    BEHIND_FORCED.set(Behind::Ready);
    for (name, text) in systems(1) {
        let one = basis(&name, &lifted(&text, &params(count(1), 1), &[]).0);
        for n in COUNTS {
            for call in 0..3 {
                let case = format!("{name}, {n} threads, call {call}");
                let (got, _) = lifted(&text, &params(count(n), 1), &[]);
                assert_eq!(basis(&case, &got), one, "{case}");
            }
        }
    }
    BEHIND_FORCED.set(Behind::Never);
}

/// A report sink that raises `cancel` at the first `combine` line that names `deferred=1`, so that
/// the cancel falls where the call's thread defers its attempts.
struct CancelAtDeferral(Cancel);

impl Write for CancelAtDeferral {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let text = String::from_utf8_lossy(buf);
        let defers = text
            .lines()
            .any(|l| l.contains(" combine ") && l.split(' ').any(|f| f == "deferred=1"));
        if defers {
            self.0.set();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Test 3, q-combine-eight-threads.1: on eight threads under `Worker`, the linear system of 30
/// variables with denominators prime to each other: a cancel raised at the first `combine` line
/// that names `deferred=1` returns `Cancel`; a deadline of 1 ms returns `Deadline`; a memory
/// ceiling of one page returns `Memory`; and a call after each returns the basis of one thread.
#[test]
fn bounds_while_deferring() {
    BEHIND_FORCED.set(Behind::Worker);
    let text = linear(30, Dens::Coprime, 2);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1)));
    let again = || basis("again", &groebner(&text, &params(count(8), 1)));
    let cancel = Cancel::new();
    let mut p = params(count(8), 1);
    p.options.cancel = Some(cancel.clone());
    p.options.report = true;
    p.options.report_sink = Some(ReportSink::new(CancelAtDeferral(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(8), 1);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 4, q-combine-eight-threads.1: under `Worker`, a stop forced at each site a call over ℚ on
/// one thread checks stops the call on four threads there, as `Deadline`; the sites a call on four
/// threads checks are those of the call on one.
#[test]
fn forced_stops_while_deferring() {
    BEHIND_FORCED.set(Behind::Worker);
    let text = wide(2, 120, 3);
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
    for &site in &sites1 {
        let (got, _) = forced(&four, Some(site));
        let stop = got.as_ref().err().and_then(stop_of).map(|(s, _)| s);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 5, q-combine-eight-threads.1 and .2: `OBJECTIVES.md`'s edge cases over ℚ
/// (`chain_tests::EDGE`) on the thread counts of `COUNTS`, the seeds of `SEEDS`, under `Worker`
/// and under `Ready`: the basis of the call on one thread.
#[test]
fn edge_cases_while_deferring() {
    for behind in [Behind::Worker, Behind::Ready] {
        BEHIND_FORCED.set(behind);
        for seed in SEEDS {
            for (name, text) in EDGE {
                let one = basis(name, &groebner(text, &params(count(1), seed)));
                for n in COUNTS {
                    let case = format!("{name}, {n} threads, seed {seed}, {behind:?}");
                    assert_eq!(
                        basis(&case, &groebner(text, &params(count(n), seed))),
                        one,
                        "{case}"
                    );
                }
            }
        }
    }
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 6, q-combine-eight-threads.1: under `Worker`, the linear system of 17 variables with nested
/// denominators and `wide(2, 40, seed)`, the seeds of `SEEDS`, with cofactors and the exact checker
/// on
/// four threads: certified, the basis and the cofactor text those of one thread; in lex on four
/// threads the basis of one thread.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn cofactors_and_lex_while_deferring() {
    BEHIND_FORCED.set(Behind::Worker);
    for seed in SEEDS {
        for (name, text) in [
            ("linear(17, nested)", linear(17, Dens::Nested, seed)),
            ("wide(2, 40)", wide(2, 40, seed)),
        ] {
            let case = format!("{name}, seed {seed}");
            let mut one = params(count(1), seed);
            one.options.cofactors = true;
            one.options.checker = Some(CheckerMode::Exact);
            let mut four = one.clone();
            four.options.threads = count(4);
            let a = groebner(&text, &one).unwrap_or_else(|e| panic!("{case}: {e:?}"));
            let b = groebner(&text, &four).unwrap_or_else(|e| panic!("{case}: {e:?}"));
            // Both are outcomes under the exact checker: it certified them.
            assert_eq!((b.basis, b.cofactors), (a.basis, a.cofactors), "{case}");
            let mut lex = params(count(1), seed);
            lex.order = MonomialOrder::Lex;
            let mut lex4 = lex.clone();
            lex4.options.threads = count(4);
            let a = groebner(&text, &lex).unwrap_or_else(|e| panic!("{case}, lex: {e:?}"));
            let b = groebner(&text, &lex4).unwrap_or_else(|e| panic!("{case}, lex: {e:?}"));
            assert_eq!(b.basis, a.basis, "{case}, lex");
        }
    }
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 7, q-combine-eight-threads.2: under `Worker`, `q_replays_threads_tests.rs` test 3's cases
/// on four threads: records dropped at misfits with the window's jobs in flight return what one
/// thread returns, with the same misfits, and `Error::Drops` at the fourth drop; a forced prime
/// that divides a denominator is skipped; a forced pair below 2^61 falls back, its primes combined
/// alone and first.
#[test]
fn drops_and_fallbacks_while_deferring() {
    BEHIND_FORCED.set(Behind::Worker);
    let text = span(&product(&U[..8]));
    for rounds in 0..=4 {
        let (one, report1) = lifted(&text, &params(count(1), 1), &misfit_rounds(rounds, 1));
        let (got, report) = lifted(&text, &params(count(4), 1), &misfit_rounds(rounds, 4));
        let case = format!("{rounds} rounds");
        assert_eq!(got, one, "{case}: {report:?}");
        assert_eq!(report.misfit, report1.misfit, "{case}: {report:?}");
        if rounds == 4 {
            assert!(
                matches!(got, Err(Error::Drops { misfits: 4, .. })),
                "{case}: {got:?}"
            );
        }
    }
    let skipped = format!("x,y\n0\nx-1/{p},\ny^2-2\n", p = W[0]);
    let forced = [L[0], L[1], W[0], W[1]];
    let (one, _) = lifted(&skipped, &params(count(1), 1), &forced);
    let (got, report) = lifted(&skipped, &params(count(4), 1), &forced);
    assert_eq!(basis("skip", &got), basis("skip, one thread", &one));
    assert!(report.skipped.contains(&W[0]), "{report:?}");
    let ranged = wide(2, 40, 1);
    let forced = [L[0], L[1], L[2], L[3]];
    let (one, _) = lifted(&ranged, &params(count(1), 1), &forced);
    let (got, report) = lifted(&ranged, &params(count(4), 1), &forced);
    assert_eq!(basis("range", &got), basis("range, one thread", &one));
    assert_eq!(report.combined[..2], [L[2], L[3]], "{report:?}");
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 8, q-combine-eight-threads.4: `wide(2, 400, 7)`: on one thread no `combine` line names
/// `deferred`; on eight threads under `Worker` every one names it, some line holds 1, and the
/// lift's report counts the lines that hold 1; under `Never` every line holds 0.
#[test]
fn the_report_names_deferred() {
    let text = wide(2, 400, 7);
    BEHIND_FORCED.set(Behind::Worker);
    let d1 = combine_counts(
        &report_of("one thread", &text, params(count(1), 1)),
        "deferred",
    );
    assert!(d1.iter().all(Option::is_none), "one thread: {d1:?}");
    let d8 = combine_counts(
        &report_of("eight threads", &text, params(count(8), 1)),
        "deferred",
    );
    assert!(d8.iter().all(Option::is_some), "eight threads: {d8:?}");
    assert!(d8.contains(&Some(1)), "eight threads: {d8:?}");
    let (_, report) = lifted(&text, &params(count(8), 1), &[]);
    let ones = d8.iter().filter(|&&d| d == Some(1)).count();
    assert_eq!(report.deferred, ones as u64, "eight threads: {report:?}");
    BEHIND_FORCED.set(Behind::Never);
    let d8 = combine_counts(
        &report_of("eight threads, never", &text, params(count(8), 1)),
        "deferred",
    );
    assert!(
        d8.iter().all(|&d| d == Some(0)),
        "eight threads, never: {d8:?}"
    );
}
