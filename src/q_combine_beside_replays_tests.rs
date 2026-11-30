//! q-combine-beside-replays, the item's test code: from `WORKERS_REPLAY` threads on the lift runs
//! a record's first job on the call's thread and every later job on a worker, and keeps more jobs
//! issued ahead of their take the more it has taken, and on every thread count a call over ℚ
//! returns the basis of the call on one thread, with the call's bounds kept on every thread
//! (`iterations/0248-q-combine-beside-replays/plan.md`, _Test code_, 1 to 8). The oracle is the
//! call on one thread and the checker. The systems are `chain_tests::EDGE`'s and
//! `q_replays_threads_tests::wide`'s, of no family of the instance corpus (`WORKFLOW.md`, step
//! 5), each call in milliseconds. A test that sets `BEHIND_FORCED` or `WORKER_PANICS` sets it
//! back at its end.

use std::io::{self, Write};
use std::panic;
use std::time::Duration;

use crate::chain_tests::EDGE;
use crate::lift::{BEHIND_FORCED, Behind, WORKER_PANICS, WORKERS_REPLAY, issued};
use crate::misfit_loop_tests::{L, U, W, product, span};
use crate::q_replays_threads_tests::{MANY, basis, count, lifted, misfit_rounds, params, wide};
use crate::shared_tests::stop_of;
use crate::{Cancel, CheckerMode, Error, MonomialOrder, ReportSink, Stop, Threads, groebner};

/// The thread counts of the tests: 2, the least with a worker; the last count on which the call's
/// thread keeps its share of a record's jobs and the first on which the workers run every job
/// after a record's first; and `MANY`.
const THREADS: [usize; 4] = [2, WORKERS_REPLAY - 1, WORKERS_REPLAY, MANY];

/// Every way the call's thread reads itself behind its replays in the test profile.
const BEHINDS: [Behind; 3] = [Behind::Never, Behind::Worker, Behind::Ready];

/// The system of many jobs: its lift on one thread takes more jobs than the count at which the
/// lift on `MANY` threads first keeps more than `MANY` jobs issued (`deeper`), so that the counts
/// of `THREADS` from `WORKERS_REPLAY` on issue jobs ahead of a turn of their threads.
const LONG: (usize, usize, u64) = (2, 400, 7);

/// The least count of jobs taken at which the lift on `threads` keeps more jobs issued than its
/// threads, None where it never does.
fn deeper(threads: usize) -> Option<usize> {
    (0..1 << 12).find(|&taken| issued(threads, taken) > threads)
}

// `MANY` threads take the workers' rule, so that `deeper(MANY)` is a count.
const _: () = assert!(
    MANY >= WORKERS_REPLAY,
    "`MANY` threads run a record's later jobs on the workers"
);

/// `deeper(MANY)`, which the lift on `MANY` threads reaches.
fn deeper_many() -> usize {
    deeper(MANY).unwrap_or_else(|| panic!("{MANY} threads never keep more than {MANY} jobs issued"))
}

/// `wide` of `LONG`.
fn long() -> String {
    wide(LONG.0, LONG.1, LONG.2)
}

/// The systems of test 2: lifts that end within a turn of the threads, lifts of a few turns, and
/// `long()`.
fn systems() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for seed in 1..=2 {
        out.push((format!("wide(2, 40, {seed})"), wide(2, 40, seed)));
        out.push((format!("wide(2, 120, {seed})"), wide(2, 120, seed)));
        out.push((format!("wide(3, 10, {seed})"), wide(3, 10, seed)));
    }
    out.push(("long()".to_owned(), long()));
    out
}

/// Test 1, q-combine-beside-replays.1 to .4: the edge cases of `OBJECTIVES.md` over ℚ on every
/// count of `THREADS` and on `Threads::All`, under every mode of `BEHINDS`: the basis of the
/// call on one thread, and no stop.
#[test]
fn the_edge_cases() {
    for (name, text) in EDGE {
        let (one, _) = lifted(text, &params(count(1), 1), &[]);
        let one = one.unwrap_or_else(|e| panic!("{name}: {e:?}"));
        for behind in BEHINDS {
            BEHIND_FORCED.set(behind);
            for threads in THREADS.iter().map(|&n| count(n)).chain([Threads::All]) {
                let case = format!("{name}, {threads:?}, {behind:?}");
                let (got, _) = lifted(text, &params(threads, 1), &[]);
                let got = got.unwrap_or_else(|e| panic!("{case}: {e:?}"));
                assert_eq!(got.basis, one.basis, "{case}");
                assert_eq!(got.stopped, None, "{case}");
            }
        }
    }
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 2, q-combine-beside-replays.1 to .4: `systems()` on every count of `THREADS` under every
/// mode of `BEHINDS`, three calls each under `Ready`, whose path follows the schedule: the basis
/// of the call on one thread. `long()` takes more pairs than `deeper(MANY)` and a turn of `MANY`
/// threads, so from `WORKERS_REPLAY` threads on its workers take jobs issued ahead of a turn.
#[test]
fn few_jobs_and_many() {
    for (name, text) in systems() {
        let (one, report1) = lifted(&text, &params(count(1), 1), &[]);
        let one = basis(&name, &one);
        if name == "long()" {
            let (primes, from) = (report1.combined.len(), deeper_many());
            assert!(
                primes > 2 * (from + MANY),
                "{name} takes {primes} primes, {MANY} threads keep more than {MANY} jobs issued \
                 from job {from} on"
            );
        }
        for behind in BEHINDS {
            BEHIND_FORCED.set(behind);
            let calls = match behind {
                Behind::Ready => 3,
                Behind::Never | Behind::Worker => 1,
            };
            for n in THREADS {
                for call in 0..calls {
                    let case = format!("{name}, {n} threads, {behind:?}, call {call}");
                    let (got, _) = lifted(&text, &params(count(n), 1), &[]);
                    assert_eq!(basis(&case, &got), one, "{case}");
                }
            }
        }
    }
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 3, q-combine-beside-replays.2 and .3: records dropped at misfits with every job the lift
/// keeps issued in flight or waiting at a worker (`q_replays_threads_tests::misfit_rounds`, whose
/// forced primes follow `issued`), on every count of `THREADS`, under `Never` and under `Worker`:
/// what one thread returns, the basis below four drops and `Error::Drops` at the fourth. A forced
/// prime that divides a denominator is skipped, and a forced pair below 2^61 falls back: the basis
/// of one thread.
#[test]
fn drops_with_jobs_issued_ahead() {
    let text = span(&product(&U[..8]));
    for behind in [Behind::Never, Behind::Worker] {
        BEHIND_FORCED.set(behind);
        for rounds in 0..=4 {
            let (one, _) = lifted(&text, &params(count(1), 1), &misfit_rounds(rounds, 1));
            for n in THREADS {
                let case = format!("{rounds} rounds, {n} threads, {behind:?}");
                let (got, report) = lifted(&text, &params(count(n), 1), &misfit_rounds(rounds, n));
                assert_eq!(got, one, "{case}: {report:?}");
                if rounds == 4 {
                    assert!(
                        matches!(got, Err(Error::Drops { misfits: 4, .. })),
                        "{case}: {got:?}"
                    );
                }
            }
        }
        let skipped = format!("x,y\n0\nx-1/{p},\ny^2-2\n", p = W[0]);
        let forced = [L[0], L[1], W[0], W[1]];
        let (one, _) = lifted(&skipped, &params(count(1), 1), &forced);
        let ranged = wide(2, 40, 1);
        let low = [L[0], L[1], L[2], L[3]];
        let (one_ranged, _) = lifted(&ranged, &params(count(1), 1), &low);
        for n in THREADS {
            let case = format!("{n} threads, {behind:?}");
            let (got, _) = lifted(&skipped, &params(count(n), 1), &forced);
            assert_eq!(
                basis(&case, &got),
                basis("skip, one thread", &one),
                "{case}: skip"
            );
            let (got, _) = lifted(&ranged, &params(count(n), 1), &low);
            assert_eq!(
                basis(&case, &got),
                basis("range, one thread", &one_ranged),
                "{case}: range"
            );
        }
    }
    BEHIND_FORCED.set(Behind::Never);
}

/// Test 4, q-combine-beside-replays.1: with cofactors and the exact checker the replays run one
/// prime a job, on every count of `THREADS`: certified, the basis and the cofactor text those of
/// one thread; in lex the basis that of one thread.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn cofactors_and_lex() {
    for seed in 1..=2 {
        let text = wide(2, 40, seed);
        let mut one = params(count(1), seed);
        one.options.cofactors = true;
        one.options.checker = Some(CheckerMode::Exact);
        let a = groebner(&text, &one).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let mut lex = params(count(1), seed);
        lex.order = MonomialOrder::Lex;
        let l = groebner(&text, &lex).unwrap_or_else(|e| panic!("lex, seed {seed}: {e:?}"));
        for n in THREADS {
            let case = format!("seed {seed}, {n} threads");
            let mut many = one.clone();
            many.options.threads = count(n);
            let b = groebner(&text, &many).unwrap_or_else(|e| panic!("{case}: {e:?}"));
            assert_eq!((&b.basis, &b.cofactors), (&a.basis, &a.cofactors), "{case}");
            let mut lex_many = lex.clone();
            lex_many.options.threads = count(n);
            let b = groebner(&text, &lex_many).unwrap_or_else(|e| panic!("{case}, lex: {e:?}"));
            assert_eq!(b.basis, l.basis, "{case}, lex");
        }
    }
}

/// A report sink that raises its cancel at the first `combine` line that holds its text.
struct CancelAtCombine(Cancel, String);

impl Write for CancelAtCombine {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let line = String::from_utf8_lossy(buf);
        if line.contains(" combine ") && line.contains(&self.1) {
            self.0.set();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Test 5, q-combine-beside-replays.2: on 2 threads, on `WORKERS_REPLAY`, and on `MANY`,
/// `long()`: a cancel raised at the first `combine` line, with the jobs issued ahead in flight or
/// waiting at their workers, returns `Cancel`, and so does one raised at the `combine` line of a
/// prime past the one at which the lift on `MANY` threads keeps more jobs issued than its
/// threads; a deadline of 1 ms returns `Deadline`; a memory ceiling of one page returns `Memory`;
/// and a call after each returns the basis of the call on one thread.
#[test]
fn bounds_with_jobs_issued_ahead() {
    let text = long();
    let one = basis("one thread", &groebner(&text, &params(count(1), 1)));
    for n in [2, WORKERS_REPLAY, MANY] {
        let again = || basis("again", &groebner(&text, &params(count(n), 1)));
        let cancel = Cancel::new();
        let mut p = params(count(n), 1);
        p.options.cancel = Some(cancel.clone());
        p.options.report = true;
        let first = String::from(" combine ");
        p.options.report_sink = Some(ReportSink::new(CancelAtCombine(cancel, first)));
        let got = groebner(&text, &p).expect_err("a stopped call");
        assert_eq!(
            stop_of(&got).map(|s| s.0),
            Some(Stop::Cancel),
            "{n} threads: {got:?}"
        );
        assert_eq!(again(), one, "{n} threads, after the cancel");
        let cancel = Cancel::new();
        let mut p = params(count(n), 1);
        p.options.cancel = Some(cancel.clone());
        p.options.report = true;
        let late = 2 * (deeper_many() + MANY);
        let at = format!(" primes={late} ");
        p.options.report_sink = Some(ReportSink::new(CancelAtCombine(cancel, at)));
        let got = groebner(&text, &p).expect_err("a stopped call");
        assert_eq!(
            stop_of(&got).map(|s| s.0),
            Some(Stop::Cancel),
            "{n} threads, late: {got:?}"
        );
        assert_eq!(again(), one, "{n} threads, after the late cancel");
        let mut p = params(count(n), 1);
        p.options.deadline = Some(Duration::from_millis(1));
        let got = groebner(&text, &p).expect_err("a stopped call");
        assert_eq!(
            stop_of(&got).map(|s| s.0),
            Some(Stop::Deadline),
            "{n} threads: {got:?}"
        );
        assert_eq!(again(), one, "{n} threads, after the deadline");
        let mut p = params(count(n), 1);
        p.options.memory = Some(4096);
        let got = groebner(&text, &p).expect_err("a stopped call");
        assert_eq!(
            stop_of(&got).map(|s| s.0),
            Some(Stop::Memory),
            "{n} threads: {got:?}"
        );
        assert_eq!(again(), one, "{n} threads, after the ceiling");
    }
}

/// Test 6, q-combine-beside-replays.1 and .2: a panic of a worker's replay is resumed on the
/// call's thread with its payload, on every count of `THREADS` under every mode of `BEHINDS`:
/// the call's thread has run its record's first job, and the worker panics at a job issued
/// ahead.
#[test]
fn a_workers_panic_reaches_the_caller() {
    let text = wide(2, 120, 3);
    WORKER_PANICS.set(true);
    for behind in BEHINDS {
        BEHIND_FORCED.set(behind);
        for n in THREADS {
            let caught = panic::catch_unwind(|| lifted(&text, &params(count(n), 1), &[]).0);
            let payload = caught.expect_err("a worker panics at its first job");
            assert_eq!(
                payload.downcast_ref::<&str>(),
                Some(&"a worker's replay panics"),
                "{n} threads, {behind:?}"
            );
        }
    }
    BEHIND_FORCED.set(Behind::Never);
    WORKER_PANICS.set(false);
}

/// Test 7, q-combine-beside-replays.2: the jobs the lift keeps issued: one on one thread whatever
/// it has taken; on more than one thread a job a thread at a record's first job, so that the
/// first issue gives every thread a job, and never fewer once it has taken more; below
/// `WORKERS_REPLAY` threads a job a thread throughout, and from it on more than a job a thread
/// once the lift has taken more jobs than it has threads.
#[test]
fn the_jobs_kept_issued() {
    for taken in [0, 1, 100, 10_000] {
        assert_eq!(issued(1, taken), 1, "one thread, {taken} taken");
    }
    for n in 2..=2 * MANY {
        assert_eq!(issued(n, 0), n, "{n} threads");
        for taken in 1..=1000 {
            assert!(
                issued(n, taken) >= issued(n, taken - 1),
                "{n} threads, {taken} taken"
            );
        }
        match deeper(n) {
            None => assert!(
                n < WORKERS_REPLAY,
                "{n} threads keep {n} jobs issued throughout"
            ),
            Some(taken) => {
                assert!(
                    n >= WORKERS_REPLAY,
                    "{n} threads keep more from {taken} jobs on"
                );
                assert!(taken > n, "{n} threads keep more from {taken} jobs on");
            }
        }
    }
}

/// Test 8, q-combine-beside-replays.1 to .4: the call through `groebner` on `MANY` threads, as a
/// caller runs it, five calls of `long()` and of each edge case: the basis of the call on one
/// thread each time.
#[test]
fn the_call_as_a_caller_runs_it() {
    let mut texts: Vec<(String, String)> = EDGE
        .iter()
        .map(|&(name, text)| (name.to_owned(), text.to_owned()))
        .collect();
    texts.push(("long()".to_owned(), long()));
    for (name, text) in texts {
        let one = basis(&name, &groebner(&text, &params(count(1), 1)));
        for call in 0..5 {
            let case = format!("{name}, call {call}");
            assert_eq!(
                basis(&case, &groebner(&text, &params(count(MANY), 1))),
                one,
                "{case}"
            );
        }
    }
}
