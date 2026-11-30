//! crew-tasks-at-once, the item's test code: every task sized by its claim, so that a call whose
//! claims all fall short, and a step beside a second task that holds some or all of the crew's
//! helpers, return what the call and the step on one thread return, the bounds of the call kept,
//! and on one thread the cap changes nothing (`iterations/0227-crew-tasks-at-once/plan.md`,
//! _Test code_, the item's 1 to 5). The oracle is the call and the step on one thread, whose
//! reduced Gröbner basis and whose rows are unique. The systems are `systems::dense`,
//! `reduce_threads_tests::systems`, and `reduce_threads_tests::edge`, and the matrices
//! `cyclic_gap_tests::Random`'s and `band_tests::Random`'s, of no family of the instance corpus
//! (`WORKFLOW.md`, step 5), each in milliseconds. Every test runs mode by mode, each mode the
//! switches that force one kind of spread step on more than one thread (`Mode`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use crate::attempt_windows_tests::TEST_WINDOW;
use crate::band_tests::reducer_of;
use crate::blocks_at_once_lanes_tests::forced;
use crate::budget::{Site, Spend};
use crate::cofactors::NoCofactors;
use crate::crew::{CLAIM_CAP, Crew};
use crate::crew_tasks_at_once_claims_tests::HELPERS;
use crate::cyclic_gap_tests::{Random, short};
use crate::fanout::FANOUT_FORCED;
use crate::field::Gf31;
use crate::gf2_packed_reduce_threads_tests::FORCED as PACKED_ROWS;
use crate::gf2_pair_update_threads_tests::FORCED as ENTER_BOUNDS;
use crate::lift::{ATTEMPT_FORCED, TEXT_FORCED, TEXT_PIECE_FORCED, WINDOW_FORCED};
use crate::local_column_tests::PRIMES;
use crate::matrix::{BACK_FORCED, Buffers};
use crate::monomial::Dense16;
use crate::order::Grevlex;
use crate::packed::split::SPLIT_FORCED;
use crate::packed::{BATCH_FORCED, PACK_FORCED};
use crate::pairs::{ENTER_FORCED, INDEX_FORCED};
use crate::q_replays_threads_tests::{basis, count};
use crate::rebuilt_reducer_tests::same;
use crate::reduce_threads_crew_tests::wait_for;
use crate::reduce_threads_share_tests::{keep, made, pivots, random, share_of};
use crate::reduce_threads_tests::{
    CHARACTERISTICS, CancelAtRound, edge, params, path, report_of, systems,
};
use crate::share::SHARE_FORCED;
use crate::shared_tests::{COMBINING, budget, stop_of};
use crate::symbolic_threads_batch_tests::{built, same_tables};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::dense;
use crate::tasks::{self, SPREAD_FORCED, Work};
use crate::waves::SYMBOLIC_FORCED;
use crate::{Cancel, ReportSink, Stop, groebner};

/// The caps of test 1 on eight threads: no helper, one, one short of every helper, and no cap.
const CAPS8: [Option<usize>; 4] = [Some(0), Some(1), Some(6), None];

/// The caps of test 1 on three threads: no helper, and no cap.
const CAPS3: [Option<usize>; 2] = [Some(0), None];

/// The caps of test 2 on three and eight threads: no helper, one, and no cap.
const CAPS: [Option<usize>; 3] = [Some(0), Some(1), None];

/// The pieces of test 3's task of `tasks::run`.
const PIECES: usize = 64;

/// The kinds of spread step, each forced on more than one thread by switches of its own.
#[derive(Clone, Copy, Debug)]
enum Mode {
    /// The sweeps shared by column ranges.
    Shared,
    /// The blocks' combinations fanned out.
    Fanned,
    /// The blocks at once.
    AtOnce,
    /// Over GF(2) the packed rows in batches, and the packed back-substitution split.
    Packed,
    /// The back-substitution's and the last inter-reduction's batches.
    Batches,
    /// Symbolic preprocessing's batches and every task of `tasks::run`.
    Symbolic,
    /// The pair updates' batches and their index.
    Updates,
    /// Over ℚ the lift's windows of attempts and the basis text's pieces.
    Lift,
}

/// Every mode.
const MODES: [Mode; 8] = [
    Mode::Shared,
    Mode::Fanned,
    Mode::AtOnce,
    Mode::Packed,
    Mode::Batches,
    Mode::Symbolic,
    Mode::Updates,
    Mode::Lift,
];

/// Sets `mode`'s switches on this thread where `on` holds, and clears them where it does not.
fn set(mode: Mode, on: bool) {
    match mode {
        Mode::Shared => SHARE_FORCED.set(on),
        Mode::Fanned => FANOUT_FORCED.set(on),
        Mode::AtOnce => forced(on),
        Mode::Packed => {
            PACK_FORCED.set(on.then_some(true));
            BATCH_FORCED.set(on.then_some(PACKED_ROWS));
            SPLIT_FORCED.set(on);
        }
        Mode::Batches => BACK_FORCED.set(on),
        Mode::Symbolic => {
            SYMBOLIC_FORCED.set(on);
            SPREAD_FORCED.set(on);
        }
        Mode::Updates => {
            ENTER_FORCED.set(on.then_some(ENTER_BOUNDS));
            INDEX_FORCED.set(on.then_some(true));
        }
        Mode::Lift => {
            ATTEMPT_FORCED.set(on);
            WINDOW_FORCED.set(on.then_some(TEST_WINDOW));
            TEXT_FORCED.set(on);
            TEXT_PIECE_FORCED.set(on.then_some(1));
        }
    }
}

/// `f` with `mode`'s switches set and `CLAIM_CAP` at `cap` on this thread, each cleared after.
fn under<T>(mode: Mode, cap: Option<usize>, f: impl FnOnce() -> T) -> T {
    set(mode, true);
    CLAIM_CAP.set(cap);
    let out = f();
    CLAIM_CAP.set(None);
    set(mode, false);
    out
}

/// The systems of test 1 under `seed`, each with its name and the modes it runs in:
/// `reduce_threads_tests::systems` over each of its characteristics in every mode, and
/// `dense(6, 3, p, seed)` over each of `COMBINING` in the modes of the blocks' combinations, whose
/// bound these primes pass. In the other modes the dense systems took most of the test's time.
fn cases(seed: u64) -> Vec<(String, String, &'static [Mode])> {
    let mut out: Vec<(String, String, &'static [Mode])> = CHARACTERISTICS
        .iter()
        .flat_map(|&p| systems(p, seed))
        .map(|(name, text)| (name, text, &MODES[..]))
        .collect();
    out.extend(COMBINING.iter().map(|&p| {
        let name = format!("dense(6, 3, {p}, {seed})");
        (
            name,
            dense(6, 3, p, seed),
            &[Mode::Fanned, Mode::AtOnce][..],
        )
    }));
    out
}

/// Test 1, crew-tasks-at-once.7, .8, and .11: `cases(1)`, signatures off and on, in its modes, on
/// 8 threads with each cap of `CAPS8` and on 3 threads with each of `CAPS3`: the basis of the call
/// on one thread.
#[test]
fn calls_with_every_claim_short() {
    let seed = 1;
    for (name, text, modes) in cases(seed) {
        for signatures in [false, true] {
            let case = format!("{name}, signatures {signatures}");
            let one = basis(&case, &groebner(&text, &params(count(1), seed, signatures)));
            for &mode in modes {
                for (n, caps) in [(8, &CAPS8[..]), (3, &CAPS3[..])] {
                    for &cap in caps {
                        let at = format!("{case}, {mode:?}, {n} threads, cap {cap:?}");
                        let got = under(mode, cap, || {
                            groebner(&text, &params(count(n), seed, signatures))
                        });
                        assert_eq!(basis(&at, &got), one, "{at}");
                    }
                }
            }
        }
    }
}

/// Test 2, crew-tasks-at-once.7 and .9: the edge cases over 65521, 2^31 − 1, 2^61 − 1, 2, and ℚ on
/// 3 and 8 threads, each cap of `CAPS`, signatures off and on, in each mode: the basis of the call
/// on one thread.
#[test]
fn edge_cases_with_every_claim_short() {
    for p in [65521, 2_147_483_647, 2_305_843_009_213_693_951, 2, 0] {
        for (name, text) in edge(p) {
            for signatures in [false, true] {
                let case = format!("{name} over {p}, signatures {signatures}");
                let one = basis(&case, &groebner(&text, &params(count(1), 1, signatures)));
                for mode in MODES {
                    for n in [3, 8] {
                        for cap in CAPS {
                            let at = format!("{case}, {mode:?}, {n} threads, cap {cap:?}");
                            let got = under(mode, cap, || {
                                groebner(&text, &params(count(n), 1, signatures))
                            });
                            assert_eq!(basis(&at, &got), one, "{at}");
                        }
                    }
                }
            }
        }
    }
}

/// Raises its flag at its drop, so that a second task's parts return however the test leaves.
struct Done<'a>(&'a AtomicBool);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// `f` run on this thread while a second thread runs a task over `held` of `crew`'s helpers,
/// whose parts wait until `f` has returned: the second task's claim holds `held` helpers, and its
/// parts have all begun before `f` starts.
fn beside<T>(crew: &Crew, held: usize, f: impl FnOnce() -> T) -> T {
    let returned = AtomicBool::new(false);
    let begun = AtomicUsize::new(0);
    thread::scope(|s| {
        let second = s.spawn(|| {
            let claim = crew.claim(held);
            assert_eq!(claim.helpers(), held, "the second task's claim");
            claim.run(
                &|_| {
                    begun.fetch_add(1, Ordering::SeqCst);
                    wait_for("a part of the second task", || {
                        returned.load(Ordering::SeqCst)
                    });
                },
                || (),
            );
        });
        let done = Done(&returned);
        wait_for("the second task's parts begin", || {
            begun.load(Ordering::SeqCst) == held
        });
        let out = f();
        drop(done);
        second.join().expect("the second task returns");
        out
    })
}

/// The task of test 3 over `tasks::run`: piece k writes k² + 1 at its slot.
struct Squares(Vec<AtomicU64>);

impl Work for Squares {
    fn count(&self) -> usize {
        self.0.len()
    }

    fn run<S: Spend>(&self, k: usize, spend: &mut S) -> Result<(), Stop> {
        let k64 = u64::try_from(k).expect("a piece's index fits a u64");
        self.0[k].store(k64 * k64 + 1, Ordering::Relaxed);
        spend.spend(1, Site::Columns)
    }
}

/// Test 3, crew-tasks-at-once.1, .2, .7, .8, and .10: on a crew of 7, while a second task holds 3
/// helpers, then 7, and then none: a `tasks::run` of `PIECES` pieces runs every piece once on the
/// helpers left, 4, 0, and 7; twin random matrices of `PRIMES` built on a budget of 8 threads with
/// that crew, every batch spread, make the matrix and the table of the build on one thread; and
/// the rows of `reduce_threads_share_tests::random` matrices over `Gf31` at 65521, seeds 0 to 19,
/// reduced by a reducer that shares its sweeps over that crew, make the rows and pivots of one
/// that does not.
#[test]
fn steps_beside_a_second_task() {
    let crew = Arc::new(Crew::spawn(HELPERS).expect("the system starts the helpers"));
    for held in [3, HELPERS, 0] {
        let name = format!("{held} helpers held");
        let squares = Squares((0..PIECES).map(|_| AtomicU64::new(0)).collect());
        let ran = beside(&crew, held, || {
            tasks::run(&squares, &crew, Site::Columns, &mut budget())
        })
        .expect("a budget with no bound");
        assert_eq!(ran, HELPERS - held, "{name}: the helpers the task ran on");
        for (k, slot) in squares.0.iter().enumerate() {
            let k64 = u64::try_from(k).expect("a piece's index fits a u64");
            assert_eq!(
                slot.load(Ordering::Relaxed),
                k64 * k64 + 1,
                "{name}: piece {k}"
            );
        }
        for p in PRIMES {
            for seed in 1..=4 {
                let case = format!("{name}, p {p}, seed {seed}");
                let mut a = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                let mut b = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                let given: Vec<_> = a.matrix.rows[..a.matrix.given].to_vec();
                let ma = built(&mut a, &Grevlex, &given, &mut Buffers::new(), &mut budget())
                    .expect("a budget with no bound");
                let mut crewed = on_threads(HELPERS + 1, false, None);
                crewed.set_crew(Arc::clone(&crew));
                let mb = beside(&crew, held, || {
                    under(Mode::Symbolic, None, || {
                        built(&mut b, &Grevlex, &given, &mut Buffers::new(), &mut crewed)
                    })
                })
                .expect("a budget with no bound");
                same(&case, &ma, &mb);
                same_tables(&case, &a, &b);
            }
        }
        for seed in 0..20 {
            let case = format!("{name}, shared rows, seed {seed}");
            let m = random(Gf31::new(65521).expect("a prime"), seed);
            let (mut shared, rest) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
            let (mut one, _) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
            // Each reducer counts the entries its budget counted since its last row, so it runs
            // every row under one budget of its own.
            let (mut b1, mut b2) = (budget(), budget());
            beside(&crew, held, || {
                under(Mode::Shared, None, || {
                    shared.sharing(share_of(&m, &crew));
                    for &r in &rest {
                        let lead = m.matrix.row(r).lead();
                        let x = shared
                            .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b1)
                            .expect("no bound stops the row");
                        let y = one
                            .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b2)
                            .expect("no bound stops the row");
                        assert_eq!(
                            (x.row, &x.cols, &x.coefs),
                            (y.row, &y.cols, &y.coefs),
                            "{case}: row {r}"
                        );
                        assert_eq!(keep(&mut shared, x), keep(&mut one, y), "{case}: row {r}");
                    }
                });
            });
            assert_eq!(made(&shared), made(&one), "{case}: rows made");
            assert_eq!(pivots(&shared), pivots(&one), "{case}: pivots");
        }
    }
}

/// Test 4, crew-tasks-at-once.7: on 3 and 8 threads with `CLAIM_CAP` at 1, signatures off,
/// `dense(6, 3, 65521, 1)` in each mode: a cancel the report's sink raises at the first `round`
/// line returns `Cancel`, a deadline of 1 ms `Deadline`, and a memory ceiling of one page
/// `Memory`; a call after each returns the basis of the call on one thread.
#[test]
fn bounds_with_every_claim_short() {
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    for mode in MODES {
        for n in [3, 8] {
            let case = format!("{mode:?}, {n} threads");
            under(mode, Some(1), || {
                let again = || basis(&case, &groebner(&text, &params(count(n), 1, false)));
                let cancel = Cancel::new();
                let mut p = params(count(n), 1, false);
                p.options.cancel = Some(cancel.clone());
                p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
                let got = groebner(&text, &p).expect_err("a stopped call");
                let stop = stop_of(&got).map(|s| s.0);
                assert_eq!(stop, Some(Stop::Cancel), "{case}: {got:?}");
                assert_eq!(again(), one, "{case}: after the cancel");
                let mut p = params(count(n), 1, false);
                p.options.deadline = Some(Duration::from_millis(1));
                let got = groebner(&text, &p).expect_err("a stopped call");
                let stop = stop_of(&got).map(|s| s.0);
                assert_eq!(stop, Some(Stop::Deadline), "{case}: {got:?}");
                assert_eq!(again(), one, "{case}: after the deadline");
                let mut p = params(count(n), 1, false);
                p.options.memory = Some(4096);
                let got = groebner(&text, &p).expect_err("a stopped call");
                let stop = stop_of(&got).map(|s| s.0);
                assert_eq!(stop, Some(Stop::Memory), "{case}: {got:?}");
                assert_eq!(again(), one, "{case}: after the ceiling");
            });
        }
    }
}

/// Test 5, crew-tasks-at-once.11: on one thread the cap changes nothing: `dense(6, 3, 65521,
/// seed)`, seeds 1 to 3, signatures off and on, under `CLAIM_CAP` at 0 and with no cap, the same
/// basis and the same call report's path (`path`).
#[test]
fn one_thread_unchanged() {
    for seed in 1..=3 {
        for signatures in [false, true] {
            let name = format!("dense(6, 3, 65521, {seed}), signatures {signatures}");
            let text = dense(6, 3, 65521, seed);
            let plain = groebner(&text, &params(count(1), seed, signatures));
            CLAIM_CAP.set(Some(0));
            let capped = groebner(&text, &params(count(1), seed, signatures));
            CLAIM_CAP.set(None);
            assert_eq!(basis(&name, &capped), basis(&name, &plain), "{name}");
            let (r0, r1) = (report_of(&name, &plain), report_of(&name, &capped));
            assert_eq!(path(r1), path(r0), "{name}");
        }
    }
}
