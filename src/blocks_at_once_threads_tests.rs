//! blocks-at-once-threads, the item's test code: on more than one thread a plain round that takes
//! blocks at once, each thread a block of its own and the pivots set by compare and swap on the
//! round's board, returns the basis the call on one thread returns, the bounds of the call kept,
//! and on one thread the switch changes nothing (`iterations/0224-blocks-at-once-threads/plan.md`,
//! _Test code_, the item's, 1 to 4). The oracle is the call on one thread and its call report's
//! path. The systems are `systems::dense` and `reduce_threads_tests::edge`, of no family of the
//! instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds. Every test sets
//! `FANOUT_FORCED` and `AT_ONCE_FORCED` by `blocks_at_once_lanes_tests::forced`, so that every
//! round whose blocks may fan out takes blocks at once on more than one thread.

use std::panic::{self, AssertUnwindSafe};
use std::thread;
use std::time::{Duration, Instant};

use crate::blocks_at_once_lanes_tests::forced;
use crate::board::Board;
use crate::columns::Row;
use crate::crew::Crew;
use crate::fanned_blocks_eight_threads_band_tests::Pivotal;
use crate::fanned_blocks_eight_threads_tests::banded_fanned;
use crate::fanout::{self, AtOnce, HELPER_STOP_FORCED, Job, Lanes};
use crate::field::{Field, Gf31};
use crate::halt::Halt;
use crate::id::{MonoId, RowId};
use crate::q_replays_threads_tests::{COUNTS, MANY, basis, count};
use crate::reduce_threads_crew_tests::message;
use crate::reduce_threads_tests::{CancelAtRound, edge, params, path, report_of};
use crate::shared_round_setup_tests::BANDLESS;
use crate::shared_tests::{budget, stop_of};
use crate::systems::dense;
use crate::unshared_reduce_threads_tests::fanned;
use crate::{Cancel, ReportSink, Stop, groebner};

/// Test 1, blocks-at-once-threads.1, .2, .5, .6, and .9: `dense(6, 3, 65521, 1)`, signatures
/// off, whose plain rounds take blocks at once, on `MANY` threads, where the helpers contend most
/// for the supply and the board: the basis of the call on one thread, and some round line's
/// `fanned` past 0, the blocks the helpers took. On `dense(5, 3)` and smaller the call's thread
/// takes every block before a helper starts in many runs.
#[test]
fn calls_on_threads() {
    forced(true);
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let got = groebner(&text, &params(count(MANY), 1, false));
    assert_eq!(basis("many threads", &got), one);
    let r = report_of("many threads", &got);
    assert!(
        fanned(r).iter().any(|&f| f > Some(0)),
        "no helper took a block"
    );
    forced(false);
}

/// Test 2, blocks-at-once-threads.1: the edge cases over 65521, 2^31 − 1, 2^61 − 1, 2, and ℚ on 2,
/// 3, and 8 threads, signatures on and off: the basis of the call on one thread. Over 2^61 − 1,
/// 2, and ℚ no plain round combines rows (`matrix::combines_rows`, `f4::combines`), and the calls
/// take no block at once.
#[test]
fn edge_cases_on_threads() {
    forced(true);
    for p in [65521, 2_147_483_647, BANDLESS, 2, 0] {
        for (name, text) in edge(p) {
            for signatures in [true, false] {
                let case = format!("{name} over {p}, signatures {signatures}");
                let one = basis(&case, &groebner(&text, &params(count(1), 1, signatures)));
                for n in COUNTS {
                    let got = basis(&case, &groebner(&text, &params(count(n), 1, signatures)));
                    assert_eq!(got, one, "{case}, {n} threads");
                }
            }
        }
    }
    forced(false);
}

/// Test 3, blocks-at-once-threads.10: on 3 threads, signatures off, `dense(6, 3, 65521, 1)`, whose
/// plain rounds take blocks at once: a cancel the report's sink raises at the first `round` line
/// returns `Cancel`, a deadline of 1 ms `Deadline`, and a memory ceiling of one page `Memory`; a
/// call after each returns the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    forced(true);
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let again = || basis("again", &groebner(&text, &params(count(3), 1, false)));
    let cancel = Cancel::new();
    let mut p = params(count(3), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    forced(false);
}

/// Test 5, a helper's memory stop inside a block it holds (`HELPER_STOP_FORCED`):
/// `dense(6, 3, 65521, 1)` on 3 and 8 threads, signatures off, stops with `Memory`, not with
/// `Cancel`, the stop the helper's failure raises in the other threads, and long before the
/// deadline, at which a failure that kept its hold on the supply ended, its threads waiting for the
/// hold until then; a call after it returns the basis of the call on one thread.
#[test]
fn a_helper_memory_stop() {
    const DEADLINE: Duration = Duration::from_secs(20);
    forced(true);
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    for n in [3, 8] {
        let mut p = params(count(n), 1, false);
        p.options.deadline = Some(DEADLINE);
        HELPER_STOP_FORCED.set(true);
        let start = Instant::now();
        let got = groebner(&text, &p);
        let took = start.elapsed();
        HELPER_STOP_FORCED.set(false);
        let got = got.expect_err("a stopped call");
        assert_eq!(
            stop_of(&got).map(|(s, _)| s),
            Some(Stop::Memory),
            "{n} threads: {got:?}"
        );
        assert!(took < DEADLINE / 2, "{n} threads: the stop took {took:?}");
        let again = groebner(&text, &params(count(n), 1, false));
        assert_eq!(basis("again", &again), one, "{n} threads");
    }
    forced(false);
}

/// What ends the waits at the board of test 6.
#[derive(Clone, Copy, Debug)]
enum End {
    Outworked,
    Memory,
    Panic,
}

/// Test 6, blocks-at-once-threads.10: on 3 and 8 threads, `fanout::at_once` over a board whose
/// every column is claimed and never published, so that a thread whose combination is nonzero waits
/// at the board until the abort flag rises. A stop of the call's thread, `Outworked`, which waits
/// for the helpers to reach the board first, ends the helpers' waits, and a helper's memory stop
/// (`HELPER_STOP_FORCED`) ends the call's thread's: the call returns that stop. A helper's panic,
/// at its first draw, ends the call's thread's wait too (`crew::Raise`) and resumes there. A wait
/// that missed the flag would not return.
#[test]
fn a_wait_at_the_board_ends() {
    const WIDTH: usize = 64;
    let field = Gf31::new(65521).expect("a prime below 2^31");
    let pivots = Pivotal::new(WIDTH);
    // Row r is the column r alone, and the rows to reduce lead further left one after another.
    let cols: Vec<[MonoId; 1]> = (0..WIDTH).map(|c| [MonoId::at(c)]).collect();
    let rows: Vec<RowId> = (0..WIDTH).rev().map(RowId::at).collect();
    let coefs = [field.coef(1)];
    let (cols, coefs) = (&cols, &coefs);
    let source = move |r: RowId| (Row::Wide(&cols[r.index()]), &coefs[..]);
    for threads in [3, 8] {
        let crew = Crew::spawn(threads - 1).expect("the system starts the helpers");
        for end in [End::Outworked, End::Memory, End::Panic] {
            let case = format!("{threads} threads, {end:?}");
            let (outworked, memory, panics) = match end {
                End::Outworked => (true, false, false),
                End::Memory => (false, true, false),
                End::Panic => (false, false, true),
            };
            // A lane's generator is its number.
            let draw = |lane: &mut usize| {
                assert!(!panics || *lane == 0, "a helper's draw panics");
                coefs[0]
            };
            let mut board: Board<Gf31> = Board::new();
            board.reset(WIDTH, WIDTH).expect("a slot a column");
            assert!((0..WIDTH).all(|c| board.claim(c)), "{case}: a free board");
            let mut b = budget();
            let mut lanes: Lanes<Gf31> = Lanes::new();
            lanes.begin();
            lanes
                .ready(threads, Job::Single, WIDTH, &mut b)
                .expect("an unbounded budget");
            let round = AtOnce {
                rows: &rows,
                base: 4,
                bands: false,
                ends: (2, WIDTH),
                board: &board,
                draw: &draw,
            };
            HELPER_STOP_FORCED.set(memory);
            let got = panic::catch_unwind(AssertUnwindSafe(|| {
                fanout::at_once(
                    crew.claim(threads - 1),
                    &mut lanes,
                    &round,
                    (false, &field, &pivots, &source),
                    &mut (0..threads).collect::<Vec<usize>>(),
                    &mut b,
                    &|_, _| {
                        if outworked {
                            thread::sleep(Duration::from_millis(50));
                        }
                        outworked
                    },
                )
                .map(|_| ())
            }));
            HELPER_STOP_FORCED.set(false);
            match (end, got) {
                (End::Outworked, Ok(Err(Halt::Outworked)))
                | (End::Memory, Ok(Err(Halt::Stop(Stop::Memory)))) => {}
                (End::Panic, Err(payload)) => {
                    assert_eq!(
                        message(payload.as_ref()),
                        "a helper's draw panics",
                        "{case}"
                    );
                }
                (End::Outworked | End::Memory | End::Panic, got) => {
                    panic!("{case}: returned {got:?}");
                }
            }
        }
    }
}

/// Test 4, blocks-at-once-threads.15: on one thread the switches change nothing:
/// `dense(4, 3, 65521, 1)`, signatures off, with and without both switches, the same basis and
/// the same call report's path (`path`); and no round takes bands and fans out.
#[test]
fn one_thread_unchanged() {
    let text = dense(4, 3, 65521, 1);
    forced(false);
    let plain = groebner(&text, &params(count(1), 1, false));
    forced(true);
    let switched = groebner(&text, &params(count(1), 1, false));
    forced(false);
    assert_eq!(basis("switched", &switched), basis("plain", &plain));
    let (r0, r1) = (report_of("plain", &plain), report_of("switched", &switched));
    assert_eq!(path(r1), path(r0));
    assert!(!banded_fanned(r1), "a round fanned out on one thread");
}
