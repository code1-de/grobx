//! crew-tasks-at-once, sub-item 1, the crate's test code: a task runs over the helpers it claims,
//! the lowest idle ones, several tasks at once over helpers of their own, a task run from `own` or
//! from a part of another, a helper idle again as its part returns, the panics of a task resumed
//! on the thread that ran it, and the test profile's `CLAIM_CAP`
//! (`iterations/0227-crew-tasks-at-once/plan.md`, _Test code_, sub-item 1's tests 1 to 9), and
//! claims on a crew past one word of idle helpers (test 10). The oracle is the crew's own count of
//! the parts that ran and of the threads they ran on.

use std::collections::HashSet;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use crate::crew::{CLAIM_CAP, Claim, Crew};
use crate::reduce_threads_crew_tests::{PATIENCE, message, wait_for};
use crate::systems::Rng;

/// The helpers of the crews of tests 1 to 8. `crew_tasks_at_once_tests.rs` takes it too.
pub(crate) const HELPERS: usize = 7;

/// The helpers of test 10's crew: three words of idle helpers, the last one of 2.
const WIDE: usize = 130;

/// The seeds of test 8's claimants, one a claimant.
const CLAIMANTS: [u64; 4] = [1, 2, 3, 4];

/// The claims each claimant of test 8 runs.
const CLAIMS: usize = 300;

/// A crew of `helpers` helpers.
fn crew(helpers: usize) -> Crew {
    Crew::spawn(helpers).expect("the system starts the helpers")
}

/// Counts an arrival at a barrier of `n` and waits, past `PATIENCE` failing, until `n` have come:
/// whatever arrives waits for every other, so the barrier passes only where all run at once.
fn arrive(count: &AtomicUsize, n: usize) {
    count.fetch_add(1, Ordering::SeqCst);
    wait_for("a barrier", || count.load(Ordering::SeqCst) >= n);
}

/// Runs `claim` with parts that record their numbers and threads, and `own`; the parts by number,
/// each with its thread, and `own`'s result.
fn recorded<R>(
    claim: Claim<'_>,
    part: impl Fn(usize) + Sync,
    own: impl FnOnce() -> R,
) -> (Vec<(usize, ThreadId)>, R) {
    let ran: Mutex<Vec<(usize, ThreadId)>> = Mutex::new(Vec::new());
    let got = claim.run(
        &|i| {
            part(i);
            ran.lock()
                .expect("no part panics")
                .push((i, thread::current().id()));
        },
        own,
    );
    let mut ran = ran.into_inner().expect("no part panics");
    ran.sort_by_key(|&(i, _)| i);
    (ran, got)
}

/// The thread each part of a full claim of `crew` runs on, by part number: entry i − 1 is part
/// i's, helper i − 1's thread.
fn threads_of(crew: &Crew) -> Vec<ThreadId> {
    let claim = crew.claim(crew.helpers());
    assert_eq!(
        claim.helpers(),
        crew.helpers(),
        "a full claim of an idle crew"
    );
    let (ran, ()) = recorded(claim, |_| {}, || ());
    ran.into_iter().map(|(_, id)| id).collect()
}

/// Test 1, crew-tasks-at-once.2, .3, .9, and .11: on an idle crew of 7, a claim of k for k in 0 to
/// 7 holds k helpers, and its run runs parts 1 to k once each on the threads of a full claim's
/// parts 1 to k, never the caller's, and returns `own`'s value; a claim of none runs `own` alone.
/// Under `CLAIM_CAP` of 2 a claim of 7 holds 2, and on another thread, which the switch does not
/// reach, 7.
#[test]
fn claims_on_an_idle_crew() {
    let crew = crew(HELPERS);
    let full = threads_of(&crew);
    let caller = thread::current().id();
    for k in 0..=HELPERS {
        let claim = crew.claim(k);
        assert_eq!(claim.helpers(), k, "a claim of {k}");
        let (ran, got) = recorded(claim, |_| {}, || 10 + k);
        assert_eq!(got, 10 + k, "a claim of {k}: own's value");
        let parts: Vec<usize> = ran.iter().map(|&(i, _)| i).collect();
        assert_eq!(
            parts,
            (1..=k).collect::<Vec<_>>(),
            "a claim of {k}: its parts"
        );
        let threads: Vec<ThreadId> = ran.iter().map(|&(_, id)| id).collect();
        assert_eq!(threads, full[..k], "a claim of {k}: the lowest helpers");
        assert!(
            !threads.contains(&caller),
            "a claim of {k}: a part on the caller"
        );
    }
    CLAIM_CAP.set(Some(2));
    assert_eq!(crew.claim(HELPERS).helpers(), 2, "a claim under a cap of 2");
    assert_eq!(crew.claim(1).helpers(), 1, "a claim of 1 under a cap of 2");
    let elsewhere = thread::scope(|s| {
        s.spawn(|| crew.claim(HELPERS).helpers())
            .join()
            .expect("the other thread claims")
    });
    assert_eq!(
        elsewhere, HELPERS,
        "a claim on a thread the cap does not reach"
    );
    CLAIM_CAP.set(Some(0));
    assert_eq!(crew.claim(HELPERS).helpers(), 0, "a claim under a cap of 0");
    CLAIM_CAP.set(None);
    assert_eq!(
        crew.claim(HELPERS).helpers(),
        HELPERS,
        "a claim without a cap"
    );
}

/// Test 2, crew-tasks-at-once.2 and .3: with a claim of 3 held, a claim of 7 holds the other 4,
/// whose parts run on a full claim's threads of parts 4 to 7; with both held a claim of 1 holds
/// none; once both are dropped a claim of 7 holds 7.
#[test]
fn a_held_claim() {
    let crew = crew(HELPERS);
    let full = threads_of(&crew);
    let held = crew.claim(3);
    assert_eq!(held.helpers(), 3, "the held claim");
    let rest = crew.claim(HELPERS);
    assert_eq!(rest.helpers(), 4, "the claim beside it");
    let both = crew.claim(1);
    assert_eq!(both.helpers(), 0, "a claim beside both");
    drop(both);
    let (ran, ()) = recorded(rest, |_| {}, || ());
    let threads: Vec<ThreadId> = ran.iter().map(|&(_, id)| id).collect();
    assert_eq!(threads, full[3..], "the claim beside the held one");
    let again = crew.claim(HELPERS);
    assert_eq!(again.helpers(), 4, "the run gave its helpers back");
    drop(again);
    drop(held);
    assert_eq!(
        crew.claim(HELPERS).helpers(),
        HELPERS,
        "every claim dropped"
    );
}

/// Test 3, crew-tasks-at-once.1: on a crew of 7 two threads at once run a claim of 3 and a claim
/// of 4, each part and each `own` waiting at one barrier of 9 before it returns: both runs return,
/// every part ran once, and the two tasks ran on 7 threads, neither claimant's.
#[test]
fn two_tasks_from_two_threads() {
    let crew = crew(HELPERS);
    let count = AtomicUsize::new(0);
    let n = HELPERS + 2;
    let (a, b) = thread::scope(|s| {
        let run = |want: usize| {
            let (crew, count) = (&crew, &count);
            s.spawn(move || {
                let claim = crew.claim(want);
                assert_eq!(claim.helpers(), want, "a claim of {want} beside the other");
                let (ran, ()) = recorded(claim, |_| arrive(count, n), || arrive(count, n));
                (ran, thread::current().id())
            })
        };
        let (a, b) = (run(3), run(4));
        (
            a.join().expect("the first task returns"),
            b.join().expect("the second task returns"),
        )
    });
    assert_eq!(a.0.iter().map(|&(i, _)| i).collect::<Vec<_>>(), [1, 2, 3]);
    assert_eq!(
        b.0.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    let threads: HashSet<ThreadId> = a.0.iter().chain(&b.0).map(|&(_, id)| id).collect();
    assert_eq!(threads.len(), HELPERS, "a helper a part");
    assert!(
        !threads.contains(&a.1) && !threads.contains(&b.1),
        "a part on a claimant"
    );
}

/// Test 4, crew-tasks-at-once.1 and .2: a claim of 3 whose `own` runs a claim of 7, which holds
/// the other 4, its parts and its `own` at a barrier of 8 with the outer task's parts: both runs
/// return, the inner first.
#[test]
fn a_task_from_own() {
    let crew = crew(HELPERS);
    let count = AtomicUsize::new(0);
    let n = HELPERS + 1;
    let outer = crew.claim(3);
    let (ran, inner) = recorded(
        outer,
        |_| arrive(&count, n),
        || {
            let inner = crew.claim(HELPERS);
            assert_eq!(inner.helpers(), 4, "the inner claim");
            recorded(inner, |_| arrive(&count, n), || arrive(&count, n)).0
        },
    );
    assert_eq!(ran.len(), 3, "the outer parts");
    assert_eq!(inner.len(), 4, "the inner parts");
    assert_eq!(count.load(Ordering::SeqCst), n, "every arrival");
}

/// Test 5, crew-tasks-at-once.1 and .2: a claim of 2 whose part 1 runs a claim of 7, which holds
/// the other 5, its parts and its `own` at a barrier of 7 with the outer part 2: all return, and
/// the outer run returns once part 1's task has.
#[test]
fn a_task_from_a_part() {
    let crew = crew(HELPERS);
    let count = AtomicUsize::new(0);
    let n = HELPERS;
    let inner = AtomicUsize::new(0);
    let outer = crew.claim(2);
    let (ran, ()) = recorded(
        outer,
        |i| {
            if i == 1 {
                let claim = crew.claim(HELPERS);
                assert_eq!(claim.helpers(), 5, "the claim of part 1");
                let (theirs, ()) = recorded(claim, |_| arrive(&count, n), || arrive(&count, n));
                inner.store(theirs.len(), Ordering::SeqCst);
            } else {
                arrive(&count, n);
            }
        },
        || (),
    );
    assert_eq!(ran.len(), 2, "the outer parts");
    assert_eq!(inner.load(Ordering::SeqCst), 5, "part 1's task ran first");
}

/// Test 6, crew-tasks-at-once.6: in a claim of 7 parts 1 to 6 wait for a flag and part 7 returns
/// at once; `own` claims 1 until it holds a helper, which is part 7's thread, runs a task on it
/// while parts 1 to 6 still wait, then raises the flag: every run returns.
#[test]
fn a_helper_idle_as_its_part_returns() {
    let crew = crew(HELPERS);
    let full = threads_of(&crew);
    let raised = AtomicBool::new(false);
    let waiting = AtomicUsize::new(0);
    let claim = crew.claim(HELPERS);
    let (_, second) = recorded(
        claim,
        |i| {
            if i < HELPERS {
                waiting.fetch_add(1, Ordering::SeqCst);
                wait_for("a part waits for the flag", || {
                    raised.load(Ordering::SeqCst)
                });
            }
        },
        || {
            wait_for("parts 1 to 6 wait", || {
                waiting.load(Ordering::SeqCst) == HELPERS - 1
            });
            let start = Instant::now();
            let one = loop {
                let one = crew.claim(1);
                if one.helpers() == 1 {
                    break one;
                }
                drop(one);
                assert!(
                    start.elapsed() < PATIENCE,
                    "part 7's helper never came back"
                );
                std::hint::spin_loop();
            };
            let (ran, ()) = recorded(one, |_| {}, || ());
            raised.store(true, Ordering::SeqCst);
            ran
        },
    );
    assert_eq!(second.len(), 1, "the second task's part");
    assert_eq!(second[0].1, full[HELPERS - 1], "part 7's helper");
}

/// Test 7, reduce-threads.14 and crew-tasks-at-once.5: a part of a task run from `own` panics, and
/// `own` catches it from its run while the outer task's parts wait for a flag `own` raises after;
/// a part of a task run from a part panics, and the outer run resumes it on the caller once every
/// other part has returned; then the crew runs a claim of 7 whole.
#[test]
fn panics_of_tasks_at_once() {
    let crew = crew(HELPERS);
    let raised = AtomicBool::new(false);
    let returned = AtomicUsize::new(0);
    crew.claim(3).run(
        &|_| {
            wait_for("an outer part waits for the flag", || {
                raised.load(Ordering::SeqCst)
            });
            returned.fetch_add(1, Ordering::SeqCst);
        },
        || {
            let got = panic::catch_unwind(AssertUnwindSafe(|| {
                crew.claim(4)
                    .run(&|i| assert!(i != 2, "inner part {i} panics"), || ());
            }));
            let payload = got.expect_err("the inner part's panic reaches own");
            assert_eq!(message(payload.as_ref()), "inner part 2 panics");
            raised.store(true, Ordering::SeqCst);
        },
    );
    assert_eq!(
        returned.load(Ordering::SeqCst),
        3,
        "the outer parts went on"
    );
    let returned = AtomicUsize::new(0);
    let got = panic::catch_unwind(AssertUnwindSafe(|| {
        crew.claim(2).run(
            &|i| {
                if i == 1 {
                    crew.claim(5).run(
                        &|j| {
                            assert!(j != 3, "part {j} of part 1 panics");
                            thread::sleep(Duration::from_millis(20));
                            returned.fetch_add(1, Ordering::SeqCst);
                        },
                        || (),
                    );
                } else {
                    thread::sleep(Duration::from_millis(20));
                    returned.fetch_add(1, Ordering::SeqCst);
                }
            },
            || (),
        );
    }));
    let payload = got.expect_err("the panic of part 1's task reaches the caller");
    assert_eq!(message(payload.as_ref()), "part 3 of part 1 panics");
    assert_eq!(
        returned.load(Ordering::SeqCst),
        5,
        "the other parts returned first"
    );
    let after = AtomicUsize::new(0);
    let claim = crew.claim(HELPERS);
    assert_eq!(
        claim.helpers(),
        HELPERS,
        "every helper idle after the panics"
    );
    claim.run(
        &|_| {
            after.fetch_add(1, Ordering::SeqCst);
        },
        || (),
    );
    assert_eq!(
        after.load(Ordering::SeqCst),
        HELPERS,
        "the crew runs after the panics"
    );
}

/// Test 8, crew-tasks-at-once.1, .4, and .6: four threads at once, each running `CLAIMS` claims
/// of a size drawn in 0 to 4: each task's parts ran once each, on threads of their own other than
/// its claimant's, and every claimant returned within `PATIENCE`.
#[test]
fn many_claims_at_once() {
    let crew = Arc::new(crew(HELPERS));
    let (sent, done) = mpsc::channel();
    for c in CLAIMANTS {
        let (crew, sent) = (Arc::clone(&crew), sent.clone());
        thread::spawn(move || {
            let mut rng = Rng::new(c);
            let me = thread::current().id();
            for run in 0..CLAIMS {
                let want = usize::try_from(rng.below(5)).expect("a draw below 5");
                let claim = crew.claim(want);
                let k = claim.helpers();
                assert!(k <= want, "claimant {c}, run {run}: {k} helpers of {want}");
                let (ran, ()) = recorded(claim, |_| {}, || ());
                let parts: Vec<usize> = ran.iter().map(|&(i, _)| i).collect();
                assert_eq!(
                    parts,
                    (1..=k).collect::<Vec<_>>(),
                    "claimant {c}, run {run}"
                );
                let threads: HashSet<ThreadId> = ran.iter().map(|&(_, id)| id).collect();
                assert_eq!(threads.len(), k, "claimant {c}, run {run}: a helper a part");
                assert!(
                    !threads.contains(&me),
                    "claimant {c}, run {run}: a part on it"
                );
            }
            sent.send(c).expect("the test waits for every claimant");
        });
    }
    drop(sent);
    for _ in CLAIMANTS {
        done.recv_timeout(PATIENCE)
            .expect("each claimant returns within PATIENCE, its asserts passed");
    }
}

/// Test 9, crew-tasks-at-once.2, .9, and reduce-threads.7: a crew of one helper: a claim of 1
/// holds it, and a claim of 1 from its `own` holds none and runs its `own` alone; a crew whose
/// helpers a held claim kept idle until they parked, dropped once the claim is, returns within
/// 1 s.
#[test]
fn a_crew_of_one_helper_and_a_drop() {
    let one = crew(1);
    let claim = one.claim(1);
    assert_eq!(claim.helpers(), 1, "the one helper");
    let parts = AtomicUsize::new(0);
    let inner = claim.run(
        &|_| {
            parts.fetch_add(1, Ordering::SeqCst);
        },
        || {
            let inner = one.claim(1);
            assert_eq!(inner.helpers(), 0, "the one helper is the outer task's");
            inner.run(&|_| panic!("a part of a claim of none runs"), || 5)
        },
    );
    assert_eq!(inner, 5, "the inner own's value");
    assert_eq!(parts.load(Ordering::SeqCst), 1, "the outer part");
    let crew = crew(HELPERS);
    let held = crew.claim(HELPERS);
    thread::sleep(Duration::from_millis(50));
    drop(held);
    let start = Instant::now();
    drop(crew);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "the drop took {took:?}",
        took = start.elapsed()
    );
}

/// Test 10, crew-tasks-at-once.2 and .3, past one word of idle helpers: on a crew of 130 a full
/// claim's parts run on 130 threads; a claim of k about the words' ends, dropped or run, holds k
/// helpers, runs parts 1 to k once each on the lowest, and gives every one back; a claim of 200
/// holds 130; beside a held claim of 60 a claim of 10 takes helpers of two words, and beside one of
/// 128 a claim of all takes the third word's two alone.
#[test]
fn claims_past_one_word() {
    let crew = crew(WIDE);
    let full = threads_of(&crew);
    let distinct: HashSet<ThreadId> = full.iter().copied().collect();
    assert_eq!(distinct.len(), WIDE, "a helper a part of a full claim");
    let idle = |when: &str| assert_eq!(crew.claim(WIDE).helpers(), WIDE, "{when}");
    for k in [64, 65, 128, 129, WIDE] {
        assert_eq!(crew.claim(k).helpers(), k, "a claim of {k}");
        idle(&format!("a claim of {k} dropped"));
        let (ran, ()) = recorded(crew.claim(k), |_| {}, || ());
        let parts: Vec<usize> = ran.iter().map(|&(i, _)| i).collect();
        assert_eq!(
            parts,
            (1..=k).collect::<Vec<_>>(),
            "a claim of {k}: its parts"
        );
        let threads: Vec<ThreadId> = ran.iter().map(|&(_, id)| id).collect();
        assert_eq!(threads, full[..k], "a claim of {k}: the lowest helpers");
        idle(&format!("a claim of {k} run"));
    }
    assert_eq!(crew.claim(200).helpers(), WIDE, "a claim past the crew");
    for (held, want, got) in [(60, 10, 10), (128, WIDE, 2)] {
        let first = crew.claim(held);
        let beside = crew.claim(want);
        assert_eq!(beside.helpers(), got, "a claim beside one of {held}");
        let (ran, ()) = recorded(beside, |_| {}, || ());
        let threads: Vec<ThreadId> = ran.iter().map(|&(_, id)| id).collect();
        assert_eq!(
            threads,
            full[held..held + got],
            "the helpers beside a claim of {held}"
        );
        drop(first);
        idle(&format!("the claim of {held} dropped"));
    }
}
