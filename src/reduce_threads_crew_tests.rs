//! reduce-threads, sub-item 1, the crate's test code: the call's crew runs each part once, on a
//! helper of its own, at once with the call's thread; a panic waits for the parts; a crew ends
//! with its drop; the field's row operations at a first column write what the operations of the
//! whole dense row write (`iterations/0185-reduce-threads/plan.md`, _Test code_, the first
//! sub-item's tests 1 to 4); and a budget keeps the call's threads and crew (test 5, log 0185-2).

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow columns below 2^16 and draws"
)]

use std::collections::{BTreeSet, HashSet};
use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use crate::Cancel;
use crate::budget::Budget;
use crate::crew::Crew;
use crate::field::{BAND, Field, Gf2, Gf31, Gf31Pair, Gf64, Gf64Pair};
use crate::gf2_field_tests::WIDTH;
use crate::id::MonoId;
use crate::systems::Rng;

/// The longest a test waits for a crew's threads before it fails.
/// `crew_tasks_at_once_claims_tests.rs` takes it too.
pub(crate) const PATIENCE: Duration = Duration::from_secs(10);

/// The runs of each count of helpers used in test 1.
const RUNS: usize = 200;

/// Spins until `done` holds, failing the test past `PATIENCE`. `crew_tasks_at_once_tests.rs` and
/// `crew_tasks_at_once_claims_tests.rs` take it too.
pub(crate) fn wait_for(what: &str, done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < PATIENCE,
            "{what}: waited past {PATIENCE:?}"
        );
        std::hint::spin_loop();
    }
}

/// Test 1, reduce-threads.7 and .14: crews of 1, 3, and 7 helpers, each count of helpers used
/// `RUNS` times: every part runs once, on a helper of its own other than the caller's thread, at
/// once with `own`, which raises the flag each part waits for and waits for every part to start;
/// the run of a claim of an idle crew returns `own`'s value. A sleep every tenth run lets the helpers park, and the next run
/// wakes them.
#[test]
fn a_crew_runs_each_part_once() {
    let caller = thread::current().id();
    for helpers in [1, 3, 7] {
        let crew = Crew::spawn(helpers).expect("the system starts the helpers");
        assert_eq!(crew.helpers(), helpers);
        for used in 1..=helpers {
            for run in 0..RUNS {
                if run % 10 == 9 {
                    thread::sleep(Duration::from_millis(2));
                }
                let name = format!("helpers {helpers}, used {used}, run {run}");
                let raised = AtomicBool::new(false);
                let started = AtomicUsize::new(0);
                let ran: Mutex<Vec<(usize, ThreadId)>> = Mutex::new(Vec::new());
                let part = |i: usize| {
                    started.fetch_add(1, Ordering::SeqCst);
                    wait_for("a part waits for own", || raised.load(Ordering::SeqCst));
                    ran.lock()
                        .expect("no part panics")
                        .push((i, thread::current().id()));
                };
                let got = crew.claim(used).run(&part, || {
                    raised.store(true, Ordering::SeqCst);
                    wait_for("own waits for the parts", || {
                        started.load(Ordering::SeqCst) == used
                    });
                    used * RUNS + run
                });
                assert_eq!(got, used * RUNS + run, "{name}");
                let mut ran = ran.into_inner().expect("no part panics");
                ran.sort_by_key(|&(i, _)| i);
                let parts: Vec<usize> = ran.iter().map(|&(i, _)| i).collect();
                assert_eq!(parts, (1..=used).collect::<Vec<_>>(), "{name}");
                let threads: HashSet<ThreadId> = ran.iter().map(|&(_, id)| id).collect();
                assert_eq!(threads.len(), used, "{name}: a helper a part");
                assert!(!threads.contains(&caller), "{name}: no part on the caller");
            }
        }
    }
}

/// The message of a panic's payload, a `String` or a `&str`.
/// `crew_tasks_at_once_claims_tests.rs` takes it too.
pub(crate) fn message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default()
}

/// Test 2, reduce-threads.14: a part that panics, and an `own` that panics: the panic reaches the
/// caller once every other part has returned, and the crew runs a task after each.
#[test]
fn a_panic_waits_for_the_parts() {
    let crew = Crew::spawn(3).expect("the system starts the helpers");
    let returned = AtomicUsize::new(0);
    let got = panic::catch_unwind(AssertUnwindSafe(|| {
        crew.claim(3).run(
            &|i| {
                assert!(i != 2, "part {i} panics");
                thread::sleep(Duration::from_millis(20));
                returned.fetch_add(1, Ordering::SeqCst);
            },
            || (),
        );
    }));
    let payload = got.expect_err("the part's panic reaches the caller");
    assert_eq!(message(payload.as_ref()), "part 2 panics");
    assert_eq!(
        returned.load(Ordering::SeqCst),
        2,
        "the other parts returned first"
    );
    let returned = AtomicUsize::new(0);
    let got = panic::catch_unwind(AssertUnwindSafe(|| {
        crew.claim(3).run(
            &|_| {
                thread::sleep(Duration::from_millis(20));
                returned.fetch_add(1, Ordering::SeqCst);
            },
            || panic!("own panics"),
        );
    }));
    let payload = got.expect_err("own's panic reaches the caller");
    assert_eq!(message(payload.as_ref()), "own panics");
    assert_eq!(
        returned.load(Ordering::SeqCst),
        3,
        "every part returned first"
    );
    let after = AtomicUsize::new(0);
    crew.claim(3).run(
        &|_| {
            after.fetch_add(1, Ordering::SeqCst);
        },
        || (),
    );
    assert_eq!(
        after.load(Ordering::SeqCst),
        3,
        "the crew runs after the panics"
    );
}

/// Test 3, reduce-threads.7: a crew dropped right after a task, its helpers spinning, and one
/// dropped once its helpers have parked, each returns within 1 s.
#[test]
fn a_crew_ends_with_its_drop() {
    for pause in [Duration::ZERO, Duration::from_millis(50)] {
        let crew = Crew::spawn(7).expect("the system starts the helpers");
        crew.claim(7).run(&|_| {}, || ());
        thread::sleep(pause);
        let start = Instant::now();
        drop(crew);
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "a pause of {pause:?}: the drop took {took:?}",
            took = start.elapsed()
        );
    }
}

/// The cases a field takes in test 4.
const CASES: usize = 300;

/// A coefficient over `field` drawn from `rng`, nonzero at every lane.
fn unit<F: Field>(field: &F, rng: &mut Rng) -> F::Coef {
    loop {
        let c = field.coef(rng.next());
        if field.is_unit(c) {
            return c;
        }
    }
}

/// A sparse row of the width `width`: increasing columns, each kept with probability about 1/3,
/// and coefficients over `field` drawn from `rng`, each nonzero as a stored row's, which over GF(2)
/// are 1 (`Gf2::sub_mul_at`'s assertion).
fn sparse<F: Field>(field: &F, rng: &mut Rng, width: usize) -> (Vec<usize>, Vec<F::Coef>) {
    let cols: BTreeSet<usize> = (0..width).filter(|_| rng.below(3) == 0).collect();
    let coefs = cols.iter().map(|_| unit(field, rng)).collect();
    (cols.into_iter().collect(), coefs)
}

/// A case's dense width and range [a, b) of it.
fn range(rng: &mut Rng) -> (usize, usize, usize) {
    let width = 1 + rng.below(WIDTH) as usize;
    let a = rng.below(width as u64 + 1) as usize;
    let b = a + rng.below((width - a) as u64 + 1) as usize;
    (width, a, b)
}

/// Over `field`, `CASES` cases: one to six rows subtracted by `sub_mul` from a dense row of the
/// whole width, and their entries in [a, b) by `sub_mul_at` from a dense row of [a, b) with `at`
/// a, through `u16` columns and through `MonoId` columns in turn. The two are equal at every
/// column of [a, b), read by `take`.
fn the_ops_at_agree<F: Field>(name: &str, field: &F, seed: u64) {
    let mut rng = Rng::new(seed);
    for case in 0..CASES {
        let (width, a, b) = range(&mut rng);
        let mut whole = vec![F::Acc::default(); width];
        let mut part = vec![F::Acc::default(); b - a];
        for k in 0..=rng.below(6) {
            let (cols, coefs) = sparse(field, &mut rng, width);
            let c = field.coef(rng.next());
            let lo = cols.partition_point(|&col| col < a);
            let hi = cols.partition_point(|&col| col < b);
            let wide: Vec<MonoId> = cols.iter().map(|&col| MonoId::at(col)).collect();
            let narrow: Vec<u16> = cols.iter().map(|&col| col as u16).collect();
            // SAFETY: every column lies below the width, the whole row's length, each column of
            // [lo, hi) lies in [a, b), the part's columns from a, and a row's columns and
            // coefficients have one length.
            unsafe {
                field.sub_mul(&mut whole, &wide, &coefs, c);
                if k % 2 == 0 {
                    field.sub_mul_at(&mut part, &wide[lo..hi], &coefs[lo..hi], c, a);
                } else {
                    field.sub_mul_at(&mut part, &narrow[lo..hi], &coefs[lo..hi], c, a);
                }
            }
        }
        for (i, entry) in part.iter_mut().enumerate() {
            let column = a + i;
            assert_eq!(
                field.take(entry),
                field.take(&mut whole[column]),
                "{name}, case {case}, column {column}"
            );
        }
    }
}

/// Over `field`, a field with bands, `CASES` cases: rows subtracted from every band row by
/// `sub_mul_band` and from one band row by `sub_mul_band_row` into a band of the whole width, and
/// their entries in [a, b) by `sub_mul_band_at` and `sub_mul_band_row_at` into a band of [a, b)
/// with `at` a. The two are equal at every column of [a, b) and band row, read by `take`.
fn the_band_ops_at_agree<F: Field>(name: &str, field: &F, seed: u64) {
    let mut rng = Rng::new(seed);
    for case in 0..CASES {
        let (width, a, b) = range(&mut rng);
        let mut whole = vec![[F::Acc::default(); BAND]; width];
        let mut part = vec![[F::Acc::default(); BAND]; b - a];
        for _ in 0..=rng.below(6) {
            let (cols, coefs) = sparse(field, &mut rng, width);
            let lo = cols.partition_point(|&col| col < a);
            let hi = cols.partition_point(|&col| col < b);
            let wide: Vec<MonoId> = cols.iter().map(|&col| MonoId::at(col)).collect();
            if rng.below(2) == 0 {
                let c: [F::Coef; BAND] = std::array::from_fn(|_| field.coef(rng.next()));
                // SAFETY: as in `the_ops_at_agree`, for the bands' lengths.
                unsafe {
                    field.sub_mul_band(&mut whole, &wide, &coefs, &c);
                    field.sub_mul_band_at(&mut part, &wide[lo..hi], &coefs[lo..hi], &c, a);
                }
            } else {
                let (k, c) = (rng.below(BAND as u64) as usize, field.coef(rng.next()));
                // SAFETY: as above, and k < BAND.
                unsafe {
                    field.sub_mul_band_row(&mut whole, k, &wide, &coefs, c);
                    field.sub_mul_band_row_at(&mut part, k, &wide[lo..hi], &coefs[lo..hi], c, a);
                }
            }
        }
        for (i, entries) in part.iter_mut().enumerate() {
            let column = a + i;
            for k in 0..BAND {
                assert_eq!(
                    field.take(&mut entries[k]),
                    field.take(&mut whole[column][k]),
                    "{name}, case {case}, column {column}, band row {k}"
                );
            }
        }
    }
}

/// Test 4, reduce-threads.10: the row operations at a first column against those of the whole
/// dense row, over every field, and the band operations over the fields with bands.
#[test]
fn the_row_operations_at_a_first_column() {
    the_ops_at_agree("Gf31 at 65521", &Gf31::new(65521).unwrap(), 1);
    the_ops_at_agree("Gf31 at 2^31 - 1", &Gf31::new(2_147_483_647).unwrap(), 2);
    the_ops_at_agree("Gf2", &Gf2::new(), 3);
    the_ops_at_agree(
        "Gf64 at 2^61 - 1",
        &Gf64::new(2_305_843_009_213_693_951).unwrap(),
        4,
    );
    the_ops_at_agree(
        "Gf31Pair",
        &Gf31Pair::primes(2_147_483_647, 2_147_483_629),
        5,
    );
    the_ops_at_agree(
        "Gf64Pair",
        &Gf64Pair::primes(4_611_686_018_427_387_847, 4_611_686_018_427_387_817),
        6,
    );
    the_band_ops_at_agree("Gf31 at 65521", &Gf31::new(65521).unwrap(), 7);
    the_band_ops_at_agree("Gf31 at 2^31 - 1", &Gf31::new(2_147_483_647).unwrap(), 8);
    the_band_ops_at_agree("Gf2", &Gf2::new(), 9);
}

/// Test 5, reduce-threads.12 and .18: a budget runs on one thread until the call sets its threads,
/// and a job's budget on one; a budget on four threads spawns its crew of three helpers at its
/// first `crew` and hands out the same crew at the next.
#[test]
fn a_budget_keeps_its_crew() {
    let mut budget = Budget::unbounded();
    assert_eq!(budget.threads().get(), 1);
    budget.set_threads(NonZeroUsize::new(4).expect("4 is not 0"));
    assert_eq!(budget.threads().get(), 4);
    let first = budget.crew().expect("the system starts the helpers");
    assert_eq!(first.helpers(), 3);
    let again = budget.crew().expect("the crew is kept");
    assert!(Arc::ptr_eq(&first, &again), "one crew a budget");
    let job = budget.job(&Cancel::new());
    assert_eq!(job.threads().get(), 1, "a job's budget runs on one thread");
}
