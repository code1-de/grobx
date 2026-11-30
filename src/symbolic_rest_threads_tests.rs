//! symbolic-rest-threads, the item's test code: the call's thread runs its replay jobs over ℚ on
//! one thread, as the workers run theirs, and a build's batches spread only once its matrix holds
//! the bound's entries (`iterations/0188-symbolic-rest-threads/plan.md`, _Test code_, 1 to 4).
//! The oracle is the call on one thread, its call report, and the loop on a twin. The systems
//! are `systems::dense`, `q_replays_threads_tests::wide`, and `cyclic_gap_tests::Random`'s
//! matrices, of no family of the instance corpus (`WORKFLOW.md`, step 5), each call in
//! milliseconds.

use std::num::NonZeroUsize;

use crate::budget::Budget;
use crate::cyclic_gap_tests::{Random, short};
use crate::field::Gf31;
use crate::lift::{CALL_JOBS, JOB_SPREAD};
use crate::local_column_tests::PRIMES;
use crate::matrix::Buffers;
use crate::order::Grevlex;
use crate::q_replays_threads_tests::{COUNTS, basis, count, wide};
use crate::rebuilt_reducer_tests::same;
use crate::reduce_threads_tests::{params, path, report_of};
use crate::shared_tests::{self, budget};
use crate::symbolic_threads_batch_tests::{built, same_tables};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::{dense, random_sparse};
use crate::waves::{SPREAD, SYMBOLIC_BATCH, SYMBOLIC_BUILD_MIN, SYMBOLIC_FORCED};
use crate::{Stop, groebner};

/// Test 1, symbolic-rest-threads.2 and .5: `wide(2, 400, 7)` over ℚ, every batch spread, on one
/// thread and on each of `COUNTS`: every call returns the basis of the call on one thread; on one
/// thread the call's thread runs no job beside a worker; on more it runs jobs beside the workers,
/// spreads no batch while it runs one, and spreads batches outside them, the learn's.
#[test]
fn call_jobs_on_one_thread() {
    SYMBOLIC_FORCED.set(true);
    let text = wide(2, 400, 7);
    CALL_JOBS.set(0);
    let one = basis("one thread", &groebner(&text, &params(count(1), 7, true)));
    assert_eq!(CALL_JOBS.get(), 0, "one thread: a job beside a worker");
    for n in COUNTS {
        let case = format!("{n} threads");
        SPREAD.set(0);
        CALL_JOBS.set(0);
        JOB_SPREAD.set(0);
        let got = groebner(&text, &params(count(n), 7, true));
        assert_eq!(basis(&case, &got), one, "{case}");
        assert!(
            CALL_JOBS.get() > 0,
            "{case}: no job on the call's thread beside a worker"
        );
        assert_eq!(
            JOB_SPREAD.get(),
            0,
            "{case}: batches spread in the call's own jobs"
        );
        assert!(SPREAD.get() > 0, "{case}: no batch spread");
    }
    SYMBOLIC_FORCED.set(false);
}

/// The batches spread on this thread over `build`, `SPREAD`'s rise.
fn spread_by(build: impl FnOnce()) -> usize {
    SPREAD.set(0);
    build();
    SPREAD.get()
}

/// Test 2, symbolic-rest-threads.3 and .4: twin random matrices built twice through their runs'
/// buffers, by the loop on one twin and over a crew of seven helpers on the other, every batch of
/// 64 entries spread that the build bound admits, the bound past every build, 0, and half the
/// entries of the loop's first matrix: the matrices, the tables, the rows taken, and the units
/// agree after each build; past every build no batch spreads, at 0 some batch does, and at half
/// fewer spread over the first build than at 0.
#[test]
fn the_build_bound() {
    for p in PRIMES {
        for seed in 1..=4 {
            let first = {
                let mut a = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                let given: Vec<_> = a.matrix.rows[..a.matrix.given].to_vec();
                let mut bufs: Buffers<Gf31> = Buffers::new();
                built(&mut a, &Grevlex, &given, &mut bufs, &mut budget())
                    .expect("the loop's first matrix")
                    .entries()
            };
            let mut at_zero = None;
            for bound in [usize::MAX, 0, first / 2] {
                let name = format!("p {p}, seed {seed}, bound {bound}");
                let mut a = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                let mut b = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                let given: Vec<_> = a.matrix.rows[..a.matrix.given].to_vec();
                let (mut bufs_a, mut bufs_b): (Buffers<Gf31>, Buffers<Gf31>) =
                    (Buffers::new(), Buffers::new());
                let mut crewed = on_threads(8, false, None);
                for build in 1..=2 {
                    let name = format!("{name}, build {build}");
                    let mut one = budget();
                    let ma = built(&mut a, &Grevlex, &given, &mut bufs_a, &mut one)
                        .expect("the loop's matrix");
                    let spent = crewed.spent();
                    SYMBOLIC_FORCED.set(true);
                    SYMBOLIC_BATCH.set(Some(64));
                    SYMBOLIC_BUILD_MIN.set(Some(bound));
                    let mut mb = None;
                    let spread = spread_by(|| {
                        mb = Some(built(&mut b, &Grevlex, &given, &mut bufs_b, &mut crewed));
                    });
                    SYMBOLIC_BUILD_MIN.set(None);
                    SYMBOLIC_BATCH.set(None);
                    SYMBOLIC_FORCED.set(false);
                    let mb = mb.expect("a build").expect("the batches' matrix");
                    same(&name, &ma, &mb);
                    assert_eq!(ma.kept(), mb.kept(), "{name}: the rows taken");
                    assert_eq!(
                        one.spent(),
                        crewed.spent() - spent,
                        "{name}: the units spent"
                    );
                    same_tables(&name, &a, &b);
                    if bound == usize::MAX {
                        assert_eq!(spread, 0, "{name}: batches spread past the bound");
                    } else if bound == 0 {
                        assert!(spread > 0, "{name}: no batch spread");
                        if build == 1 {
                            at_zero = Some(spread);
                        }
                    } else if build == 1 {
                        let zero = at_zero.expect("the bound 0 ran first");
                        assert!(
                            spread > 0 && spread < zero,
                            "{name}: {spread} batches spread, {zero} at the bound 0"
                        );
                    }
                    bufs_a.keep(ma);
                    bufs_b.keep(mb);
                }
            }
        }
    }
}

/// Test 3, symbolic-rest-threads.3: `dense(4, 4, 65521, 1)` on eight threads, every batch spread
/// that the bound admits, the bound past every build and 0: each call returns the basis and the
/// report path of the call on one thread; past every build no batch spreads, at 0 some do.
#[test]
fn a_call_below_the_bound() {
    let text = dense(4, 4, 65521, 1);
    let one = groebner(&text, &params(count(1), 1, true));
    let (b1, r1) = (basis("one thread", &one), report_of("one thread", &one));
    for bound in [usize::MAX, 0] {
        let case = format!("bound {bound}");
        SYMBOLIC_FORCED.set(true);
        SYMBOLIC_BUILD_MIN.set(Some(bound));
        let mut got = None;
        let spread = spread_by(|| got = Some(groebner(&text, &params(count(8), 1, true))));
        SYMBOLIC_BUILD_MIN.set(None);
        SYMBOLIC_FORCED.set(false);
        let got = got.expect("a call");
        assert_eq!(basis(&case, &got), b1, "{case}");
        assert_eq!(path(report_of(&case, &got)), path(r1), "{case}");
        if bound == 0 {
            assert!(spread > 0, "{case}: no batch spread");
        } else {
            assert_eq!(spread, 0, "{case}: batches spread past the bound");
        }
    }
}

/// symbolic-threads.18, signature-pruning.8: signature calls on two threads whose search batches
/// spread from `SEARCH_MIN` monomials on, the build bound at 0, so that the rows of finds below
/// `PRODUCT_MIN` entries are built row by row, rejected reducers among them: each call returns the
/// basis and the report path of the call on one thread.
#[test]
fn rejected_reducers_in_short_product_batches() {
    let mut spread = 0;
    for seed in 1..=3 {
        for (name, text) in [
            ("dense", dense(5, 3, 65521, seed)),
            ("random_sparse", random_sparse(5, 65521, seed)),
        ] {
            let case = format!("{name}, seed {seed}");
            let one = groebner(&text, &params(count(1), seed, true));
            let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
            SYMBOLIC_BUILD_MIN.set(Some(0));
            let mut got = None;
            spread += spread_by(|| got = Some(groebner(&text, &params(count(2), seed, true))));
            SYMBOLIC_BUILD_MIN.set(None);
            let got = got.expect("a call");
            assert_eq!(basis(&case, &got), b1, "{case}");
            assert_eq!(path(report_of(&case, &got)), path(r1), "{case}");
        }
    }
    assert!(spread > 0, "no batch spread");
}

/// Test 4, symbolic-rest-threads.2: inside `Budget::alone` a budget counts one thread, and after
/// it the threads it counted before, also where the job returns a stop.
#[test]
fn alone_counts_one_thread() {
    for n in [1, 8] {
        let mut b = Budget::new(std::time::Instant::now(), &shared_tests::params(1))
            .expect("a budget of these parameters");
        b.set_threads(NonZeroUsize::new(n).expect("a count of 1 or more"));
        let inside = b.alone(|b| b.threads().get());
        assert_eq!(inside, 1, "{n} threads: inside");
        assert_eq!(b.threads().get(), n, "{n} threads: after");
        let stopped: Result<(), Stop> = b.alone(|b| {
            assert_eq!(b.threads().get(), 1, "{n} threads: inside a stop");
            Err(Stop::Cancel)
        });
        assert_eq!(stopped, Err(Stop::Cancel), "{n} threads");
        assert_eq!(b.threads().get(), n, "{n} threads: after a stop");
    }
}
