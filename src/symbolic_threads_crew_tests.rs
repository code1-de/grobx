//! symbolic-threads, sub-item 3, the crate's test code: a build whose batches spread over the
//! call's crew makes the matrix, the table, and the units of the loop on one thread; a call on
//! several threads whose builds spread returns the basis and the report path of the call on one
//! thread; and a stop in a spread batch (`iterations/0186-symbolic-threads/plan.md`, _Test code_,
//! the third sub-item's 1 to 3). The oracle is the loop on a twin. The matrices and the calls are
//! the second sub-item's (`symbolic_threads_batch_tests.rs`).

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use crate::budget::{Budget, CHECKS_FORCED, STOP_FORCED, Site};
use crate::cyclic_gap_tests::{Random, short};
use crate::field::Gf31;
use crate::halt::Halt;
use crate::local_column_tests::PRIMES;
use crate::matrix::Buffers;
use crate::order::Grevlex;
use crate::q_replays_threads_tests::{COUNTS, basis, count};
use crate::rebuilt_reducer_tests::same;
use crate::reduce_threads_tests::{params, path, report_of};
use crate::shared_tests::{self, budget};
use crate::symbolic_threads_batch_tests::{built, calls, same_tables};
use crate::waves::{SPREAD, SYMBOLIC_BATCH, SYMBOLIC_CHUNK, SYMBOLIC_FORCED};
use crate::{Cancel, Stop, groebner};

/// A budget of a call on `threads` threads, whose crew the build spreads over: with a raised
/// cancel where `cancel` holds, and every spend checking with a stop forced at the first check of
/// `site` where it is Some. `symbolic_rest_threads_tests.rs` takes it too.
pub(crate) fn on_threads(threads: usize, cancel: bool, site: Option<Site>) -> Budget {
    let mut p = shared_tests::params(1);
    if cancel {
        let c = Cancel::new();
        c.set();
        p.options.cancel = Some(c);
    }
    CHECKS_FORCED.set(site.is_some());
    STOP_FORCED.set(site);
    let mut b = Budget::new(Instant::now(), &p).expect("a budget of these parameters");
    CHECKS_FORCED.set(false);
    STOP_FORCED.set(None);
    b.set_threads(NonZeroUsize::new(threads).expect("a count of 1 or more"));
    b
}

/// The bounds of test 1's and test 2's builds in batches, `SYMBOLIC_BATCH`'s and
/// `SYMBOLIC_CHUNK`'s: the constants; every searched monomial and every entry a chunk of its own,
/// so that the threads take a step's many chunks from their counter; and batches of a few rows in
/// chunks of 3.
const CUTS: [(Option<usize>, Option<usize>); 3] =
    [(None, None), (None, Some(1)), (Some(64), Some(3))];

/// Sets the bounds of one of `CUTS`.
fn cut((batch, chunk): (Option<usize>, Option<usize>)) {
    SYMBOLIC_BATCH.set(batch);
    SYMBOLIC_CHUNK.set(chunk);
}

/// Test 1, symbolic-threads.4, .5, .7, and .16: twin random matrices built twice through their
/// runs' buffers, by the loop on one and with every batch spread over a crew of T − 1 helpers on
/// the other, for T of 2, 3, and 8, under each of `CUTS`: the matrices, the tables, and the units
/// agree after each build, and some batch spread.
#[test]
fn crew_batches_make_the_loops_matrix() {
    for threads in COUNTS {
        for p in PRIMES {
            for (seed, bounds) in (1..=8).flat_map(|seed| CUTS.map(|c| (seed, c))) {
                let name = format!("{threads} threads, p {p}, seed {seed}, bounds {bounds:?}");
                let mut a = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                let mut b = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                let given: Vec<_> = a.matrix.rows[..a.matrix.given].to_vec();
                let (mut bufs_a, mut bufs_b): (Buffers<Gf31>, Buffers<Gf31>) =
                    (Buffers::new(), Buffers::new());
                let mut crewed = on_threads(threads, false, None);
                for build in 1..=2 {
                    let name = format!("{name}, build {build}");
                    let mut one = budget();
                    let ma = built(&mut a, &Grevlex, &given, &mut bufs_a, &mut one).unwrap();
                    SPREAD.set(0);
                    SYMBOLIC_FORCED.set(true);
                    cut(bounds);
                    let spent = crewed.spent();
                    let mb = built(&mut b, &Grevlex, &given, &mut bufs_b, &mut crewed).unwrap();
                    cut((None, None));
                    SYMBOLIC_FORCED.set(false);
                    assert!(SPREAD.get() > 0, "{name}: no batch spread");
                    same(&name, &ma, &mb);
                    assert_eq!(ma.kept(), mb.kept(), "{name}: the rows taken");
                    assert_eq!(
                        one.spent(),
                        crewed.spent() - spent,
                        "{name}: the units spent"
                    );
                    same_tables(&name, &a, &b);
                    bufs_a.keep(ma);
                    bufs_b.keep(mb);
                }
            }
        }
    }
}

/// Test 2, symbolic-threads.4, .16, and .17: the second sub-item's calls on two, three, and eight
/// threads, every batch spread, under each of `CUTS`, return the basis and the report path of the
/// call on one thread with the batches off.
#[test]
fn calls_with_crew_batches() {
    for (name, text) in calls() {
        for signatures in [true, false] {
            let case = format!("{name}, signatures {signatures}");
            let one = groebner(&text, &params(count(1), 1, signatures));
            SYMBOLIC_FORCED.set(true);
            for (n, bounds) in COUNTS.into_iter().flat_map(|n| CUTS.map(|c| (n, c))) {
                SPREAD.set(0);
                cut(bounds);
                let got = groebner(&text, &params(count(n), 1, signatures));
                cut((None, None));
                let case = format!("{case}, {n} threads, bounds {bounds:?}");
                assert_eq!(basis(&case, &got), basis(&case, &one), "{case}");
                assert_eq!(
                    path(report_of(&case, &got)),
                    path(report_of(&case, &one)),
                    "{case}"
                );
                assert!(SPREAD.get() > 0, "{case}: no batch spread");
            }
            SYMBOLIC_FORCED.set(false);
        }
    }
}

/// The cancelled builds of test 3: their first full checks after as many units, from 1, every
/// spend checking, to the units of the whole build. `symbolic_eight_threads_wall_tests.rs` takes
/// it too.
pub(crate) const CANCELS: u64 = 16;

/// A stop of test 3: the cancel raised and the first full check after that many units, or every
/// spend checking with a stop forced at the first check of that site.
#[derive(Clone, Copy, Debug)]
enum Stopped {
    Cancel(u64),
    Forced(Site),
}

/// Test 3, symbolic-threads.18: a build in batches spread over a crew of 3 helpers under a budget
/// whose cancel is raised returns `Stop::Cancel`, its first full check after w units for `CANCELS`
/// values of w from 1, where every spend checks, to the units of the whole build, so that some
/// stops come after a spread batch began; and under one whose every spend checks, with a stop
/// forced at the first check of `Site::Products` or of `Site::Divisors`, it returns
/// `Stop::Deadline`, the divisors made under a budget of their own (`built`), so that the build's
/// first check at `Site::Divisors` is a spread search batch's. After each stop the crew of the
/// stopped budget spreads the next build under a budget that does not stop, as every full check
/// after a forced stop stops too, and that build's matrix is the loop's.
#[test]
fn a_stop_in_a_spread_batch() {
    let shape = short(12, 30, 3, 2);
    let drawn = |seed| {
        let m = Random::with_order(65521, seed, &shape, &Grevlex);
        let given: Vec<_> = m.matrix.rows[..m.matrix.given].to_vec();
        (m, given)
    };
    let (mut a, given) = drawn(4);
    let ma = built(&mut a, &Grevlex, &given, &mut Buffers::new(), &mut budget()).unwrap();
    let (mut whole, given) = drawn(3);
    let mut b = budget();
    built(&mut whole, &Grevlex, &given, &mut Buffers::new(), &mut b).unwrap();
    let units = b.spent();
    let mut cases: Vec<Stopped> = (0..CANCELS)
        .map(|k| Stopped::Cancel(1 + k * (units - 1) / (CANCELS - 1)))
        .collect();
    cases.extend([Site::Products, Site::Divisors].map(Stopped::Forced));
    let mut spread_before = 0;
    SYMBOLIC_FORCED.set(true);
    for stopped in cases {
        let case = format!("{stopped:?} of {units} units");
        let (mut b, want) = match stopped {
            Stopped::Cancel(w) => {
                let mut b = on_threads(4, true, None);
                b.set_work(w);
                (b, Stop::Cancel)
            }
            Stopped::Forced(site) => (on_threads(4, false, Some(site)), Stop::Deadline),
        };
        let (mut m, given) = drawn(3);
        SPREAD.set(0);
        let got = built(&mut m, &Grevlex, &given, &mut Buffers::new(), &mut b).err();
        assert!(
            matches!(got, Some(Halt::Stop(s)) if s == want),
            "{case}: {got:?}"
        );
        spread_before += usize::from(SPREAD.get() > 0);
        let crew = b.crew().expect("a crew of 3 helpers");
        let mut next = on_threads(4, false, None);
        next.set_crew(Arc::clone(&crew));
        let (mut m, given) = drawn(4);
        SPREAD.set(0);
        let mb = built(&mut m, &Grevlex, &given, &mut Buffers::new(), &mut next).unwrap();
        assert!(SPREAD.get() > 0, "{case}: no batch spread after the stop");
        assert!(
            Arc::ptr_eq(&next.crew().expect("the crew set"), &crew),
            "{case}: the stopped budget's crew"
        );
        same(&case, &ma, &mb);
    }
    SYMBOLIC_FORCED.set(false);
    assert!(spread_before > 0, "no stop came after a spread batch began");
}
