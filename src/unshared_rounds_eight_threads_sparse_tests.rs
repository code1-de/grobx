//! unshared-rounds-eight-threads, the first sub-item's test code: on more than one thread a
//! signature round in sparse rows reduces its runs' reductants in batches over the call's crew,
//! finished in order on the call's thread, and makes the rows, the zeros, the order, and the draws
//! of the round on one thread; a stop in a batch returns the stop
//! (`iterations/0195-unshared-rounds-eight-threads/plan.md`, _Test code_, sub-item 1, 1 to 3). The
//! oracle is the round's reduction on one thread. The rounds are `signature_zero_tests::Round`'s
//! random signature rounds, of no family of the instance corpus (`WORKFLOW.md`, step 5), each in
//! milliseconds. Every test sets `FANOUT_FORCED`, so that every signature round in sparse rows
//! that may batch does, and test 1 sets `SHARE_FORCED` beside it too, so that such a round shares
//! its sweeps as well.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::num::NonZeroUsize;

use crate::Stop;
use crate::budget::Budget;
use crate::fanout::FANOUT_FORCED;
use crate::field::{Field, Gf31, Gf64};
use crate::gf2_packed_reduce_threads_batch_tests::AFTER;
use crate::halt::Halt;
use crate::matrix::{Buffers, Combine};
use crate::q_replays_threads_tests::COUNTS;
use crate::share::SHARE_FORCED;
use crate::shared_tests::passed_after;
use crate::signature_zero_tests::{Made, Round, made};
use crate::symbolic_threads_crew_tests::on_threads;

/// The rounds' shapes: elements, reducer rows, reductants, and the tail's copies, the third with
/// many reductants after few reducers, so that long runs cut into several batches, and the fourth
/// with no reductant but the tail's copies of reducer rows, which all reduce to zero.
const SHAPES: [(usize, usize, usize, usize); 4] = [
    (8, 16, 8, 4),
    (12, 24, 16, 6),
    (5, 10, 30, 80),
    (8, 16, 0, 12),
];

/// What tests 1 and 2 compare of a reduction: what it made (`signature_zero_tests::made`), its
/// reductions, and its zeros.
type Compared<C> = (Made<C>, u64, u64);

/// The rounds of tests 1 and 2 over `field`, each with its name: every shape of `SHAPES`, seeds 0 to
/// 7, short and long elements, the long ones taking bands where the field has them.
fn rounds<F: Field>(field: F) -> Vec<(String, Round<F>)> {
    let p = field.characteristic();
    let mut out = Vec::new();
    for (i, &(elements, reducers, reductants, tail)) in SHAPES.iter().enumerate() {
        for seed in 0..8u64 {
            for long in [false, true] {
                out.push((
                    format!("p {p}, shape {i}, seed {seed}, long {long}"),
                    Round::random(
                        field,
                        0xb510 + 16 * i as u64 + seed,
                        elements,
                        reducers,
                        reductants,
                        tail,
                        long,
                    ),
                ));
            }
        }
    }
    out
}

/// `round` reduced on `b` from fresh buffers with `FANOUT_FORCED` on, and `SHARE_FORCED` where
/// `share` holds, with the draws of a `Combine` of `seed` where it is Some: what tests 1 and 2
/// compare, the jobs the round's helpers ran, and the sweeps it shared. Where `twice` holds, the
/// same `Combine` reduces the round a second time after the first, so that the second's tests read
/// the draws the first left, and the second reduction is returned.
fn reduced<F: Field>(
    round: &Round<F>,
    seed: Option<u64>,
    (twice, share): (bool, bool),
    b: &mut Budget,
) -> (Compared<F::Coef>, u64, u64) {
    FANOUT_FORCED.set(true);
    SHARE_FORCED.set(share);
    let mut combine = seed.map(Combine::new);
    let mut got = round.reduce_on(combine.as_mut(), &mut Buffers::new(), b);
    if twice {
        got = got.and_then(|_| round.reduce_on(combine.as_mut(), &mut Buffers::new(), b));
    }
    FANOUT_FORCED.set(false);
    SHARE_FORCED.set(false);
    let reduction = got.unwrap_or_else(|h| panic!("an unbounded budget: {h:?}"));
    let compared = (made(&reduction), reduction.reductions, reduction.zeros);
    (compared, reduction.fanned, reduction.shared)
}

/// Test 1, unshared-rounds-eight-threads.1 to .5, .9, .13, and .17: the rounds of `rounds` over
/// `Gf31` of 65521 and 2^31 − 1 and over `Gf64` of 2^61 − 1, reduced without a `Combine`, with the
/// share forced and without: on every count of `q_replays_threads_tests::COUNTS` the made rows
/// entry for entry, the zero rows, every column's pivot, the order taken, the reductions, and the
/// zeros of the round on one thread, on which no helper ran a job; on more than one thread some
/// helper ran a job, in a round that takes bands and in one that takes none, each with the share
/// forced and without, and with the share forced some round both shared a sweep and ran a job on
/// a helper, a cut of `SIG_JOBS` jobs or more beside its share.
#[test]
fn rounds_in_batches() {
    let gf31: Vec<(String, Round<Gf31>)> = [65521, 2_147_483_647]
        .into_iter()
        .flat_map(|p| rounds(Gf31::new(p).expect("a prime below 2^31")))
        .collect();
    let gf64 = rounds(Gf64::new(2_305_843_009_213_693_951).expect("a prime below 2^64"));
    for share in [false, true] {
        let (mut banded, mut single, mut beside) = (0, 0, 0);
        for (name, round) in &gf31 {
            let (one, none, _) =
                reduced(round, None, (false, share), &mut on_threads(1, false, None));
            assert_eq!(none, 0, "{name}, share {share}: one thread ran a helper");
            for n in COUNTS {
                let (got, jobs, shared) =
                    reduced(round, None, (false, share), &mut on_threads(n, false, None));
                assert_eq!(got, one, "{name}, share {share}, {n} threads");
                if round.takes_bands() {
                    banded += jobs;
                } else {
                    single += jobs;
                }
                beside += u64::from(jobs > 0 && shared > 0);
            }
        }
        for (name, round) in &gf64 {
            let (one, none, _) =
                reduced(round, None, (false, share), &mut on_threads(1, false, None));
            assert_eq!(none, 0, "{name}, share {share}: one thread ran a helper");
            for n in COUNTS {
                let (got, jobs, shared) =
                    reduced(round, None, (false, share), &mut on_threads(n, false, None));
                assert_eq!(got, one, "{name}, share {share}, {n} threads");
                single += jobs;
                beside += u64::from(jobs > 0 && shared > 0);
            }
        }
        assert!(banded > 0, "share {share}: no helper ran a band's job");
        assert!(
            single > 0,
            "share {share}: no helper ran a single reductant's job"
        );
        assert!(!share || beside > 0, "no round ran a job beside its share");
    }
}

/// Test 2, unshared-rounds-eight-threads.6 and .7: the rounds of `rounds` over `Gf31` of 65521 and
/// 2^31 − 1, each reduced twice with one `Combine` of its seed, so that the second reduction's
/// tests read the draws the first left: on eight threads the second reduction's made rows, zero
/// rows, pivots, order, reductions, and zeros of the reductions on one thread; among the rounds a
/// test ran, where the reductions differ from those of the round reduced without a `Combine`.
#[test]
fn the_tests_of_a_runs_rest() {
    let mut tested = 0;
    for p in [65521, 2_147_483_647] {
        for (name, round) in rounds(Gf31::new(p).expect("a prime below 2^31")) {
            let seed = Some(0xb530 ^ p);
            let (one, ..) = reduced(&round, seed, (true, false), &mut on_threads(1, false, None));
            let (got, ..) = reduced(&round, seed, (true, false), &mut on_threads(8, false, None));
            assert_eq!(got, one, "{name}");
            let (plain, ..) = reduced(
                &round,
                None,
                (false, false),
                &mut on_threads(1, false, None),
            );
            tested += usize::from(one.1 != plain.1);
        }
    }
    assert!(tested > 0, "no test ran");
}

/// Test 3, unshared-rounds-eight-threads.6: a round of many reductants over 65521, long elements,
/// on eight threads, under a budget whose deadline has passed and which checks after each count of
/// units of `gf2_packed_reduce_threads_batch_tests::AFTER` that the round on one thread spends more
/// than: `Halt::Stop(Stop::Deadline)`; and the same buffers then reduce the round on eight threads
/// under a budget of no bound to what the round on one thread makes.
#[test]
fn a_stop_in_a_batch() {
    let field = Gf31::new(65521).expect("a prime");
    let round = Round::random(field, 0xb590, 12, 40, 120, 20, true);
    let mut one = on_threads(1, false, None);
    let before = one.spent();
    let (want, ..) = reduced(&round, None, (false, false), &mut one);
    let spends = one.spent() - before;
    let mut stopped = 0;
    for after in AFTER.into_iter().filter(|&a| a < spends) {
        let mut bufs = Buffers::new();
        let mut b = passed_after(after);
        b.set_threads(NonZeroUsize::new(8).expect("eight threads"));
        FANOUT_FORCED.set(true);
        let got = round.reduce_on(None, &mut bufs, &mut b);
        assert!(
            matches!(got, Err(Halt::Stop(Stop::Deadline))),
            "after {after} units: {made:?}",
            made = got.map(|r| r.made.len())
        );
        let again = round
            .reduce_on(None, &mut bufs, &mut on_threads(8, false, None))
            .unwrap_or_else(|h| panic!("after {after} units, again: {h:?}"));
        FANOUT_FORCED.set(false);
        assert_eq!(
            (made(&again), again.reductions, again.zeros),
            want,
            "after {after} units, again"
        );
        stopped += 1;
    }
    assert!(stopped >= 4, "the round spends {spends} units");
}
