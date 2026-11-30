//! symbolic-eight-threads-wall, the item's test code: a build whose products calls form their
//! events over parts, cut their batches from the events' counts, and write each batch's plan in
//! its lookups' run makes the loop's matrix, rows taken, table id by id, and units, over owners on
//! the call's thread and over the crew, in chunks of a few events, at the kept slack, the narrow
//! bound, and the batch bound; a call on several threads whose builds do so returns the basis and
//! the report path of the call on one thread, the edge cases among them, with a stop in a batch
//! and the call's bounds kept (`iterations/0234-symbolic-eight-threads-wall/plan.md`, _Test code_,
//! the item's 1 to 5). The oracle is the loop on a twin and the call on one thread. The matrices
//! are `cyclic_gap_tests::Random`'s, their given rows shifted as `symbolic_eight_threads_tests`
//! shifts them, built through a run's buffers twice so that the second build takes rows of the
//! first; the calls' systems are `reduce_threads_tests::systems`, `reduce_threads_tests::edge`,
//! `symbolic_threads_batch_tests::calls`, and `systems::dense`, of no family of the instance
//! corpus (`WORKFLOW.md`, step 5), each call in milliseconds.

use std::sync::Arc;
use std::time::Duration;

use crate::budget::{Budget, Site};
use crate::cyclic_gap_tests::Random;
use crate::field::Gf31;
use crate::halt::Halt;
use crate::id::RowSource;
use crate::local_column_tests::PRIMES;
use crate::matrix::{Buffers, KEPT_BOUND, Matrix, NARROW_BOUND};
use crate::monomial::Dense16;
use crate::order::{Grevlex, Lex, Order};
use crate::q_replays_threads_tests::{COUNTS, basis, count};
use crate::rebuilt_reducer_tests::same;
use crate::reduce_threads_tests::{
    CHARACTERISTICS, CancelAtRound, edge, params, path, report_of, systems,
};
use crate::shared_tests::{budget, stop_of};
use crate::symbolic_eight_threads_tests::{shapes, shifted};
use crate::symbolic_threads_batch_tests::{BOUNDS, built, calls, same_tables};
use crate::symbolic_threads_crew_tests::{CANCELS, on_threads};
use crate::systems::dense;
use crate::waves::{SPREAD, SYMBOLIC_BATCH, SYMBOLIC_CHUNK, SYMBOLIC_FORCED, SYMBOLIC_OWNERS};
use crate::{Cancel, ReportSink, Stop, groebner};

/// The events, entries, and monomials of a chunk: one, two, and three, so that a batch's cut and
/// its first and last events fall inside chunks and at their ends, and the constants.
const CHUNKS: [Option<usize>; 4] = [Some(1), Some(2), Some(3), None];

/// The kept slack and the narrow bound of test 1: as built; a slack of 64 words, so that some
/// second builds drop the matrix before at a batch's first row or in the loop between batches,
/// after their events were formed; and 24 monomials a narrow build holds, so that the vector
/// widens inside a wave and the narrow bound cuts batches.
const LIMITS: [(Option<usize>, Option<usize>); 3] =
    [(None, None), (Some(64), None), (None, Some(24))];

/// How the spread twin's build runs: over `owners` owners one after another on the call's
/// thread, or over the crew of a call on `threads` threads.
#[derive(Clone, Copy, Debug)]
enum Run {
    Owners(usize),
    Crew(usize),
}

/// The runs of test 1.
const RUNS: [Run; 4] = [Run::Owners(1), Run::Owners(3), Run::Crew(2), Run::Crew(8)];

/// `built` of `given` on `m` through `bufs` in `order` with every batch spread as `run` says, at
/// most `bound` entries a batch and `chunk` events, entries, and monomials a chunk where Some,
/// and the units it spent.
fn built_in<O: Order<Dense16>>(
    m: &mut Random,
    order: &O,
    given: &[RowSource],
    bufs: &mut Buffers<Gf31>,
    run: Run,
    bound: Option<usize>,
    chunk: Option<usize>,
) -> (Matrix, u64) {
    let mut b = match run {
        Run::Owners(owners) => {
            SYMBOLIC_OWNERS.set(Some(owners));
            budget()
        }
        Run::Crew(threads) => on_threads(threads, false, None),
    };
    SYMBOLIC_FORCED.set(true);
    SYMBOLIC_BATCH.set(bound);
    SYMBOLIC_CHUNK.set(chunk);
    let matrix = built(m, order, given, bufs, &mut b).expect("a budget with no bound");
    SYMBOLIC_FORCED.set(false);
    SYMBOLIC_BATCH.set(None);
    SYMBOLIC_CHUNK.set(None);
    SYMBOLIC_OWNERS.set(None);
    (matrix, b.spent())
}

/// Test 1 in one order: twin random matrices of the first two of `symbolic_eight_threads_tests`'
/// shapes, their given rows shifted, each built twice through its run's buffers; on one twin by
/// the loop, on the other with every batch spread under each of `RUNS`, `BOUNDS`, `CHUNKS`, and
/// `LIMITS`. The matrices, the rows taken, the tables id by id, and the units agree after each
/// build. Returned: the builds in which some batch spread, the second builds that took a row of
/// the first, and the second builds that took none of the first's reducer rows.
fn formed_in<O: Order<Dense16> + Copy>(order: O, order_name: &str) -> (usize, usize, usize) {
    let (mut spread, mut taken, mut dropped) = (0, 0, 0);
    for (k, shape) in shapes().iter().take(2).enumerate() {
        for p in PRIMES {
            for seed in 1..=2 {
                for (run, bound, chunk, (slack, narrow)) in RUNS.into_iter().flat_map(|r| {
                    BOUNDS.into_iter().flat_map(move |b| {
                        CHUNKS
                            .into_iter()
                            .flat_map(move |c| LIMITS.map(|l| (r, b, c, l)))
                    })
                }) {
                    let name = format!(
                        "{order_name}, shape {k}, p {p}, seed {seed}, {run:?}, bound {bound:?}, \
                         chunk {chunk:?}, slack {slack:?}, narrow {narrow:?}"
                    );
                    KEPT_BOUND.set(slack);
                    NARROW_BOUND.set(narrow);
                    let mut a = Random::with_order(p, seed, shape, &order);
                    let mut b = Random::with_order(p, seed, shape, &order);
                    let given = shifted(&mut a);
                    assert_eq!(shifted(&mut b), given, "{name}: the twins' given rows");
                    let (mut bufs_a, mut bufs_b): (Buffers<Gf31>, Buffers<Gf31>) =
                        (Buffers::new(), Buffers::new());
                    let mut reducers = 0;
                    for build in 1..=2 {
                        let name = format!("{name}, build {build}");
                        let mut one = budget();
                        let ma = built(&mut a, &order, &given, &mut bufs_a, &mut one)
                            .expect("a budget with no bound");
                        SPREAD.set(0);
                        let (mb, ub) =
                            built_in(&mut b, &order, &given, &mut bufs_b, run, bound, chunk);
                        spread += usize::from(SPREAD.get() > 0);
                        same(&name, &ma, &mb);
                        assert_eq!(ma.kept(), mb.kept(), "{name}: the rows taken");
                        assert_eq!(one.spent(), ub, "{name}: the units spent");
                        same_tables(&name, &a, &b);
                        if build == 2 {
                            taken += usize::from(mb.kept() > 0);
                            dropped += usize::from(reducers > 0 && mb.kept() == 0);
                        }
                        reducers = mb.rows.len() - mb.given;
                        bufs_a.keep(ma);
                        bufs_b.keep(mb);
                    }
                    KEPT_BOUND.set(None);
                    NARROW_BOUND.set(None);
                }
            }
        }
    }
    (spread, taken, dropped)
}

/// Test 1, symbolic-eight-threads-wall.1 to .3, .5, .6, and .8: the formed events, the cut, the
/// room replayed, and the plan in the lookups' run make the loop's matrix, rows taken, table,
/// and units, in grevlex, whose numbering merges with the matrix before, and in lex, whose
/// numbering sorts; some batch spread, some second build took rows of the first, and some, at the
/// kept slack of 64 words, dropped them.
#[test]
fn formed_batches_make_the_loops_matrix() {
    for (order_name, (spread, taken, dropped)) in [
        ("grevlex", formed_in(Grevlex, "grevlex")),
        ("lex", formed_in(Lex, "lex")),
    ] {
        assert!(spread > 0, "{order_name}: no batch spread");
        assert!(
            taken > 0,
            "{order_name}: no second build took a row of the first"
        );
        assert!(
            dropped > 0,
            "{order_name}: no second build dropped the matrix before"
        );
    }
}

/// Test 2, symbolic-eight-threads-wall.1, .2, .6, .7, and .10: the calls of
/// `reduce_threads_tests::systems` over each characteristic, seed 1, and of
/// `symbolic_threads_batch_tests::calls`, signatures on and off, on the thread counts of `COUNTS`
/// with
/// every batch spread in chunks of 1 and of 3 events, return the basis and the report path of the
/// call on one thread; some batch of each call spread.
#[test]
fn calls_with_formed_batches() {
    let mut cases: Vec<(String, String)> = Vec::new();
    for p in CHARACTERISTICS {
        cases.extend(systems(p, 1));
    }
    cases.extend(calls());
    for (name, text) in cases {
        for signatures in [true, false] {
            let case = format!("{name}, signatures {signatures}");
            let one = groebner(&text, &params(count(1), 1, signatures));
            let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
            SYMBOLIC_FORCED.set(true);
            for (n, chunk) in COUNTS
                .into_iter()
                .flat_map(|n| [Some(1), Some(3)].map(|c| (n, c)))
            {
                let case = format!("{case}, {n} threads, chunk {chunk:?}");
                SPREAD.set(0);
                SYMBOLIC_CHUNK.set(chunk);
                let got = groebner(&text, &params(count(n), 1, signatures));
                SYMBOLIC_CHUNK.set(None);
                assert_eq!(basis(&case, &got), b1, "{case}");
                assert_eq!(path(report_of(&case, &got)), path(r1), "{case}");
                assert!(SPREAD.get() > 0, "{case}: no batch spread");
            }
            SYMBOLIC_FORCED.set(false);
        }
    }
}

/// Test 3: the edge cases over 65521, 2, and ℚ on the thread counts of `COUNTS` with every batch
/// spread in
/// chunks of one event return the basis of the call on one thread.
#[test]
fn edge_cases_with_formed_batches() {
    for p in [65521, 2, 0] {
        for (name, text) in edge(p) {
            let case = format!("{name} over {p}");
            let one = basis(&case, &groebner(&text, &params(count(1), 1, true)));
            SYMBOLIC_FORCED.set(true);
            SYMBOLIC_CHUNK.set(Some(1));
            for n in COUNTS {
                let got = basis(&case, &groebner(&text, &params(count(n), 1, true)));
                assert_eq!(got, one, "{case}, {n} threads");
            }
            SYMBOLIC_CHUNK.set(None);
            SYMBOLIC_FORCED.set(false);
        }
    }
}

/// Test 4, symbolic-eight-threads-wall.7: a build with every batch spread over a crew of 3
/// helpers in chunks of one event, under a budget whose cancel is raised, returns `Stop::Cancel`
/// for a first full check after w units, `CANCELS` values of w from 1 to the units of the whole
/// build; under one whose every spend checks with a stop forced at the first check of
/// `Site::Products`, it returns `Stop::Deadline`. After each stop the stopped budget's crew
/// builds the next matrix under a budget that does not stop, and that matrix is the loop's.
#[test]
fn a_stop_in_a_formed_batch() {
    let shapes = shapes();
    let drawn = |seed| {
        let mut m = Random::with_order(65521, seed, &shapes[0], &Grevlex);
        let given = shifted(&mut m);
        (m, given)
    };
    let (mut a, given) = drawn(4);
    let ma = built(&mut a, &Grevlex, &given, &mut Buffers::new(), &mut budget()).unwrap();
    let (mut whole, given) = drawn(3);
    let mut b = budget();
    built(&mut whole, &Grevlex, &given, &mut Buffers::new(), &mut b).unwrap();
    let units = b.spent();
    let mut cases: Vec<(String, Budget, Stop)> = (0..CANCELS)
        .map(|k| {
            let w = 1 + k * (units - 1) / (CANCELS - 1);
            let mut b = on_threads(4, true, None);
            b.set_work(w);
            (
                format!("a cancel after {w} of {units} units"),
                b,
                Stop::Cancel,
            )
        })
        .collect();
    cases.push((
        "a stop forced at the products".to_string(),
        on_threads(4, false, Some(Site::Products)),
        Stop::Deadline,
    ));
    SYMBOLIC_FORCED.set(true);
    SYMBOLIC_CHUNK.set(Some(1));
    for (case, mut b, want) in cases {
        let (mut m, given) = drawn(3);
        let got = built(&mut m, &Grevlex, &given, &mut Buffers::new(), &mut b).err();
        assert!(
            matches!(got, Some(Halt::Stop(s)) if s == want),
            "{case}: {got:?}"
        );
        let crew = b.crew().expect("a crew of 3 helpers");
        let mut next = on_threads(4, false, None);
        next.set_crew(Arc::clone(&crew));
        let (mut m, given) = drawn(4);
        SPREAD.set(0);
        let mb = built(&mut m, &Grevlex, &given, &mut Buffers::new(), &mut next).unwrap();
        assert!(SPREAD.get() > 0, "{case}: no batch spread after the stop");
        same(&case, &ma, &mb);
    }
    SYMBOLIC_CHUNK.set(None);
    SYMBOLIC_FORCED.set(false);
}

/// Test 5: on eight threads with every batch spread in chunks of three events,
/// `dense(5, 3, 65521, 1)`: a cancel the report's sink raises at the first `round` line returns
/// `Cancel`, a deadline of 1 ms returns `Deadline`, a memory ceiling of one page returns
/// `Memory`, and a call after each returns the basis of the call on one thread.
#[test]
fn bounds_with_formed_batches() {
    let text = dense(5, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, true)));
    SYMBOLIC_FORCED.set(true);
    SYMBOLIC_CHUNK.set(Some(3));
    let again = || basis("again", &groebner(&text, &params(count(8), 1, true)));
    let cancel = Cancel::new();
    let mut p = params(count(8), 1, true);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, true);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, true);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    SYMBOLIC_CHUNK.set(None);
    SYMBOLIC_FORCED.set(false);
}
