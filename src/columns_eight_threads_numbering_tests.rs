//! columns-eight-threads, sub-item 2, the crate's test code: a build whose numbering spreads its
//! sort and its map over the call's crew makes the matrix, the table, and the units of the
//! numbering on one thread; a call whose numberings spread returns the basis of the call on one
//! thread and the report path of the call that spreads none; and a stop in a spread numbering
//! (`iterations/0196-columns-eight-threads/plan.md`, _Test code_, 5 to 7). The oracle is the build
//! on one thread on a twin, and the call on one thread. The matrices are `cyclic_gap_tests::Random`'s,
//! built through a run's buffers twice so that the second build takes rows of the first and merges
//! its columns; the calls' systems are `systems::dense`, `systems::boolean`, and `systems::cubics`,
//! of no family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds.

use std::sync::Arc;

use crate::budget::Site;
use crate::cyclic_gap_tests::{Random, short};
use crate::field::Gf31;
use crate::halt::Halt;
use crate::local_column_tests::PRIMES;
use crate::matrix::{Buffers, NARROW_BOUND};
use crate::monomial::Dense16;
use crate::order::{Grevlex, Lex, Order};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::rebuilt_reducer_tests::same;
use crate::reduce_threads_tests::{params, path, report_of};
use crate::shared_tests::budget;
use crate::symbolic_threads_batch_tests::{built, same_tables};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::{boolean, cubics, dense};
use crate::tasks::{SPREAD_FORCED, SPREAD_TASKS, TASK_PIECE};
use crate::{Stop, groebner};

/// The pieces' sizes of test 5's spread numberings, `TASK_PIECE`'s: the steps' own, an entry or a
/// key a piece, and three a piece.
const PIECE_CUTS: [Option<usize>; 3] = [None, Some(1), Some(3)];

/// `NARROW_BOUND`'s values in test 5: the builds' own, which keeps the random matrices narrow, and
/// a bound of 8 monomials, which widens every build.
const WIDTHS: [Option<usize>; 2] = [None, Some(8)];

/// Test 5 in one order: twin random matrices over each of `PRIMES`, seeds 1 to 8, each built twice
/// through its run's buffers, the second build taking rows of the first; one twin on a budget of
/// one thread, the other on a budget of each count of `COUNTS` under `SPREAD_FORCED`, each of
/// `PIECE_CUTS`, and each of `WIDTHS`: after each build the matrices, their rows taken, the tables,
/// and the units agree, and where the pieces are cut small a task ran over the crew. At the steps'
/// own sizes a numbering of these matrices may fill one piece, which the call's thread runs alone.
fn numberings_agree<O: Order<Dense16>>(order: &O) {
    for threads in COUNTS {
        for (p, seed) in PRIMES
            .into_iter()
            .flat_map(|p| (1..=8).map(move |s| (p, s)))
        {
            for (cut, width) in PIECE_CUTS.into_iter().flat_map(|c| WIDTHS.map(|w| (c, w))) {
                let name =
                    format!("{order:?}, {threads} threads, p {p}, seed {seed}, {cut:?}, {width:?}");
                let mut a = Random::with_order(p, seed, &short(12, 30, 3, 2), order);
                let mut b = Random::with_order(p, seed, &short(12, 30, 3, 2), order);
                let given: Vec<_> = a.matrix.rows[..a.matrix.given].to_vec();
                let (mut bufs_a, mut bufs_b): (Buffers<Gf31>, Buffers<Gf31>) =
                    (Buffers::new(), Buffers::new());
                let mut crewed = on_threads(threads, false, None);
                NARROW_BOUND.set(width);
                for build in 1..=2 {
                    let name = format!("{name}, build {build}");
                    let mut one = budget();
                    let ma = built(&mut a, order, &given, &mut bufs_a, &mut one).unwrap();
                    SPREAD_FORCED.set(true);
                    TASK_PIECE.set(cut);
                    SPREAD_TASKS.set(0);
                    let spent = crewed.spent();
                    let mb = built(&mut b, order, &given, &mut bufs_b, &mut crewed).unwrap();
                    SPREAD_FORCED.set(false);
                    TASK_PIECE.set(None);
                    if cut.is_some() {
                        assert!(SPREAD_TASKS.get() > 0, "{name}: no task over the crew");
                    }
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
                NARROW_BOUND.set(None);
            }
        }
    }
}

/// Test 5, columns-eight-threads.1, .10, .12, .15, and .16: `numberings_agree` in grevlex, whose
/// sort and map spread, and in lex, whose sort stays on the call's thread and whose map spreads.
#[test]
fn the_numbering_over_a_crew() {
    numberings_agree(&Grevlex);
    numberings_agree(&Lex);
}

/// The systems of test 6 for `seed`, with their names and characteristics: `dense(3, 5, p, seed)`
/// and `dense(4, 4, p, seed)` over 65521 and 2^31 − 1, `boolean(9, 18, s)` and `cubics(8, 9, s)`
/// over GF(2), and `dense(3, 3, 0, seed)` over ℚ.
fn spread_systems(seed: u64) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for p in [65521, 2_147_483_647] {
        out.push((format!("dense(3, 5, {p}, {seed})"), dense(3, 5, p, seed)));
        out.push((format!("dense(4, 4, {p}, {seed})"), dense(4, 4, p, seed)));
    }
    let s = 0xc600 + seed;
    out.push((format!("boolean(9, 18, {s:#x})"), boolean(9, 18, s)));
    out.push((format!("cubics(8, 9, {s:#x})"), cubics(8, 9, s)));
    out.push((format!("dense(3, 3, 0, {seed})"), dense(3, 3, 0, seed)));
    out
}

/// Test 6, columns-eight-threads.1: the systems of `spread_systems`, the seeds of `SEEDS`,
/// signatures on and off, on every count of `COUNTS` under `SPREAD_FORCED`: the basis of the call
/// on one thread, and the report path of the call on the same count without the switch; some call
/// ran a task over the crew.
#[test]
fn calls_with_the_numbering_spread() {
    let mut ran = 0;
    for seed in SEEDS {
        for (name, text) in spread_systems(seed) {
            for signatures in [true, false] {
                let case = format!("{name}, signatures {signatures}");
                let one = groebner(&text, &params(count(1), seed, signatures));
                for n in COUNTS {
                    let case = format!("{case}, {n} threads");
                    let plain = groebner(&text, &params(count(n), seed, signatures));
                    SPREAD_FORCED.set(true);
                    SPREAD_TASKS.set(0);
                    let got = groebner(&text, &params(count(n), seed, signatures));
                    SPREAD_FORCED.set(false);
                    ran += SPREAD_TASKS.get();
                    assert_eq!(basis(&case, &got), basis(&case, &one), "{case}");
                    assert_eq!(
                        path(report_of(&case, &got)),
                        path(report_of(&case, &plain)),
                        "{case}"
                    );
                }
            }
        }
    }
    assert!(ran > 0, "no call ran a task over the crew");
}

/// Test 7, columns-eight-threads.3: a build of test 5 over 65521, seed 3, on a budget of 8 threads
/// whose every spend checks, with a stop forced at the first check of `Site::Columns`, under
/// `SPREAD_FORCED` with a key or an entry a piece, returns `Stop::Deadline`, as the build on one
/// thread under the same stop does; then the stopped budget's crew, under a budget that does not
/// stop, builds the twin's matrix and table.
#[test]
fn a_stop_in_a_spread_numbering() {
    let shape = short(12, 30, 3, 2);
    let drawn = || {
        let m = Random::with_order(65521, 3, &shape, &Grevlex);
        let given: Vec<_> = m.matrix.rows[..m.matrix.given].to_vec();
        (m, given)
    };
    let (mut a, given) = drawn();
    let mut one = on_threads(1, false, Some(Site::Columns));
    let got = built(&mut a, &Grevlex, &given, &mut Buffers::new(), &mut one).err();
    assert!(
        matches!(got, Some(Halt::Stop(Stop::Deadline))),
        "one thread: {got:?}"
    );
    let (mut a, given) = drawn();
    let ma = built(&mut a, &Grevlex, &given, &mut Buffers::new(), &mut budget()).unwrap();
    SPREAD_FORCED.set(true);
    TASK_PIECE.set(Some(1));
    let mut b = on_threads(8, false, Some(Site::Columns));
    let (mut m, given) = drawn();
    let got = built(&mut m, &Grevlex, &given, &mut Buffers::new(), &mut b).err();
    assert!(
        matches!(got, Some(Halt::Stop(Stop::Deadline))),
        "eight threads: {got:?}"
    );
    let crew = b.crew().expect("a crew of 7 helpers");
    let mut next = on_threads(8, false, None);
    next.set_crew(Arc::clone(&crew));
    let (mut m, given) = drawn();
    SPREAD_TASKS.set(0);
    let mb = built(&mut m, &Grevlex, &given, &mut Buffers::new(), &mut next).unwrap();
    SPREAD_FORCED.set(false);
    TASK_PIECE.set(None);
    assert!(
        SPREAD_TASKS.get() > 0,
        "no task over the crew after the stop"
    );
    same("after the stop", &ma, &mb);
    same_tables("after the stop", &a, &m);
}
