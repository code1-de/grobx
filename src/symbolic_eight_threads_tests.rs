//! symbolic-eight-threads, the item's test code: a build whose spread batches store their new
//! monomials by their owners makes the loop's matrix, table id by id, and units, over any count
//! of owners on the call's thread and over the crew; a call on several threads whose builds spread
//! returns the basis and the report path of the call on one thread, the edge cases among them,
//! with the call's bounds kept (`iterations/0202-symbolic-eight-threads/plan.md`, _Test code_,
//! the item's 1 to 6). The oracle is the loop on a twin, the call on one thread, and the checker.
//! The matrices are `cyclic_gap_tests::Random`'s, their given rows' multipliers shifted so that
//! their builds store monomials, built through a run's buffers twice so that the second build
//! takes rows of the first; the calls' systems are `systems::dense`, `systems::random_sparse`, a
//! sparse system spread through a ring of 72 variables, and `symbolic_threads_batch_tests::calls`,
//! of no family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds.

use std::time::Duration;

use crate::budget::Budget;
use crate::cyclic_gap_tests::{Random, Shape, short};
use crate::field::Gf31;
use crate::gf2_bound_losses_tests::certified;
use crate::id::RowSource;
use crate::local_column_tests::PRIMES;
use crate::matrix::{Buffers, Matrix};
use crate::monomial::Dense16;
use crate::order::{Grevlex, Lex, Order};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::rebuilt_reducer_tests::same;
use crate::reduce_threads_tests::{
    CHARACTERISTICS, CancelAtRound, edge, params, path, report_of, systems,
};
use crate::shared_tests::stop_of;
use crate::symbolic_threads_batch_tests::{BOUNDS, built, built_by, calls, same_tables};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::{dense, random_sparse};
use crate::waves::{SPREAD, STORES_GROWN, STORES_SHARED, SYMBOLIC_BATCH, SYMBOLIC_FORCED};
use crate::wide_format_products_tests::spread;
use crate::{Cancel, CheckerMode, ReportSink, Stop, groebner};

/// The owners a batch's steps run for, one after another on the call's thread.
const OWNERS: [usize; 5] = [1, 2, 3, 8, 64];

/// The threads whose crew a build's batches spread over.
const CREWS: [usize; 2] = [2, 8];

/// The shapes of the twins' matrices: small ones, and larger ones whose builds pass the slot
/// array's first load of 512 monomials inside a batch (`shifted`).
/// `symbolic_eight_threads_wall_tests.rs` takes them too.
pub(crate) fn shapes() -> [Shape; 3] {
    [
        short(12, 30, 3, 2),
        short(24, 80, 3, 2),
        short(40, 200, 2, 4),
    ]
}

/// How a twin's build runs: by the loop, in batches over `owners` owners on the call's thread,
/// or in batches over the crew of a call on `threads` threads; each batch at most `bound` entries
/// where Some.
#[derive(Clone, Copy, Debug)]
enum Run {
    Loop,
    Owners(usize, Option<usize>),
    Crew(usize, Option<usize>),
}

/// The given rows of `m`'s matrix, given row k's multiplier times x1^a·x2^b·x3^c, a, b, and c
/// the digits of k in base 3, which `m`'s table interns: `Random`'s constructor built its matrix,
/// so its table holds every product of its own given rows, and a build of the shifted rows stores
/// the products the table lacks, more than the first load of 512 in the larger shapes.
/// `symbolic_eight_threads_wall_tests.rs` takes it too.
pub(crate) fn shifted(m: &mut Random) -> Vec<RowSource> {
    let mut b = Budget::unbounded();
    let given = m.matrix.rows[..m.matrix.given].to_vec();
    given
        .into_iter()
        .zip(0u32..)
        .map(|(r, k)| {
            let digits = [k % 3, k / 3 % 3, k / 9 % 3, 0];
            let s = m
                .table
                .intern(&digits, &mut b)
                .expect("a budget of no bound");
            RowSource {
                element: r.element,
                multiplier: m
                    .table
                    .mul(r.multiplier, s, &mut b)
                    .expect("a product within Dense16"),
            }
        })
        .collect()
}

/// `built` of `given` on `m` through `bufs` in `order`, run as `run` says, and the units it spent:
/// by the loop and over owners on the call's thread as `built_by` builds, over a crew under a
/// budget of `on_threads`.
fn built_as<O: Order<Dense16>>(
    m: &mut Random,
    order: &O,
    given: &[RowSource],
    bufs: &mut Buffers<Gf31>,
    run: Run,
) -> (Matrix, u64) {
    match run {
        Run::Loop => built_by(m, order, given, bufs, None),
        Run::Owners(owners, bound) => built_by(m, order, given, bufs, Some((owners, bound))),
        Run::Crew(threads, bound) => {
            let mut b = on_threads(threads, false, None);
            SYMBOLIC_FORCED.set(true);
            SYMBOLIC_BATCH.set(bound);
            let matrix = built(m, order, given, bufs, &mut b).expect("a budget with no bound");
            SYMBOLIC_FORCED.set(false);
            SYMBOLIC_BATCH.set(None);
            (matrix, b.spent())
        }
    }
}

/// Test 1 and test 2 in one order: twin random matrices of each shape, their given rows shifted
/// (`shifted`), each built twice through its run's buffers, the second build taking rows of the
/// first; on one twin by the loop, on the
/// other in batches by every count of owners and over every crew under every bound. The
/// matrices, the rows taken, the tables id by id, and the units agree after each build; some
/// batch spread. The counts of the batches whose stores grew the slot array and of the lacked
/// entries a batch's own new monomial resolved, summed over every build, are returned.
fn owners_in<O: Order<Dense16> + Copy>(order: O, order_name: &str) -> (usize, usize) {
    let (mut grown, mut shared) = (0, 0);
    let runs: Vec<Run> = OWNERS
        .iter()
        .flat_map(|&o| BOUNDS.map(|b| Run::Owners(o, b)))
        .chain(CREWS.iter().flat_map(|&t| BOUNDS.map(|b| Run::Crew(t, b))))
        .collect();
    for (k, shape) in shapes().iter().enumerate() {
        for p in PRIMES {
            for seed in 1..=4 {
                for &run in &runs {
                    let name = format!("{order_name}, shape {k}, p {p}, seed {seed}, {run:?}");
                    let mut a = Random::with_order(p, seed, shape, &order);
                    let mut b = Random::with_order(p, seed, shape, &order);
                    let given = shifted(&mut a);
                    assert_eq!(shifted(&mut b), given, "{name}: the twins' given rows");
                    let (mut bufs_a, mut bufs_b): (Buffers<Gf31>, Buffers<Gf31>) =
                        (Buffers::new(), Buffers::new());
                    for build in 1..=2 {
                        let name = format!("{name}, build {build}");
                        SPREAD.set(0);
                        STORES_GROWN.set(0);
                        STORES_SHARED.set(0);
                        let (ma, ua) = built_as(&mut a, &order, &given, &mut bufs_a, Run::Loop);
                        assert_eq!(SPREAD.get(), 0, "{name}: the loop spread a batch");
                        let (mb, ub) = built_as(&mut b, &order, &given, &mut bufs_b, run);
                        assert!(SPREAD.get() > 0, "{name}: no batch spread");
                        grown += STORES_GROWN.get();
                        shared += STORES_SHARED.get();
                        same(&name, &ma, &mb);
                        assert_eq!(ma.kept(), mb.kept(), "{name}: the rows taken");
                        assert_eq!(ua, ub, "{name}: the units spent");
                        same_tables(&name, &a, &b);
                        assert_eq!(
                            a.table.slot_count(),
                            b.table.slot_count(),
                            "{name}: the slots"
                        );
                        bufs_a.keep(ma);
                        bufs_b.keep(mb);
                    }
                }
            }
        }
    }
    (grown, shared)
}

/// Test 1 and test 2, symbolic-eight-threads.1 to .10: the batches' stores by owner make the
/// loop's matrix, table, and units, in grevlex, whose numbering merges with the matrix before,
/// and in lex, whose numbering sorts; some batch grew the slot array, and some lacked multiplier
/// or signature product took a new monomial a candidate before it in the batch made, the cases
/// test 2 names.
#[test]
fn owners_store_the_loops_table() {
    let (g1, s1) = owners_in(Grevlex, "grevlex");
    let (g2, s2) = owners_in(Lex, "lex");
    assert!(g1 + g2 > 0, "no batch grew the slot array");
    assert!(
        s1 + s2 > 0,
        "no lacked entry took a new monomial of its batch"
    );
}

/// Test 3, symbolic-eight-threads.1 to .10: the systems over every characteristic, signatures on
/// and off, the seeds of `SEEDS`, the calls of `symbolic_threads_batch_tests::calls`, one that
/// widens its format among them, and a sparse system spread through a ring of 72 variables, 9
/// words of `Dense8`, whose table keeps supports, each on the thread counts of `COUNTS` under
/// `SYMBOLIC_FORCED`: the basis of the call on one thread and its report's path; some batch of
/// each call spread.
#[test]
fn calls_on_every_thread_count() {
    SYMBOLIC_FORCED.set(true);
    let mut cases: Vec<(String, String, u64)> = Vec::new();
    for p in CHARACTERISTICS {
        for seed in SEEDS {
            cases.extend(systems(p, seed).into_iter().map(|(n, t)| (n, t, seed)));
        }
    }
    cases.extend(calls().into_iter().map(|(n, t)| (n, t, 1)));
    cases.push((
        "random_sparse(4, 65521, 3) in 72 variables".to_string(),
        spread(&random_sparse(4, 65521, 3), 72).0,
        3,
    ));
    for (name, text, seed) in cases {
        for signatures in [true, false] {
            let case = format!("{name}, signatures {signatures}");
            SPREAD.set(0);
            let one = groebner(&text, &params(count(1), seed, signatures));
            assert_eq!(SPREAD.get(), 0, "{case}: one thread spread a batch");
            let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
            for n in COUNTS {
                let case = format!("{case}, {n} threads");
                let got = groebner(&text, &params(count(n), seed, signatures));
                assert_eq!(basis(&case, &got), b1, "{case}");
                assert_eq!(path(report_of(&case, &got)), path(r1), "{case}");
                assert!(SPREAD.replace(0) > 0, "{case}: no batch spread");
            }
        }
    }
    SYMBOLIC_FORCED.set(false);
}

/// Test 4: the edge cases over 65521, 2, and ℚ on the thread counts of `COUNTS` under
/// `SYMBOLIC_FORCED` return the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    SYMBOLIC_FORCED.set(true);
    for p in [65521, 2, 0] {
        for (name, text) in edge(p) {
            let case = format!("{name} over {p}");
            let one = basis(&case, &groebner(&text, &params(count(1), 1, true)));
            for n in COUNTS {
                let got = basis(&case, &groebner(&text, &params(count(n), 1, true)));
                assert_eq!(got, one, "{case}, {n} threads");
            }
        }
    }
    SYMBOLIC_FORCED.set(false);
}

/// Test 5, symbolic-eight-threads.6: on eight threads under `SYMBOLIC_FORCED`,
/// `dense(5, 3, 65521, 1)`: a cancel the report's sink raises at the first `round` line returns
/// `Cancel`; a deadline of 1 ms returns `Deadline`; a memory ceiling of one page returns
/// `Memory`; and a call after each returns the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    SYMBOLIC_FORCED.set(true);
    let text = dense(5, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, true)));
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
    SYMBOLIC_FORCED.set(false);
}

/// Test 6: the checker, exact, certifies the calls of test 3 over 65521 and ℚ on eight threads
/// under `SYMBOLIC_FORCED`, and their bases are the bases on one thread the checker certified.
#[test]
fn certified_on_eight_threads() {
    SYMBOLIC_FORCED.set(true);
    for p in [65521, 0] {
        for (name, text) in systems(p, 1) {
            let case = format!("{name} over {p}");
            SYMBOLIC_FORCED.set(false);
            let checked = certified(&case, &text, 1);
            SYMBOLIC_FORCED.set(true);
            let mut params = params(count(8), 1, true);
            params.options.checker = Some(CheckerMode::Exact);
            // An outcome under the exact checker: it certified on eight threads.
            let got = groebner(&text, &params).unwrap_or_else(|e| panic!("{case}: {e:?}"));
            assert_eq!(got.basis, checked, "{case}: the basis");
        }
    }
    SYMBOLIC_FORCED.set(false);
}
