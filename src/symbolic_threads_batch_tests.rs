//! symbolic-threads, sub-item 2, the crate's test code: a build whose waves run in batches on the
//! call's thread, the owners one after another, makes the matrix, the table, and the units of the
//! loop on one thread, and a call whose builds run so returns the loop's basis along its path
//! (`iterations/0186-symbolic-threads/plan.md`, _Test code_, the second sub-item's 1 to 3), and a
//! build past the format's degree returns the loop's overflow (test 4, the implementer's). The
//! oracle is the loop on a twin: `waves::build_by` with the batches off. The matrices are
//! `cyclic_gap_tests::Random`'s, built through a run's buffers twice so that the second build takes
//! rows of the first, as `local_column_tests::kept_rows_and_the_merge_in` builds them; the calls'
//! systems are `systems::dense`, `systems::random_sparse`, `gf2_input_time_tests::sparse_pivots`,
//! whose runs take the tails' rounds, and a run that widens its format, of no family of the
//! instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds.

use rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::Error;
use crate::budget::Budget;
use crate::cyclic_gap_tests::{Random, short};
use crate::divisors::Divisors;
use crate::field::{Field, Gf31};
use crate::gf2_bound_losses_tests::certified;
use crate::gf2_input_time_tests::sparse_pivots;
use crate::halt::Halt;
use crate::id::{MonoId, RowSource};
use crate::local_column_tests::PRIMES;
use crate::matrix::{Buffers, KEPT_BOUND, Matrix, NARROW_BOUND};
use crate::module::Rank1;
use crate::monomial::{Dense16, Format};
use crate::order::{Grevlex, Lex, Order};
use crate::poly::{Basis, Poly};
use crate::q_replays_threads_tests::{basis, count};
use crate::rebuilt_reducer_tests::same;
use crate::reduce_threads_tests::{params, path, report_of};
use crate::report_tests::lines;
use crate::shared_tests::budget;
use crate::systems::{dense, random_sparse};
use crate::table::Table;
use crate::waves::{self, PlainSearch, SPREAD, SYMBOLIC_BATCH, SYMBOLIC_FORCED, SYMBOLIC_OWNERS};
use crate::{Outcome, groebner};

/// The owners a batch's steps run for, one after another on the call's thread.
const OWNERS: [usize; 4] = [1, 2, 3, 8];

/// The batch bounds: `BATCH` itself, one that cuts a wave into batches of a few rows, and one that
/// cuts rows. `symbolic_eight_threads_tests.rs` takes them too.
pub(crate) const BOUNDS: [Option<usize>; 3] = [None, Some(64), Some(7)];

/// The switches of a build in batches: every batch spread, over `owners` owners on the call's
/// thread, at most `bound` entries a batch where Some; or all of them off.
fn batches(on: Option<(usize, Option<usize>)>) {
    SYMBOLIC_FORCED.set(on.is_some());
    SYMBOLIC_OWNERS.set(on.map(|(owners, _)| owners));
    SYMBOLIC_BATCH.set(on.and_then(|(_, bound)| bound));
}

/// The plain run's build of `given` on `m`'s table and basis through `bufs` in `order` under
/// `budget`, every monomial searched, the divisors made under a budget of their own, so that
/// `budget` spends and checks for the build alone. `symbolic_threads_crew_tests.rs` takes it too.
pub(crate) fn built<O: Order<Dense16>>(
    m: &mut Random,
    order: &O,
    given: &[RowSource],
    bufs: &mut Buffers<Gf31>,
    budget: &mut Budget,
) -> Result<Matrix, Halt> {
    let divisors = Divisors::new(&m.table, &m.basis, &mut Budget::unbounded())?;
    let search = PlainSearch::new(&divisors, |_| true);
    let (matrix, _) = waves::build_by(
        &mut m.table,
        &m.basis,
        order,
        given.to_vec(),
        bufs,
        budget,
        &search,
    )?;
    Ok(matrix)
}

/// `built` under a budget of no bound and the switches `on` sets (`batches`), and the units it
/// spent. `symbolic_eight_threads_tests.rs` takes it too.
pub(crate) fn built_by<O: Order<Dense16>>(
    m: &mut Random,
    order: &O,
    given: &[RowSource],
    bufs: &mut Buffers<Gf31>,
    on: Option<(usize, Option<usize>)>,
) -> (Matrix, u64) {
    let mut b = budget();
    batches(on);
    let matrix = built(m, order, given, bufs, &mut b).expect("a budget with no bound");
    batches(None);
    (matrix, b.spent())
}

/// Asserts that the twins' tables hold the same monomials id by id, with the same stamps and
/// column slots. `symbolic_threads_crew_tests.rs` takes it too.
pub(crate) fn same_tables(name: &str, a: &Random, b: &Random) {
    assert_eq!(a.table.len(), b.table.len(), "{name}: the monomials stored");
    for id in (0..a.table.len()).map(MonoId::at) {
        assert_eq!(
            a.table.monomial(id),
            b.table.monomial(id),
            "{name}: id {id}"
        );
        assert_eq!(
            a.table.stamp(id),
            b.table.stamp(id),
            "{name}: the stamp of {id}"
        );
        assert_eq!(
            a.table.column(id),
            b.table.column(id),
            "{name}: the column of {id}"
        );
    }
}

/// Test 1 and test 2 in one order: twin random matrices, each built twice through its run's
/// buffers, the second build taking rows of the first; on one twin by the loop, on the other in
/// batches over each count of owners under each bound. The matrices, the tables, and the units
/// agree after each build, some batch spread, and some second build took a row of the first.
fn batches_in<O: Order<Dense16> + Copy>(
    order: O,
    order_name: &str,
    kept: Option<usize>,
    narrow: Option<usize>,
) {
    KEPT_BOUND.set(kept);
    NARROW_BOUND.set(narrow);
    // The rows taken, and the second builds that took none of the first's reducer rows.
    let (mut taken, mut dropped) = (0, 0);
    for p in PRIMES {
        for seed in 1..=8 {
            for owners in OWNERS {
                for bound in BOUNDS {
                    let name = format!(
                        "{order_name}, p {p}, seed {seed}, {owners} owners, bound {bound:?}, \
                         kept {kept:?}, narrow {narrow:?}"
                    );
                    let mut a = Random::with_order(p, seed, &short(12, 30, 3, 2), &order);
                    let mut b = Random::with_order(p, seed, &short(12, 30, 3, 2), &order);
                    let given: Vec<_> = a.matrix.rows[..a.matrix.given].to_vec();
                    let (mut bufs_a, mut bufs_b): (Buffers<Gf31>, Buffers<Gf31>) =
                        (Buffers::new(), Buffers::new());
                    // The reducer rows of the build before.
                    let mut reducers = 0;
                    for build in 1..=2 {
                        let name = format!("{name}, build {build}");
                        SPREAD.set(0);
                        let (ma, ua) = built_by(&mut a, &order, &given, &mut bufs_a, None);
                        let (mb, ub) =
                            built_by(&mut b, &order, &given, &mut bufs_b, Some((owners, bound)));
                        assert!(SPREAD.get() > 0, "{name}: no batch spread");
                        same(&name, &ma, &mb);
                        assert_eq!(ma.kept(), mb.kept(), "{name}: the rows taken");
                        assert_eq!(ua, ub, "{name}: the units spent");
                        same_tables(&name, &a, &b);
                        taken += mb.kept();
                        if build == 2 && reducers > 0 && mb.kept() == 0 {
                            dropped += 1;
                        }
                        reducers = mb.rows.len() - mb.given;
                        bufs_a.keep(ma);
                        bufs_b.keep(mb);
                    }
                }
            }
        }
    }
    KEPT_BOUND.set(None);
    NARROW_BOUND.set(None);
    assert!(
        taken > 0,
        "{order_name}: no build took a row of the build before"
    );
    assert!(
        kept.is_none() || dropped > 0,
        "{order_name}: no build dropped the rows of the build before"
    );
}

/// Test 1, symbolic-threads.2, .4, .7 to .10, .12, .13, and .15: the batches make the loop's
/// matrix, table, and units, in grevlex, whose numbering merges with the matrix before, and in
/// lex, whose numbering sorts.
#[test]
fn batches_make_the_loops_matrix() {
    batches_in(Grevlex, "grevlex", None, None);
    batches_in(Lex, "lex", None, None);
}

/// Test 2, symbolic-threads.13 and .14: as test 1 with the slack past the most words a matrix
/// held 64, so that some second builds drop the matrix before's rows at a given row's room,
/// inside a batch where the bound cuts none, and others take rows, and with the round's monomials
/// a narrow build holds 24, so that the vector widens inside a wave; each row's columns agree as
/// columns (`same`). A second build takes every reducer row of the first where it keeps them, as
/// both build the same given rows, so a drop comes at a given row; a slack of 0 drops at the
/// first, and no build then takes a row.
#[test]
fn batches_at_the_bounds() {
    batches_in(Grevlex, "grevlex", Some(64), None);
    batches_in(Grevlex, "grevlex", None, Some(24));
    batches_in(Lex, "lex", Some(64), Some(24));
}

/// Test 4, symbolic-threads.4: in lex, x + y^(D − 1) + z, D the format's degree bound, leads with
/// x, and the given row y^2 times it passes the format at its tail's product while its lead lies
/// within it: the build returns `Halt::Overflow` by the loop and in batches over one owner and
/// three, the latter at most 7 entries a batch.
#[test]
fn batches_past_the_degree_bound() {
    let field = Gf31::new(65521).unwrap();
    let max = Dense16::MAX_DEGREE;
    for on in [None, Some((1, None)), Some((3, Some(7)))] {
        let mut table = Table::new(Dense16::new(4), &mut Xoshiro256PlusPlus::seed_from_u64(5));
        let mut intern = |e: [u32; 4]| table.intern(&e, &mut Budget::unbounded()).unwrap();
        let (x, tail, z, t) = (
            intern([1, 0, 0, 0]),
            intern([0, max - 1, 0, 0]),
            intern([0, 0, 1, 0]),
            intern([0, 2, 0, 0]),
        );
        let mut terms = vec![
            (x, field.coef(1)),
            (tail, field.coef(2)),
            (z, field.coef(3)),
        ];
        let g: Poly<Gf31, Rank1> = Poly::from_terms(&mut terms, &field, &table, &Lex, ());
        let mut basis: Basis<Gf31, Rank1> = Basis::new();
        basis.push_min(&table, g, &mut Budget::unbounded()).unwrap();
        let given = vec![RowSource {
            element: basis.min()[0],
            multiplier: t,
        }];
        let mut b = budget();
        let divisors = Divisors::new(&table, &basis, &mut b).unwrap();
        let search = PlainSearch::new(&divisors, |_| true);
        SPREAD.set(0);
        batches(on);
        let got = waves::build_by(
            &mut table,
            &basis,
            &Lex,
            given,
            &mut Buffers::<Gf31>::new(),
            &mut b,
            &search,
        )
        .err();
        batches(None);
        assert_eq!(got, Some(Halt::Overflow), "batches {on:?}");
        assert_eq!(SPREAD.get() > 0, on.is_some(), "batches {on:?}: the spread");
    }
}

/// The calls of test 3: their names and texts. `symbolic_threads_crew_tests.rs` takes them too.
pub(crate) fn calls() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for p in [65521, 2] {
        out.push((format!("dense(4, 4, {p}, 1)"), dense(4, 4, p, 1)));
        out.push((
            format!("sparse_pivots(16, 6, 12, {p}, 0x0186)"),
            sparse_pivots(16, 6, 12, p, 0x0186),
        ));
    }
    out.push(("dense(3, 4, 0, 1)".to_string(), dense(3, 4, 0, 1)));
    out.push(("random_sparse(6, 2, 1)".to_string(), random_sparse(6, 2, 1)));
    out.push((
        "a run that widens".to_string(),
        "x,y,z\n65521\nx^100*y+y^2+z+1,\nx*y^30+x^2*z+x,\nz^2+x*y+3\n".to_string(),
    ));
    out
}

/// Whether a call's report holds a `tails` line of given rows, a tails' build.
fn tails_built(got: &Result<Outcome, Error>) -> bool {
    lines(report_of("tails", got))
        .iter()
        .any(|l| l.kind == "tails" && l.get("given").is_some_and(|g| g != "0"))
}

/// Test 3, symbolic-threads.2 to .11 and .21: on one thread, each call with the batches off and
/// with every batch spread over 3 owners at most 64 entries a batch returns one basis and one
/// report path; with the batches off, the basis the exact checker certifies. Some call took a
/// tails' build.
#[test]
fn calls_with_batches_on_one_thread() {
    let mut tails = 0;
    for (name, text) in calls() {
        for signatures in [true, false] {
            let case = format!("{name}, signatures {signatures}");
            let checked = certified(&case, &text, 1);
            let off = groebner(&text, &params(count(1), 1, signatures));
            batches(Some((3, Some(64))));
            let on = groebner(&text, &params(count(1), 1, signatures));
            batches(None);
            assert_eq!(basis(&case, &off), checked, "{case}: the waves' order");
            assert_eq!(basis(&case, &on), checked, "{case}: in batches");
            assert_eq!(
                path(report_of(&case, &on)),
                path(report_of(&case, &off)),
                "{case}: the path in batches"
            );
            tails += u32::from(tails_built(&on));
        }
    }
    assert!(tails > 0, "no call took a tails' build");
}
