//! reduce-threads, sub-item 2, the crate's test code: a reducer that shares its sweeps over a
//! crew makes the rows, the zeros, the pivots, and the counts of a reducer on one thread, row by
//! row and band by band; the round's cuts and every pivot row's splits; a stop in a shared sweep;
//! and the sweeps a reducer shares (`iterations/0185-reduce-threads/plan.md`, _Test code_, the
//! second sub-item's tests 1 to 5); a stop at every check of a shared sweep (test 6) and a panic in
//! each of its stages (test 7). The matrices are `band_tests::Random`'s, and the reducers
//! `band_tests::reducer_of`'s.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::time::Instant;

use crate::band_tests::{Random, reducer_of};
use crate::budget::{Budget, CHECKS_FORCED, STOP_FORCED, STOP_SKIPS, Site};
use crate::cofactors::NoCofactors;
use crate::columns::Row;
use crate::crew::Crew;
use crate::field::{BAND, Field, Gf2, Gf31, Gf64};
use crate::id::{KeepId, MadeId, MonoId, Pivot, RowId};
use crate::matrix::{Buffers, Reducer, Scan};
use crate::module::Rank1;
use crate::monomial::Dense16;
use crate::q_replays_threads_tests::COUNTS;
use crate::reduce_threads_crew_tests::message;
use crate::share::{self, Pivots, SHARE_FORCED, SHARE_WORK, Share};
use crate::shared_tests::{budget, params};
use crate::sweep::Reduced;
use crate::systems::Rng;
use crate::{Cancel, Stop};

/// A crew of `threads` − 1 helpers.
fn crew(threads: usize) -> Arc<Crew> {
    Arc::new(Crew::spawn(threads - 1).expect("the system starts the helpers"))
}

/// The mass of `m`'s matrix (`share::mass`), under a budget of its own.
fn mass_of<F: Field>(m: &Random<F>) -> Vec<u64> {
    share::mass(&m.matrix, &mut budget()).expect("a budget with no bound")
}

/// The share of `m`'s reducer over `crew`, made under a budget of its own.
/// `crew_tasks_at_once_tests.rs` takes it too.
pub(crate) fn share_of<F: Field>(m: &Random<F>, crew: &Arc<Crew>) -> Share<F> {
    Share::new(Arc::clone(crew), &m.matrix, mass_of(m), &mut budget())
        .expect("a budget with no bound")
}

/// The made rows of `red` as their rows, columns, coefficients, and keepings.
/// `crew_tasks_at_once_tests.rs` takes it too.
#[allow(
    clippy::type_complexity,
    reason = "a made row's four parts, compared whole"
)]
pub(crate) fn made<F: Field>(
    red: &Reducer<'_, F, Rank1>,
) -> Vec<(RowId, Vec<MonoId>, Vec<F::Coef>, KeepId)> {
    red.made
        .iter()
        .map(|r: &Reduced<F>| (r.row, r.cols.clone(), r.coefs.clone(), r.kept))
        .collect()
}

/// The pivots of `red` as pairs, to compare two pivot arrays. `crew_tasks_at_once_tests.rs` takes
/// it too.
pub(crate) fn pivots<F: Field>(red: &Reducer<'_, F, Rank1>) -> Vec<(u8, usize)> {
    red.pivot
        .iter()
        .map(|p| match *p {
            Pivot::None => (0, 0),
            Pivot::Row(r) => (1, r.index()),
            Pivot::New(k) => (2, k.index()),
        })
        .collect()
}

/// Keeps `row` in `red` where it is nonzero; whether it was. `crew_tasks_at_once_tests.rs` takes
/// it too.
pub(crate) fn keep<F: Field>(red: &mut Reducer<'_, F, Rank1>, row: Reduced<F>) -> bool {
    if row.cols.is_empty() {
        return false;
    }
    assert!(
        red.keep::<Dense16, NoCofactors>(row, &mut NoCofactors, &mut Budget::unbounded())
            .expect("a budget without bounds never stops"),
        "a unit leads the row"
    );
    true
}

/// The matrix of a seed, as `band_tests`' test 2 shapes it: given rows twice every third draw.
/// `crew_tasks_at_once_tests.rs` takes it too.
pub(crate) fn random<F: Field>(field: F, seed: u64) -> Random<F> {
    let shape = (4 + (seed % 9) as usize, 6 + (seed % 23) as usize, 3);
    let terms = [8, 30, 80][(seed % 3) as usize];
    Random::of(field, seed, shape, (terms, 5))
}

/// Over `field`, seeds 0 to 59, on every count of `COUNTS`: each row to reduce reduced by
/// `Reducer::reduce` from its leading column, by a reducer that shares and by one that does not,
/// and kept where nonzero. After every row the rows made, the zeros, the pivots, and the two
/// budgets' counts agree; at the end the sharing reducer's dense row is zero.
fn rows_agree<F: Field>(name: &str, field: F) {
    SHARE_FORCED.set(true);
    for threads in COUNTS {
        let crew = crew(threads);
        for seed in 0..60 {
            let case = format!("{name}, {threads} threads, seed {seed}");
            let m = random(field, seed);
            let (mut shared, rest) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
            shared.sharing(share_of(&m, &crew));
            let (mut one, _) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
            let (mut b1, mut b2) = (budget(), budget());
            for &r in &rest {
                let lead = m.matrix.row(r).lead();
                let a = shared
                    .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b1)
                    .expect("no bound stops the row");
                let b = one
                    .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b2)
                    .expect("no bound stops the row");
                assert_eq!(
                    (a.row, &a.cols, &a.coefs),
                    (b.row, &b.cols, &b.coefs),
                    "{case}: row {r}"
                );
                assert_eq!(keep(&mut shared, a), keep(&mut one, b), "{case}: row {r}");
                assert_eq!(b1.counts(), b2.counts(), "{case}: counts after row {r}");
            }
            assert_eq!(made(&shared), made(&one), "{case}: rows made");
            assert_eq!(pivots(&shared), pivots(&one), "{case}: pivots");
            assert!(shared.dense_is_zero(), "{case}: the dense row holds zeros");
        }
    }
    SHARE_FORCED.set(false);
}

/// Test 1, reduce-threads.1 to .5 and .9: rows shared over `Gf31` at 7, 65521, and 2147483647 and
/// over `Gf64` make the rows of one thread.
#[test]
fn shared_rows_make_the_rows_of_one_thread() {
    rows_agree("Gf31 at 7", Gf31::new(7).unwrap());
    rows_agree("Gf31 at 65521", Gf31::new(65521).unwrap());
    rows_agree("Gf31 at 2^31 - 1", Gf31::new(2_147_483_647).unwrap());
    rows_agree(
        "Gf64 at 2^61 - 1",
        Gf64::new(2_305_843_009_213_693_951).unwrap(),
    );
}

/// Over `field`, a field with bands, as `rows_agree` with runs of 2 to `BAND` rows reduced by
/// `Reducer::reduce_band`: the same agreements after every run, the bands zero at the end; among
/// the cases band rows that met the leading column of a band row before them and band rows that
/// reduced to zero.
fn bands_agree<F: Field>(name: &str, field: F) {
    SHARE_FORCED.set(true);
    let (mut met, mut zeros) = (0, 0);
    for threads in COUNTS {
        let crew = crew(threads);
        for seed in 0..60 {
            let case = format!("{name}, {threads} threads, seed {seed}");
            let m = random(field, seed);
            let (mut shared, rest) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
            shared.sharing(share_of(&m, &crew));
            let (mut one, _) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
            let mut rng = Rng::new(seed.rotate_left(7) ^ field.characteristic());
            let (mut b1, mut b2) = (budget(), budget());
            let mut k = 0;
            while k < rest.len() {
                let end = (k + 2 + rng.below(BAND as u64 - 1) as usize).min(rest.len());
                let run = &rest[k..end];
                if run.len() < 2 {
                    break;
                }
                let a = shared
                    .reduce_band(run, &mut b1)
                    .expect("no bound stops the band");
                let b = one
                    .reduce_band(run, &mut b2)
                    .expect("no bound stops the band");
                for (i, (a, b)) in a.into_iter().zip(b).enumerate() {
                    assert_eq!(
                        (a.row, &a.cols, &a.coefs),
                        (b.row, &b.cols, &b.coefs),
                        "{case}: band at {k}, row {i}"
                    );
                    if b.cols.is_empty() {
                        zeros += 1;
                        let twin = m.matrix.rows[run[i].index()];
                        if run[..i].iter().any(|&q| m.matrix.rows[q.index()] == twin) {
                            met += 1;
                        }
                    }
                    assert_eq!(
                        keep(&mut shared, a),
                        keep(&mut one, b),
                        "{case}: band at {k}"
                    );
                }
                assert_eq!(
                    b1.counts(),
                    b2.counts(),
                    "{case}: counts after the band at {k}"
                );
                k = end;
            }
            assert_eq!(made(&shared), made(&one), "{case}: rows made");
            assert_eq!(pivots(&shared), pivots(&one), "{case}: pivots");
            assert!(
                shared
                    .band
                    .iter()
                    .all(|e| e.iter().all(|x| *x == F::Acc::default())),
                "{case}: the band holds zeros"
            );
        }
    }
    SHARE_FORCED.set(false);
    assert!(
        met > 0,
        "{name}: no band row met the lead of a band row before it"
    );
    assert!(zeros > 0, "{name}: no band row reduced to zero");
}

/// Test 2, reduce-threads.1 to .5 and .9: bands shared over `Gf31` at 7, 65521, and 2147483647
/// and over `Gf2` make the bands of one thread.
#[test]
fn shared_bands_make_the_bands_of_one_thread() {
    bands_agree("Gf31 at 7", Gf31::new(7).unwrap());
    bands_agree("Gf31 at 65521", Gf31::new(65521).unwrap());
    bands_agree("Gf31 at 2^31 - 1", Gf31::new(2_147_483_647).unwrap());
    bands_agree("Gf2", Gf2::new());
}

/// The offset of `cols`' first column at or past `cut`.
fn offset(cols: &[usize], cut: usize) -> usize {
    cols.partition_point(|&c| c < cut)
}

/// A matrix row's columns as indices.
fn columns(row: Row<'_>) -> Vec<usize> {
    match row {
        Row::Narrow(cols) => cols.iter().map(|&c| usize::from(c)).collect(),
        Row::Wide(cols) => cols.iter().map(|c| c.index()).collect(),
    }
}

/// Test 3, reduce-threads.4 and .5: the share of a random matrix on eight threads: its cuts run
/// from 0 to the width without decreasing, and each matrix row's split at each cut, and each made
/// row's after its keep, is the offset of its first column at or past the cut.
#[test]
fn the_cuts_and_the_splits() {
    SHARE_FORCED.set(true);
    let crew = crew(8);
    for seed in 0..20 {
        let m = random(Gf31::new(65521).unwrap(), seed);
        let (mut red, rest) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
        red.sharing(share_of(&m, &crew));
        let cuts = red
            .share
            .as_ref()
            .expect("the reducer shares")
            .cuts()
            .to_vec();
        assert_eq!(cuts.len(), 9, "seed {seed}");
        assert_eq!((cuts[0], cuts[8]), (0, m.matrix.columns()), "seed {seed}");
        assert!(
            cuts.windows(2).all(|w| w[0] <= w[1]),
            "seed {seed}: {cuts:?}"
        );
        for r in (0..m.matrix.rows.len()).map(RowId::at) {
            let cols = columns(m.matrix.row(r));
            for (t, &cut) in cuts.iter().enumerate() {
                let share = red.share.as_ref().expect("the reducer shares");
                assert_eq!(
                    share.split(Pivot::Row(r), t),
                    offset(&cols, cut),
                    "seed {seed}, row {r}, cut {t}"
                );
            }
        }
        let mut b = budget();
        for &r in &rest {
            let lead = m.matrix.row(r).lead();
            let row = red
                .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b)
                .expect("no bound stops the row");
            keep(&mut red, row);
        }
        for (k, row) in red.made.iter().enumerate() {
            let cols: Vec<usize> = row.cols.iter().map(|c| c.index()).collect();
            for (t, &cut) in cuts.iter().enumerate() {
                let share = red.share.as_ref().expect("the reducer shares");
                assert_eq!(
                    share.split(Pivot::New(MadeId::at(k)), t),
                    offset(&cols, cut),
                    "seed {seed}, made row {k}, cut {t}"
                );
            }
        }
    }
    SHARE_FORCED.set(false);
}

/// Test 6, reduce-threads.9: on eight threads a stop forced at each full check at `Site::Row` in
/// turn, at the call's thread's own range and at its spends of the helpers' units after it, returns
/// `Deadline` from a shared row and from a shared band, and the first run that passes every check
/// makes the rows of one thread.
#[test]
fn a_stop_at_every_check_of_a_shared_sweep() {
    SHARE_FORCED.set(true);
    let crew = crew(8);
    let after = |checks: u64| {
        STOP_SKIPS.set(checks);
        let b = stopping(true);
        STOP_SKIPS.set(0);
        b
    };
    for seed in [11, 14, 17] {
        let m = with_rest(seed);
        let fresh = || reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
        let shared = || {
            let (mut red, _) = fresh();
            red.sharing(share_of(&m, &crew));
            red
        };
        let rest = fresh().1;
        let lead = m.matrix.row(rest[0]).lead();
        let row = fresh()
            .0
            .reduce::<Dense16, NoCofactors>(rest[0], lead, &mut NoCofactors, &mut budget())
            .expect("no bound stops the row");
        for checks in 0.. {
            let got = shared().reduce::<Dense16, NoCofactors>(
                rest[0],
                lead,
                &mut NoCofactors,
                &mut after(checks),
            );
            match got {
                Err(stop) => assert_eq!(stop, Stop::Deadline, "seed {seed}, a row, {checks}"),
                Ok(got) => {
                    assert!(checks > 0, "seed {seed}: no check in a shared row");
                    assert_eq!(
                        (&got.cols, &got.coefs),
                        (&row.cols, &row.coefs),
                        "seed {seed}, a row past {checks} checks"
                    );
                    break;
                }
            }
        }
        let entries = |band: Vec<Reduced<Gf31>>| -> Vec<_> {
            band.into_iter().map(|r| (r.cols, r.coefs)).collect()
        };
        let band = fresh()
            .0
            .reduce_band(&rest[1..3], &mut budget())
            .map(|b| entries(b.into_iter().collect()))
            .expect("no bound stops the band");
        for checks in 0.. {
            let got = shared()
                .reduce_band(&rest[1..3], &mut after(checks))
                .map(|b| entries(b.into_iter().collect()));
            match got {
                Err(stop) => assert_eq!(stop, Stop::Deadline, "seed {seed}, a band, {checks}"),
                Ok(got) => {
                    assert!(checks > 0, "seed {seed}: no check in a shared band");
                    assert_eq!(got, band, "seed {seed}, a band past {checks} checks");
                    break;
                }
            }
        }
    }
    SHARE_FORCED.set(false);
}

/// No pivot, and a panic at each column of the range.
struct Panicking(Range<usize>);

impl Pivots<Gf31> for Panicking {
    fn at(&self, c: usize) -> Pivot {
        assert!(!self.0.contains(&c), "a stage's column panics");
        Pivot::None
    }

    fn row(&self, _: Pivot) -> (Row<'_>, &[u32]) {
        (Row::Wide(&[]), &[])
    }
}

/// Test 7, reduce-threads.14: on eight threads a panic in each stage of a shared row in turn, the
/// call's thread's and every helper's, resumes on the call's thread once the other stages have left
/// the sweep (`share::Leave`), and the share's next sweep gives every column.
#[test]
fn a_panic_in_a_shared_sweep() {
    SHARE_FORCED.set(true);
    let crew = crew(8);
    let m = with_rest(11);
    let width = m.matrix.columns();
    let mut share = share_of(&m, &crew);
    let cuts = share.cuts().to_vec();
    let mut stages = 0;
    for cut in cuts.windows(2).filter(|w| w[0] < w[1]) {
        let case = format!("columns {from} to {to}", from = cut[0], to = cut[1]);
        let mut sweep = |pivots: Panicking| {
            let mut dense = vec![1; width];
            let mut given = Vec::new();
            let swept = share.sweep_row(
                &m.field,
                &pivots,
                &mut dense,
                MonoId::at(0),
                &mut budget(),
                |_, cols, _| given.extend_from_slice(cols),
            );
            (swept, given)
        };
        let got = panic::catch_unwind(AssertUnwindSafe(|| sweep(Panicking(cut[0]..cut[1]))));
        let payload = got.expect_err("the stage's panic reaches the caller");
        assert_eq!(
            message(payload.as_ref()),
            "a stage's column panics",
            "{case}"
        );
        let (swept, given) = sweep(Panicking(0..0));
        assert_eq!(swept, Ok(true), "{case}: the next sweep");
        let all: Vec<MonoId> = (0..width).map(MonoId::at).collect();
        assert_eq!(given, all, "{case}: the next sweep's columns");
        stages += 1;
    }
    SHARE_FORCED.set(false);
    assert!(stages > 1, "{stages} stages");
}

/// The first matrix of `random` over 65521 from seed `seed` on whose rows to reduce number three
/// or more.
fn with_rest(seed: u64) -> Random<Gf31> {
    (seed..)
        .map(|s| random(Gf31::new(65521).unwrap(), s))
        .find(|m| {
            reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new())
                .1
                .len()
                >= 3
        })
        .expect("a seed whose matrix has three rows to reduce")
}

/// The budget of a call whose every spend checks, its cancel raised, or a stop forced at
/// `Site::Row` where `forced`.
fn stopping(forced: bool) -> Budget {
    let mut p = params(1);
    if !forced {
        let cancel = Cancel::new();
        cancel.set();
        p.options.cancel = Some(cancel);
    }
    CHECKS_FORCED.set(true);
    STOP_FORCED.set(forced.then_some(Site::Row));
    let b = Budget::new(Instant::now(), &p).expect("a budget of these parameters");
    CHECKS_FORCED.set(false);
    STOP_FORCED.set(None);
    b
}

/// Test 4, reduce-threads.9: a shared row and a shared band under a budget whose cancel is raised
/// return `Stop::Cancel`, and under one with a stop forced at `Site::Row` return
/// `Stop::Deadline`; the next sweep under a budget without a stop makes the rows of one thread.
#[test]
fn a_stop_in_a_shared_sweep() {
    SHARE_FORCED.set(true);
    let crew = crew(8);
    for (forced, want) in [(false, Stop::Cancel), (true, Stop::Deadline)] {
        let m = with_rest(11);
        let (mut shared, rest) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
        shared.sharing(share_of(&m, &crew));
        let r = rest[0];
        let lead = m.matrix.row(r).lead();
        let got =
            shared.reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut stopping(forced));
        assert_eq!(got.err(), Some(want), "a row, forced {forced}");
        let got = shared.reduce_band(&rest[1..3], &mut stopping(forced));
        assert_eq!(got.err(), Some(want), "a band, forced {forced}");
        let m = with_rest(12);
        let (mut shared, rest) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
        shared.sharing(share_of(&m, &crew));
        let (mut one, _) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
        let (mut b1, mut b2) = (budget(), budget());
        for &r in &rest {
            let lead = m.matrix.row(r).lead();
            let a = shared
                .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b1)
                .expect("no bound stops the row");
            let b = one
                .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b2)
                .expect("no bound stops the row");
            assert_eq!(
                (&a.cols, &a.coefs),
                (&b.cols, &b.coefs),
                "after a stop, row {r}"
            );
            keep(&mut shared, a);
            keep(&mut one, b);
        }
    }
    SHARE_FORCED.set(false);
}

/// Test 5, reduce-threads.6 and .8: without `SHARE_FORCED`, `shares` holds where the lengths of
/// the reducer rows leading at the sweep's first column or right of it, times its rows, reach
/// `SHARE_WORK`, and not below; the mass is those lengths. A reducer whose rows take the marked
/// scan makes the rows of one thread with no sweep shared.
#[test]
fn what_a_reducer_shares() {
    let crew = crew(8);
    let m = with_rest(5);
    let mass = mass_of(&m);
    assert_eq!(
        mass.len(),
        m.matrix.columns() + 1,
        "a mass a column and one"
    );
    for (c, &got) in mass.iter().enumerate() {
        let want: u64 = (m.matrix.given..m.matrix.rows.len())
            .map(RowId::at)
            .filter(|&r| m.matrix.row(r).lead().index() >= c)
            .map(|r| m.matrix.row(r).len() as u64)
            .sum();
        assert_eq!(got, want, "column {c}");
    }
    let share = share_of(&m, &crew);
    for (c, &at) in mass.iter().enumerate().take(m.matrix.columns()) {
        for rows in [1, 4] {
            assert_eq!(
                share.shares(MonoId::at(c), rows),
                at * rows as u64 >= SHARE_WORK,
                "column {c}, {rows} rows"
            );
        }
    }
    SHARE_FORCED.set(true);
    let mut bufs = Buffers::new();
    bufs.scan = Scan::Marked;
    let (mut shared, rest) = reducer_of(&m.field, &m.basis, &m.matrix, &mut bufs);
    shared.sharing(share_of(&m, &crew));
    let (mut one, _) = reducer_of(&m.field, &m.basis, &m.matrix, &mut Buffers::new());
    let (mut b1, mut b2) = (budget(), budget());
    for &r in &rest {
        let lead = m.matrix.row(r).lead();
        let a = shared
            .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b1)
            .expect("no bound stops the row");
        let b = one
            .reduce::<Dense16, NoCofactors>(r, lead, &mut NoCofactors, &mut b2)
            .expect("no bound stops the row");
        assert_eq!(
            (&a.cols, &a.coefs),
            (&b.cols, &b.coefs),
            "the marked scan, row {r}"
        );
        keep(&mut shared, a);
        keep(&mut one, b);
    }
    assert_eq!(
        shared.share.as_ref().expect("the reducer shares").sweeps,
        0,
        "the marked scan shares no sweep"
    );
    SHARE_FORCED.set(false);
}
