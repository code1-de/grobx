//! fanned-blocks-eight-threads, sub-item 1's test code: the band sweep in the marked scan makes the
//! results of the band sweep in the dense scan, and the finish of a band job's results in its band
//! makes each result's reduction by every pivot and by the results before it, sweeps nothing where
//! no row made since the batch reaches a result, and returns a stop of its spend
//! (`iterations/0204-fanned-blocks-eight-threads/plan.md`, _Test code_, sub-item 1, 1 to 4). The
//! oracle is a reduction in plain modular arithmetic of the test's own: each row dense, cancelled
//! left to right by monic pivot rows. The bands and pivot rows are random, of a few hundred
//! columns, of no family of the instance corpus (`WORKFLOW.md`, step 5).

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::sync::atomic::AtomicBool;

use crate::Stop;
use crate::budget::{Site, Units};
use crate::columns::Row;
use crate::field::{BAND, Field, Gf31};
use crate::id::{KeepId, MadeId, MonoId, Pivot, RowId};
use crate::share::Pivots;
use crate::shared_tests::COMBINING;
use crate::sweep::{MARK_BITS, Reduced, finish_band, mark, sweep_band_from};
use crate::systems::Rng;

/// A sparse row: its increasing columns and their coefficients, of [1, p).
/// `backsub_eight_threads_jobs_tests.rs` takes it too.
pub(crate) type Sparse = (Vec<MonoId>, Vec<u32>);

/// Pivot rows by their leading columns: `pivot[c]` the pivot of column c, `old[i]` the pivot row
/// `Pivot::Row` i, a row of the matrix, and `made[k]` the pivot row `Pivot::New` k, a made row;
/// each monic, its leading entry first. `backsub_eight_threads_jobs_tests.rs` and
/// `blocks_at_once_board_tests.rs` take them too.
pub(crate) struct Pivotal {
    pivot: Vec<Pivot>,
    old: Vec<Sparse>,
    pub(crate) made: Vec<Sparse>,
}

impl Pivots<Gf31> for Pivotal {
    fn at(&self, c: usize) -> Pivot {
        self.pivot[c]
    }

    fn row(&self, p: Pivot) -> (Row<'_>, &[u32]) {
        let r = match p {
            Pivot::Row(i) => &self.old[i.index()],
            Pivot::New(k) => &self.made[k.index()],
            Pivot::None => return (Row::Wide(&[]), &[]),
        };
        (Row::Wide(&r.0), &r.1)
    }
}

impl Pivotal {
    /// No pivot over `width` columns.
    pub(crate) fn new(width: usize) -> Pivotal {
        Pivotal {
            pivot: vec![Pivot::None; width],
            old: Vec::new(),
            made: Vec::new(),
        }
    }

    /// Holds the monic row `row`, nonzero, as the pivot of its leading column, which holds none
    /// yet: a made row where `made` holds, else a row of the matrix.
    pub(crate) fn hold(&mut self, row: Sparse, made: bool) {
        let lead = row.0[0].index();
        assert!(self.pivot[lead].is_none(), "column {lead} holds a pivot");
        assert_eq!(row.1[0], 1, "a monic pivot row");
        if made {
            self.pivot[lead] = Pivot::New(MadeId::at(self.made.len()));
            self.made.push(row);
        } else {
            self.pivot[lead] = Pivot::Row(RowId::at(self.old.len()));
            self.old.push(row);
        }
    }

    /// Every pivot row with its leading column, for `reduce`: the matrix's where `made` is false,
    /// else the made rows too.
    pub(crate) fn leads(&self, made: bool) -> Vec<(usize, &Sparse)> {
        let rows = self.old.iter().chain(self.made.iter().filter(|_| made));
        rows.map(|r| (r.0[0].index(), r)).collect()
    }
}

/// A random sparse row over `width` columns from column `first` on: each later column kept with
/// probability about `density` in 16, column `first` always, nonzero coefficients of [1, p).
fn sparse(p: u64, rng: &mut Rng, (first, width): (usize, usize), density: u64) -> Sparse {
    let (mut cols, mut coefs) = (Vec::new(), Vec::new());
    for c in first..width {
        if c == first || rng.below(16) < density {
            cols.push(MonoId::at(c));
            coefs.push((1 + rng.below(p - 1)) as u32);
        }
    }
    (cols, coefs)
}

/// `x⁻¹` mod the prime p, x not 0, by Fermat.
fn inverse(p: u64, x: u64) -> u64 {
    let (mut base, mut e, mut out) = (x % p, p - 2, 1u64);
    while e > 0 {
        if e & 1 == 1 {
            out = out * base % p;
        }
        base = base * base % p;
        e >>= 1;
    }
    out
}

/// `row` reduced mod p by `pivots`, monic rows by their leading columns, over `width` columns:
/// dense, each entry at a pivot's leading column cancelled from the left; the sparse result.
/// `backsub_eight_threads_jobs_tests.rs` takes it too.
pub(crate) fn reduce(p: u64, width: usize, row: &Sparse, pivots: &[(usize, &Sparse)]) -> Sparse {
    let mut by_lead: Vec<Option<&Sparse>> = vec![None; width];
    for &(c, r) in pivots {
        by_lead[c] = Some(r);
    }
    let mut v = vec![0u64; width];
    for (&c, &a) in row.0.iter().zip(&row.1) {
        v[c.index()] = u64::from(a);
    }
    for c in 0..width {
        if v[c] == 0 {
            continue;
        }
        if let Some(r) = by_lead[c] {
            let k = v[c];
            for (&d, &a) in r.0.iter().zip(&r.1) {
                let d = d.index();
                v[d] = (v[d] + p - k * u64::from(a) % p) % p;
            }
        }
    }
    let (mut cols, mut coefs) = (Vec::new(), Vec::new());
    for (c, &a) in v.iter().enumerate() {
        if a != 0 {
            cols.push(MonoId::at(c));
            coefs.push(a as u32);
        }
    }
    (cols, coefs)
}

/// `row` scaled mod p to a leading coefficient of 1; empty where it is.
fn monic(p: u64, row: &Sparse) -> Sparse {
    let Some(&lead) = row.1.first() else {
        return (Vec::new(), Vec::new());
    };
    let inv = inverse(p, u64::from(lead));
    let coefs = row
        .1
        .iter()
        .map(|&a| (u64::from(a) * inv % p) as u32)
        .collect();
    (row.0.clone(), coefs)
}

/// The pivots of one case over `width` columns: `old` random rows as rows of the matrix
/// (`Pivot::Row`), then `new` as made rows (`Pivot::New`, numbered from 0), each reduced by the
/// pivot rows before it and made monic, and held where it is not zero and its leading column holds
/// no pivot yet. `backsub_eight_threads_jobs_tests.rs` takes them too.
pub(crate) fn pivots(p: u64, rng: &mut Rng, width: usize, (old, new): (usize, usize)) -> Pivotal {
    let mut t = Pivotal::new(width);
    for i in 0..old + new {
        let first = rng.below(width as u64 - 1) as usize;
        let row = sparse(p, rng, (first, width), 3);
        let row = monic(p, &reduce(p, width, &row, &t.leads(true)));
        if row.0.is_empty() || !t.pivot[row.0[0].index()].is_none() {
            continue;
        }
        t.hold(row, i >= old);
    }
    t
}

/// An empty result.
fn empty() -> Reduced<Gf31> {
    Reduced {
        row: RowId::NONE,
        cols: Vec::new(),
        coefs: Vec::new(),
        kept: KeepId::NONE,
    }
}

/// A band of `width` columns, zero, and its marks, clear.
fn zero_band(width: usize) -> (Vec<[i64; BAND]>, Vec<u64>) {
    (vec![[0; BAND]; width], vec![0; width.div_ceil(MARK_BITS)])
}

/// Test 1, fanned-blocks-eight-threads.5: over `Gf31` at each of `COMBINING`, seeds 1 to 24, the
/// band sweep in the marked scan, `sweep_band_from::<false, true, …>`, over 1 to `BAND` band rows
/// of random entries loaded with their columns marked, makes the results of the band sweep in the
/// dense scan on a copy of the band, column for column and coefficient for coefficient; both bands
/// are zero after, and the marks are clear; both count as subtracted the same entries.
#[test]
fn the_marked_band_sweep_is_the_dense_one() {
    for p in COMBINING {
        let f = Gf31::new(p).expect("a prime below 2^31");
        for seed in 1..=24u64 {
            let mut rng = Rng::new(0x0204_0100 + seed);
            let width = 48 + rng.below(253) as usize;
            let t = pivots(p, &mut rng, width, (width / 3, 0));
            let n = 1 + rng.below(BAND as u64) as usize;
            let (mut band, mut marks) = zero_band(width);
            let mut from = MonoId::NONE;
            for k in 0..n {
                let first = rng.below(width as u64 / 2) as usize;
                let (cols, coefs) = sparse(p, &mut rng, (first, width), 4);
                from = from.min(cols[0]);
                // SAFETY: the columns lie below the band's width, a coefficient each, k < BAND.
                unsafe { f.load_band(&mut band, k, &cols, &coefs) };
                mark(&mut marks, &cols);
            }
            let mut dense = band.clone();
            let abort = AtomicBool::new(false);
            let (mut ua, mut ub) = (Units::new(&abort), Units::new(&abort));
            let mut a: Vec<Reduced<Gf31>> = (0..n).map(|_| empty()).collect();
            let mut b: Vec<Reduced<Gf31>> = (0..n).map(|_| empty()).collect();
            let case = format!("p {p}, seed {seed}, {n} band rows, {width} columns");
            sweep_band_from::<false, true, Gf31, Pivotal, Units<'_>>(
                &f,
                &t,
                (&mut band, &mut marks, n, from),
                &mut a,
                (&mut ua, Site::Row),
            )
            .unwrap_or_else(|s| panic!("{case}: {s:?}"));
            sweep_band_from::<false, false, Gf31, Pivotal, Units<'_>>(
                &f,
                &t,
                (&mut dense, &mut [], n, from),
                &mut b,
                (&mut ub, Site::Row),
            )
            .unwrap_or_else(|s| panic!("{case}: {s:?}"));
            for k in 0..n {
                assert_eq!(
                    (&a[k].cols, &a[k].coefs),
                    (&b[k].cols, &b[k].coefs),
                    "{case}: band row {k}"
                );
            }
            assert!(band.iter().all(|e| *e == [0; BAND]), "{case}: the band");
            assert!(dense.iter().all(|e| *e == [0; BAND]), "{case}: the copy");
            assert!(marks.iter().all(|&w| w == 0), "{case}: the marks");
            assert_eq!(
                ua.spent().subtracted,
                ub.spent().subtracted,
                "{case}: subtracted"
            );
        }
    }
}

/// The results of a band job over `width` columns for the pivots `t`: up to `BAND` random rows,
/// some empty, each reduced by the pivots set before the batch alone (`Pivot::Row`), as the job's
/// sweep leaves them.
fn results(p: u64, rng: &mut Rng, width: usize, t: &Pivotal) -> Vec<Sparse> {
    let before = t.leads(false);
    let n = 1 + rng.below(BAND as u64) as usize;
    (0..n)
        .map(|_| {
            if rng.below(5) == 0 {
                return (Vec::new(), Vec::new());
            }
            let first = rng.below(width as u64 / 2) as usize;
            let row = sparse(p, rng, (first, width), 4);
            reduce(p, width, &row, &before)
        })
        .collect()
}

/// `rows` as a job's results.
fn as_results(rows: &[Sparse]) -> Vec<Reduced<Gf31>> {
    rows.iter()
        .map(|(cols, coefs)| Reduced {
            row: RowId::at(0),
            cols: cols.clone(),
            coefs: coefs.clone(),
            kept: KeepId::NONE,
        })
        .collect()
}

/// Test 2, fanned-blocks-eight-threads.4: over `Gf31` at each of `COMBINING`, seeds 1 to 24,
/// pivots set before a batch and rows made since, and a band job's results reduced by the pivots
/// set before the batch, some empty: `finish_band` sweeps them, and each result, made monic, is
/// the test's reduction of it by every pivot and by the results before it, each made monic and
/// held as a pivot where it is not zero; a result that reduces to zero is empty; the band is zero
/// after and the marks clear.
#[test]
fn a_band_finish_is_the_reduction_in_turn() {
    let mut swept = 0;
    for p in COMBINING {
        let f = Gf31::new(p).expect("a prime below 2^31");
        for seed in 1..=24u64 {
            let mut rng = Rng::new(0x0204_0200 + seed);
            let width = 48 + rng.below(253) as usize;
            let new = 6 + rng.below(10) as usize;
            let t = pivots(p, &mut rng, width, (width / 4, new));
            let rows = results(p, &mut rng, width, &t);
            let case = format!("p {p}, seed {seed}, {n} results", n = rows.len());
            let mut want: Vec<Sparse> = Vec::new();
            let mut held: Vec<Sparse> = Vec::new();
            for row in &rows {
                let mut by = t.leads(true);
                by.extend(held.iter().map(|r| (r.0[0].index(), r)));
                let r = monic(p, &reduce(p, width, row, &by));
                if !r.0.is_empty() {
                    held.push(r.clone());
                }
                want.push(r);
            }
            let reaches = rows
                .iter()
                .any(|r| r.0.iter().any(|c| t.at(c.index()).is_new()));
            let (mut band, mut marks) = zero_band(width);
            let mut got = as_results(&rows);
            let abort = AtomicBool::new(false);
            let mut spend = Units::new(&abort);
            let did = finish_band(&f, &t, 0, (&mut band, &mut marks), &mut got, &mut spend)
                .unwrap_or_else(|s| panic!("{case}: {s:?}"));
            assert_eq!(did, reaches, "{case}: whether it swept");
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                let g = monic(p, &(g.cols.clone(), g.coefs.clone()));
                if did {
                    assert_eq!(&g, w, "{case}: result {k}");
                }
            }
            assert!(band.iter().all(|e| *e == [0; BAND]), "{case}: the band");
            assert!(marks.iter().all(|&w| w == 0), "{case}: the marks");
            swept += usize::from(did);
        }
    }
    assert!(swept >= 24, "{swept} finishes swept");
}

/// Test 3, fanned-blocks-eight-threads.6: where every made row counts as made before the batch,
/// and where rows were made since but no result holds a column of one, `finish_band` sweeps
/// nothing: every result stands as it was, the band is zero and the marks clear, and the spend
/// counts the results' columns read and nothing as subtracted.
#[test]
fn no_sweep_without_a_row_made_since() {
    for p in COMBINING {
        let f = Gf31::new(p).expect("a prime below 2^31");
        for seed in 1..=12u64 {
            let mut rng = Rng::new(0x0204_0300 + seed);
            let width = 48 + rng.below(253) as usize;
            let t = pivots(p, &mut rng, width, (width / 4, 6));
            let made = t.made.len();
            let rows = results(p, &mut rng, width, &t);
            // Every made row counts as made before the batch.
            let case = format!("p {p}, seed {seed}, before");
            let (mut band, mut marks) = zero_band(width);
            let mut got = as_results(&rows);
            let abort = AtomicBool::new(false);
            let mut spend = Units::new(&abort);
            let did = finish_band(&f, &t, made, (&mut band, &mut marks), &mut got, &mut spend)
                .unwrap_or_else(|s| panic!("{case}: {s:?}"));
            assert!(!did, "{case}");
            for (g, r) in got.iter().zip(&rows) {
                assert_eq!((&g.cols, &g.coefs), (&r.0, &r.1), "{case}");
            }
            assert!(band.iter().all(|e| *e == [0; BAND]), "{case}: the band");
            assert!(marks.iter().all(|&w| w == 0), "{case}: the marks");
            let read: usize = rows.iter().map(|r| r.0.len()).sum();
            assert_eq!(spend.spent().rest, read as u64, "{case}: the columns read");
            assert_eq!(spend.spent().subtracted, 0, "{case}: subtracted");
            // Rows made since, at columns no result holds.
            let case = format!("p {p}, seed {seed}, apart");
            let held: Vec<usize> = (0..width).filter(|&c| t.at(c).is_new()).collect();
            let apart: Vec<Sparse> = rows
                .iter()
                .map(|(cols, coefs)| {
                    cols.iter()
                        .zip(coefs)
                        .filter(|(c, _)| !held.contains(&c.index()))
                        .map(|(&c, &a)| (c, a))
                        .unzip()
                })
                .collect();
            let mut got = as_results(&apart);
            let mut spend = Units::new(&abort);
            let did = finish_band(&f, &t, 0, (&mut band, &mut marks), &mut got, &mut spend)
                .unwrap_or_else(|s| panic!("{case}: {s:?}"));
            assert!(!did, "{case}");
            for (g, r) in got.iter().zip(&apart) {
                assert_eq!((&g.cols, &g.coefs), (&r.0, &r.1), "{case}");
            }
            assert_eq!(spend.spent().subtracted, 0, "{case}: subtracted");
        }
    }
}

/// Test 4, fanned-blocks-eight-threads.4: with the abort flag of its spend raised, `finish_band`
/// over results that a row made since the batch reaches returns `Stop::Cancel`.
#[test]
fn a_raised_abort_stops_the_finish() {
    let p = 65521;
    let f = Gf31::new(p).expect("a prime below 2^31");
    let mut stopped = 0;
    for seed in 1..=12u64 {
        let mut rng = Rng::new(0x0204_0400 + seed);
        let width = 64 + rng.below(200) as usize;
        let t = pivots(p, &mut rng, width, (width / 4, 8));
        let rows = results(p, &mut rng, width, &t);
        let reaches = rows
            .iter()
            .any(|r| r.0.iter().any(|c| t.at(c.index()).is_new()));
        if !reaches {
            continue;
        }
        let (mut band, mut marks) = zero_band(width);
        let mut got = as_results(&rows);
        let abort = AtomicBool::new(true);
        let mut spend = Units::new(&abort);
        let r = finish_band(&f, &t, 0, (&mut band, &mut marks), &mut got, &mut spend);
        assert_eq!(r, Err(Stop::Cancel), "seed {seed}");
        stopped += 1;
    }
    assert!(stopped >= 6, "{stopped} finishes stopped");
}
