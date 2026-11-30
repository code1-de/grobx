//! unshared-reduce-threads, the first sub-item's test code: a block's combinations as the jobs of
//! a batch, each loaded and swept in a lane of its own by the functions the reducer's own methods
//! call, and run over the call's crew, against the reducer's loads and sweeps of the same
//! combinations (`iterations/0189-unshared-reduce-threads/plan.md`, _Test code_, sub-item 1, 1 to
//! 3). The oracle is the reducer on one thread and a job run alone on the call's thread. The
//! matrices are `cyclic_gap_tests::Random`'s, of no family of the instance corpus (`WORKFLOW.md`,
//! step 5), each in milliseconds.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use crate::Stop;
use crate::budget::{Budget, Site, Spent};
use crate::cofactors::NoCofactors;
use crate::columns::Row;
use crate::cyclic_gap_tests::{Random, long, short};
use crate::fanout::{self, Job, Lanes, Load};
use crate::field::{BAND, Field, Gf31};
use crate::id::{MonoId, Pivot, RowId};
use crate::matrix::{BLOCK, Buffers, Reducer, Scan};
use crate::monomial::Dense16;
use crate::share::Pivots;
use crate::shared_tests::{COMBINING, budget};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::Rng;

/// A result row, its columns and coefficients.
type Made = (Vec<MonoId>, Vec<u32>);

/// The pivots of a random matrix as `matrix::reduce` sets them (`Random::split`): every reducer
/// row the pivot of its leading column, and the given rows that lead a column no sparser row
/// leads.
struct Set<'m> {
    m: &'m Random,
    pivot: Vec<Pivot>,
}

impl<'m> Set<'m> {
    fn new(m: &'m Random) -> Set<'m> {
        let mut pivot = vec![Pivot::None; m.matrix.columns()];
        for q in m.split().0 {
            pivot[m.lead(q) as usize] = Pivot::Row(RowId::at(q));
        }
        Set { m, pivot }
    }
}

impl Pivots<Gf31> for Set<'_> {
    fn at(&self, c: usize) -> Pivot {
        self.pivot[c]
    }

    fn row(&self, p: Pivot) -> (Row<'_>, &[u32]) {
        match p {
            Pivot::None => (Row::Wide(&[]), &[]),
            Pivot::Row(q) => (
                self.m.matrix.row(q),
                &self
                    .m
                    .basis
                    .element(self.m.matrix.rows[q.index()].element)
                    .coefs,
            ),
            Pivot::New(_) => unreachable!("no made row among a matrix's own pivots"),
        }
    }
}

/// The matrices of the tests over p under seed, each with its name: one of long rows, which takes
/// bands, and one of short rows, which takes none, the shapes of
/// `cyclic_gap_tests::blocks_go_from_the_right`.
fn matrices(p: u64, seed: u64) -> Vec<(String, Random)> {
    let lengthy = long(12 + (seed % 6) as usize, 160 + 8 * seed as usize, 3, 12);
    let brief = short(30 + (seed % 10) as usize, 180 + 6 * seed as usize, 4, 20);
    vec![
        (
            format!("long rows, p {p}, seed {seed}"),
            Random::new(p, 0x7b10 + seed, &lengthy),
        ),
        (
            format!("short rows, p {p}, seed {seed}"),
            Random::new(p, 0x7b20 + seed, &brief),
        ),
    ]
}

/// The blocks of `m`'s rows to reduce, in the order of cyclic-gap.1, each with its name: its first
/// `BLOCK` rows, its first row alone, and the rows the shape gives twice, which their twins among
/// the pivots reduce to zero; an empty block left out.
fn blocks(m: &Random) -> Vec<(&'static str, Vec<RowId>)> {
    let (pivots, rest) = m.split();
    let ids = |rs: &[usize]| rs.iter().map(|&r| RowId::at(r)).collect::<Vec<_>>();
    let spanned: Vec<usize> = rest
        .iter()
        .copied()
        .filter(|&r| pivots.iter().any(|&q| m.matrix.rows[q] == m.matrix.rows[r]))
        .collect();
    [
        ("the first block", ids(&rest[..rest.len().min(BLOCK)])),
        ("one row", ids(&rest[..rest.len().min(1)])),
        ("rows in the span", ids(&spanned)),
    ]
    .into_iter()
    .filter(|(_, b)| !b.is_empty())
    .collect()
}

/// A block's combinations' coefficients, `BAND` a block row, each of [1, p), drawn by the test's
/// own generator; a single combination takes lane 0.
fn draws(p: u64, rows: usize, seed: u64) -> Vec<[u32; BAND]> {
    let field = Gf31::new(p).unwrap();
    let mut rng = Rng::new(seed ^ p.rotate_left(23) ^ 0x5c17);
    (0..rows)
        .map(|_| std::array::from_fn(|_| field.coef(1 + rng.below(p - 1))))
        .collect()
}

/// The first column of a block's sweep: its last row's leading column, which every row of the
/// block leads at or right of.
fn from(m: &Random, block: &[RowId]) -> MonoId {
    m.matrix.row(block[block.len() - 1]).lead()
}

/// A block row's columns and coefficients, as a job loads it.
fn source<'m>(m: &'m Random) -> impl Fn(RowId) -> (Row<'m>, &'m [u32]) + Sync + 'm {
    |r| {
        (
            m.matrix.row(r),
            &m.basis.element(m.matrix.rows[r.index()].element).coefs,
        )
    }
}

/// The units of the budget `b` since `before`, its counts and its spent units: the entries the
/// loads added, those the sweeps subtracted, and the rest of its units, the scans', less `setup`;
/// a job's loads and sweeps tick nothing. `backsub_eight_threads_jobs_tests.rs` takes it too.
pub(crate) fn since(b: &Budget, before: ((u64, u64), u64), setup: u64) -> Spent {
    let ((subtracted, added), spent) = (b.counts(), b.spent());
    let (subtracted, added) = (subtracted - before.0.0, added - before.0.1);
    Spent {
        added,
        subtracted,
        packed: 0,
        words: 0,
        rest: spent - before.1 - added - subtracted - setup,
        ticks: 0,
    }
}

/// The reducer's loads and sweep of the block's combinations, `k` a block row's coefficients:
/// where `job` is a band, `BAND` combinations by `Reducer::add_band` and
/// `Reducer::reduce_band_loaded`; where it is a single combination, lane 0's by `Reducer::add` and
/// `Reducer::reduce_loaded` in the scan `scan`. The results, and the budget's units over them, less
/// the band's widening at its first band.
fn by_reducer(
    m: &Random,
    block: &[RowId],
    k: &[[u32; BAND]],
    job: Job,
    scan: Scan,
) -> (Vec<Made>, Spent) {
    let mut bufs: Buffers<Gf31> = Buffers::new();
    bufs.scan = scan;
    let mut b = budget();
    let mut red =
        Reducer::new(&m.field, &m.basis, &m.matrix, &mut bufs, &b).expect("room with no ceiling");
    for q in m.split().0 {
        red.pivot[m.lead(q) as usize] = Pivot::Row(RowId::at(q));
    }
    let before = (b.counts(), b.spent());
    let (rows, setup) = match job {
        Job::Band => {
            for (&r, k) in block.iter().zip(k) {
                red.add_band(r, k, &mut b).expect("an unbounded budget");
            }
            let rows = red
                .reduce_band_loaded(BAND, block[0], from(m, block), &mut b)
                .expect("an unbounded budget");
            (rows, (BAND * m.matrix.columns()) as u64)
        }
        Job::Single => {
            for (&r, k) in block.iter().zip(k) {
                red.add(r, k[0], &mut b).expect("an unbounded budget");
            }
            let row = red
                .reduce_loaded::<Dense16, NoCofactors>(
                    block[0],
                    from(m, block),
                    &mut NoCofactors,
                    &mut b,
                )
                .expect("an unbounded budget");
            (vec![row], 0)
        }
    };
    let spent = since(&b, before, setup);
    red.give_back(&mut bufs);
    (rows.into_iter().map(|r| (r.cols, r.coefs)).collect(), spent)
}

/// The results of lane i after a run of `job`, `BAND` rows for a band and one for a single
/// combination.
fn results(lanes: &Lanes<Gf31>, i: usize, job: Job) -> Vec<Made> {
    let n = match job {
        Job::Band => BAND,
        Job::Single => 1,
    };
    lanes.lane(i).results()[..n]
        .iter()
        .map(|r| (r.cols.clone(), r.coefs.clone()))
        .collect()
}

/// The jobs of a test, each with its name and its scan, the reducer's and whether the job takes
/// the marked scan: a band in the dense scan, which bands take, and a single combination in the
/// dense scan and in the marked.
const JOBS: [(&str, Job, Scan, bool); 3] = [
    ("a band", Job::Band, Scan::Dense, false),
    (
        "a single combination, dense",
        Job::Single,
        Scan::Dense,
        false,
    ),
    (
        "a single combination, marked",
        Job::Single,
        Scan::Marked,
        true,
    ),
];

/// Test 1, unshared-reduce-threads.11: over each of `COMBINING`, seeds 1 to 4, each matrix's
/// blocks, a band of drawn combinations and a single drawn combination run as one job by
/// `fanout::run` on the call's thread, in a lane, spending on a budget, against the reducer's
/// loads and sweep of the same combinations on another: the same results, entry for entry, and the
/// same units, the counts and the scans'.
#[test]
fn jobs_match_the_reducer() {
    let mut cases = 0;
    for p in COMBINING {
        for seed in 1..=4 {
            for (name, m) in matrices(p, seed) {
                let pivots = Set::new(&m);
                for (block_name, block) in blocks(&m) {
                    for (job_name, job, scan, marked) in JOBS {
                        let case = format!("{name}, {block_name}, {job_name}");
                        let k = draws(p, block.len(), seed);
                        let (want, units) = by_reducer(&m, &block, &k, job, scan);
                        let mut lanes: Lanes<Gf31> = Lanes::new();
                        lanes.begin();
                        let mut b = budget();
                        lanes
                            .ready(1, job, m.matrix.columns(), &mut b)
                            .expect("an unbounded budget");
                        lanes.lane_mut(0).coefs.clone_from(&k);
                        let before = (b.counts(), b.spent());
                        fanout::run(
                            None,
                            &mut lanes,
                            1,
                            (
                                Load::Block {
                                    rows: &block,
                                    job,
                                    from: from(&m, &block),
                                },
                                marked,
                            ),
                            &m.field,
                            &pivots,
                            &source(&m),
                            &mut b,
                        )
                        .expect("an unbounded budget");
                        assert_eq!(results(&lanes, 0, job), want, "{case}");
                        assert_eq!(since(&b, before, 0), units, "{case}: the units");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases >= 48, "{cases} cases");
}

/// The jobs of one batch over the block of `m`: J jobs of `job`, job j with draws of seed
/// `seed + j`.
fn batch_draws(m: &Random, block: &[RowId], jobs: usize, seed: u64) -> Vec<Vec<[u32; BAND]>> {
    let p = m.field.characteristic();
    (0..jobs as u64)
        .map(|j| draws(p, block.len(), seed + j))
        .collect()
}

/// Each job of `k` run alone on the call's thread, as job 0 of a batch of one, on a fresh budget:
/// its results and the budget's units over it.
fn alone(
    m: &Random,
    pivots: &Set<'_>,
    block: &[RowId],
    k: &[Vec<[u32; BAND]>],
    job: Job,
    marked: bool,
) -> Vec<(Vec<Made>, Spent)> {
    k.iter()
        .map(|k| {
            let mut lanes: Lanes<Gf31> = Lanes::new();
            lanes.begin();
            let mut b = budget();
            lanes
                .ready(1, job, m.matrix.columns(), &mut b)
                .expect("an unbounded budget");
            lanes.lane_mut(0).coefs.clone_from(k);
            let before = (b.counts(), b.spent());
            fanout::run(
                None,
                &mut lanes,
                1,
                (
                    Load::Block {
                        rows: block,
                        job,
                        from: from(m, block),
                    },
                    marked,
                ),
                &m.field,
                pivots,
                &source(m),
                &mut b,
            )
            .expect("an unbounded budget");
            (results(&lanes, 0, job), since(&b, before, 0))
        })
        .collect()
}

/// Test 2, unshared-reduce-threads.1 and .10: the matrices and blocks of test 1, J = 1 to 8 jobs,
/// each with draws of its own, by `fanout::run` over a crew of seven helpers, against each job run
/// alone on the call's thread: every lane's results those of its job alone, each helper's units
/// those of its job alone, and job 0's spent on the call's budget.
#[test]
fn jobs_over_the_crew() {
    for p in COMBINING {
        for seed in 1..=2 {
            for (name, m) in matrices(p, seed) {
                let pivots = Set::new(&m);
                for (block_name, block) in blocks(&m) {
                    for (job_name, job, _, marked) in JOBS {
                        for jobs in 1..=8 {
                            let case = format!("{name}, {block_name}, {job_name}, {jobs} jobs");
                            let k = batch_draws(&m, &block, jobs, seed);
                            let want = alone(&m, &pivots, &block, &k, job, marked);
                            let mut b = on_threads(8, false, None);
                            let crew = b.crew().expect("a crew of seven helpers");
                            let mut lanes: Lanes<Gf31> = Lanes::new();
                            lanes.begin();
                            lanes
                                .ready(jobs, job, m.matrix.columns(), &mut b)
                                .expect("an unbounded budget");
                            for (j, k) in k.iter().enumerate() {
                                lanes.lane_mut(j).coefs.clone_from(k);
                            }
                            let before = (b.counts(), b.spent());
                            fanout::run(
                                Some(crew.claim(jobs - 1)),
                                &mut lanes,
                                jobs,
                                (
                                    Load::Block {
                                        rows: &block,
                                        job,
                                        from: from(&m, &block),
                                    },
                                    marked,
                                ),
                                &m.field,
                                &pivots,
                                &source(&m),
                                &mut b,
                            )
                            .expect("an unbounded budget");
                            for (j, (rows, units)) in want.iter().enumerate() {
                                assert_eq!(&results(&lanes, j, job), rows, "{case}: job {j}");
                                if j > 0 {
                                    assert_eq!(&lanes.lane(j).units(), units, "{case}: job {j}");
                                }
                            }
                            assert_eq!(since(&b, before, 0), want[0].1, "{case}: job 0's units");
                        }
                    }
                }
            }
        }
    }
}

/// Test 3, unshared-reduce-threads.10 and .13: a batch of eight jobs over the first block of each
/// matrix of seed 1, on a budget of eight threads whose first check at `Site::Row` stops it: the
/// run returns the stop, once every helper has left; then the same lanes, made ready for a new
/// reduction, run the batch on a fresh budget and give each job's results alone.
#[test]
fn a_stop_in_a_batch() {
    for p in COMBINING {
        for (name, m) in matrices(p, 1) {
            let pivots = Set::new(&m);
            let (_, block) = blocks(&m).swap_remove(0);
            for (job_name, job, _, marked) in JOBS {
                let case = format!("{name}, {job_name}");
                let k = batch_draws(&m, &block, 8, 1);
                let mut lanes: Lanes<Gf31> = Lanes::new();
                let run = |b: &mut Budget, lanes: &mut Lanes<Gf31>| -> Result<(), Stop> {
                    let crew = b.crew().expect("a crew of seven helpers");
                    lanes.begin();
                    lanes.ready(8, job, m.matrix.columns(), b)?;
                    for (j, k) in k.iter().enumerate() {
                        lanes.lane_mut(j).coefs.clone_from(k);
                    }
                    fanout::run(
                        Some(crew.claim(7)),
                        lanes,
                        8,
                        (
                            Load::Block {
                                rows: &block,
                                job,
                                from: from(&m, &block),
                            },
                            marked,
                        ),
                        &m.field,
                        &pivots,
                        &source(&m),
                        b,
                    )
                };
                let mut stopping = on_threads(8, false, Some(Site::Row));
                let got = run(&mut stopping, &mut lanes);
                assert_eq!(got, Err(Stop::Deadline), "{case}: the forced stop");
                let mut fresh = on_threads(8, false, None);
                run(&mut fresh, &mut lanes).expect("an unbounded budget");
                let want = alone(&m, &pivots, &block, &k, job, marked);
                for (j, (rows, _)) in want.iter().enumerate() {
                    assert_eq!(
                        &results(&lanes, j, job),
                        rows,
                        "{case}: job {j} after the stop"
                    );
                }
            }
        }
    }
}
