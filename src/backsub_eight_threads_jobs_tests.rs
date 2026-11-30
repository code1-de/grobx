//! backsub-eight-threads, sub-item 1's test code: a job of a round's back-substitution, its own
//! made rows each led by its leading entry and its tail swept by every pivot as the pivots stand,
//! run alone on the call's thread and in a batch over the call's crew, and a stop in a batch
//! (`iterations/0206-backsub-eight-threads/plan.md`, _Test code_, sub-item 1, 1 to 3). The oracle
//! is a reduction in plain modular arithmetic of the test's own and a job run alone on the call's
//! thread. The pivot rows are random, of a few hundred columns, of no family of the instance
//! corpus (`WORKFLOW.md`, step 5).

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use crate::Stop;
use crate::budget::{Budget, Site, Spent};
use crate::columns::Row;
use crate::fanned_blocks_eight_threads_band_tests::{Pivotal, Sparse, pivots, reduce};
use crate::fanout::{self, Job, Lanes, Load};
use crate::fanout_jobs_tests::since;
use crate::field::{BAND, Gf31};
use crate::id::{MadeId, Pivot, RowId};
use crate::shared_tests::{COMBINING, budget};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::Rng;

/// The rows' source of a batch, which a job of `Load::Led` does not read: no row.
fn no_rows(_: RowId) -> (Row<'static>, &'static [u32]) {
    (Row::Wide(&[]), &[])
}

/// The pivots of a case over `width` columns under `rng`: a quarter of the width in random rows of
/// the matrix, then 8 to 23 made rows, each reduced by the pivot rows before it
/// (`fanned_blocks_eight_threads_band_tests::pivots`), so that a made row's tail may hold the
/// leading columns of the made rows after it.
fn case_pivots(p: u64, rng: &mut Rng, width: usize) -> Pivotal {
    let new = 8 + rng.below(16) as usize;
    pivots(p, rng, width, (width / 4, new))
}

/// A job's own made rows: 2 to `BAND` distinct made rows of `t` drawn at random, None where `t`
/// holds fewer than two.
fn led(t: &Pivotal, rng: &mut Rng) -> Option<Vec<MadeId>> {
    let made = t.made.len();
    if made < 2 {
        return None;
    }
    let n = (2 + rng.below(BAND as u64 - 1) as usize).min(made);
    let mut rows: Vec<MadeId> = Vec::with_capacity(n);
    while rows.len() < n {
        let k = MadeId::at(rng.below(made as u64) as usize);
        if !rows.contains(&k) {
            rows.push(k);
        }
    }
    Some(rows)
}

/// What a job makes of made row k of `t` over `width` columns: its leading entry, then its tail
/// reduced by every pivot of `t` as it stands, the test's own reduction.
fn swept(p: u64, width: usize, t: &Pivotal, k: MadeId) -> Sparse {
    let (cols, coefs) = &t.made[k.index()];
    let tail = (cols[1..].to_vec(), coefs[1..].to_vec());
    let (rest_cols, rest_coefs) = reduce(p, width, &tail, &t.leads(true));
    let mut out = (vec![cols[0]], vec![coefs[0]]);
    out.0.extend(rest_cols);
    out.1.extend(rest_coefs);
    out
}

/// Whether the tail of some row of `rows` holds the leading column of another, so that the job's
/// sweep subtracts a row of the job as `t` holds it (backsub-eight-threads.2).
fn meet(t: &Pivotal, rows: &[MadeId]) -> bool {
    rows.iter().any(|&a| {
        rows.iter()
            .any(|&b| a != b && t.made[a.index()].0[1..].contains(&t.made[b.index()].0[0]))
    })
}

/// Job i's `n` copies after a run of `Load::Led`, moved out of lane i in band order.
fn copies(lanes: &mut Lanes<Gf31>, i: usize, n: usize) -> Vec<Sparse> {
    (0..n)
        .map(|b| {
            let r = lanes.lane_mut(i).take_copy(b);
            (r.cols, r.coefs)
        })
        .collect()
}

/// Each job of `jobs` run alone on the call's thread, as job 0 of a batch of one, on a fresh
/// budget: its copies and the budget's units over it.
fn alone(f: &Gf31, t: &Pivotal, width: usize, jobs: &[Vec<MadeId>]) -> Vec<(Vec<Sparse>, Spent)> {
    jobs.iter()
        .map(|rows| {
            let mut lanes: Lanes<Gf31> = Lanes::new();
            lanes.begin();
            let mut b = budget();
            lanes
                .ready(1, Job::Band, width, &mut b)
                .expect("an unbounded budget");
            lanes.lane_mut(0).led(rows.iter().map(|&k| Pivot::New(k)));
            let before = (b.counts(), b.spent());
            fanout::run(
                None,
                &mut lanes,
                1,
                (Load::Led(Site::BackBands), false),
                f,
                t,
                &no_rows,
                &mut b,
            )
            .expect("an unbounded budget");
            (copies(&mut lanes, 0, rows.len()), since(&b, before, 0))
        })
        .collect()
}

/// Test 1, backsub-eight-threads.9: over `Gf31` at each of `COMBINING`, seeds 1 to 24, a width of
/// 48 to 300 columns, a job of 2 to `BAND` made rows run alone by `fanout::run` with `Load::Led`
/// on the call's thread, no crew: each copy, in band order, is its made row's leading entry and its
/// tail reduced by every pivot as the pivots stand; some case's rows hold each other's leading
/// columns.
#[test]
fn a_job_alone_sweeps_its_rows_by_every_pivot() {
    let (mut cases, mut met) = (0, 0);
    for p in COMBINING {
        let f = Gf31::new(p).expect("a prime below 2^31");
        for seed in 1..=24u64 {
            let mut rng = Rng::new(0x0206_0100 + seed);
            let width = 48 + rng.below(253) as usize;
            let t = case_pivots(p, &mut rng, width);
            let Some(rows) = led(&t, &mut rng) else {
                continue;
            };
            let case = format!(
                "p {p}, seed {seed}, {n} rows, {width} columns",
                n = rows.len()
            );
            let got = alone(&f, &t, width, std::slice::from_ref(&rows));
            for (b, (&k, g)) in rows.iter().zip(&got[0].0).enumerate() {
                assert_eq!(g, &swept(p, width, &t, k), "{case}: band row {b}");
            }
            met += usize::from(meet(&t, &rows));
            cases += 1;
        }
    }
    assert!(cases >= 40, "{cases} cases");
    assert!(met > 0, "no case whose rows meet");
}

/// Test 2, backsub-eight-threads.1, .2, and .9: the pivots of test 1, seeds 1 to 8, J = 1 to 8
/// jobs of 2 to `BAND` made rows each, drawn at random, by `fanout::run` with `Load::Led` over a
/// crew of seven helpers on a budget of eight threads: every lane's copies those of its job alone,
/// each helper's units those of its job alone, and job 0's spent on the call's budget.
#[test]
fn a_batch_over_the_crew_makes_its_jobs_alone() {
    for p in COMBINING {
        let f = Gf31::new(p).expect("a prime below 2^31");
        for seed in 1..=8u64 {
            let mut rng = Rng::new(0x0206_0200 + seed);
            let width = 48 + rng.below(253) as usize;
            let t = case_pivots(p, &mut rng, width);
            for jobs in 1..=8 {
                let batch: Vec<Vec<MadeId>> = (0..jobs).filter_map(|_| led(&t, &mut rng)).collect();
                if batch.is_empty() {
                    continue;
                }
                let case = format!("p {p}, seed {seed}, {jobs} jobs");
                let want = alone(&f, &t, width, &batch);
                let mut b = on_threads(8, false, None);
                let crew = b.crew().expect("a crew of seven helpers");
                let mut lanes: Lanes<Gf31> = Lanes::new();
                lanes.begin();
                lanes
                    .ready(batch.len(), Job::Band, width, &mut b)
                    .expect("an unbounded budget");
                for (j, rows) in batch.iter().enumerate() {
                    lanes.lane_mut(j).led(rows.iter().map(|&k| Pivot::New(k)));
                }
                let before = (b.counts(), b.spent());
                fanout::run(
                    Some(crew.claim(batch.len() - 1)),
                    &mut lanes,
                    batch.len(),
                    (Load::Led(Site::BackBands), false),
                    &f,
                    &t,
                    &no_rows,
                    &mut b,
                )
                .expect("an unbounded budget");
                assert_eq!(since(&b, before, 0), want[0].1, "{case}: job 0's units");
                for (j, ((rows, units), job)) in want.iter().zip(&batch).enumerate() {
                    if j > 0 {
                        assert_eq!(&lanes.lane(j).units(), units, "{case}: job {j}'s units");
                    }
                    assert_eq!(&copies(&mut lanes, j, job.len()), rows, "{case}: job {j}");
                }
            }
        }
    }
}

/// Test 3, backsub-eight-threads.8: over each of `COMBINING`, a batch of eight jobs on a budget of
/// eight threads whose first check at `Site::BackBands` stops it: the run returns the stop, once
/// every helper has left; then the same lanes, made ready for a new reduction, run the batch on a
/// fresh budget and give each job's copies alone.
#[test]
fn a_stop_in_a_batch() {
    for p in COMBINING {
        let f = Gf31::new(p).expect("a prime below 2^31");
        let mut rng = Rng::new(0x0206_0300 ^ p);
        let width = 300;
        let t = pivots(p, &mut rng, width, (width / 4, 24));
        let batch: Vec<Vec<MadeId>> = (0..8)
            .map(|_| led(&t, &mut rng).expect("two made rows or more"))
            .collect();
        let mut lanes: Lanes<Gf31> = Lanes::new();
        let run = |b: &mut Budget, lanes: &mut Lanes<Gf31>| -> Result<(), Stop> {
            let crew = b.crew().expect("a crew of seven helpers");
            lanes.begin();
            lanes.ready(8, Job::Band, width, b)?;
            for (j, rows) in batch.iter().enumerate() {
                lanes.lane_mut(j).led(rows.iter().map(|&k| Pivot::New(k)));
            }
            fanout::run(
                Some(crew.claim(7)),
                lanes,
                8,
                (Load::Led(Site::BackBands), false),
                &f,
                &t,
                &no_rows,
                b,
            )
        };
        let mut stopping = on_threads(8, false, Some(Site::BackBands));
        assert_eq!(
            run(&mut stopping, &mut lanes),
            Err(Stop::Deadline),
            "p {p}: the forced stop"
        );
        let mut fresh = on_threads(8, false, None);
        run(&mut fresh, &mut lanes).expect("an unbounded budget");
        let want = alone(&f, &t, width, &batch);
        for (j, ((rows, _), job)) in want.iter().zip(&batch).enumerate() {
            assert_eq!(
                &copies(&mut lanes, j, job.len()),
                rows,
                "p {p}: job {j} after the stop"
            );
        }
    }
}
