//! gf2-packed-backsub-threads, sub-item 1's test code: the back-substitution in packed rows split
//! over the call's crew by ranges of the K columns' words (`packed::Rows::back_substitute_split`)
//! hands over the rows and spends the entries, the words, and the units that the back-substitution
//! on one thread does; the cut of a sequence of weights into ranges of equal weight
//! (`share::cut_weights`); and a split the budget stops returns the stop
//! (`iterations/0207-gf2-packed-backsub-threads/plan.md`, _Test code_, sub-item 1's, 1 to 3). The
//! oracle is `packed::Rows::back_substitute` on one thread. The made rows are
//! `gf2_packed_backsub_time_tests`' random rows of a few hundred K columns, of no family of the
//! instance corpus (`WORKFLOW.md`, step 5).

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::num::NonZeroUsize;

use crate::Stop;
use crate::budget::Budget;
use crate::gf2_packed_backsub_time_tests::echelon;
use crate::id::MonoId;
use crate::packed::Rows;
use crate::q_replays_threads_tests::COUNTS as THREAD_COUNTS;
use crate::share::cut_weights;
use crate::shared_tests::{budget, passed_after};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::Rng;

/// The made rows counts of test 1: none, one, a block less one, a block, a block and one, two
/// blocks and one, and many blocks with a short last, up to rows of several words.
const COUNTS: [usize; 11] = [0, 1, 7, 8, 9, 17, 40, 63, 100, 300, 600];

/// The K columns of test 1: a word less one, a word, a word and one, past three words, and ten
/// words.
const WIDTHS: [usize; 5] = [63, 64, 65, 200, 640];

/// The made rows of `echelon(seed, width, n, density)` kept as the forward reduction keeps them
/// (`packed::Rows::keep_columns`), and their leading columns by decreasing column.
fn kept(seed: u64, width: usize, n: usize, density: u64) -> (Rows, Vec<MonoId>) {
    let rows = echelon(seed, width, n, density);
    let mut packed =
        Rows::new(std::iter::repeat_n(None, width)).expect("no ceiling refuses a test's room");
    for row in &rows {
        let cols: Vec<MonoId> = row.iter().map(|&c| MonoId::at(c)).collect();
        packed.keep_columns(&cols);
    }
    let mut leads: Vec<MonoId> = rows.iter().map(|r| MonoId::at(r[0])).collect();
    leads.sort_by_key(|&c| std::cmp::Reverse(c));
    (packed, leads)
}

/// What a back-substitution spent on `b` since `before`: its subtracted entries, its row work, and
/// its units.
fn spent(b: &Budget, before: (u64, u64, u64)) -> (u64, u64, u64) {
    (
        b.counts().0 - before.0,
        b.row_work() - before.1,
        b.spent() - before.2,
    )
}

/// The counts of `b` now, as `spent` reads them.
fn counts(b: &Budget) -> (u64, u64, u64) {
    (b.counts().0, b.row_work(), b.spent())
}

/// The rows a back-substitution hands over: per changed row, by increasing index, its index and
/// its columns, its leading column first.
type Heard = Vec<(usize, Vec<MonoId>)>;

/// The back-substitution of `leads` on one thread: each changed row by increasing index, its
/// leading column first and its tail after, and what it spent.
fn one_thread(packed: &Rows, leads: &[MonoId]) -> (Heard, (u64, u64, u64)) {
    let mut heard = Vec::new();
    let mut b = budget();
    let before = counts(&b);
    packed
        .back_substitute(
            leads,
            |i, tail| {
                let mut cols = vec![leads[i]];
                cols.extend_from_slice(tail);
                heard.push((i, cols));
            },
            &mut b,
        )
        .expect("an unbounded budget");
    (heard, spent(&b, before))
}

/// Test 1, gf2-packed-backsub-threads.1 to .4, .7, .8, and .13: on the made rows of `kept` over
/// each width of `WIDTHS`, each count of `COUNTS` that fits, sparse and dense, three seeds each,
/// `back_substitute_split` over the crew of a budget of each count of `THREAD_COUNTS` hands over the
/// rows that the back-substitution on one thread hears, in its order, each its leading column and
/// its tail, and spends the subtracted entries, the row work, and the units that it spends. On
/// eight threads some split of rows over more than one word ran a part on a helper.
#[test]
fn the_split_back_substitution() {
    let mut helped = 0;
    for &width in &WIDTHS {
        for &n in COUNTS.iter().filter(|&&n| n <= width) {
            for density in [1, 4] {
                for seed in 0..3u64 {
                    let (packed, leads) = kept(
                        0x5b10 + 64 * seed + width as u64 + n as u64,
                        width,
                        n,
                        density,
                    );
                    let (want, one) = one_thread(&packed, &leads);
                    let rows = format!("width {width}, {n} rows, density {density}, seed {seed}");
                    for threads in THREAD_COUNTS {
                        let case = format!("{rows}, {threads} threads");
                        let mut b = on_threads(threads, false, None);
                        let crew = b.crew().unwrap_or_else(|h| panic!("{case}: {h:?}"));
                        let before = counts(&b);
                        let split = packed
                            .back_substitute_split(&leads, &crew, &mut b)
                            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
                        assert_eq!(split.rows, want, "{case}: the rows");
                        assert_eq!(spent(&b, before), one, "{case}: the spends");
                        if threads == 8 && width > 64 && n > 2 * crate::packed::TABLE_ROWS {
                            helped += usize::from(split.helped > 0);
                        }
                    }
                }
            }
        }
    }
    assert!(helped > 0, "no split ran a part on a helper");
}

/// The weights of test 2 drawn under `seed`: `len` of them below `top`.
fn drawn(seed: u64, len: usize, top: u64) -> Vec<u64> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.below(top)).collect()
}

/// Test 2, gf2-packed-backsub-threads.4: `cut_weights` over 1 to 9 parts, on no weight, zeros,
/// a single weight, equal weights, one weight past the rest, weights that grow toward the end, and
/// drawn weights, of `u64` and of `u32`: T + 1 places from 0 to the length, increasing, each
/// range's weight at most its share of the sum plus the largest weight; the places spent in all.
#[test]
fn the_cut_by_weights() {
    let mut sets: Vec<(String, Vec<u64>)> = vec![
        ("none".to_string(), Vec::new()),
        ("zeros".to_string(), vec![0; 10]),
        ("one".to_string(), vec![7]),
        ("equal".to_string(), vec![3; 17]),
        (
            "one past the rest".to_string(),
            [vec![1; 20], vec![1000], vec![1; 5]].concat(),
        ),
        ("growing".to_string(), (0..64u64).map(|w| w * w).collect()),
    ];
    for seed in 0..4u64 {
        sets.push((
            format!("drawn {seed}"),
            drawn(0x5b20 + seed, 50 + 40 * seed as usize, 1 << 20),
        ));
    }
    for (name, weights) in &sets {
        let total: u64 = weights.iter().sum();
        let top = weights.iter().copied().max().unwrap_or(0);
        for parts in 1..=9usize {
            let case = format!("{name}, {parts} parts");
            let mut places = 0;
            let cuts = cut_weights(weights, parts, |n| {
                places += n;
                Ok(())
            })
            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
            assert_eq!(cuts.len(), parts + 1, "{case}: {cuts:?}");
            assert_eq!(cuts[0], 0, "{case}: {cuts:?}");
            assert_eq!(cuts[parts], weights.len(), "{case}: {cuts:?}");
            assert!(cuts.windows(2).all(|w| w[0] <= w[1]), "{case}: {cuts:?}");
            for w in cuts.windows(2) {
                let range: u64 = weights[w[0]..w[1]].iter().sum();
                assert!(
                    range * parts as u64 <= total + top * parts as u64,
                    "{case}: range {w:?} weighs {range} of {total}"
                );
            }
            assert_eq!(places, weights.len() + 1, "{case}: the places spent");
            let narrow: Vec<u32> = weights.iter().map(|&w| w as u32).collect();
            if narrow.iter().zip(weights).all(|(&a, &b)| u64::from(a) == b) {
                let again = cut_weights(&narrow, parts, |_| Ok(())).unwrap();
                assert_eq!(again, cuts, "{case}: the weights as u32");
            }
        }
    }
}

/// Test 3, gf2-packed-backsub-threads.8: on 300 made rows over 640 K columns, dense,
/// `back_substitute_split` on a budget of eight threads whose deadline has passed with e units
/// between full checks, for each e of 1 to the back-substitution's units by doubling, returns
/// `Stop::Deadline`; then the same rows split on a fresh budget of eight threads are those of one
/// thread.
#[test]
fn a_stopped_split() {
    let (packed, leads) = kept(0x5b30, 640, 300, 4);
    let (want, (_, _, units)) = one_thread(&packed, &leads);
    assert!(
        units > 0 && !want.is_empty(),
        "{units} units, {rows} rows",
        rows = want.len()
    );
    let eight = NonZeroUsize::new(8).expect("eight");
    let mut e = 1;
    while e <= units {
        let mut b = passed_after(e);
        b.set_threads(eight);
        let crew = b.crew().expect("a crew");
        let stopped = packed.back_substitute_split(&leads, &crew, &mut b);
        assert!(
            matches!(stopped, Err(Stop::Deadline)),
            "{e} units: {got:?}",
            got = stopped.map(|s| s.rows.len())
        );
        let mut fresh = on_threads(8, false, None);
        let crew = fresh.crew().expect("a crew");
        let again = packed
            .back_substitute_split(&leads, &crew, &mut fresh)
            .expect("an unbounded budget");
        assert_eq!(again.rows, want, "{e} units, the split after the stop");
        e *= 2;
    }
}
