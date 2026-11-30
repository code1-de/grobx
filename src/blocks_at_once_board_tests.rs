//! blocks-at-once-threads, sub-item 1's test code: the round's board, on which a thread claims a
//! column by compare and swap and publishes its row there, read by every thread; the joined view of
//! the reducer's pivots and the board's; and the lanes' generators, each the call's jumped
//! (`iterations/0224-blocks-at-once-threads/plan.md`, _Test code_, sub-item 1, 1 to 4); and test 5,
//! which session 0224-2 added, the claims of eight threads that meet at every column. The oracle
//! is the rows each test publishes and the pivots it sets. The rows are random, of a few dozen
//! columns, of no family of the instance corpus (`WORKFLOW.md`, step 5).

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::thread;

use crate::board::{Board, Joined};
use crate::fanned_blocks_eight_threads_band_tests::Pivotal;
use crate::field::{Field, Gf31};
use crate::id::{KeepId, MadeId, MonoId, Pivot, RowId};
use crate::matrix::Combine;
use crate::narrow_matrix_tests::pivot;
use crate::share::Pivots;
use crate::shared_tests::COMBINING;
use crate::sweep::Reduced;
use crate::systems::Rng;

/// The columns of the boards of tests 1 and 2.
const WIDTH: usize = 64;

/// The columns of test 5's boards, which eight threads claim in the same order.
const RACE_WIDTH: usize = 1 << 16;

/// Test 5's boards: with `RACE_WIDTH` columns each, enough that a claim by a load and a store, in
/// place of the compare and swap, wins columns twice on more than two cores, also while the other
/// tests run (log 0224-2, _The test command_).
const RACES: usize = 8;

/// A monic row over p leading at `lead`, of `len` entries at columns past it, drawn by `rng`, its
/// coefficients in [1, p), made from no row of a matrix and kept by no cofactor tracking.
fn row(p: u64, lead: usize, len: usize, rng: &mut Rng) -> Reduced<Gf31> {
    let f = Gf31::new(p).expect("a prime below 2^31");
    let mut cols: BTreeSet<usize> = BTreeSet::new();
    while cols.len() < len.min(WIDTH - lead - 1) {
        cols.insert(lead + 1 + rng.below((WIDTH - lead - 1) as u64) as usize);
    }
    let mut out = Reduced {
        row: RowId::NONE,
        cols: vec![MonoId::at(lead)],
        coefs: vec![f.coef(1)],
        kept: KeepId::NONE,
    };
    for c in cols {
        out.cols.push(MonoId::at(c));
        out.coefs.push((1 + rng.below(p - 1)) as u32);
    }
    out
}

/// Test 1, blocks-at-once-threads.3: a board of `WIDTH` columns and 16 rows on one thread over each
/// of `COMBINING`. A free column reads none and is not settled; a claimed one reads none, is not
/// settled, and a second claim of it fails; once published it reads its row in slot order and is
/// settled. `drain` returns the rows in slot order with their columns and leaves every column free,
/// and after `reset` no column reads a row.
#[test]
fn one_thread() {
    for p in COMBINING {
        let mut rng = Rng::new(0x0224_0100 + p);
        let mut board: Board<Gf31> = Board::new();
        board.reset(WIDTH, 16).expect("16 slots");
        assert!(board.row(5).is_none(), "a free column");
        assert!(!board.settled(5), "a free column is not settled");
        assert!(board.claim(5), "the first claim of column 5");
        assert!(board.row(5).is_none(), "a claimed column reads none");
        assert!(!board.settled(5), "a claimed column is not settled");
        assert!(!board.claim(5), "a second claim of column 5");
        let first = row(p, 5, 6, &mut rng);
        let k = board.publish(5, first.clone());
        assert_eq!(k, 0, "the first slot");
        let (slot, got) = board.row(5).expect("a published column");
        assert_eq!(
            (slot, &got.cols, &got.coefs),
            (0, &first.cols, &first.coefs)
        );
        assert!(board.settled(5), "a published column is settled");
        assert!(!board.claim(5), "a claim of a published column");
        let mut published = vec![(5, first)];
        for lead in [9, 2, 40] {
            assert!(board.claim(lead), "column {lead}");
            let r = row(p, lead, 4, &mut rng);
            let k = board.publish(lead, r.clone());
            assert_eq!(k, published.len(), "slot of column {lead}");
            published.push((lead, r));
        }
        let drained = board.drain();
        assert_eq!(drained.len(), published.len());
        for ((c, got), (lead, r)) in drained.iter().zip(&published) {
            assert_eq!((c, &got.cols, &got.coefs), (lead, &r.cols, &r.coefs));
        }
        assert!((0..WIDTH).all(|c| board.row(c).is_none() && !board.settled(c)));
        board.reset(WIDTH, 16).expect("16 slots");
        assert!((0..WIDTH).all(|c| board.row(c).is_none()));
        assert!(board.claim(5), "a column free again after the drain");
    }
}

/// Test 2, blocks-at-once-threads.2 and .3: eight threads at once over a board of `WIDTH` columns,
/// each claiming 200 columns drawn by a generator of its own and publishing a row of its own at
/// each claim that wins, reading the column back where it loses once the column has settled. Every
/// column ends with one row or none; every claim that won published one row, `drain` returns each
/// once, its column the row's lead, in slot order; and every row a thread read back was the row its
/// column's winner published.
#[test]
fn eight_threads() {
    for p in COMBINING {
        let mut board: Board<Gf31> = Board::new();
        board.reset(WIDTH, 8 * 200).expect("1,600 slots");
        let won: Mutex<Vec<(usize, Reduced<Gf31>)>> = Mutex::new(Vec::new());
        let read: Mutex<Vec<(usize, Reduced<Gf31>)>> = Mutex::new(Vec::new());
        thread::scope(|s| {
            for t in 0..8u64 {
                let (board, won, read) = (&board, &won, &read);
                s.spawn(move || {
                    let mut rng = Rng::new(0x0224_0200 + 16 * p + t);
                    for _ in 0..200 {
                        let lead = rng.below(WIDTH as u64 - 1) as usize;
                        if board.claim(lead) {
                            let r = row(p, lead, 5, &mut rng);
                            board.publish(lead, r.clone());
                            won.lock().unwrap().push((lead, r));
                        } else {
                            while !board.settled(lead) {
                                std::hint::spin_loop();
                            }
                            let (_, got) = board.row(lead).expect("a settled column");
                            read.lock().unwrap().push((lead, got.clone()));
                        }
                    }
                });
            }
        });
        let won = won.into_inner().unwrap();
        let leads: BTreeSet<usize> = won.iter().map(|(c, _)| *c).collect();
        assert_eq!(leads.len(), won.len(), "one winner a column");
        let drained = board.drain();
        assert_eq!(drained.len(), won.len(), "every winner's row drained once");
        for (c, got) in &drained {
            assert_eq!(got.cols[0], MonoId::at(*c), "a row leads at its column");
            let (_, r) = won.iter().find(|(l, _)| l == c).expect("a winner");
            assert_eq!((&got.cols, &got.coefs), (&r.cols, &r.coefs), "column {c}");
        }
        for (c, got) in read.into_inner().unwrap() {
            let (_, r) = won.iter().find(|(l, _)| *l == c).expect("a winner");
            assert_eq!(
                (&got.cols, &got.coefs),
                (&r.cols, &r.coefs),
                "column {c} read back"
            );
        }
    }
}

/// Test 3, blocks-at-once-threads.4: `Joined` over pivots of `WIDTH` columns, its columns 0 to 9
/// matrix rows and 10 to 14 made rows (`Pivotal`), and a board whose columns 20 to 24 hold rows
/// and whose column 30 is claimed: `at(c)` is the pivot array's where it holds one,
/// `Pivot::New(made + k)` where it holds none and the board's column holds row k, and none else;
/// `row` of a board pivot is the board's row, of a made row the made row.
#[test]
fn joined_view() {
    let p = 65521;
    let mut rng = Rng::new(0x0224_0300);
    let mut base = Pivotal::new(WIDTH);
    for lead in 0..15 {
        let r = row(p, lead, 3, &mut rng);
        base.hold((r.cols, r.coefs), lead >= 10);
    }
    let made = base.made.clone();
    let board: Board<Gf31> = {
        let mut board = Board::new();
        board.reset(WIDTH, 8).expect("8 slots");
        board
    };
    let mut on_board = Vec::new();
    for lead in 20..25 {
        assert!(board.claim(lead));
        let r = row(p, lead, 3, &mut rng);
        board.publish(lead, r.clone());
        on_board.push(r);
    }
    assert!(board.claim(30), "a claimed column, unpublished");
    let joined = Joined::new(base, made.len(), &board);
    for c in 0..WIDTH {
        let want = match c {
            0..=9 => Pivot::Row(RowId::at(c)),
            10..=14 => Pivot::New(MadeId::at(c - 10)),
            20..=24 => Pivot::New(MadeId::at(made.len() + c - 20)),
            _ => Pivot::None,
        };
        assert_eq!(pivot(joined.at(c)), pivot(want), "column {c}");
    }
    for (k, r) in on_board.iter().enumerate() {
        let (cols, coefs) = joined.row(Pivot::New(MadeId::at(made.len() + k)));
        assert_eq!(
            (cols.to_wide(), coefs.to_vec()),
            (r.cols.clone(), r.coefs.clone())
        );
    }
    for (j, r) in made.iter().enumerate() {
        let (cols, coefs) = joined.row(Pivot::New(MadeId::at(j)));
        assert_eq!((cols.to_wide(), coefs.to_vec()), r.clone());
    }
}

/// Test 4, blocks-at-once-threads.8: lanes jumped 1 to 8 times from one generator each draw 1,000
/// coefficients over each of `COMBINING`: every coefficient in [1, p), no two lanes' sequences
/// equal, and the generator jumped 9 times draws neither lane's sequence.
#[test]
fn jumped_generators() {
    for p in COMBINING {
        let base = Combine::new(0x0224_0400 ^ p);
        let draws = |mut c: Combine| -> Vec<u64> { (0..1000).map(|_| c.coef(p)).collect() };
        let lanes: Vec<Vec<u64>> = (1..=8).map(|k| draws(base.jumped(k))).collect();
        let after = draws(base.jumped(9));
        for (i, lane) in lanes.iter().enumerate() {
            assert!(
                lane.iter().all(|&c| (1..p).contains(&c)),
                "lane {i} over {p}"
            );
            assert_ne!(
                lane, &after,
                "lane {i} against the generator after the lanes"
            );
            for other in &lanes[i + 1..] {
                assert_ne!(lane, other, "two lanes' sequences over {p}");
            }
        }
    }
}

/// Test 5, blocks-at-once-threads.2 and .3: eight threads claim every column of a board of
/// `RACE_WIDTH` columns in the same order, so that their claims of a column meet, over `RACES`
/// boards: each column is won by one claim, whatever the threads' timing.
#[test]
fn one_claim_wins_a_column() {
    for race in 0..RACES {
        let mut board: Board<Gf31> = Board::new();
        board.reset(RACE_WIDTH, 0).expect("no slot");
        let board = &board;
        let won: Vec<Vec<usize>> = thread::scope(|s| {
            let threads: Vec<_> = (0..8)
                .map(|_| s.spawn(move || (0..RACE_WIDTH).filter(|&c| board.claim(c)).collect()))
                .collect();
            threads
                .into_iter()
                .map(|t| t.join().expect("a claiming thread"))
                .collect()
        });
        let mut all: Vec<usize> = won.into_iter().flatten().collect();
        all.sort_unstable();
        let twice = all.windows(2).filter(|w| w[0] == w[1]).count();
        assert_eq!(
            (all.len(), twice),
            (RACE_WIDTH, 0),
            "race {race}: the claims won, and the columns won twice"
        );
    }
}
