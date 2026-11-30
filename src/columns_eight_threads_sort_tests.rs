//! columns-eight-threads, sub-item 1, the crate's test code: a task over the call's crew runs each
//! of its pieces once and keeps the call's bounds, and the keyed sort over the crew returns the
//! keys of the sort on one thread, element for element, and spends its units
//! (`iterations/0196-columns-eight-threads/plan.md`, _Test code_, 1 to 4). The oracle is the sort
//! with no crew and the comparison sort. The monomials are the tied sets of `shared_tests::windows`,
//! of no family of the instance corpus (`WORKFLOW.md`, step 5).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use crate::Stop;
use crate::budget::{Budget, Site, Spend};
use crate::crew::Crew;
use crate::id::MonoId;
use crate::monomial::{Dense8, Dense16, Dense32, Format, PAYLOAD_BITS};
use crate::order::Grevlex;
use crate::q_replays_threads_tests::COUNTS;
use crate::shared_tests::{budget, per_key, windows};
use crate::sort::{PIECE_FORCED, keyed_decreasing, sort_decreasing};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::table::Table;
use crate::tasks::{self, SPREAD_FORCED, SPREAD_TASKS, TASK_PIECE, Work};

/// The helpers of test 1's crews.
const HELPERS: [usize; 5] = [1, 2, 3, 7, 63];

/// The pieces of test 1's tasks.
const PIECES: [usize; 4] = [0, 1, 5, 1000];

/// The pieces' sizes of test 2's spread sorts, `TASK_PIECE`'s: the sort's own, a key a piece, and
/// seven keys a piece.
const CUTS: [Option<usize>; 3] = [None, Some(1), Some(7)];

/// How long piece 0 of test 1's task waits for a helper to run a piece.
const HELPER_WAIT: Duration = Duration::from_secs(10);

/// Test 1's task: each piece it runs counted in `ran`, the pieces run on a thread other than
/// `caller` in `on_helpers`, and k + 1 units spent at piece k at `Site::Columns`. Where the task
/// holds two pieces or more, piece 0 waits for a piece on a helper, up to `HELPER_WAIT`, so that
/// the calling thread does not run every piece before a helper wakes.
struct Counted {
    ran: Vec<AtomicUsize>,
    on_helpers: AtomicUsize,
    caller: ThreadId,
}

impl Counted {
    fn new(pieces: usize) -> Counted {
        Counted {
            ran: (0..pieces).map(|_| AtomicUsize::new(0)).collect(),
            on_helpers: AtomicUsize::new(0),
            caller: thread::current().id(),
        }
    }

    /// The units the task spends whole: k + 1 for each piece k.
    fn units(&self) -> u64 {
        let n = self.ran.len() as u64;
        n * (n + 1) / 2
    }
}

impl Work for Counted {
    fn count(&self) -> usize {
        self.ran.len()
    }

    fn run<S: Spend>(&self, k: usize, spend: &mut S) -> Result<(), Stop> {
        self.ran[k].fetch_add(1, Ordering::Relaxed);
        if thread::current().id() != self.caller {
            self.on_helpers.fetch_add(1, Ordering::Relaxed);
        }
        if k == 0 && self.ran.len() > 1 {
            let start = Instant::now();
            while self.on_helpers.load(Ordering::Relaxed) == 0 && start.elapsed() < HELPER_WAIT {
                thread::yield_now();
            }
        }
        spend.spend(k + 1, Site::Columns)
    }
}

/// Test 1, columns-eight-threads.2 and .3: a task of each count of `PIECES` over a crew of each
/// count of `HELPERS` runs every piece once, the budget spends the units of the pieces summed,
/// and where the task holds two pieces or more some piece runs on a helper. Over a budget whose
/// every spend checks, with a stop forced at the first check of `Site::Columns`, a task of 1,000
/// pieces returns `Stop::Deadline`, as the call's thread's first piece stops; a later task over
/// the same crew under a budget with no bound runs every piece once.
#[test]
fn every_piece_once() {
    for helpers in HELPERS {
        let crew = Crew::spawn(helpers).expect("a crew of helpers");
        for pieces in PIECES {
            let case = format!("{helpers} helpers, {pieces} pieces");
            let task = Counted::new(pieces);
            let mut b = budget();
            tasks::run(&task, &crew, Site::Columns, &mut b).expect("a budget with no bound");
            assert!(
                task.ran.iter().all(|r| r.load(Ordering::Relaxed) == 1),
                "{case}: a piece not run once"
            );
            assert_eq!(b.spent(), task.units(), "{case}: the units spent");
            if pieces > 1 {
                assert!(
                    task.on_helpers.load(Ordering::Relaxed) > 0,
                    "{case}: no piece ran on a helper"
                );
            }
        }
        let stopped = Counted::new(1000);
        let mut b = on_threads(helpers + 1, false, Some(Site::Columns));
        let got = tasks::run(&stopped, &crew, Site::Columns, &mut b);
        assert_eq!(got, Err(Stop::Deadline), "{helpers} helpers, a forced stop");
        let after = Counted::new(1000);
        tasks::run(&after, &crew, Site::Columns, &mut budget()).expect("no bound");
        assert!(
            after.ran.iter().all(|r| r.load(Ordering::Relaxed) == 1),
            "{helpers} helpers: a piece after the stop not run once"
        );
    }
}

/// The keyed sort of `ids` in grevlex at `Site::Columns`, over `crew` where it is Some, on `b`.
fn keyed_on<M: Format>(
    t: &Table<M>,
    ids: &[MonoId],
    crew: Option<&Crew>,
    b: &mut Budget,
) -> Vec<u128> {
    keyed_decreasing(t, &Grevlex, ids, crew, b, Site::Columns).expect("a budget with no bound")
}

/// The sets of test 2 on n variables of `bits` bits in format M: the tied sets of
/// `shared_tests::windows` over the windows `sort_ties_tests` draws, at degree 6, 300 draws each,
/// their union, its first 0, 1, 2, 3, and 100 ids, and its largest set of ids whose keys agree
/// above their payloads; with the table that holds them.
fn tied_sets<M: Format>(n: usize, bits: u32, seed: u64) -> (Table<M>, Vec<Vec<MonoId>>) {
    let (first, lanes) = per_key(bits);
    let mut w = vec![(0, n)];
    if n > first {
        w.push((0, n - first));
    }
    if n > first + lanes {
        w.push((0, n - first - lanes));
    }
    let (t, mut sets) = windows::<M>(n, &w, 6, 300, seed);
    let union: Vec<MonoId> = sets.concat();
    for len in [0, 1, 2, 3, 100] {
        sets.push(union[..len.min(union.len())].to_vec());
    }
    let mut by_part: Vec<(u128, MonoId)> = union
        .iter()
        .map(|&u| (t.key(&Grevlex, u) >> PAYLOAD_BITS, u))
        .collect();
    by_part.sort_unstable();
    let tied = by_part
        .chunk_by(|a, b| a.0 == b.0)
        .max_by_key(|run| run.len())
        .expect("a set of ids")
        .iter()
        .map(|&(_, u)| u)
        .collect::<Vec<MonoId>>();
    assert!(
        tied.len() >= 2,
        "{n} variables of {bits} bits: no two keys agree"
    );
    sets.push(tied);
    sets.push(union);
    (t, sets)
}

/// Test 2 for one table: every set of `tied_sets` under `SPREAD_FORCED` and each of `CUTS`, over
/// a crew of each count of `COUNTS`: the keys of the sort with no crew, element for element, and
/// its units; `sort_decreasing` given the crew returns the comparison sort's ids; a set of two ids
/// or more cut a key a piece runs a task over the crew.
fn sorts_over_crews<M: Format>(n: usize, bits: u32, seed: u64) {
    let (t, sets) = tied_sets::<M>(n, bits, seed);
    for threads in COUNTS {
        let crew = Crew::spawn(threads - 1).expect("a crew of helpers");
        for cut in CUTS {
            SPREAD_FORCED.set(true);
            TASK_PIECE.set(cut);
            for set in &sets {
                let case = format!(
                    "{n} variables of {bits} bits, {threads} threads, {cut:?}, {len} ids",
                    len = set.len()
                );
                let mut one = budget();
                let want = keyed_on(&t, set, None, &mut one);
                SPREAD_TASKS.set(0);
                let mut spread = budget();
                let got = keyed_on(&t, set, Some(&crew), &mut spread);
                assert_eq!(got, want, "{case}");
                assert_eq!(spread.spent(), one.spent(), "{case}: the units spent");
                if cut == Some(1) && set.len() >= 2 {
                    assert!(SPREAD_TASKS.get() > 0, "{case}: no task over the crew");
                }
                let mut ids = set.clone();
                sort_decreasing(
                    &t,
                    &Grevlex,
                    &mut ids,
                    Some(&crew),
                    &mut budget(),
                    Site::Columns,
                )
                .expect("no bound");
                let mut cmp = set.clone();
                cmp.sort_by(|&a, &b| t.cmp(&Grevlex, b, a));
                assert_eq!(ids, cmp, "{case}: sort_decreasing");
            }
            SPREAD_FORCED.set(false);
            TASK_PIECE.set(None);
        }
    }
}

/// Test 2, columns-eight-threads.5 to .8, .17, and .18: the tied sets in `Dense8` on 13, 24, and
/// 54 variables, in `Dense16` on 13, and in `Dense32` on 8 (`sorts_over_crews`).
#[test]
fn the_sort_over_a_crew() {
    for n in [13, 24, 54] {
        sorts_over_crews::<Dense8>(n, 8, 0x6a00 + n as u64);
    }
    sorts_over_crews::<Dense16>(13, 16, 0x6b0d);
    sorts_over_crews::<Dense32>(8, 32, 0x6c08);
}

/// Test 3, columns-eight-threads.5: the union of test 2's sets in `Dense8` on 24 and 54 variables
/// under `PIECE_FORCED` at 16 and at 64, spread over a crew of 8 threads: the keys of the sort with
/// no crew under the same switch, element for element.
#[test]
fn pieces_past_piece() {
    let crew = Crew::spawn(7).expect("a crew of 7 helpers");
    for n in [24, 54] {
        let (t, sets) = tied_sets::<Dense8>(n, 8, 0x6d00 + n as u64);
        let union = sets.last().expect("the union");
        for piece in [16, 64] {
            PIECE_FORCED.set(Some(piece));
            SPREAD_FORCED.set(true);
            let want = keyed_on(&t, union, None, &mut budget());
            let got = keyed_on(&t, union, Some(&crew), &mut budget());
            SPREAD_FORCED.set(false);
            PIECE_FORCED.set(None);
            assert_eq!(got, want, "{n} variables, pieces of {piece}");
        }
    }
}

/// The cancelled sorts of test 4: their first full checks after as many units, from 1 to the units
/// of the whole sort.
const CANCELS: u64 = 12;

/// Test 4, columns-eight-threads.3: the union of test 2's sets in `Dense8` on 54 variables, spread
/// over the crew of a budget of 8 threads under `SPREAD_FORCED`, the keys a piece of 7: where the
/// budget's cancel is raised and its first full check comes after w units, for `CANCELS` values of
/// w from 1 to the units of the whole sort, the sort returns `Stop::Cancel`; where every spend
/// checks and a stop is forced at the first check of `Site::Columns`, it returns `Stop::Deadline`.
/// After each stop the stopped budget's crew sorts the union whole under a budget with no bound,
/// and the keys are those of the sort with no crew.
#[test]
fn a_stop_in_a_spread_sort() {
    let (t, sets) = tied_sets::<Dense8>(54, 8, 0x6e36);
    let union = sets.last().expect("the union");
    let mut whole = budget();
    let want = keyed_on(&t, union, None, &mut whole);
    let units = whole.spent();
    let mut stops: Vec<(Budget, Stop)> = (0..CANCELS)
        .map(|k| {
            let mut b = on_threads(8, true, None);
            b.set_work(1 + k * (units - 1) / (CANCELS - 1));
            (b, Stop::Cancel)
        })
        .collect();
    stops.push((on_threads(8, false, Some(Site::Columns)), Stop::Deadline));
    SPREAD_FORCED.set(true);
    TASK_PIECE.set(Some(7));
    for (mut b, stop) in stops {
        let crew = b.crew().expect("a crew of 7 helpers");
        let got = keyed_decreasing(&t, &Grevlex, union, Some(&crew), &mut b, Site::Columns);
        assert_eq!(got.err(), Some(stop), "{stop:?}");
        let mut next = on_threads(8, false, None);
        next.set_crew(Arc::clone(&crew));
        let again = keyed_on(&t, union, Some(&crew), &mut next);
        assert_eq!(again, want, "{stop:?}: the sort after the stop");
    }
    SPREAD_FORCED.set(false);
    TASK_PIECE.set(None);
}
