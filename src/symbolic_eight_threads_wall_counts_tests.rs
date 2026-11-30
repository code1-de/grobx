//! symbolic-eight-threads-wall, sub-item 1, the crate's test code: the counts of a products
//! call's events find the first event past a bound as a scan of every event finds it; the drop
//! bound is the rule `Matrix::drops` applies; the room replayed at its crossings leaves the
//! capacity that the room made row by row leaves; and the ticks in one step stop where as many
//! single ticks stop (`iterations/0234-symbolic-eight-threads-wall/plan.md`, _Test code_, sub-item
//! 1's 1 to 4). The oracles are a linear scan, `Matrix::drops` and the rule on the vector's words
//! it applies (`dropped`), the loop's room on a twin vector,
//! and single ticks on a twin budget. The matrices are `cyclic_gap_tests::Random`'s, of no family
//! of the instance corpus (`WORKFLOW.md`, step 5); every test runs in milliseconds.

use rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::Cancel;
use crate::Stop;
use crate::budget::{Budget, Site};
use crate::columns::Columns;
use crate::cyclic_gap_tests::{Random, short};
use crate::field::Gf31;
use crate::local_column_tests::PRIMES;
use crate::matrix::{
    Buffers, KEPT_BOUND, Matrix, NARROW_BOUND, RESERVATION, RESERVE_PAST, make_room_at, replay_room,
};
use crate::order::Grevlex;
use crate::shared_tests::{self, budget};
use crate::sort::RUN;
use crate::symbolic_threads_batch_tests::built;
use crate::waves::Counts;

/// The events a chunk of the counts holds: one, a few, a prime, and the constant's 2^8.
const CHUNKS: [usize; 5] = [1, 2, 3, 7, 256];

/// The linear scan of test 1: the least k ≥ `from` whose prefix sum through k passes `bound`,
/// else the count of `values`.
fn scanned(values: &[u64], from: usize, bound: u64) -> usize {
    let mut through: u64 = values[..from].iter().sum();
    for (k, &v) in values.iter().enumerate().skip(from) {
        through += v;
        if through > bound {
            return k;
        }
    }
    values.len()
}

/// Test 1, symbolic-eight-threads-wall.1 and .3: for random counts of 0 to 5 an event, 0 to 600
/// events, in chunks of each of `CHUNKS`, the counts filled chunk by chunk as the parts fill
/// them and sealed as the call's thread seals them give each event's prefix sum through it, and
/// `first_past(from, bound)` gives the linear scan's index for every start and for the bounds
/// at, just below, and just past each prefix sum.
#[test]
fn counts_find_the_first_past() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0234);
    for chunk in CHUNKS {
        for len in [0, 1, 2, 3, 7, 8, 255, 256, 257, 600] {
            let values: Vec<u64> = (0..len).map(|_| rng.next_u64() % 6).collect();
            let counts = Counts::of(&values, chunk);
            let mut sum = 0;
            for (k, &v) in values.iter().enumerate() {
                sum += v;
                assert_eq!(
                    counts.through(k),
                    sum,
                    "chunk {chunk}, {len} events: through {k}"
                );
            }
            for from in 0..=len {
                let before: u64 = values[..from].iter().sum();
                let mut bounds = vec![0, before, before + 1, sum, sum + 1];
                bounds.extend(values.iter().scan(0, |s, &v| {
                    *s += v;
                    Some(*s)
                }));
                for &b in &bounds {
                    for bound in [b.saturating_sub(1), b, b + 1] {
                        assert_eq!(
                            counts.first_past(from, bound),
                            scanned(&values, from, bound),
                            "chunk {chunk}, {len} events, from {from}, bound {bound}"
                        );
                    }
                }
            }
        }
    }
}

/// The capacities of test 2 and test 3, in words: none, a few, just below `RESERVE_PAST`, and
/// past `RESERVATION`.
const CAPACITIES: [usize; 4] = [0, 3, RESERVE_PAST - 7, RESERVATION + 5];

/// The rule by which `Matrix::room` drops the rows of the matrix before at a row of `need`
/// entries where the vector holds `len`, on the vector's words: past the kept bound, past
/// `RESERVE_PAST` while the capacity lies below `RESERVATION`, or past the capacity while it
/// does not. No matrix before drops nothing.
fn dropped(m: &Matrix, len: usize, need: usize) -> bool {
    let Some(kept) = m.kept_words() else {
        return false;
    };
    let (words, capacity) = (m.cols.words_for(len + need), m.cols.capacity());
    words > kept
        || (capacity < RESERVATION && words > RESERVE_PAST)
        || (capacity >= RESERVATION && words > capacity)
}

/// Test 2, symbolic-eight-threads-wall.4: a random matrix built and kept by its run's buffers,
/// narrow and wide, the slack past the most words a matrix held at 64 words and as built, and the
/// next build's matrix taken with its rows (`Buffers::take_last`), its vector's capacity raised to
/// each of `CAPACITIES` that lies past it: `drops(len, need)` holds exactly where `len + need`
/// passes `drop_bound`, and exactly where the rule on the vector's words (`dropped`) holds, for
/// the vector's length and needs from 0 to 2^20 entries past the bound; a matrix with no matrix
/// before has no drop bound and drops nothing.
#[test]
fn drop_bound_is_the_drops_rule() {
    let (mut held, mut narrow) = (0, 0);
    for (slack, wide) in [Some(64), None]
        .into_iter()
        .flat_map(|s| [(s, false), (s, true)])
    {
        KEPT_BOUND.set(slack);
        NARROW_BOUND.set(wide.then_some(0));
        for p in PRIMES {
            for seed in 1..=4 {
                for capacity in CAPACITIES {
                    let name = format!(
                        "p {p}, seed {seed}, slack {slack:?}, wide {wide}, capacity {capacity}"
                    );
                    let mut m = Random::with_order(p, seed, &short(12, 30, 3, 2), &Grevlex);
                    let given: Vec<_> = m.matrix.rows[..m.matrix.given].to_vec();
                    let mut bufs: Buffers<Gf31> = Buffers::new();
                    let first = built(&mut m, &Grevlex, &given, &mut bufs, &mut budget()).unwrap();
                    bufs.keep(first);
                    let (cols, before) = bufs.take_last(&mut Budget::unbounded()).unwrap();
                    let mut next = Matrix::new(given.clone(), cols, before);
                    if next.cols.capacity() < capacity {
                        next.cols
                            .reserve_exact(capacity - next.cols.words().len())
                            .expect("room with no ceiling");
                    }
                    let Some(bound) = next.drop_bound() else {
                        assert!(!next.drops(next.cols.len(), 1), "{name}: no drop bound");
                        continue;
                    };
                    held += 1;
                    narrow += usize::from(next.cols.is_narrow());
                    assert_eq!(next.cols.is_narrow(), !wide, "{name}: the width");
                    let len = next.cols.len();
                    for need in (0..1 << 12).chain((1 << 12..1 << 20).step_by(997)) {
                        let past = bound.saturating_sub(len).saturating_add(need);
                        for need in [need, past.saturating_sub(1), past, past + 1] {
                            let drops = next.drops(len, need);
                            let at = format!("need {need} past the length {len}, bound {bound}");
                            assert_eq!(drops, len + need > bound, "{name}: {at}");
                            assert_eq!(drops, dropped(&next, len, need), "{name}: {at}, words");
                        }
                    }
                }
            }
        }
    }
    KEPT_BOUND.set(None);
    NARROW_BOUND.set(None);
    assert!(held > 0, "no build held a matrix before");
    assert!(narrow > 0 && narrow < held, "{narrow} of {held} narrow");
    let empty = Matrix::new(Vec::new(), Columns::new(), None);
    assert_eq!(empty.drop_bound(), None, "a matrix with no matrix before");
    assert!(
        !empty.drops(0, 1 << 30),
        "a matrix with no matrix before drops nothing"
    );
}

/// The loop's room for the built row of `len` entries from entry `at`, as the plan made it row
/// by row: `make_room_at`, then `reserve_to` every `RUN` entries and at the row's end.
fn room_by_row(cols: &mut Columns, at: usize, len: usize) {
    if len == 0 {
        return;
    }
    make_room_at(cols, at, len).expect("room with no ceiling");
    for j in 1..=len.div_ceil(RUN) {
        cols.reserve_to(at + (j * RUN).min(len))
            .expect("room with no ceiling");
    }
}

/// Test 3, symbolic-eight-threads-wall.5: twin vectors, wide and narrow, each of `CAPACITIES`,
/// and batches of 1 to 40 rows of 0 to 3 · `RUN` entries one after another, a row of no entry
/// standing for an event that builds no row: the room made row by row on one twin and
/// `replay_room` over the batch's ends on the other leave the same capacity after each batch,
/// and some batch crossed `RESERVE_PAST` from below `RESERVATION` and some doubled the capacity.
#[test]
fn the_room_replays_the_loops_room() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2340);
    let (mut reserved, mut doubled) = (0, 0);
    for narrow in [false, true] {
        for capacity in CAPACITIES {
            for seed in 0..8 {
                let mut by_row = Columns::new();
                by_row.set_narrow(narrow);
                by_row
                    .reserve_exact(capacity)
                    .expect("room with no ceiling");
                let mut replayed = Columns::new();
                replayed.set_narrow(narrow);
                replayed
                    .reserve_exact(capacity)
                    .expect("room with no ceiling");
                let mut start = 0;
                for batch in 0..6 {
                    let name =
                        format!("narrow {narrow}, capacity {capacity}, seed {seed}, batch {batch}");
                    let n = 1 + (rng.next_u64() % 40) as usize;
                    let lens: Vec<usize> = (0..n)
                        .map(|_| match rng.next_u64() % 8 {
                            0 => 0,
                            1 => rng.next_u32() as usize % (3 * RUN),
                            _ => (rng.next_u64() % 600) as usize,
                        })
                        .collect();
                    let ends: Vec<usize> = lens
                        .iter()
                        .scan(start, |at, &len| {
                            *at += len;
                            Some(*at)
                        })
                        .collect();
                    let before = by_row.capacity();
                    let mut at = start;
                    for &len in &lens {
                        room_by_row(&mut by_row, at, len);
                        at += len;
                    }
                    replay_room(&mut replayed, start, n, |i| ends[i])
                        .expect("room with no ceiling");
                    assert_eq!(replayed.capacity(), by_row.capacity(), "{name}");
                    reserved +=
                        usize::from(before < RESERVATION && by_row.capacity() >= RESERVATION);
                    doubled += usize::from(before > 0 && by_row.capacity() >= 2 * before);
                    start = at;
                }
            }
        }
    }
    assert!(reserved > 0, "no batch took the reservation");
    assert!(doubled > 0, "no batch doubled the capacity");
}

/// A budget whose cancel is raised, so that its next full check stops the call.
fn cancelled() -> Budget {
    let mut p = shared_tests::params(1);
    let cancel = Cancel::new();
    cancel.set();
    p.options.cancel = Some(cancel);
    Budget::new(None, &p).expect("a budget of these parameters")
}

/// Test 4, symbolic-eight-threads-wall.7: twin budgets whose cancels are raised, each ticked k
/// times one tick at a time, k from 0 to 63 so that no full check came; then n ticks at
/// `Site::Products` in one step on one twin and one at a time on the other, n from 1 to 130:
/// the step returns `Stop::Cancel` exactly where a single tick does, and where neither stopped,
/// single ticks on both from there stop at the same tick.
#[test]
fn ticks_stop_as_single_ticks() {
    for k in 0..64 {
        for n in 1..=130 {
            let name = format!("{k} ticks before, {n} at once");
            let (mut a, mut b) = (cancelled(), cancelled());
            for _ in 0..k {
                a.tick(Site::Products).expect("no check before 64 ticks");
                b.tick(Site::Products).expect("no check before 64 ticks");
            }
            let stepped = a.ticks(n, Site::Products).err();
            let single = (0..n).find_map(|_| b.tick(Site::Products).err());
            assert_eq!(stepped, single, "{name}");
            if stepped.is_none() {
                let more = |b: &mut Budget| (1..=64).find(|_| b.tick(Site::Products).is_err());
                assert_eq!(more(&mut a), more(&mut b), "{name}: the next check");
            } else {
                assert_eq!(stepped, Some(Stop::Cancel), "{name}");
            }
        }
    }
}
