//! hard-memory-ceiling, the item's test code inside the crate: `room`, and
//! the allocator's flag past the least limit of the calls that run.

use std::collections::HashMap;
use std::hash::Hash;
use std::hint::black_box;

#[cfg(debug_assertions)]
use crate::Params;
use crate::Stop;
use crate::blocks::{self, ANNOUNCED, GROUP, Watched};
use crate::budget::Budget;
#[cfg(debug_assertions)]
use crate::call;
#[cfg(debug_assertions)]
use crate::id::{RowId, RowSource};
use crate::monomial::{Dense16, Format};
use crate::order::Grevlex;
use crate::queue::Queue;
use crate::shared_tests::rng;
use crate::sig::Sig;
use crate::table::Table;
#[cfg(debug_assertions)]
use crate::trace::{NoLearner, Trace};

/// The outcome of `room(bytes)`, as a word.
fn granted(bytes: usize) -> &'static str {
    match blocks::room(bytes) {
        Ok(()) => "granted",
        Err(Stop::Memory) => "refused",
        Err(Stop::Deadline | Stop::Cancel) => "another stop",
    }
}

/// `room` grants every request on a thread that watches for no call and on
/// one whose call has no limit, grants one that keeps the bytes held at or
/// below the limit, and refuses with `Stop::Memory` one that would take
/// them past it.
#[test]
fn room() {
    let mut failed = Vec::new();
    let mut case = |case: &str, got: &str, want: &str| {
        if got != want {
            failed.push(format!("{case}: {got}, not {want}"));
        }
    };
    case("no watch", granted(usize::MAX), "granted");
    {
        let _watch = blocks::watch(Watched::default());
        case("no limit", granted(usize::MAX), "granted");
    }
    let held = usize::try_from(blocks::held()).unwrap_or(usize::MAX);
    let _watch = blocks::watch(Watched {
        limit: Some(held + (1 << 30)),
        ..Watched::default()
    });
    case("below the limit", granted(ANNOUNCED), "granted");
    case("past the limit", granted(2 << 30), "refused");
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Every round of `queue`, taken until it is empty.
fn rounds(queue: &mut Queue, table: &Table<Dense16>) -> Vec<Vec<Sig>> {
    let mut out = Vec::new();
    while !queue.is_empty() {
        out.push(
            queue
                .pop_least(table, &Grevlex, &mut Budget::unbounded())
                .expect("no limit stops an unbounded round"),
        );
    }
    out
}

/// Under a limit `Queue::push` refuses a new degree's list and entry and a
/// full list's growth with `Stop::Memory`, the queue as it was, and takes a
/// signature its list has room for.
#[test]
fn queue_push() {
    let mut failed = Vec::new();
    let mut table = Table::new(Dense16::new(2), &mut rng(61));
    let mut sig = |e: &[u32], index| Sig {
        monomial: table
            .intern(e, &mut Budget::unbounded())
            .expect("an unbounded intern of a small monomial"),
        index,
    };
    let (one, two, three) = (sig(&[1, 0], 0), sig(&[0, 1], 0), sig(&[1, 0], 1));
    let (spare, new) = (sig(&[2, 0], 0), sig(&[3, 0], 0));
    let mut queue = Queue::new();
    let mut want = Queue::new();
    for s in [one, two] {
        queue.push(&table, s).expect("no limit refuses room");
        want.push(&table, s).expect("no limit refuses room");
    }
    queue.push(&table, spare).expect("no limit refuses room");
    want.push(&table, spare).expect("no limit refuses room");
    {
        let _watch = blocks::watch(Watched {
            limit: Some(0),
            ..Watched::default()
        });
        let mut case = |case: &str, s: Sig, stop: Option<Stop>| {
            let got = queue.push(&table, s).err();
            if got != stop {
                failed.push(format!("{case}: {got:?}, not {stop:?}"));
            }
        };
        case("a new degree", new, Some(Stop::Memory));
        case("a list with room", three, None);
        case("a full list", spare, Some(Stop::Memory));
    }
    want.push(&table, three).expect("no limit refuses room");
    let (got, want) = (rounds(&mut queue, &table), rounds(&mut want, &table));
    if got != want {
        failed.push(format!("the queue: {got:?}, not {want:?}"));
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A trace that asks for `ANNOUNCED` bytes at each matrix with no `room`.
#[cfg(debug_assertions)]
struct Unannounced;

#[cfg(debug_assertions)]
impl Trace for Unannounced {
    fn matrix(&mut self, _: &[RowSource]) {
        drop(black_box(Vec::<u8>::with_capacity(ANNOUNCED)));
    }

    fn counted(&mut self, _: &[RowId]) {}
}

/// In the crate's test code a call with no memory ceiling fails on a large
/// request that no `room` announced, as a call under one does.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "no `blocks::room` announced")]
fn call_without_ceiling() {
    let _outcome = call::groebner(
        "x,y\n65521\nx^2+y,\nx*y+1\n",
        &Params::default(),
        &mut Unannounced,
        &mut NoLearner,
    );
}

/// `room_of_map` and `room_for_map` announce every table a map asks for, as
/// it is made and as it grows.
#[cfg(debug_assertions)]
#[test]
fn room_for_map() {
    let missed = blocks::Missed::default();
    let _watch = blocks::watch(Watched {
        limit: Some(usize::MAX),
        missed: missed.clone(),
        ..Watched::default()
    });
    blocks::room_of_map::<(u32, u64)>(200_000).expect("no limit refuses room");
    drop(black_box(HashMap::<u32, u64>::with_capacity(200_000)));
    let mut map = HashMap::new();
    for key in 0..500_000_u32 {
        blocks::room_for_map(&map, 1).expect("no limit refuses room");
        map.insert(key, u64::from(key));
    }
    missed.check();
}

/// `table_bytes` bounds the table std's `HashMap` takes for each capacity it
/// is made with, the small tables of small entries among them, whose
/// buckets hashbrown raises: the buckets read off the map's capacity, all
/// but one of them below 8, seven eighths from 16 on.
#[test]
fn table_bytes() {
    const FULL_FROM: usize = 8;
    fn taken<T>(capacity: usize) -> usize {
        let buckets = if capacity < FULL_FROM {
            capacity + 1
        } else {
            capacity / 7 * 8
        };
        (buckets * size_of::<T>()).next_multiple_of(GROUP) + buckets + GROUP
    }
    fn misses<K: Eq + Hash, V>(n: usize) -> Option<String> {
        let capacity = HashMap::<K, V>::with_capacity(n).capacity();
        let (taken, bound) = (taken::<(K, V)>(capacity), blocks::table_bytes::<(K, V)>(n));
        let size = size_of::<(K, V)>();
        (bound < taken).then(|| format!("{n} entries of {size} bytes: {bound}, the table {taken}"))
    }
    let mut failures = Vec::new();
    for n in 1..=100 {
        failures.extend(misses::<u8, ()>(n));
        failures.extend(misses::<u16, ()>(n));
        failures.extend(misses::<u32, ()>(n));
        failures.extend(misses::<u64, ()>(n));
        failures.extend(misses::<u64, u64>(n));
        failures.extend(misses::<u64, (u64, u64)>(n));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A request that takes the bytes held past the least limit of the calls
/// that run raises the flag, whatever the other calls' limits.
#[test]
fn over() {
    let limited = blocks::limited(0);
    let block = black_box(vec![0_u8; 64]);
    assert!(blocks::over(), "no flag past a limit of 0");
    drop(block);
    drop(limited);
}
