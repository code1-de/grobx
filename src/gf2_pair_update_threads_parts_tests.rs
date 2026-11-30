//! gf2-pair-update-threads, the first sub-item's test code: the update's parts on a `Spend`, and
//! the pairs an element keeps from the members a `Live` names
//! (`iterations/0194-gf2-pair-update-threads/plan.md`, _Test code_, sub-item 1, 1 and 2). The
//! oracles are the parts run on the call's budget, `pairs::update`, and joux-2011's Algorithm 2 on
//! exponent vectors (`divisibility_tests::kept_pairs`). The items and leads are drawn, of no family
//! of the instance corpus (`WORKFLOW.md`, step 5), each test in milliseconds.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::sync::atomic::AtomicBool;

use crate::Stop;
use crate::bitmap::Bitmap;
use crate::budget::{Budget, Site, Spend, Spent, Units};
use crate::divisibility_tests::{Engine, degree, exponents, kept_pairs, random_lanes};
use crate::id::ElementId;
use crate::monomial::{Dense8, Dense16, Format, SUPPORT_BITS};
use crate::order::Grevlex;
use crate::pairs::{self, COLONS_FIRST, Every, INDEX_FORCED, Live};
use crate::shared_tests::{below, budget, rng};
use crate::sort::{RUN, counting, sort_runs};

/// What `f` returned on a budget of no bound, the units it spent, and the full checks it took.
fn on_budget<T>(f: impl FnOnce(&mut Budget) -> T) -> (T, u64, u64) {
    let mut b = budget();
    let (spent, checks) = (b.spent(), b.checks());
    let out = f(&mut b);
    (out, b.spent() - spent, b.checks() - checks)
}

/// What `f` returned on a helper's `Units` whose abort flag stands `raised`, and what it counted.
fn on_units<T>(raised: bool, f: impl FnOnce(&mut Units<'_>) -> T) -> (T, Spent) {
    let abort = AtomicBool::new(raised);
    let mut units = Units::new(&abort);
    let out = f(&mut units);
    let spent = units.spent();
    (out, spent)
}

/// Asserts that `units` counted what the budget spent: `spent` units and `checks` full checks,
/// a check a tick.
fn same_count(case: &str, units: Spent, spent: u64, checks: u64) {
    assert_eq!(units.rest, spent, "{case}: the units");
    assert_eq!(units.ticks, checks, "{case}: the checks");
    assert_eq!(
        (units.added, units.subtracted, units.packed, units.words),
        (0, 0, 0, 0),
        "{case}: no entries"
    );
}

/// `items` sorted by `sort_runs` on `spend`.
fn by_runs<S: Spend>(items: &[u32], spend: &mut S) -> Result<Vec<u32>, Stop> {
    let mut v = items.to_vec();
    sort_runs(&mut v, Ord::cmp, spend, Site::Update).map(|()| v)
}

/// `items`, each below `KEYS`, sorted by `counting` on `spend`.
fn by_counts<S: Spend>(items: &[u32], spend: &mut S) -> Result<Vec<u32>, Stop> {
    let (mut counts, mut out) = (Vec::new(), Vec::new());
    counting(
        items,
        |&x| x as usize,
        KEYS,
        &mut counts,
        &mut out,
        spend,
        Site::Update,
    )
    .map(|()| out)
}

/// The keys of test 1's items.
const KEYS: usize = 1000;

/// The places `holding` visits on `spend`.
fn held<S: Spend>(
    set: &Bitmap,
    query: u128,
    places: usize,
    buffer: &mut Vec<u64>,
    spend: &mut S,
) -> Result<Vec<usize>, Stop> {
    let mut got = Vec::new();
    set.holding(query, places, buffer, 3, spend, Site::Update, |k| {
        got.push(k);
    })
    .map(|()| got)
}

/// The places `meeting` visits on `spend`.
fn met<S: Spend>(set: &Bitmap, query: u128, spend: &mut S) -> Result<Vec<usize>, Stop> {
    let mut got = Vec::new();
    set.meeting(query, 2, spend, Site::Update, |k| got.push(k))
        .map(|()| got)
}

/// The places `meeting_less` visits on `spend`.
fn met_less<S: Spend>(
    set: &Bitmap,
    query: u128,
    less: u128,
    extra: &[usize],
    buffer: &mut Vec<u64>,
    spend: &mut S,
) -> Result<Vec<usize>, Stop> {
    let mut got = Vec::new();
    set.meeting_less(query, less, extra, buffer, 2, spend, Site::Update, |k| {
        got.push(k);
    })
    .map(|()| got)
}

/// The place `meeting_last` finds on `spend`, the last whose index is 3 modulo 7.
fn met_last<S: Spend>(set: &Bitmap, query: u128, spend: &mut S) -> Result<Option<usize>, Stop> {
    set.meeting_last(query, 2, spend, Site::Update, |k| k % 7 == 3)
}

/// Test 1, gf2-pair-update-threads.12: `sort_runs` and `counting` over 0 to 70,000 drawn items,
/// `RUN` and one past it among them, and `Bitmap`'s `holding`, `meeting`, `meeting_less`, and
/// `meeting_last` over drawn supports of 1 to 128 bits on 1 to 20,000 places, each run once on
/// the call's budget and once on a helper's `Units`: the same result, and `Units` counts as units
/// the units the budget spent and as ticks the full checks it took. With the abort flag raised,
/// each run that spends returns `Stop::Cancel`.
#[test]
fn the_units_on_a_spend() {
    let mut r = rng(0x94a0);
    for n in [0, 1, 7, 300, RUN, RUN + 1, 70_000] {
        let items: Vec<u32> = (0..n).map(|_| below(&mut r, KEYS as u64) as u32).collect();
        let case = format!("{n} items");
        let (want, spent, checks) = on_budget(|b| by_runs(&items, b));
        let (got, units) = on_units(false, |u| by_runs(&items, u));
        assert_eq!(got, want, "{case}: sort_runs");
        same_count(&format!("{case}, sort_runs"), units, spent, checks);
        let (want, spent, checks) = on_budget(|b| by_counts(&items, b));
        let (got, units) = on_units(false, |u| by_counts(&items, u));
        assert_eq!(got, want, "{case}: counting");
        same_count(&format!("{case}, counting"), units, spent, checks);
        if n > 0 {
            let (stopped, _) = on_units(true, |u| by_runs(&items, u));
            assert_eq!(stopped, Err(Stop::Cancel), "{case}: sort_runs aborted");
            let (stopped, _) = on_units(true, |u| by_counts(&items, u));
            assert_eq!(stopped, Err(Stop::Cancel), "{case}: counting aborted");
        }
    }
    let mut buffer = Vec::new();
    for bits in [1, 5, 64, 128] {
        let top: u128 = if bits == SUPPORT_BITS {
            u128::MAX
        } else {
            (1 << bits) - 1
        };
        for places in [1, 63, 64, 65, 16_384, 16_385, 20_000] {
            let supports: Vec<u128> = (0..places)
                .map(|_| (0..3).fold(0u128, |s, _| s | 1 << below(&mut r, bits as u64)) & top)
                .collect();
            let mut set = Bitmap::new(bits);
            for (k, &s) in supports.iter().enumerate() {
                set.set(k, s);
            }
            for _ in 0..4 {
                let query = supports[below(&mut r, places as u64) as usize];
                let less = (1u128 << below(&mut r, bits as u64)) & top & !query;
                let extra: Vec<usize> = (0..places).filter(|_| below(&mut r, 32) == 0).collect();
                let case = format!("{bits} bits, {places} places, {query:#x}");
                let (want, spent, checks) =
                    on_budget(|b| held(&set, query, places, &mut buffer, b));
                let (got, units) = on_units(false, |u| held(&set, query, places, &mut buffer, u));
                assert_eq!(got, want, "{case}: holding");
                same_count(&format!("{case}, holding"), units, spent, checks);
                let (want, spent, checks) = on_budget(|b| met(&set, query, b));
                let (got, units) = on_units(false, |u| met(&set, query, u));
                assert_eq!(got, want, "{case}: meeting");
                same_count(&format!("{case}, meeting"), units, spent, checks);
                let (want, spent, checks) =
                    on_budget(|b| met_less(&set, query, less, &extra, &mut buffer, b));
                let (got, units) = on_units(false, |u| {
                    met_less(&set, query, less, &extra, &mut buffer, u)
                });
                assert_eq!(got, want, "{case}: meeting_less");
                same_count(&format!("{case}, meeting_less"), units, spent, checks);
                let (want, spent, checks) = on_budget(|b| met_last(&set, query, b));
                let (got, units) = on_units(false, |u| met_last(&set, query, u));
                assert_eq!(got, want, "{case}: meeting_last");
                same_count(&format!("{case}, meeting_last"), units, spent, checks);
                let (stopped, _) = on_units(true, |u| held(&set, query, places, &mut buffer, u));
                assert_eq!(stopped, Err(Stop::Cancel), "{case}: holding aborted");
                let (stopped, _) = on_units(true, |u| met(&set, query, u));
                assert_eq!(stopped, Err(Stop::Cancel), "{case}: meeting aborted");
            }
        }
    }
}

/// Every place of `G_min`'s arrays but one.
struct Hide(usize);

impl Live for Hide {
    fn live(&self, k: usize) -> bool {
        k != self.0
    }
}

/// Kept pairs as `kept_pairs` writes them: the element by its index, the lcm's exponents, and its
/// degree.
fn as_ref(kept: Vec<(ElementId, Vec<u32>, u32)>) -> Vec<(u32, Vec<u32>, u32)> {
    kept.into_iter()
        .map(|(i, l, d)| (i.index() as u32, l, d))
        .collect()
}

/// Test 2 in format M on n variables, the pair set's index forced to `index` and `COLONS_FIRST` to
/// `first`, under `seed`: 60 drawn leads of degree at most 6 entered by `update` one at a time,
/// the constant left out. Before every third, `kept_for` with `Every` gives the pairs `update` then
/// pushes for it, and with one drawn member of `G_min` hidden the pairs `kept_pairs` keeps over
/// `G_min` without that member. The comparisons made.
fn members_for<M: Format>(n: usize, index: bool, first: Option<bool>, seed: u64) -> usize {
    INDEX_FORCED.set(Some(index));
    COLONS_FIRST.set(first);
    let mut e = Engine::<M>::new(n, seed);
    let mut r = rng(seed ^ 0x94b7);
    let mut compared = 0;
    for step in 0..60 {
        let lead = random_lanes(&mut r, n, 3, Some(6));
        if lead.iter().all(|&x| x == 0) {
            continue;
        }
        let case = format!(
            "{n} variables, index {index}, colons first {first:?}, seed {seed:#x}, step {step}, \
             {lead:?}"
        );
        if step % 3 != 0 || e.min_len() == 0 {
            e.enter(&Grevlex, &lead, degree(&lead))
                .0
                .unwrap_or_else(|l| panic!("{case}: {l:?}"));
            continue;
        }
        let id = e
            .table
            .intern(&lead, &mut Budget::unbounded())
            .expect("an interned lead");
        let every = pairs::kept_for(
            &e.table,
            &e.basis,
            &mut e.new,
            id,
            &Every,
            &mut Budget::unbounded(),
        )
        .unwrap_or_else(|s| panic!("{case}: {s:?}"));
        let members = e.min_members().to_vec();
        let hidden = members[below(&mut r, members.len() as u64) as usize];
        let place = e
            .new
            .place_of(hidden)
            .expect("a member's place in the arrays");
        let got = pairs::kept_for(
            &e.table,
            &e.basis,
            &mut e.new,
            id,
            &Hide(place),
            &mut Budget::unbounded(),
        )
        .unwrap_or_else(|s| panic!("{case}: {s:?}"));
        let rest: Vec<(u32, Vec<u32>)> = members
            .iter()
            .filter(|&&i| i != hidden)
            .map(|&i| (i.index() as u32, exponents(&e.table, e.basis.lead(i))))
            .collect();
        let rest: Vec<(u32, &[u32])> = rest.iter().map(|(i, l)| (*i, l.as_slice())).collect();
        let mut want = kept_pairs(&rest, &lead, M::MAX_DEGREE).expect("no lcm past the bound");
        let mut got = as_ref(got);
        got.sort();
        want.sort();
        assert_eq!(got, want, "{case}: member {hidden:?} hidden");
        e.enter(&Grevlex, &lead, degree(&lead))
            .0
            .unwrap_or_else(|l| panic!("{case}: {l:?}"));
        let t = (e.basis.len() - 1) as u32;
        let mut pushed: Vec<(u32, Vec<u32>, u32)> = e
            .written()
            .into_iter()
            .filter(|p| p.j == t)
            .map(|p| (p.i, p.lcm, p.degree))
            .collect();
        pushed.sort();
        let mut every = as_ref(every);
        every.sort();
        assert_eq!(every, pushed, "{case}: every member");
        compared += 1;
    }
    INDEX_FORCED.set(None);
    COLONS_FIRST.set(None);
    compared
}

/// Test 2, gf2-pair-update-threads.5's `Live` on `Every`: on drawn leads over 4, 10, 40, and 140
/// variables, in `Dense8` and `Dense16`, the pair set's index forced on and off, and the kept
/// colons of one variable found first as the members visited rule and forced each way
/// (`COLONS_FIRST`), `kept_for` with `Every` keeps the pairs `update` pushes, and with a member of
/// `G_min` hidden by a `Live` it keeps the pairs joux-2011's Algorithm 2 keeps over `G_min` without
/// that member.
#[test]
fn the_pairs_of_the_members_for_an_element() {
    let mut compared = 0;
    for (k, n) in [4usize, 10, 40, 140].into_iter().enumerate() {
        for index in [false, true] {
            for first in [None, Some(true), Some(false)] {
                let seed = 0x94b0 + 4 * k as u64 + 2 * u64::from(index);
                compared += members_for::<Dense8>(n, index, first, seed);
                compared += members_for::<Dense16>(n, index, first, seed + 1);
            }
        }
    }
    assert!(compared >= 200, "{compared} comparisons");
}
