//! symbolic-eight-threads, sub-item 1, the crate's test code: a table's stores over several
//! threads make the table that interning the same monomials in turn makes, id by id, with the same
//! slot count and the same units, and a store that returns a limit leaves the table as it was;
//! `waves::ranks` gives each key its rank in the union of the lists
//! (`iterations/0202-symbolic-eight-threads/plan.md`, _Test code_, sub-item 1's 1 to 3); and
//! stores dropped unsealed leave the table its old monomials (test 4, of the implementer's
//! symbolic-eight-threads.12). The oracle is a twin table that interns the monomials in turn, and
//! a sort of the keys. The monomials are drawn, of no system of the instance corpus
//! (`WORKFLOW.md`, step 5).

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::collections::HashSet;
use std::thread;

use rand_core::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::budget::Budget;
use crate::id::MonoId;
use crate::lookup_tests::draw;
use crate::monomial::{Dense16, Format};
use crate::shared_tests::{below, budget, multipliers, passed_after, rng, table};
use crate::table::{Limit, Table};
use crate::waves::ranks;

/// The threads a test's stores run over.
const THREADS: [usize; 4] = [1, 2, 3, 8];

/// The monomials a twin pair holds before the stores and the monomials the stores add: none, a
/// few, up to the slot array's first load, past it, and past several doublings from the 2^10
/// slots a table starts with (`table::SLOTS`).
const SIZES: [(usize, usize); 7] = [
    (0, 0),
    (0, 1),
    (3, 5),
    (100, 412),
    (100, 413),
    (511, 2),
    (700, 5000),
];

/// `count` distinct monomials of `variables` variables of format `M`, drawn under `seed`, each sum
/// of two within the format's degree bound.
fn drawn<M: Format>(variables: usize, count: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut r = rng(seed);
    let cap = M::MAX_DEGREE / 2;
    let top = (cap / variables as u32).clamp(1, 40);
    let mut distinct = HashSet::new();
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let e = draw(&mut r, variables, top, cap);
        if distinct.insert(e.clone()) {
            out.push(e);
        }
    }
    out
}

/// Twin tables of `variables` variables, one hash multiplier set, each holding the first `old`
/// of `monomials` interned in turn: the oracle and the table the stores run on.
fn twins<M: Format>(
    variables: usize,
    seed: u64,
    monomials: &[Vec<u32>],
    old: usize,
) -> [Table<M>; 2] {
    [0, 1].map(|_| {
        let mut t = table::<M>(variables, multipliers("drawn", variables, seed));
        for e in &monomials[..old] {
            t.intern(e, &mut Budget::unbounded())
                .expect("a table of no bound");
        }
        t
    })
}

/// Asserts that the twins hold the same monomials id by id, with the same degree, hash, mask,
/// stamp, and column, that every monomial's lookup in `b` finds its id, and that the slot counts
/// agree.
fn same_twins<M: Format>(case: &str, a: &Table<M>, b: &Table<M>) {
    assert_eq!(a.len(), b.len(), "{case}: the monomials");
    assert_eq!(a.slot_count(), b.slot_count(), "{case}: the slots");
    for id in (0..a.len()).map(MonoId::at) {
        assert_eq!(a.monomial(id), b.monomial(id), "{case}: id {id}");
        assert_eq!(a.degree(id), b.degree(id), "{case}: the degree of {id}");
        assert_eq!(a.hash(id), b.hash(id), "{case}: the hash of {id}");
        assert_eq!(a.mask(id), b.mask(id), "{case}: the mask of {id}");
        assert_eq!(a.stamp(id), b.stamp(id), "{case}: the stamp of {id}");
        assert_eq!(a.column(id), b.column(id), "{case}: the column of {id}");
        assert_eq!(
            b.find_words(b.monomial(id), b.hash(id)),
            Some(id),
            "{case}: the lookup of {id}"
        );
    }
}

/// Test 1 on format `M` over `variables` variables: for each size and thread count, one twin
/// interns the new monomials in turn, the other stores them over the threads, thread t the ks
/// congruent to t and an equal share of the old ids where the stores place them, and seals. The
/// new monomials' records read as their stores wrote them before the seal, the twins agree
/// (`same_twins`), as do the units each spent, and every product of two monomials the twins hold
/// takes the same id in both, which a table that keeps supports looks up by them.
fn stores_in<M: Format>(variables: usize) {
    for (seed, &(old, new)) in (1..).zip(SIZES.iter()) {
        let monomials = drawn::<M>(variables, old + new, seed);
        for threads in THREADS {
            let case = format!("{variables} variables, {old} old, {new} new, {threads} threads");
            let [mut a, mut b] = twins::<M>(variables, seed, &monomials, old);
            let (mut ua, mut ub) = (budget(), budget());
            let ids: Vec<MonoId> = monomials[old..]
                .iter()
                .map(|e| a.intern(e, &mut ua).expect("a budget of no bound"))
                .collect();
            assert!(
                ids.iter().enumerate().all(|(k, id)| id.index() == old + k),
                "{case}: the twin's ids"
            );
            {
                let stores = b.stores(new, &mut ub).expect("a budget of no bound");
                let placing = stores.placing();
                thread::scope(|s| {
                    for t in 0..threads {
                        let (stores, a, ids) = (&stores, &a, &ids);
                        s.spawn(move || {
                            if placing {
                                stores.place(old * t / threads..old * (t + 1) / threads);
                            }
                            for k in (t..new).step_by(threads) {
                                // SAFETY: k lies below the stores' count, and thread t alone
                                // stores it, once.
                                unsafe {
                                    stores.store(
                                        k,
                                        a.monomial(ids[k]),
                                        a.degree(ids[k]),
                                        a.hash(ids[k]),
                                    );
                                }
                            }
                        });
                    }
                });
                let cells = stores.seen_cells();
                for k in 0..new {
                    // SAFETY: id old + k was stored, and no thread touches its record now.
                    let record = unsafe { cells.get(MonoId::at(old + k)) };
                    assert_eq!(record, (0, MonoId::NONE), "{case}: the record of {k}");
                }
                // SAFETY: every k below the count was stored, and every old id placed where the
                // stores place them.
                unsafe { stores.seal() };
            }
            same_twins(&case, &a, &b);
            assert_eq!(ua.spent(), ub.spent(), "{case}: the units spent");
            let mut r = rng(seed ^ 0x5702);
            for _ in 0..(old + new).min(200) {
                let (x, y) = (
                    MonoId::at(below(&mut r, (old + new).max(1) as u64) as usize),
                    MonoId::at(below(&mut r, (old + new).max(1) as u64) as usize),
                );
                if old + new == 0 {
                    break;
                }
                let pa = a
                    .mul(x, y, &mut Budget::unbounded())
                    .expect("a product within the bound");
                let pb = b
                    .mul(x, y, &mut Budget::unbounded())
                    .expect("a product within the bound");
                assert_eq!(pa, pb, "{case}: the product of {x} and {y}");
            }
            same_twins(&case, &a, &b);
        }
    }
}

/// Test 1, symbolic-eight-threads.2, .5 to .7: the stores over 1, 2, 3, and 8 threads make the
/// table that interning in turn makes, over `Dense16` on 6 variables, two words, and on 40
/// variables, ten words, whose table keeps supports.
#[test]
fn stores_make_the_interned_table() {
    stores_in::<Dense16>(6);
    stores_in::<Dense16>(40);
}

/// Test 2, symbolic-eight-threads.5 and .6: stores whose last id would reach `u32::MAX`, and
/// stores of `usize::MAX` monomials, return `Limit::Size`; stores that would grow the slot array
/// under a budget whose deadline passed return `Limit::Stop`. Each leaves the table as it was:
/// its monomials, its slot count, and every lookup. Stores of none leave it so too.
#[test]
fn stores_past_a_limit_leave_the_table() {
    let monomials = drawn::<Dense16>(6, 600, 7);
    for old in [0, 3, 511, 600] {
        let case = format!("{old} old");
        let [a, mut b] = twins::<Dense16>(6, 7, &monomials, old);
        let past = (u32::MAX as usize) - old + 1;
        for n in [past, usize::MAX] {
            let got = b.stores(n, &mut budget()).map(|_| ());
            assert_eq!(got, Err(Limit::Size), "{case}, {n} new");
            same_twins(&format!("{case}, {n} new"), &a, &b);
        }
        let grow = (b.slot_count() / 2 + 1).saturating_sub(old).max(1);
        let got = b.stores(grow, &mut passed_after(1)).map(|_| ());
        assert!(
            matches!(got, Err(Limit::Stop(_))),
            "{case}: {got:?} past the deadline"
        );
        same_twins(&format!("{case}, a stop"), &a, &b);
        {
            let stores = b.stores(0, &mut budget()).expect("no stores");
            // SAFETY: there is no k to store, and no old id to place for none.
            unsafe { stores.seal() };
        }
        same_twins(&format!("{case}, none"), &a, &b);
    }
}

/// Test 4, symbolic-eight-threads.12, the implementer's: stores dropped unsealed, with half their
/// monomials stored and, where the slot array grew, half the old ids placed, leave the table its
/// old monomials, each found by its lookup; the new monomials interned after take the ids the
/// twin gives them, and the twins then agree (`same_twins`).
#[test]
fn stores_dropped_unsealed_leave_the_old_monomials() {
    let monomials = drawn::<Dense16>(6, 1200, 11);
    for (old, new) in [(0, 0), (0, 1), (3, 5), (100, 413), (511, 2), (700, 500)] {
        let case = format!("{old} old, {new} new");
        let [mut a, mut b] = twins::<Dense16>(6, 11, &monomials, old);
        let ids: Vec<MonoId> = monomials[old..old + new]
            .iter()
            .map(|e| a.intern(e, &mut budget()).expect("a budget of no bound"))
            .collect();
        {
            let stores = b.stores(new, &mut budget()).expect("a budget of no bound");
            stores.place(0..old / 2);
            for (k, &id) in ids.iter().enumerate().take(new / 2) {
                // SAFETY: k lies below the stores' count, and this thread stores it once.
                unsafe { stores.store(k, a.monomial(id), a.degree(id), a.hash(id)) };
            }
        }
        assert_eq!(b.len(), old, "{case}: the monomials");
        for id in (0..old).map(MonoId::at) {
            assert_eq!(b.monomial(id), a.monomial(id), "{case}: id {id}");
            assert_eq!(
                b.find_words(b.monomial(id), b.hash(id)),
                Some(id),
                "{case}: the lookup of {id}"
            );
        }
        for (e, &id) in monomials[old..old + new].iter().zip(&ids) {
            let got = b.intern(e, &mut budget());
            assert_eq!(got, Ok(id), "{case}: the new monomial {id}");
        }
        same_twins(&case, &a, &b);
    }
}

/// The ranks `ranks` gives list i's keys among `lists`, the others in their order.
fn ranked(lists: &[Vec<u64>], i: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let others = lists
        .iter()
        .enumerate()
        .filter(|&(j, _)| j != i)
        .map(|(_, l)| &l[..]);
    ranks(&lists[i], others, &mut out);
    out
}

/// Test 3, symbolic-eight-threads.3 and .8: random disjoint increasing key lists, 1 to 64 of
/// them, empty ones among them: each key's rank is its index in the sorted union.
#[test]
fn ranks_in_the_union() {
    let mut r: Xoshiro256PlusPlus = rng(0x3202);
    for lists_count in [1, 2, 3, 7, 8, 64] {
        for keys in [0, 1, 5, 100, 3000] {
            let mut picked = HashSet::new();
            while picked.len() < keys {
                picked.insert(r.next_u64() >> 1);
            }
            let mut lists = vec![Vec::new(); lists_count];
            for &k in &picked {
                // A third of the keys go to list 0, so that the lists differ in length.
                let i = if below(&mut r, 3) == 0 {
                    0
                } else {
                    below(&mut r, lists_count as u64) as usize
                };
                lists[i].push(k);
            }
            for l in &mut lists {
                l.sort_unstable();
            }
            let mut union: Vec<u64> = picked.into_iter().collect();
            union.sort_unstable();
            for i in 0..lists_count {
                let got = ranked(&lists, i);
                let want: Vec<u32> = lists[i]
                    .iter()
                    .map(|k| union.binary_search(k).expect("a key of the union") as u32)
                    .collect();
                assert_eq!(got, want, "{lists_count} lists, {keys} keys, list {i}");
            }
        }
    }
}
