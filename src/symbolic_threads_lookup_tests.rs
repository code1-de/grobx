//! symbolic-threads, sub-item 1, the crate's test code: the table's lookups that store nothing
//! against the lookups that store, and the searches of a wave against the loop's search
//! (`iterations/0186-symbolic-threads/plan.md`, _Test code_, the first sub-item's 1 to 3). The
//! oracle is a twin table on which the build on one thread's calls run: `Table::div`, `mul`, and
//! `row_products`, `Divisors::find`, `Signatures::reducer`, and `Sig::mul`. The tables, bases, and
//! queries are drawn as `build_tests.rs` draws them. The sub-item makes `matrix::FORMED`
//! `pub(crate)` for test 3. Test 4 checks the records' cells, which threads write at once.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::collections::HashSet;

use crate::budget::Budget;
use crate::build_tests::{SIZES, draw, lead, poly, queries};
use crate::divisors::Divisors;
use crate::field::Gf31;
use crate::id::{MonoId, RowSource};
use crate::matrix::FORMED;
use crate::module::Rank1;
use crate::monomial::{Dense8, Dense16, Dense32, Format, Overflow};
use crate::order::Grevlex;
use crate::poly::Basis;
use crate::shared_tests::{below, exponents, grevlex, multipliers, rng, table};
use crate::sig::{Sig, Signatures};
use crate::table::{Limit, Lookup, LookupSink, Table, search_units};
use crate::waves::{self, Found, PlainSearch, Search, SigFound, SigSearch, owner};

/// One call of `row_lookups` or `kept_lookups` on a sink, by the term's index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    Held(usize, MonoId),
    Pending(usize, MonoId, u64),
    Missed(usize, u64),
}

/// A sink that records its calls in order.
struct Recorder {
    calls: Vec<Call>,
}

impl Recorder {
    fn new() -> Recorder {
        Recorder { calls: Vec::new() }
    }
}

impl LookupSink for Recorder {
    fn held(&mut self, k: usize, column: MonoId) {
        self.calls.push(Call::Held(k, column));
    }

    fn pending(&mut self, k: usize, id: MonoId, hash: u64) {
        self.calls.push(Call::Pending(k, id, hash));
    }

    fn missed(&mut self, k: usize, hash: u64) {
        self.calls.push(Call::Missed(k, hash));
    }
}

/// Exponents a + b, variable by variable.
fn sum(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// What `Table::div(x, d)` gives on `b`, which holds what the table that looks it up holds: its id
/// where `b` held it, else its hash and degree. `b` then holds the quotient.
fn quotient_on<M: Format>(b: &mut Table<M>, x: MonoId, d: MonoId) -> (MonoId, Lookup) {
    let before = b.len();
    let q = b.div(x, d, &mut Budget::unbounded()).unwrap();
    let want = if q.index() < before {
        Lookup::Found(q)
    } else {
        Lookup::Absent {
            hash: b.hash(q),
            degree: b.degree(q),
        }
    };
    (q, want)
}

/// Test 1 on one format, symbolic-threads.5 and .10: twin tables of n variables, 200 quotients
/// x / d drawn, the quotient interned on both twins in half of them and in the other half drawn
/// again, up to 16 times, while the twins hold it, as on one variable they hold every quotient
/// after a few draws: `find_quotient` gives `div`'s
/// id where `div` finds it and `Absent` with its hash and degree where `div` stores it;
/// `form_quotient_into` gives the quotient's words, degree, and hash; `find_words` finds x by its
/// words and misses the quotient where the table lacks it; and no lookup stores a monomial.
fn lookups_store_nothing_in<M: Format>(n: usize, seed: u64) {
    let case = format!("{words} words on {n} variables", words = M::new(n).words());
    let (mut a, mut b) = (
        table::<M>(n, multipliers("drawn", n, seed)),
        table::<M>(n, multipliers("drawn", n, seed)),
    );
    let mut r = rng(seed ^ 0x0186);
    let cap = M::MAX_DEGREE / 2;
    let top = (cap / n as u32).clamp(1, 20);
    let (mut found, mut absent) = (0, 0);
    // The exponents the twins hold.
    let mut held: HashSet<Vec<u32>> = HashSet::new();
    for k in 0..200 {
        let (mut c, d) = (draw(&mut r, n, top, cap / 2), draw(&mut r, n, top, cap / 2));
        if k % 2 == 1 {
            for _ in 0..16 {
                if !held.contains(&c) {
                    break;
                }
                c = draw(&mut r, n, top, cap / 2);
            }
        }
        let x = sum(&c, &d);
        let both = |t: &mut Table<M>, e: &[u32]| t.intern(e, &mut Budget::unbounded()).unwrap();
        if k % 2 == 0 {
            assert_eq!(both(&mut a, &c), both(&mut b, &c), "{case}");
        }
        let (xa, da) = (both(&mut a, &x), both(&mut a, &d));
        assert_eq!((both(&mut b, &x), both(&mut b, &d)), (xa, da), "{case}");
        let len = a.len();
        let got = a.find_quotient(xa, da);
        let mut out = vec![M::Word::default(); M::new(n).words()];
        let formed = a.form_quotient_into(xa, da, &mut out);
        let (fw, fd, fh) = (formed.words.to_vec(), formed.degree, formed.hash);
        assert_eq!(
            a.find_words(b.monomial(xa), b.hash(xa)),
            Some(xa),
            "{case}: x"
        );
        let (q, want) = quotient_on(&mut b, xa, da);
        assert_eq!(got, want, "{case}, quotient {k}");
        assert_eq!(
            (fw.as_slice(), fd, fh),
            (b.monomial(q), b.degree(q), b.hash(q)),
            "{case}, quotient {k}: the formed factor"
        );
        match want {
            Lookup::Found(_) => found += 1,
            Lookup::Absent { .. } => {
                assert_eq!(a.find_words(&fw, fh), None, "{case}: an absent quotient");
                absent += 1;
            }
        }
        assert_eq!(
            a.len(),
            len,
            "{case}, quotient {k}: the lookups stored nothing"
        );
        assert_eq!(
            a.div(xa, da, &mut Budget::unbounded()),
            Ok(q),
            "{case}: the twins store alike"
        );
        held.extend([c, x, d]);
    }
    assert!(
        found > 0 && absent > 0,
        "{case}: {found} found, {absent} absent"
    );
}

#[test]
fn lookups_store_nothing() {
    for n in [1, 3, 8, 9, 24, 40, 72] {
        lookups_store_nothing_in::<Dense8>(n, 0x0186_0001 ^ n as u64);
    }
    for n in [1, 4, 5, 20, 36] {
        lookups_store_nothing_in::<Dense16>(n, 0x0186_0002 ^ n as u64);
    }
    for n in [1, 2, 3, 10, 18] {
        lookups_store_nothing_in::<Dense32>(n, 0x0186_0003 ^ n as u64);
    }
}

/// The calls `row_lookups` makes for t·u over `monomials` where the twin `b` holds what the table
/// that looks them up held as the row started, `start` monomials, and `a`, that table, holds the
/// round's stamps and columns: per term, `Held` with the column where the product bore `round` on
/// `a`, `Pending` with its id and hash where it was among the `start`, `Missed` with its hash
/// where it was not. `b` then holds every product.
fn expected<M: Format>(
    a: &Table<M>,
    b: &mut Table<M>,
    t: MonoId,
    monomials: &[MonoId],
    round: u32,
    start: usize,
) -> Vec<Call> {
    let mut want = Vec::new();
    for (k, &u) in monomials.iter().enumerate() {
        let p = b.mul(t, u, &mut Budget::unbounded()).unwrap();
        want.push(if p.index() >= start {
            Call::Missed(k, b.hash(p))
        } else if a.stamp(p) == round {
            Call::Held(k, a.column(p))
        } else {
            Call::Pending(k, p, a.hash(p))
        });
    }
    want
}

/// Enters the products of t over `monomials` into round `round` on `t1`, which stores those it
/// lacks, as `Table::enter` enters them, every product's local column the count before it.
fn enter_row<M: Format>(
    t1: &mut Table<M>,
    t: MonoId,
    monomials: &[MonoId],
    round: u32,
    n: &mut usize,
) {
    for &u in monomials {
        let p = t1.mul(t, u, &mut Budget::unbounded()).unwrap();
        if t1.stamp(p) != round {
            t1.set_stamp(p, round);
            t1.set_column(p, MonoId::at(*n));
            *n += 1;
        }
    }
}

/// Test 2 on one format, symbolic-threads.5, .7, .10, and .23: twin tables, the unit monomial and
/// 600 drawn monomials interned on both, then 150 rows of 1 to 40 of them and a multiplier, a third
/// of the rows starting a round of their own; every fifth row repeats the row before's multiplier
/// and every other of its monomials in its round, as on many variables two drawn rows' products
/// seldom meet. Each row's `row_lookups` on one twin, the multiplier
/// read from the table, the unit monomial among them, formed from a quotient the table holds, or
/// formed from one it lacks, makes the calls
/// the products on the other twin give (`expected`), and stores nothing; then both twins store and
/// enter the row's products, so that later rows find some of them in the round. `kept_lookups` of
/// drawn ids makes `Held` and `Pending` calls alike.
fn row_lookups_in<M: Format>(n: usize, seed: u64) {
    let case = format!("{words} words on {n} variables", words = M::new(n).words());
    let (mut a, mut b) = (
        table::<M>(n, multipliers("drawn", n, seed)),
        table::<M>(n, multipliers("drawn", n, seed)),
    );
    let mut r = rng(seed ^ 0x0018_610c);
    let cap = M::MAX_DEGREE / 4;
    let top = (cap / n as u32).clamp(1, 20);
    // The unit monomial, every sixth row's multiplier, whose products need no lookup.
    let unit = a.intern(&vec![0; n], &mut Budget::unbounded()).unwrap();
    assert_eq!(
        b.intern(&vec![0; n], &mut Budget::unbounded()),
        Ok(unit),
        "{case}"
    );
    let mut ids = vec![unit];
    for _ in 0..600 {
        let e = draw(&mut r, n, top, cap);
        let x = a.intern(&e, &mut Budget::unbounded()).unwrap();
        assert_eq!(b.intern(&e, &mut Budget::unbounded()), Ok(x), "{case}");
        if !ids.contains(&x) {
            ids.push(x);
        }
    }
    let (mut round, mut entered) = (1, 0);
    let (mut held, mut pending, mut missed) = (0, 0, 0);
    // The row before's multiplier and monomials.
    let mut last: Option<(MonoId, Vec<MonoId>)> = None;
    for row in 0..150 {
        let repeated = last.as_ref().filter(|_| row % 5 == 4);
        if repeated.is_none() && below(&mut r, 3) == 0 {
            round += 1;
            entered = 0;
        }
        let len = 1 + below(&mut r, 40) as usize;
        let mut ms: Vec<MonoId> = repeated.map_or_else(Vec::new, |(_, before)| {
            before.iter().copied().step_by(2).collect()
        });
        while ms.len() < len.min(ids.len()) {
            let u = ids[below(&mut r, ids.len() as u64) as usize];
            if !ms.contains(&u) {
                ms.push(u);
            }
        }
        let name = format!("{case}, row {row} in round {round}");
        let mut out = vec![M::Word::default(); M::new(n).words()];
        let mut sink = Recorder::new();
        // The multiplier, and the monomials the table held as its lookups started.
        let (t, start) = match (repeated, row % 3) {
            (Some(&(t, _)), _) => {
                let start = a.len();
                // SAFETY: t and every u are ids of the table.
                unsafe { a.row_lookups(&a.factor(t), &ms, round, &mut sink) }.unwrap();
                (t, start)
            }
            (None, 0) => {
                let t = if row % 6 == 0 {
                    unit
                } else {
                    ids[below(&mut r, ids.len() as u64) as usize]
                };
                let start = a.len();
                // SAFETY: t and every u are ids of the table.
                unsafe { a.row_lookups(&a.factor(t), &ms, round, &mut sink) }.unwrap();
                (t, start)
            }
            (None, kind) => {
                // x = q·d; the quotient q interned before where `kind` is 1, not where it is 2.
                let (qe, de) = (draw(&mut r, n, top, cap / 2), draw(&mut r, n, top, cap / 2));
                let both =
                    |t: &mut Table<M>, e: &[u32]| t.intern(e, &mut Budget::unbounded()).unwrap();
                if kind == 1 {
                    assert_eq!(both(&mut a, &qe), both(&mut b, &qe), "{name}");
                }
                let (x, d) = (both(&mut a, &sum(&qe, &de)), both(&mut a, &de));
                assert_eq!(
                    (both(&mut b, &sum(&qe, &de)), both(&mut b, &de)),
                    (x, d),
                    "{name}"
                );
                let start = a.len();
                let factor = a.form_quotient_into(x, d, &mut out);
                // SAFETY: every u is an id of the table.
                unsafe { a.row_lookups(&factor, &ms, round, &mut sink) }.unwrap();
                assert_eq!(a.len(), start, "{name}: the lookups stored nothing");
                let q = b.div(x, d, &mut Budget::unbounded()).unwrap();
                assert_eq!(a.div(x, d, &mut Budget::unbounded()), Ok(q), "{name}");
                (q, start)
            }
        };
        let want = expected(&a, &mut b, t, &ms, round, start);
        assert_eq!(sink.calls, want, "{name}");
        for call in &sink.calls {
            match call {
                Call::Held(..) => held += 1,
                Call::Pending(..) => pending += 1,
                Call::Missed(..) => missed += 1,
            }
        }
        let mut n_a = entered;
        enter_row(&mut a, t, &ms, round, &mut n_a);
        enter_row(&mut b, t, &ms, round, &mut entered);
        assert_eq!(n_a, entered, "{name}");
        let kept: Vec<MonoId> = (0..8)
            .map(|_| ids[below(&mut r, ids.len() as u64) as usize])
            .collect();
        let mut sink = Recorder::new();
        a.kept_lookups(kept.iter().copied(), round, &mut sink);
        let want: Vec<Call> = kept
            .iter()
            .enumerate()
            .map(|(k, &id)| {
                if a.stamp(id) == round {
                    Call::Held(k, a.column(id))
                } else {
                    Call::Pending(k, id, a.hash(id))
                }
            })
            .collect();
        assert_eq!(sink.calls, want, "{name}: the kept lookups");
        last = Some((t, ms));
    }
    assert!(
        held > 0 && pending > 0 && missed > 0,
        "{case}: {held}, {pending}, {missed}"
    );
    for id in (0..a.len()).map(MonoId::at) {
        assert_eq!(
            a.monomial(id),
            b.monomial(id),
            "{case}: id {id} names one monomial"
        );
    }
}

/// The row of `build_tests::at_the_bound` whose third product passes the degree bound:
/// `row_lookups` returns Overflow there, the sink holding the calls of the first two terms.
fn lookups_at_the_bound<M: Format>(n: usize) {
    let max = M::MAX_DEGREE;
    let case = format!("{words} words on {n} variables", words = M::new(n).words());
    let mut a = table::<M>(n, multipliers("drawn", n, 3));
    let unit = |i: usize, e: u32| {
        let mut v = vec![0u32; n];
        v[i] = e;
        v
    };
    let mut two = vec![0u32; n];
    two[0] = 2;
    if n >= 2 {
        two[1] = 1;
    }
    let ids: Vec<MonoId> = [
        unit(n - 1, max - 3),
        unit(0, 3),
        two,
        unit(0, 4),
        unit(0, 1),
    ]
    .iter()
    .map(|e| a.intern(e, &mut Budget::unbounded()).unwrap())
    .collect();
    let mut sink = Recorder::new();
    // SAFETY: every id is one `intern` returned.
    let got = unsafe { a.row_lookups(&a.factor(ids[0]), &ids[1..], 1, &mut sink) };
    assert_eq!(got, Err(Overflow), "{case}");
    assert_eq!(sink.calls.len(), 2, "{case}: the first two terms' calls");
}

#[test]
fn row_lookups_against_row_products() {
    for n in [1, 8, 9, 24, 72] {
        row_lookups_in::<Dense8>(n, 0x0186_0011 ^ n as u64);
        lookups_at_the_bound::<Dense8>(n);
    }
    for n in [1, 4, 5, 20, 36] {
        row_lookups_in::<Dense16>(n, 0x0186_0012 ^ n as u64);
        lookups_at_the_bound::<Dense16>(n);
    }
    for n in [1, 2, 3, 10, 18] {
        row_lookups_in::<Dense32>(n, 0x0186_0013 ^ n as u64);
        lookups_at_the_bound::<Dense32>(n);
    }
    let mut r = rng(0x0186_0014);
    for t in 1..=64 {
        assert_eq!(owner(0, t), 0, "{t} owners");
        assert_eq!(owner(u64::MAX, t), t - 1, "{t} owners");
        for _ in 0..100 {
            let h = below(&mut r, u64::MAX);
            let o = owner(h, t);
            assert!(o < t, "{t} owners: {h} owned by {o}");
            assert_eq!(
                o,
                ((u128::from(h) * t as u128) >> 64) as usize,
                "{t} owners, {h}"
            );
        }
    }
}

/// Twin tables and bases of `count` elements on n variables, drawn as `build_tests::reducer_agrees`
/// draws them: each element a polynomial of 1 to 3 terms whose lead `lead` draws, with a signature
/// of drawn monomial and index, a quarter of them of a degree 0 to 3 below the format's bound.
fn twins<M: Format>(
    n: usize,
    count: usize,
    seed: u64,
) -> [(Table<M>, Basis<Gf31, Rank1>, Signatures); 2] {
    let field = Gf31::new(65521).unwrap();
    std::array::from_fn(|_| {
        let mut r = rng(seed);
        let mut t: Table<M> = Table::new(M::new(n), &mut rng(seed ^ 0x5157));
        let mut basis: Basis<Gf31, Rank1> = Basis::new();
        let mut sigs = Signatures::new(2);
        for _ in 0..count {
            let l = lead(&mut r, n);
            let terms = 1 + below(&mut r, 3) as usize;
            let g = poly(&mut r, &mut t, &field, &l, terms);
            let mut s = lead(&mut r, n);
            if below(&mut r, 4) == 0 {
                // A signature of degree 0 to 3 below the bound, whose products pass it.
                let slack = below(&mut r, 4) as u32;
                s[0] += M::MAX_DEGREE - s.iter().sum::<u32>() - slack;
            }
            let sig = Sig {
                monomial: t.intern(&s, &mut Budget::unbounded()).unwrap(),
                index: below(&mut r, 2) as u32,
            };
            basis.push(g, false).unwrap();
            sigs.push(&t, &Grevlex, &basis, sig, &mut Budget::unbounded())
                .unwrap();
        }
        (t, basis, sigs)
    })
}

/// Test 3 on one format, symbolic-threads.6 and .11: for each query monomial of `build_tests`'s
/// queries, the plain run's and the signature run's `find` on one twin against the loop on the
/// other: the same reducer and units, the multiplier's id where the table held it and its hash and
/// degree where it did not, and in the signature run the signature product's id or absence,
/// whether it lies below the largest, or its overflow; then `waves::apply` on the first twin stores
/// what the loop stored, so that the twins hold the same monomials id by id, and returns the
/// loop's row, or none where the loop rejects the reducer. The signature products past the format's
/// degree. Each search searches the monomials its run searches: the plain run those its closure
/// holds, the signature run every one. The largest reductant signature is the median of the
/// queries' signature products, as one fixed signature left every product below it in a case.
fn searches_in<M: Format>(n: usize, seed: u64) -> u32 {
    let mut overflows = 0;
    for count in SIZES {
        let case = format!(
            "{words} words on {n} variables, {count} elements",
            words = M::new(n).words()
        );
        let [(mut a, basis, sigs), (mut b, basis_b, sigs_b)] =
            twins::<M>(n, count, seed ^ count as u64);
        let divisors = Divisors::new(&a, &basis, &mut Budget::unbounded()).unwrap();
        let divisors_b = Divisors::new(&b, &basis_b, &mut Budget::unbounded()).unwrap();
        let mut r = rng(seed ^ 0x0018_65ea);
        let qs = queries(&mut r, n);
        let both = |a: &mut Table<M>, b: &mut Table<M>, e: &[u32]| {
            let m = a.intern(e, &mut Budget::unbounded()).unwrap();
            assert_eq!(b.intern(e, &mut Budget::unbounded()), Ok(m), "{case}");
            m
        };
        // The largest reductant signature: the median of the queries' signature products within
        // the format, at index 1, so that some lie below it and some at or above it.
        let mut products: Vec<Vec<i64>> = Vec::new();
        for q in &qs {
            let u = both(&mut a, &mut b, q);
            if let (Some(g), _) = sigs_b.reducer(&b, u) {
                let (s, l) = (
                    exponents(&b, sigs_b.sig(g).monomial),
                    exponents(&b, basis_b.lead(g)),
                );
                let p: Vec<i64> = (0..n)
                    .map(|i| i64::from(s[i]) + i64::from(q[i]) - i64::from(l[i]))
                    .collect();
                if p.iter().sum::<i64>() <= i64::from(M::MAX_DEGREE) {
                    products.push(p);
                }
            }
        }
        products.sort_by(|x, y| grevlex(x, y));
        let median = products.get(products.len() / 2).map_or(vec![3; n], |p| {
            p.iter().map(|&e| u32::try_from(e).unwrap()).collect()
        });
        let largest = Sig {
            monomial: both(&mut a, &mut b, &median),
            index: 1,
        };
        let plain = PlainSearch::new(&divisors, |_| true);
        let refusing = PlainSearch::new(&divisors, |m: MonoId| !m.index().is_multiple_of(3));
        let signature = SigSearch::new(&sigs, largest, &Grevlex);
        let mut scratch = Vec::new();
        let (mut below_n, mut above_n, mut overflow_n) = (0, 0, 0);
        for q in qs {
            let u = a.intern(&q, &mut Budget::unbounded()).unwrap();
            assert_eq!(b.intern(&q, &mut Budget::unbounded()), Ok(u), "{case}");
            let name = format!("{case}: {q:?}");
            assert_eq!(
                [
                    Search::<Gf31, M, Rank1>::searched(&plain, u),
                    Search::<Gf31, M, Rank1>::searched(&refusing, u),
                    Search::<Gf31, M, Rank1>::searched(&signature, u),
                ],
                [true, !u.index().is_multiple_of(3), true],
                "{name}: searched"
            );
            // The plain run.
            let found: Found = plain.find(&a, &basis, u, &mut scratch);
            let (g, units) = divisors_b.find(&b, u);
            assert_eq!(
                (found.hit.map(|h| h.element), found.units),
                (g, units),
                "{name}: plain"
            );
            let row = waves::apply(&mut a, &basis, &found, &mut Budget::unbounded()).unwrap();
            match g {
                Some(g) => {
                    let (t, want) = quotient_on(&mut b, u, basis_b.lead(g));
                    assert_eq!(
                        found.hit.map(|h| (h.multiplier, h.sig)),
                        Some((want, SigFound::Plain)),
                        "{name}: plain multiplier"
                    );
                    assert_eq!(
                        row,
                        Some((
                            RowSource {
                                element: g,
                                multiplier: t
                            },
                            None
                        )),
                        "{name}: plain row"
                    );
                }
                None => assert_eq!(row, None, "{name}: plain, no reducer"),
            }
            assert_eq!(a.len(), b.len(), "{name}: plain, the twins store alike");
            // The signature run.
            let found = signature.find(&a, &basis, u, &mut scratch);
            let (g, tested) = sigs_b.reducer(&b, u);
            let want_units = search_units(sigs_b.len(), tested) + g.map_or(0, |_| FORMED);
            assert_eq!(
                (found.hit.map(|h| h.element), found.units),
                (g, want_units),
                "{name}: signature"
            );
            let row = waves::apply(&mut a, &basis, &found, &mut Budget::unbounded()).unwrap();
            let Some(g) = g else {
                assert_eq!(row, None, "{name}: signature, no reducer");
                continue;
            };
            let (t, want) = quotient_on(&mut b, u, basis_b.lead(g));
            let hit = found.hit.unwrap();
            assert_eq!(hit.multiplier, want, "{name}: signature multiplier");
            let sig = sigs_b.sig(g);
            let before = b.len();
            match sig.mul(t, &mut b, &mut Budget::unbounded()) {
                Ok(s) => {
                    let lookup = if s.monomial.index() < before {
                        Lookup::Found(s.monomial)
                    } else {
                        Lookup::Absent {
                            hash: b.hash(s.monomial),
                            degree: b.degree(s.monomial),
                        }
                    };
                    if s.cmp(largest, &b, &Grevlex).is_lt() {
                        assert_eq!(hit.sig, SigFound::Below(sig, lookup), "{name}");
                        assert_eq!(
                            row,
                            Some((
                                RowSource {
                                    element: g,
                                    multiplier: t
                                },
                                Some(s)
                            )),
                            "{name}: signature row"
                        );
                        below_n += 1;
                    } else {
                        assert_eq!(hit.sig, SigFound::Above(sig, lookup), "{name}");
                        assert_eq!(row, None, "{name}: rejected");
                        above_n += 1;
                    }
                }
                Err(Limit::Overflow) => {
                    assert_eq!(hit.sig, SigFound::Overflow, "{name}");
                    assert_eq!(row, None, "{name}: past the format");
                    overflow_n += 1;
                }
                Err(e) => panic!("{name}: {e:?}"),
            }
            assert_eq!(a.len(), b.len(), "{name}: signature, the twins store alike");
        }
        for id in (0..a.len()).map(MonoId::at) {
            assert_eq!(
                a.monomial(id),
                b.monomial(id),
                "{case}: id {id} names one monomial"
            );
        }
        if count >= 16 {
            assert!(
                below_n > 0 && above_n > 0,
                "{case}: {below_n} below, {above_n} above"
            );
        }
        overflows += overflow_n;
    }
    overflows
}

#[test]
fn searches_decide_as_the_loop() {
    // Dense8: one word on 3 and 8 variables, two on 9; lanes of 8 bits, whose bound the
    // signatures near it pass.
    let overflows = searches_in::<Dense8>(3, 0x0186_0021) + searches_in::<Dense8>(9, 0x0186_0022);
    assert!(
        overflows > 0,
        "no signature product past the bound of lanes of 8 bits"
    );
    searches_in::<Dense16>(9, 0x0186_0023);
}

/// Test 4: the records' cells (`Table::seen_cells`) read and write the stamps and the column slots
/// the table's accessors read, from four threads at once, each the owner of every fourth id.
#[test]
fn seen_cells_read_and_write_the_records() {
    let mut t = table::<Dense16>(3, multipliers("drawn", 3, 0x0186_0031));
    let ids: Vec<MonoId> = (0..200)
        .map(|i| t.intern(&[i, 0, 1], &mut Budget::unbounded()).unwrap())
        .collect();
    let owners = 4;
    {
        let cells = t.seen_cells();
        std::thread::scope(|s| {
            for part in 0..owners {
                let (cells, ids) = (&cells, &ids);
                s.spawn(move || {
                    for (k, &id) in ids.iter().enumerate().skip(part).step_by(owners) {
                        // SAFETY: each id is an id of the table, and its record this
                        // thread's alone.
                        unsafe {
                            assert_eq!(cells.get(id), (0, MonoId::NONE), "id {id}");
                            cells.set(id, 5 + part as u32, MonoId::at(k));
                            assert_eq!(cells.get(id), (5 + part as u32, MonoId::at(k)), "id {id}");
                        }
                    }
                });
            }
        });
    }
    for (k, &id) in ids.iter().enumerate() {
        assert_eq!(
            (t.stamp(id), t.column(id)),
            (5 + (k % owners) as u32, MonoId::at(k)),
            "id {id}"
        );
    }
}
