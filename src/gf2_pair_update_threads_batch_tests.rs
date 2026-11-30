//! gf2-pair-update-threads, the second sub-item's test code: an enter's updates as a batch,
//! `pairs::update_all`, leave the pair set, the basis, and `G_min` as the sequential updates leave
//! them, spend the same units on every thread count, and stop where the budget stops
//! (`iterations/0194-gf2-pair-update-threads/plan.md`, _Test code_, sub-item 2, 3 to 5). The
//! oracle is `pairs::update`, one element at a time, from the same history over the same table.
//! The leads are drawn (`divisibility_tests::random_lanes`), of no family of the instance corpus
//! (`WORKFLOW.md`, step 5), each enter in milliseconds.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use rand_xoshiro::Xoshiro256PlusPlus;

use crate::Stop;
use crate::budget::Budget;
use crate::crew::Crew;
use crate::divisibility_tests::{degree, monomial, random_lanes};
use crate::field::Gf31;
use crate::halt::Halt;
use crate::id::{ElementId, MonoId};
use crate::module::Rank1;
use crate::monomial::{Dense8, Dense16, Format};
use crate::order::Grevlex;
use crate::pairs::{
    self, Batch, COLON_MASKS, COLONS_FIRST, ENTER_FORCED, HOLES, INDEX_FORCED, NewPairs, ONE_PAIR,
    PairSet, TOMBS,
};
use crate::poly::{Basis, Poly};
use crate::shared_tests::{below, passed_after, rng};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::table::Table;

/// One side of a twin run: a basis, its pair set, every element's sugar, and the update's buffers.
struct Side<M: Format> {
    basis: Basis<Gf31, Rank1>,
    pairs: PairSet<M::Word>,
    sugar: Vec<u32>,
    new: NewPairs<M::Word>,
}

impl<M: Format> Side<M> {
    fn new(words: usize) -> Side<M> {
        Side {
            basis: Basis::new(),
            pairs: PairSet::new(words),
            sugar: Vec::new(),
            new: NewPairs::new(),
        }
    }

    /// The leading monomials of every element, in the order entered.
    fn leads(&self) -> Vec<MonoId> {
        (0..self.basis.len())
            .map(|i| self.basis.lead(ElementId::at(i)))
            .collect()
    }
}

/// Two runs from one history over one table: `one` enters each element by `update`, `all` each
/// enter by `update_all`, its batch's buffers in `batch`.
struct Twin<M: Format> {
    table: Table<M>,
    field: Gf31,
    one: Side<M>,
    all: Side<M>,
    batch: Batch<M::Word>,
}

impl<M: Format> Twin<M> {
    /// A twin over n variables, its table's multipliers drawn from `seed`.
    fn new(n: usize, seed: u64, batch: Batch<M::Word>) -> Twin<M> {
        let table = Table::new(M::new(n), &mut rng(seed));
        let words = table.format().words();
        Twin {
            table,
            field: Gf31::new(65521).expect("a prime"),
            one: Side::new(words),
            all: Side::new(words),
            batch,
        }
    }

    /// `k` drawn leads on the table's variables, distinct, of the exponents and degrees
    /// `lead_bounds` allows, each with a sugar of its degree plus a drawn fall of 0 to 2, by
    /// increasing grevlex where `increasing` holds and decreasing elsewhere, as `pairs::entering`
    /// orders an enter over GF(2) and over the other fields.
    fn draw(
        &mut self,
        r: &mut Xoshiro256PlusPlus,
        k: usize,
        increasing: bool,
    ) -> Vec<(Vec<u32>, u32)> {
        let n = self.table.format().variables();
        let (top, most) = lead_bounds(n);
        let mut drawn: Vec<(MonoId, Vec<u32>)> = Vec::new();
        while drawn.len() < k {
            let lead = random_lanes(r, n, top, Some(most));
            if lead.iter().all(|&x| x == 0) {
                continue;
            }
            let id = self
                .table
                .intern(&lead, &mut Budget::unbounded())
                .expect("an interned lead");
            if drawn.iter().all(|(other, _)| *other != id) {
                drawn.push((id, lead));
            }
        }
        let table = &self.table;
        drawn.sort_by(|a, b| {
            let up = table.cmp(&Grevlex, a.0, b.0);
            if increasing { up } else { up.reverse() }
        });
        drawn
            .into_iter()
            .map(|(_, lead)| {
                let fall = [0, 0, 0, 1, 2][below(r, 5) as usize];
                let sugar = degree(&lead) + fall;
                (lead, sugar)
            })
            .collect()
    }

    /// Enters `leads`, each with its sugar, in their order, the pairs whose sugar is at most
    /// `covered` left out: one at a time by `update` on `one`, under a budget of no bound, and as
    /// one enter by `update_all` on `all`, under `budget` with `crew`. What `update_all` returned.
    fn enter(
        &mut self,
        leads: &[(Vec<u32>, u32)],
        covered: u32,
        crew: Option<&Crew>,
        budget: &mut Budget,
    ) -> Result<u64, Halt> {
        for (lead, sugar) in leads {
            let h = monomial(&mut self.table, &self.field, lead);
            self.one.sugar.push(*sugar);
            pairs::update(
                &self.table,
                &Grevlex,
                &mut self.one.basis,
                &mut self.one.pairs,
                &self.one.sugar,
                h,
                &mut self.one.new,
                covered,
                &mut Budget::unbounded(),
            )
            .expect("the sequential update under no bound");
        }
        let hs: Vec<Poly<Gf31, Rank1>> = leads
            .iter()
            .map(|(lead, _)| monomial(&mut self.table, &self.field, lead))
            .collect();
        self.all.sugar.extend(leads.iter().map(|&(_, s)| s));
        pairs::update_all(
            &self.table,
            &Grevlex,
            &mut self.all.basis,
            &mut self.all.pairs,
            &self.all.sugar,
            hs,
            &mut self.all.new,
            &mut self.batch,
            covered,
            crew,
            budget,
        )
    }

    /// Asserts that the two sides agree: the pair set's state place for place, the basis's leads
    /// and `G_min`, the arrays' live members and their masks, and the sugars.
    fn agree(&self, case: &str) {
        assert_eq!(
            self.all.pairs.state(),
            self.one.pairs.state(),
            "{case}: the pair set"
        );
        assert_eq!(self.all.leads(), self.one.leads(), "{case}: the leads");
        assert_eq!(self.all.basis.min(), self.one.basis.min(), "{case}: G_min");
        assert_eq!(
            self.all.new.min_arrays(),
            self.one.new.min_arrays(),
            "{case}: the arrays' members"
        );
        assert_eq!(self.all.sugar, self.one.sugar, "{case}: the sugars");
    }
}

/// The largest exponent and degree of a drawn lead on n variables: 3 and 6, and below 10
/// variables 6 and 12, as 4 variables hold 149 leads of exponents to 3 and degree to 6 and an enter
/// of `SIZES` takes 300 distinct leads.
fn lead_bounds(n: usize) -> (u32, u32) {
    if n < 10 { (6, 12) } else { (3, 6) }
}

/// The sizes of a run's ten enters: one element, a few, about `CHUNK`, past `BATCH_LEAST`, and 300.
const SIZES: [usize; 10] = [3, 1, 40, 17, 120, 64, 300, 2, 90, 65];

/// A twin run's settings: the variables, the seed, the threads, `None` for no crew, the chunk,
/// the sugar the pairs left out must pass, and the leads' order.
#[derive(Clone, Copy, Debug)]
struct Run {
    n: usize,
    seed: u64,
    threads: Option<usize>,
    chunk: usize,
    covered: u32,
    increasing: bool,
}

/// What a twin run found: the parts the helpers ran, and whether an enter closed the latch
/// `defers` within it.
#[derive(Default)]
struct Found {
    parts: u64,
    latched: bool,
}

/// A twin run of `run` in format M: `SIZES`' enters of drawn leads, each by `update` and by
/// `update_all` under a budget of no bound on `run.threads` with the call's crew, and after each
/// the two sides agree.
fn twin<M: Format>(run: Run, name: &str) -> Found {
    ENTER_FORCED.set(Some((1, run.chunk)));
    let mut t = Twin::<M>::new(run.n, run.seed, Batch::new());
    let mut r = rng(run.seed ^ 0x94d1);
    let mut budget = on_threads(run.threads.unwrap_or(1), false, None);
    let crew = run.threads.map(|_| budget.crew().expect("a crew"));
    let mut found = Found::default();
    for (k, &size) in SIZES.iter().enumerate() {
        let leads = t.draw(&mut r, size, run.increasing);
        let case = format!("{name}, {run:?}, enter {k} of {size}");
        let open = t.one.pairs.state().defers;
        found.parts += t
            .enter(&leads, run.covered, crew.as_deref(), &mut budget)
            .unwrap_or_else(|h| panic!("{case}: {h:?}"));
        t.agree(&case);
        found.latched |= open && !t.one.pairs.state().defers;
    }
    ENTER_FORCED.set(None);
    found
}

/// Test 3's runs over `n` in format M, by both orders, on 8 threads in chunks of 3.
fn both_orders<M: Format>(n: usize, seed: u64, name: &str) -> Found {
    let mut found = Found::default();
    for increasing in [true, false] {
        let run = Run {
            n,
            seed: seed + u64::from(increasing),
            threads: Some(8),
            chunk: 3,
            covered: 0,
            increasing,
        };
        let f = twin::<M>(run, name);
        found.parts += f.parts;
        found.latched |= f.latched;
    }
    found
}

/// A choice of the test profile by its name, and its setter: the choice made where the argument
/// holds, the default restored where it does not.
type Switch = (&'static str, fn(bool));

/// Test 3, gf2-pair-update-threads.1 to .10, .13, and .20: twin runs from one history, ten enters
/// of 1 to 300 drawn leads each, by increasing and by decreasing grevlex: over 4, 10, 40, 70, and
/// 140 variables in `Dense8` and `Dense16` on 8 threads; on 10 and 70 variables with no crew and
/// on 2, 3, and 64 threads; on 40 variables in chunks of 1 and 16; with `covered` 3; and with each
/// of `HOLES`, `TOMBS`, `ONE_PAIR`, and `COLON_MASKS` off, `COLONS_FIRST` forced each way, and
/// `INDEX_FORCED` each way on 10 and 70 variables. After each enter the pair set's state, the
/// basis's leads and `G_min`, the arrays' live members, and the sugars of the batch are those of
/// the sequential updates. Some helper ran a part, and some enter closed the latch `defers`.
#[test]
fn the_batch_is_the_sequential_updates() {
    let mut found = Found::default();
    let mut add = |f: Found| {
        found.parts += f.parts;
        found.latched |= f.latched;
    };
    for (k, n) in [4usize, 10, 40, 70, 140].into_iter().enumerate() {
        add(both_orders::<Dense8>(n, 0x94d0 + 4 * k as u64, "Dense8"));
        add(both_orders::<Dense16>(n, 0x94e0 + 4 * k as u64, "Dense16"));
    }
    for n in [10usize, 70] {
        for threads in [None, Some(2), Some(3), Some(64)] {
            for increasing in [true, false] {
                let run = Run {
                    n,
                    seed: 0x94f0 + n as u64,
                    threads,
                    chunk: 3,
                    covered: 0,
                    increasing,
                };
                add(twin::<Dense8>(run, "threads"));
            }
        }
        let run = Run {
            n,
            seed: 0x9500 + n as u64,
            threads: Some(8),
            chunk: 3,
            covered: 3,
            increasing: true,
        };
        add(twin::<Dense8>(run, "covered"));
    }
    for chunk in [1, 16] {
        let run = Run {
            n: 40,
            seed: 0x9510 + chunk as u64,
            threads: Some(8),
            chunk,
            covered: 0,
            increasing: false,
        };
        add(twin::<Dense16>(run, "chunks"));
    }
    let switches: [Switch; 7] = [
        ("HOLES off", |on| HOLES.set(!on)),
        ("TOMBS off", |on| TOMBS.set(!on)),
        ("ONE_PAIR off", |on| ONE_PAIR.set(!on)),
        ("COLON_MASKS off", |on| COLON_MASKS.set(!on)),
        ("COLONS_FIRST at every update", |on| {
            COLONS_FIRST.set(on.then_some(true));
        }),
        ("COLONS_FIRST at none", |on| {
            COLONS_FIRST.set(on.then_some(false));
        }),
        ("INDEX_FORCED flipped", |_| {}),
    ];
    for (s, &(name, set)) in switches.iter().enumerate() {
        for n in [10usize, 70] {
            if name == "INDEX_FORCED flipped" {
                INDEX_FORCED.set(Some(n <= 32));
            } else {
                set(true);
            }
            let run = Run {
                n,
                seed: 0x9520 + 2 * s as u64 + n as u64,
                threads: Some(8),
                chunk: 3,
                covered: 0,
                increasing: n <= 32,
            };
            add(twin::<Dense8>(run, name));
            set(false);
            INDEX_FORCED.set(None);
        }
    }
    assert!(found.parts > 0, "no helper ran a part");
    assert!(found.latched, "no enter closed the latch within it");
}

/// The parts a batch of `size` elements on `threads` hands its helpers in chunks of `chunk`, the
/// set indexing where `indexed`: a part per helper used and task, three tasks where the set
/// indexes and two where it does not.
fn parts(size: usize, threads: Option<usize>, chunk: usize, indexed: bool) -> u64 {
    let jobs = threads.map_or(1, |t| t.min(size.div_ceil(chunk)));
    let tasks = if indexed { 3 } else { 2 };
    ((jobs - 1) * tasks) as u64
}

/// Test 4, gf2-pair-update-threads.7 and .11: on 10 and 70 variables, where the set does not index
/// and where it does, a history of enters of 20 and 50 drawn leads and then an enter of 200, in
/// chunks of 16: the last enter's `update_all` spends the same units of the call's budget with no
/// crew and on 2, 3, 8, and 64 threads, every helper's counted units among them, and returns the
/// parts `parts` counts.
#[test]
fn the_units_of_a_batch() {
    for n in [10usize, 70] {
        let mut spent = Vec::new();
        for threads in [None, Some(2), Some(3), Some(8), Some(64)] {
            ENTER_FORCED.set(Some((1, 16)));
            let mut t = Twin::<Dense8>::new(n, 0x9540 + n as u64, Batch::new());
            let mut r = rng(0x9541 + n as u64);
            let mut budget = on_threads(threads.unwrap_or(1), false, None);
            let crew = threads.map(|_| budget.crew().expect("a crew"));
            for size in [20, 50] {
                let leads = t.draw(&mut r, size, n > 32);
                t.enter(&leads, 0, crew.as_deref(), &mut budget)
                    .expect("an enter under no bound");
            }
            let leads = t.draw(&mut r, 200, n > 32);
            let before = budget.spent();
            let got = t
                .enter(&leads, 0, crew.as_deref(), &mut budget)
                .expect("an enter under no bound");
            let case = format!("{n} variables, threads {threads:?}");
            t.agree(&case);
            assert_eq!(got, parts(200, threads, 16, n > 32), "{case}: the parts");
            spent.push(budget.spent() - before);
            ENTER_FORCED.set(None);
        }
        assert!(
            spent.windows(2).all(|w| w[0] == w[1]),
            "{n} variables: the units by thread count {spent:?}"
        );
    }
}

/// Test 5, gf2-pair-update-threads.11: on 10 and 70 variables, a history of enters of 20 and 50
/// drawn leads under no bound, then an enter of 120 under a budget whose deadline has passed and
/// which checks after 1 to 65,536 units, with no crew and on 2 and 8 threads: `update_all`
/// returns `Stop::Deadline`. With the same batch's buffers, a fresh twin then runs the history and
/// the enter under no bound to the sequential updates' state, the abort flag lowered.
#[test]
fn a_stop_in_a_batch() {
    for n in [10usize, 70] {
        for threads in [None, Some(2), Some(8)] {
            for units in [1u64, 4, 16, 256, 4096, 65_536] {
                ENTER_FORCED.set(Some((1, 3)));
                let case = format!("{n} variables, threads {threads:?}, checks after {units}");
                let seed = 0x9560 + n as u64;
                let mut free = on_threads(threads.unwrap_or(1), false, None);
                let crew = threads.map(|_| free.crew().expect("a crew"));
                let mut t = Twin::<Dense8>::new(n, seed, Batch::new());
                let mut r = rng(seed + 1);
                for size in [20, 50] {
                    let leads = t.draw(&mut r, size, n > 32);
                    t.enter(&leads, 0, crew.as_deref(), &mut free)
                        .expect("an enter under no bound");
                }
                let leads = t.draw(&mut r, 120, n > 32);
                let mut stopped = passed_after(units);
                if let Some(k) = threads {
                    stopped.set_threads(std::num::NonZeroUsize::new(k).expect("a count"));
                }
                let got = t.enter(&leads, 0, crew.as_deref(), &mut stopped);
                assert!(
                    matches!(got, Err(Halt::Stop(Stop::Deadline))),
                    "{case}: {got:?}"
                );
                let mut again = Twin::<Dense8>::new(n, seed, t.batch);
                let mut r = rng(seed + 1);
                for size in [20, 50, 120] {
                    let leads = again.draw(&mut r, size, n > 32);
                    again
                        .enter(&leads, 0, crew.as_deref(), &mut free)
                        .unwrap_or_else(|h| panic!("{case}, again: {h:?}"));
                    again.agree(&format!("{case}, again, enter of {size}"));
                }
                ENTER_FORCED.set(None);
            }
        }
    }
}
