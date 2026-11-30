//! Symbolic preprocessing wave by wave (symbolic-threads): the build of a
//! round's matrix, which takes the monomials that wait for their reducer
//! search a wave at a time and runs a large wave of a large matrix in
//! batches whose steps spread over the call's crew, the monomials parted
//! among the threads by their owners; the reducer searches, which read the
//! table alone; what the build on one thread spends and stores for each
//! find; and the owner of a monomial among the threads that store a batch's
//! new monomials and enter its monomials into the round.

// symbolic-rest-threads.1 design-checked -- the build takes iteration 0186's waves and batches whole, merged with its decisions symbolic-threads.1 to .30, and mends the two places that lost over Q, not a parallel build of another design such as the insertions spread over the crew under one lock (log 0188-1)
#[cfg(test)]
use std::cell::Cell;
use std::ops::Range;
use std::slice::ChunksMut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::Stop;
use crate::blocks;
use crate::budget::{Budget, Site};
use crate::columns::Columns;
use crate::crew::{Crew, lock};
use crate::divisors::Divisors;
use crate::field::Field;
use crate::halt::Halt;
use crate::id::{Column, ElementId, MonoId, RowSource};
use crate::matrix::{self, Buffers, FORMED, Marks, Matrix, PRODUCT, Taken, fit, narrow_bound};
use crate::module::Module;
use crate::monomial::{Format, Overflow};
use crate::narrow::Narrow;
use crate::order::Order;
use crate::poly::Basis;
use crate::sig::{Sig, Signatures, cmp_formed};
use crate::sort::Places;
use crate::table::{Factor, Limit, Lookup, LookupSink, Stores, Table, search_units};

// symbolic-threads.15 design-checked -- a product batch holds at most BATCH, 2^20, entries and a search batch SEARCH_BATCH, 2^14, monomials, not a wave in one batch, as each pending entry takes a record of 8 bytes and wave 0's entries are nearly all pending, so that a large wave's records would grow with its entries, and a bounded batch bounds a crew run's time (not measured)
/// The most entries a product batch holds beside its first row's.
pub(crate) const BATCH: usize = 1 << 20;

/// The most monomials a search batch searches.
pub(crate) const SEARCH_BATCH: usize = 1 << 14;

// symbolic-threads.16 cited-checked: pearce-2026 §2.2 -- threads acquire work from a global structure as opposed to being assigned work in advance, which is key to good timings on small problems and small steps
/// The entries of a product batch's chunk, the unit of its lookups.
pub(crate) const CHUNK: usize = 1 << 12;

/// The monomials of a search batch's chunk, the unit of its searches.
pub(crate) const SEARCH_CHUNK: usize = 1 << 8;

// symbolic-threads.17 tuned-checked -- a search batch spreads where it holds SEARCH_MIN, 2^6, monomials and a product batch where its entries reach PRODUCT_MIN, 2^14, on more than one thread, not every batch spread, as a crew run costs more than a small batch's work: searches from 2^10 and 2^12 monomials ran slower than from 2^4 to 2^8, which ran within the noise of each other, 2^6 the middle; products from 2^14 entries faster than from 2^13, from 2^15 losing an instance's spread batches, and from 2^17 slower (log 0186-5)
/// The monomials from which a search batch spreads.
pub(crate) const SEARCH_MIN: usize = 1 << 6;

/// The entries from which a product batch spreads.
pub(crate) const PRODUCT_MIN: usize = 1 << 14;

// symbolic-rest-threads.3 tuned-checked -- a batch spreads only where the build's column vector holds BUILD_MIN, 2^16, entries as the batch starts, beside SEARCH_MIN and PRODUCT_MIN, not every build's batches spread, as a small build's batches each pay a crew run that their work does not earn back while a large build's come back to back: 2^16 ran faster than no bound, 2^18, and 2^20, and took the least sum of the three fields' mean d beside 2^15 and 2^17, within the noise of each other (log 0188-1, 0188-2)
/// The entries a build's column vector holds, the rows of the matrix
/// before it keeps and the rows built, from which its batches spread.
pub(crate) const BUILD_MIN: usize = 1 << 16;

// symbolic-eight-threads-wall.9 tuned-checked -- a products call forms its events over the crew from EVENT_SPREAD, 2^9, sources, not from 2^7 or 2^11, nor every products call's events spread, as a crew run costs microseconds: 2^9 took the least time over GF(65521)'s calls on eight threads, past the margin against 2^7 and within the noise against 2^11, and neither lost past the margin over another field (log 0234-3)
/// The sources from which a products call forms its events over the crew,
/// beside `BUILD_MIN`.
pub(crate) const EVENT_SPREAD: usize = 1 << 9;

// symbolic-eight-threads-wall.10 cited-checked: pearce-2026 §2.2 -- threads acquire work from a global structure as opposed to being assigned work in advance, which is key to good timings on small problems and small steps
/// The sources of a chunk of a products call's events, the unit its parts
/// form.
pub(crate) const EVENT_CHUNK: usize = 1 << 8;

/// The places a product batch numbers its entries by stay below 2^31, the
/// bits a record keeps for them (`Record`).
const PLACES: usize = 1 << 31;

#[cfg(test)]
thread_local! {
    // symbolic-threads.21 design-checked -- in the test profile thread-local switches spread every batch, run the batches on the call's thread with k owners, bound the batches, the search batches and the chunks with them, and bound the chunks alone, not parameters of the call nor the constants lowered, so that the test code drives small builds through every step and cuts their steps into chunks over the crew (not measured)
    /// Whether every batch of a build on this thread that runs in batches
    /// spreads, a products call's among them, whatever its size and the
    /// entries the build holds (`Waves::spreads`).
    pub(crate) static SYMBOLIC_FORCED: Cell<bool> = const { Cell::new(false) };
    /// The owners a build's batches run for on this thread, one after
    /// another on the call's thread, where Some.
    pub(crate) static SYMBOLIC_OWNERS: Cell<Option<usize>> = const { Cell::new(None) };
    /// The bound in place of `BATCH`, and of `SEARCH_BATCH`, `CHUNK`, and
    /// `SEARCH_CHUNK` where it is lower, where Some.
    pub(crate) static SYMBOLIC_BATCH: Cell<Option<usize>> = const { Cell::new(None) };
    /// The entries, the monomials, and the sources of a chunk, in place of
    /// `CHUNK`, `SEARCH_CHUNK`, and `EVENT_CHUNK` and of the bound
    /// `SYMBOLIC_BATCH` sets the first two to, where Some.
    pub(crate) static SYMBOLIC_CHUNK: Cell<Option<usize>> = const { Cell::new(None) };
    // symbolic-rest-threads.4 design-checked -- in the test profile a thread-local switch sets the build's bound in place of BUILD_MIN, and SYMBOLIC_FORCED alone sets it to 0, not the bound left out of the test profile nor SYMBOLIC_FORCED keeping BUILD_MIN, so that the test code drives small builds across the bound and the forced builds spread every batch (not measured)
    /// The entries of the build's column vector from which its batches
    /// spread, in place of `BUILD_MIN`, where Some; where None, 0 under
    /// `SYMBOLIC_FORCED` and `BUILD_MIN` without it.
    pub(crate) static SYMBOLIC_BUILD_MIN: Cell<Option<usize>> = const { Cell::new(None) };
    // symbolic-threads.20 design-checked -- no report line names the batches, and the test profile counts the spread batches on the call's thread, not a field on the round line, which reduce_threads_tests compares across thread counts (not measured)
    /// The batches spread on this thread, search and product batches alike.
    pub(crate) static SPREAD: Cell<usize> = const { Cell::new(0) };
    // symbolic-eight-threads.11 design-checked -- in the test profile two thread-local counts on the call's thread name the batches whose stores grew the slot array and the lacked entries a new monomial of their own batch resolved, a candidate before them having made it, not the test code's twins alone, which agree whether or not such a case came up (not measured)
    /// The spread product batches on this thread whose stores grew the slot
    /// array.
    pub(crate) static STORES_GROWN: Cell<usize> = const { Cell::new(0) };
    /// The lacked entries of the spread product batches on this thread that
    /// a new monomial of their own batch resolved, a candidate before them
    /// having made it.
    pub(crate) static STORES_SHARED: Cell<usize> = const { Cell::new(0) };
}

// symbolic-threads.1 design-checked -- the plain run's and the signature run's builds are one loop over a `Search` of each run, not the two loops of `build_searched` and `build_sig` side by side, each made parallel, as the loops differ in the search and the reducer's test alone (not measured)
/// The reducer search of one run's symbolic preprocessing, which threads
/// may run at once: each find reads the table alone.
pub(crate) trait Search<F: Field, M: Format, D: Module>: Sync {
    /// Whether the given rows' leading monomials enter the round before
    /// their products, as done, so that no search takes them
    /// (`matrix::enter_leads`).
    const LEADS_FIRST: bool;
    /// What each row the build adds carries: a signature in the signature
    /// run, whose search finds `SigFound::Below` for each, none in the plain
    /// run, whose search finds `SigFound::Plain`.
    const ADDED: Added;
    /// Whether the build searches a reducer for u.
    fn searched(&self, u: MonoId) -> bool;
    /// The search for u, reading the table alone, with `scratch` for the
    /// words it forms.
    fn find(
        &self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        u: MonoId,
        scratch: &mut Vec<M::Word>,
    ) -> Found;
}

/// What the rows a build adds carry beside their sources
/// (`Search::ADDED`).
#[derive(Clone, Copy)]
pub(crate) enum Added {
    /// No signature: the plain run's.
    Plain,
    /// A signature each: the signature run's.
    Signed,
}

// symbolic-threads.27 design-checked -- a find holds its reducer, the multiplier, and the signature product together in an option, None where the search finds no reducer, not each in a field of its own that holds a placeholder where it finds none (not measured)
/// What a search found for the monomial u: the units the build on one
/// thread spends for the search, and the reducer where it found one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Found {
    pub(crate) u: MonoId,
    pub(crate) units: usize,
    pub(crate) hit: Option<Hit>,
}

/// A reducer a search found for u: the element, its multiplier u over the
/// element's leading monomial looked up without storing it, and in the
/// signature run its signature product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hit {
    pub(crate) element: ElementId,
    pub(crate) multiplier: Lookup,
    pub(crate) sig: SigFound,
}

/// The signature product σ·t of a reducer of signature σ and multiplier t,
/// looked up without storing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SigFound {
    /// The plain run's reducer, which has no signature.
    Plain,
    /// σ, and the lookup of σ·t, which lies below the largest reductant
    /// signature: the reducer's row joins the matrix.
    Below(Sig, Lookup),
    /// σ, and the lookup of σ·t, which lies at or above it: the reducer is
    /// rejected.
    Above(Sig, Lookup),
    /// σ·t passes the format's degree: the reducer is rejected.
    Overflow,
}

/// The plain run's search: the member of `G_min` with the fewest terms
/// whose leading monomial divides u (`Divisors::find`), for the monomials
/// `searched` holds alone (gf2-tails-time.5).
pub(crate) struct PlainSearch<'a, S> {
    divisors: &'a Divisors,
    searched: S,
}

impl<'a, S: Fn(MonoId) -> bool + Sync> PlainSearch<'a, S> {
    pub(crate) fn new(divisors: &'a Divisors, searched: S) -> PlainSearch<'a, S> {
        PlainSearch { divisors, searched }
    }
}

impl<F: Field, M: Format, D: Module, S: Fn(MonoId) -> bool + Sync> Search<F, M, D>
    for PlainSearch<'_, S>
{
    const LEADS_FIRST: bool = true;
    const ADDED: Added = Added::Plain;

    fn searched(&self, u: MonoId) -> bool {
        (self.searched)(u)
    }

    fn find(
        &self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        u: MonoId,
        _: &mut Vec<M::Word>,
    ) -> Found {
        let (element, units) = self.divisors.find(table, u);
        Found {
            u,
            units,
            hit: element.map(|element| Hit {
                element,
                multiplier: table.find_quotient(u, basis.lead(element)),
                sig: SigFound::Plain,
            }),
        }
    }
}

/// The signature run's search: the reducer of least (sig-lead ratio,
/// index) whose leading monomial divides u (`Signatures::reducer`), whose
/// row joins the matrix where its signature product lies below the largest
/// reductant signature `largest` under `order` (signature-pruning.11).
pub(crate) struct SigSearch<'a, O> {
    sigs: &'a Signatures,
    largest: Sig,
    order: &'a O,
}

impl<'a, O> SigSearch<'a, O> {
    pub(crate) fn new(sigs: &'a Signatures, largest: Sig, order: &'a O) -> SigSearch<'a, O> {
        SigSearch {
            sigs,
            largest,
            order,
        }
    }
}

impl<F: Field, M: Format, O: Order<M>, D: Module> Search<F, M, D> for SigSearch<'_, O> {
    const LEADS_FIRST: bool = false;
    const ADDED: Added = Added::Signed;

    fn searched(&self, _: MonoId) -> bool {
        true
    }

    // symbolic-threads.11 design-checked -- the search forms the reducer's signature product σ·u/lead on words and compares it with the largest reductant signature on words, not the product stored at the search (`Sig::mul`), a write, and the batch ended there (log 0186-1)
    // symbolic-threads.26 design-checked -- the product is formed by `Format::mul_quotient` in a scratch the search's caller hands it, not the multiplier formed first and multiplied in a second scratch, nor a scratch allocated per search as `cmp_ratio` allocates one (not measured)
    /// The search's units are those of `Signatures::reducer`'s masks and
    /// candidates (`table::search_units`), and `FORMED` more where it
    /// finds a reducer, as the build on one thread spends them.
    fn find(
        &self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        u: MonoId,
        scratch: &mut Vec<M::Word>,
    ) -> Found {
        let (element, tested) = self.sigs.reducer(table, u);
        let units = search_units(self.sigs.len(), tested);
        let Some(element) = element else {
            return Found {
                u,
                units,
                hit: None,
            };
        };
        let (lead, sig) = (basis.lead(element), self.sigs.sig(element));
        scratch.resize(table.format().words(), M::Word::default());
        let product = match form_sig_product(table, sig, lead, u, scratch) {
            Ok((degree, hash)) => {
                let lookup = table
                    .find_words(scratch, hash)
                    .map_or(Lookup::Absent { hash, degree }, Lookup::Found);
                let below = cmp_formed(
                    (scratch, degree, sig.index),
                    self.largest,
                    table,
                    self.order,
                );
                // signature-pruning.11 design-checked -- symbolic preprocessing adds no reducer whose signature reaches the largest reductant signature of the matrix (not measured)
                if below.is_lt() {
                    SigFound::Below(sig, lookup)
                } else {
                    SigFound::Above(sig, lookup)
                }
            }
            // A signature the format cannot hold lies above the largest,
            // which it holds.
            Err(Overflow) => SigFound::Overflow,
        };
        // call-stop-latency.72 design-checked -- a reducer the search finds spends FORMED, 3 · PROBE, units for its multiplier's quotient, its signature's product, and their comparison with the largest, before the tests that may reject it, not the tick of the row it adds alone, which a reducer rejected never reaches (log 0138-8)
        Found {
            u,
            units: units + FORMED,
            hit: Some(Hit {
                element,
                multiplier: table.find_quotient(u, lead),
                sig: product,
            }),
        }
    }
}

/// The signature product σ·u/lead of a reducer of leading monomial `lead`
/// and signature `sig` that a search found for u, formed in `out`, which
/// holds the format's words: its degree and its hash, or Overflow where it
/// passes the format.
fn form_sig_product<M: Format>(
    table: &Table<M>,
    sig: Sig,
    lead: MonoId,
    u: MonoId,
    out: &mut [M::Word],
) -> Result<(u32, u64), Overflow> {
    // σ·lcm(lead, u)/lead is σ·u/lead, as lead divides u.
    let degree = table.format().mul_quotient(
        table.monomial(sig.monomial),
        table.monomial(lead),
        table.monomial(u),
        out,
    )?;
    let hash = table
        .hash(sig.monomial)
        .wrapping_add(table.hash(u))
        .wrapping_sub(table.hash(lead));
    Ok((degree, hash))
}

// symbolic-threads.25 design-checked -- what the build on one thread spends and stores for a find is one function over what the find holds, not a method of each run's search (the plan's `Search::apply`), whose two would share the spends and the multiplier's store (not measured)
/// What the build on one thread spends and stores for `found`, a find on
/// this table in the round it builds, in that build's order, and the row it
/// adds with the row's signature; None where it adds none. The search's
/// units are spent at `Site::Divisors`. In the plain run the row ticks the
/// budget and the multiplier is stored where the table lacks it
/// (`Table::div`). In the signature run the multiplier is stored, then the
/// signature product where it lies within the format (`Sig::mul`), and a
/// row whose signature product lies below the largest ticks the budget; a
/// rejected reducer adds no row. A limit or a stop the stores or the spends
/// reach.
pub(crate) fn apply<F: Field, M: Format, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    found: &Found,
    budget: &mut Budget,
) -> Result<Option<(RowSource, Option<Sig>)>, Halt> {
    // call-stop-latency.14 design-checked -- the divisor search of symbolic preprocessing spends a unit per block of G_min's masks a search may test, and the signature run's reducer search per block of the basis's, a search that finds none as one that finds one, not unspent (matrix-stop-latency.9), where stretches of searches that found none went 0.38 s between two checks on PHP(8,7) (log 0138-1)
    // call-stop-latency.71 design-checked -- a search by find_passing spends PROBE units per candidate its test ran on beside its blocks of masks, the candidates counted in the test's closure, not the blocks alone (.14), as on few variables most masks pass and each candidate's test reads its words at a random place (log 0138-8)
    budget.spend(found.units, Site::Divisors)?;
    store(table, basis, found, budget)
}

/// `apply` but the search's units, which a spread search batch spends for
/// its finds at once.
fn store<F: Field, M: Format, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    found: &Found,
    budget: &mut Budget,
) -> Result<Option<(RowSource, Option<Sig>)>, Halt> {
    let Some(hit) = found.hit else {
        return Ok(None);
    };
    let lead = basis.lead(hit.element);
    let multiplier = |table: &mut Table<M>, budget: &mut Budget| match hit.multiplier {
        Lookup::Found(t) => {
            debug_assert_eq!(
                table.find_quotient(found.u, lead),
                hit.multiplier,
                "the multiplier the search found"
            );
            Ok(t)
        }
        Lookup::Absent { .. } => table.div(found.u, lead, budget),
    };
    let row = |multiplier| RowSource {
        element: hit.element,
        multiplier,
    };
    match hit.sig {
        SigFound::Plain => {
            budget.tick(Site::Products)?;
            Ok(Some((row(multiplier(table, budget)?), None)))
        }
        SigFound::Below(sig, product) => {
            let t = multiplier(table, budget)?;
            let s = sig_product(sig, product, t, table, budget)?;
            budget.tick(Site::Products)?;
            Ok(Some((row(t), Some(s))))
        }
        SigFound::Above(sig, product) => {
            let t = multiplier(table, budget)?;
            sig_product(sig, product, t, table, budget)?;
            Ok(None)
        }
        SigFound::Overflow => {
            multiplier(table, budget)?;
            Ok(None)
        }
    }
}

/// The signature product σ·t whose lookup a search gave as `product`: its
/// id where the table held it, else stored (`Sig::mul`).
fn sig_product<M: Format>(
    sig: Sig,
    product: Lookup,
    t: MonoId,
    table: &mut Table<M>,
    budget: &mut Budget,
) -> Result<Sig, Limit> {
    match product {
        Lookup::Found(monomial) => Ok(Sig {
            monomial,
            index: sig.index,
        }),
        Lookup::Absent { .. } => sig.mul(t, table, budget),
    }
}

// symbolic-threads.7 cited-checked: maier-2018 §5.5 -- a batch of insertions is integer sorted by the hash key and co-partitioned with the table into corresponding pieces, which circumvents contention
// symbolic-threads.23 practice-checked: hash partitioning -- the owner of a monomial is the thread of the top bits of its hash, not its id modulo the owners, as a missed product has no id before the insertions and its hash is the monomial's (not measured)
/// The owner of a monomial of hash `hash` among `owners` owners:
/// ⌊hash · owners / 2^64⌋, the thread its hash's top bits name.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the product's top 64 bits lie below owners, a usize"
)]
pub(crate) fn owner(hash: u64, owners: usize) -> usize {
    debug_assert!(owners > 0, "an owner");
    ((u128::from(hash) * owners as u128) >> u64::BITS) as usize
}

// symbolic-eight-threads.3 design-checked -- an owner ranks its own new monomials by a walk of each other owner's key list, inside a crew run the batch runs anyway, not the owners' lists merged by key ranges over the crew in a run of their own, nor merged on the call's thread (not measured)
/// The rank of each key of `own` in the union of `own` and the lists of
/// `others`, to `out`: its index in `own` plus the keys of the other lists
/// below it, which one walk of each other list counts. Every list increases,
/// and no key stands in two.
pub(crate) fn ranks<'k, K: Ord + Copy + 'k>(
    own: &[K],
    others: impl Iterator<Item = &'k [K]>,
    out: &mut Vec<u32>,
) {
    debug_assert!(own.is_sorted_by(|a, b| a < b), "the own keys increase");
    out.clear();
    // An owner's own new monomials of a batch, at most BATCH.
    blocks::bounded(blocks::growth(out, own.len()));
    out.extend((0..own.len()).map(|i| -> u32 { i.narrow() }));
    for other in others {
        debug_assert!(other.is_sorted_by(|a, b| a < b), "a list's keys increase");
        let mut below = 0;
        for (rank, key) in out.iter_mut().zip(own) {
            below += other[below..].iter().take_while(|&o| o < key).count();
            let counted: u32 = below.narrow();
            *rank += counted;
        }
    }
}

// order-family.12 cited-checked: giovini-1991 §2 -- simplifying only where it does not increase the sugar was found often equivalent to the original strategy, and sometimes worse; bigatti-2025 §3.2, Remark 58 -- symPre ends, since every term it adds is strictly lower than the one it reduces, in any term order
/// Builds the matrix of the rows `given` in the table's next round
/// (`Table::open`): symbolic
/// preprocessing adds a reducer row for every monomial of the matrix that a
/// leading monomial of `G_min` divides, save the given rows' leading
/// monomials, whatever the sugar of the reducer, wave by wave over the
/// call's threads (`build_by`). Each reducer row ticks the budget. Overflow where a product
/// passes the format. Every row spends its products, a given row's lead
/// `PRODUCT` units, each divisor search its masks' blocks and the
/// candidates it tests (`Divisors::find`), and the columns their
/// sort and mapping (`matrix::multiply`, `matrix::columns`); a stop where the budget's
/// check stops the call. The rows' columns fill the column vector of
/// `bufs`, behind the rows of the run's last matrix where `bufs` keeps it
/// (`Buffers::take_last`): a reducer row that matrix holds is taken from it
/// as built (`Matrix::take_kept`), the rest of it is dropped before the
/// columns are numbered (`Matrix::drop_kept`), and the numbering merges
/// its columns with the new ones and maps the taken rows through it
/// (`matrix::columns`).
pub(crate) fn build<F: Field, M: Format, O: Order<M>, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    order: &O,
    given: Vec<RowSource>,
    bufs: &mut Buffers<F>,
    budget: &mut Budget,
) -> Result<Matrix, Halt> {
    build_searched(table, basis, order, given, bufs, budget, |_| true)
}

/// As `build`, where symbolic preprocessing searches a divisor for the
/// monomials `searched` holds alone: the caller knows that no leading
/// monomial of `G_min` divides a monomial `searched` refuses
/// (gf2-tails-time.5).
pub(crate) fn build_searched<F: Field, M: Format, O: Order<M>, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    order: &O,
    given: Vec<RowSource>,
    bufs: &mut Buffers<F>,
    budget: &mut Budget,
    searched: impl Fn(MonoId) -> bool + Sync,
) -> Result<Matrix, Halt> {
    let divisors = Divisors::new(table, basis, budget)?;
    let search = PlainSearch::new(&divisors, searched);
    let (m, _) = build_by(table, basis, order, given, bufs, budget, &search)?;
    Ok(m)
}

// signature-pruning.8 cited-checked: albrecht-2010 §5 -- F5/Ars adds both components of an S-polynomial to the polynomials scheduled for reduction, while F4/5 adds only the component with the bigger signature and relies on Symbolic Preprocessing to find a reductor, which may have had more reductions applied to it already
/// Builds the matrix of the table's next round (`Table::open`) from its
/// reductants `given`, each with its signature: symbolic preprocessing adds, for every monomial of
/// the matrix, the reductants' leading monomials among them, the reducer
/// of least signature where that signature lies below the largest
/// reductant signature, wave by wave over the call's threads
/// (`build_by`). Each reducer row ticks the budget, every row spends
/// its products, each reducer search the blocks of the basis's masks and
/// the candidates it tests (`table::search_units`), each reducer found
/// `FORMED` units, and the columns their sort and mapping
/// (`matrix::multiply`, `matrix::columns`). The matrix, and each row's signature. Overflow where a
/// product passes the format, a stop where the budget's check stops the
/// call. The rows' columns fill the column vector of `bufs`, behind the
/// rows of the run's last matrix where `bufs` keeps it, as in `build`: a
/// reducer row that matrix holds is taken from it as built
/// (`Matrix::take_kept`), and the rest of it is dropped before the
/// columns are numbered (`Matrix::drop_kept`).
// rebuilt-reducer-time.10 design-checked -- the signature run's build takes a reducer row from the matrix before by the plain run's rule, the row's signature formed and tested before the row is pushed as without kept rows, not the plain run's build alone (log 0102-1, _Step 0_, _The signature run's repeated rows_)
#[allow(
    clippy::too_many_arguments,
    reason = "the table, basis, signatures, and order the rows come from, the rows and the run's buffers, and the budget, none of which belongs with another"
)]
pub(crate) fn build_sig<F: Field, M: Format, O: Order<M>, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    sigs: &Signatures,
    order: &O,
    given: Vec<(RowSource, Sig)>,
    bufs: &mut Buffers<F>,
    budget: &mut Budget,
) -> Result<(Matrix, Vec<Sig>), Halt> {
    #[allow(clippy::expect_used, reason = "the only caller skips an empty given")]
    let largest = given
        .iter()
        .map(|&(_, s)| s)
        .max_by(|a, b| a.cmp(*b, table, order))
        .expect("a matrix has a reductant");
    let (rows, mut row_sigs): (Vec<RowSource>, Vec<Sig>) = given.into_iter().unzip();
    let search = SigSearch::new(sigs, largest, order);
    let (m, added) = build_by(table, basis, order, rows, bufs, budget, &search)?;
    blocks::room_for(&row_sigs, added.len())?;
    row_sigs.extend(added);
    Ok((m, row_sigs))
}

// symbolic-threads.2 cited-checked: pearce-2026 §2.2 -- in an outer loop the remaining rows to be processed are examined, and threads are spawned to process those rows; monagan-2015 §2.4 -- each multiplication spawned as a task, its result awaited at a sentinel and new monomials under a lock, was an unsuccessful experiment
// symbolic-threads.3 design-checked -- the build runs the waves' order on every thread count, on one thread as one loop, not the work stack's order on one thread and the waves on more, so that every thread count's matrices, ids, and report lines are those of one thread; the order took the builds a little longer on one thread (log 0186-1)
/// Builds the matrix of the rows `given` in the table's next round
/// (`Table::open`), as `build_searched` and `build_sig` do,
/// with `search`'s reducer search, the monomials new to the round taken first
/// in, first out: wave 0 multiplies the given rows, and wave w + 1 searches
/// the monomials that entered the round in wave w, in the order they
/// entered, and adds the rows its finds give. Where the build runs in
/// batches (`Waves::spreads`), a wave's searches and its rows' products run
/// in batches whose steps the owners of the monomials share, each batch
/// making what the loop on one thread makes over the same stretch: the same
/// rows, entries, local columns, ids, and units. The matrix, and the
/// signatures of the rows the build added, none in the plain run. Spent,
/// ticked, and stopped as those two builds spend, tick, and stop.
pub(crate) fn build_by<F: Field, M: Format, O: Order<M>, D: Module, S: Search<F, M, D>>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    order: &O,
    given: Vec<RowSource>,
    bufs: &mut Buffers<F>,
    budget: &mut Budget,
    search: &S,
) -> Result<(Matrix, Vec<Sig>), Halt> {
    let round = table.open()?;
    let (cols, before) = bufs.take_last(budget)?;
    let mut m = Matrix::new(given, cols, before);
    let leads = if S::LEADS_FIRST {
        matrix::enter_leads(table, basis, round, &mut m, budget)?;
        m.monomials.len()
    } else {
        0
    };
    let mut waves = Waves::new(round, budget);
    waves.preprocess(table, basis, &mut m, budget, search, leads)?;
    m.drop_kept(budget)?;
    matrix::columns(table, order, &mut m, budget)?;
    Ok((m, waves.sigs))
}

/// Counts a spread batch in the test profile (`SPREAD`).
fn spread() {
    #[cfg(test)]
    SPREAD.set(SPREAD.get() + 1);
}

// crew-tasks-at-once.8 design-checked -- a step of fixed parts that wait on no other runs them on the threads of its claim in turn, thread t the parts t, t + T, t + 2T, …, not the owners and the pieces resized by the claim, as the build's owners hold their state across its batches (not measured)
/// Runs `part(i)` for every i below `parts`: over `crew` where it is Some,
/// on the T threads of a claim of at most `parts` − 1 of its helpers, the
/// call's thread 0 and the claim's helper t thread t, each running the
/// parts t, t + T, t + 2T, … one after another; else one after another on
/// the call's thread.
fn run_parts(crew: Option<&Crew>, parts: usize, part: &(dyn Fn(usize) + Sync)) {
    let Some(crew) = crew.filter(|_| parts > 1) else {
        (0..parts).for_each(part);
        return;
    };
    let claim = crew.claim(parts - 1);
    let threads = claim.helpers() + 1;
    let thread = |t: usize| (t..parts).step_by(threads).for_each(part);
    claim.run(&thread, || thread(0));
}

/// The parts of a step whose `pieces` pieces its parts take from a counter
/// they share: one on each thread of `crew` where it is Some, and no more
/// than the pieces; else one.
fn parts(crew: Option<&Crew>, pieces: usize) -> usize {
    crew.map_or(1, |crew| (crew.helpers() + 1).min(pieces))
}

/// Where a row of a product batch comes from.
#[derive(Clone, Copy)]
enum Source {
    /// The given row of that index.
    Given(usize),
    /// The reducer a search found for the monomial u.
    Found(MonoId, Hit),
}

impl Source {
    /// The element of its row: the given row's, or the reducer.
    fn element(self, m: &Matrix) -> ElementId {
        match self {
            Source::Given(r) => m.rows[r].element,
            Source::Found(_, hit) => hit.element,
        }
    }
}

/// What a row of a product batch makes.
#[derive(Clone, Copy)]
enum Kind {
    /// A row built from its products, its first entry at entry `at` of the
    /// column vector.
    Built { at: usize },
    /// A row taken from the matrix before (`Matrix::kept_row`).
    Taken(Taken),
    /// A reducer the signature run rejects: no row, its multiplier and its
    /// signature product stored all the same (`apply`).
    Rejected,
}

/// One row, or one rejected reducer, of a product batch: where it comes
/// from, what it makes, its row of the matrix, the place q of its first
/// entry in the batch, and its entries.
#[derive(Clone, Copy)]
struct Event {
    source: Source,
    kind: Kind,
    row: usize,
    q: usize,
    len: usize,
}

impl Event {
    /// The value a vector of events takes where it grows, before the part
    /// that forms each writes it (`Waves::form`).
    const UNFORMED: Event = Event {
        source: Source::Given(0),
        kind: Kind::Rejected,
        row: 0,
        q: 0,
        len: 0,
    };

    /// The entries of its built row, 0 where it builds none.
    fn built(&self) -> usize {
        match self.kind {
            Kind::Built { .. } => self.len,
            Kind::Taken(_) | Kind::Rejected => 0,
        }
    }

    /// Its own counts (`Formed`): its entries, its built row's entries,
    /// whether it adds a row to the matrix, a found row that is no rejected
    /// reducer's, and whether it takes a span, a built or a taken row.
    fn counts(&self) -> [u64; 4] {
        let (len, found) = match self.source {
            Source::Given(_) => (self.len as u64, 0),
            Source::Found(..) => (self.len as u64, 1),
        };
        match self.kind {
            Kind::Built { .. } => [len, len, found, 1],
            Kind::Taken(_) => [len, 0, found, 1],
            Kind::Rejected => [0, 0, 0, 0],
        }
    }
}

/// The counts a products call's events keep (`Formed`), in the order
/// `Event::counts` gives them.
const ENTRIES: usize = 0;
const BUILT: usize = 1;
const ROWS: usize = 2;
const SPANS: usize = 3;

// symbolic-eight-threads-wall.1 cited-checked: gokavarapu-2026 §4.3, attributes the prefix sums to Blelloch 1990 [Blelloch90] -- dynamic growth is replaced by two-pass planning: per-row sizes are computed first, then global offsets by a prefix sum, then a fill into disjoint, contiguous segments
/// One count of a products call's events, such as their entries, summed in
/// chunks of `chunk` events: per event the count of its chunk's events
/// through it, which a part writes for its chunk (`fill`), and per chunk the
/// count of the call's events through its last, which the call's thread
/// sums from them (`seal`).
#[derive(Default)]
pub(crate) struct Counts {
    chunk: usize,
    /// Per event, the count of its chunk's events up to it and its own.
    local: Vec<u64>,
    /// Per chunk, the count of the call's events up to its last and its own.
    ends: Vec<u64>,
}

impl Counts {
    /// Readies the counts of `n` events in chunks of `chunk`, each count
    /// left as an earlier call left it, or 0 where the counts grow, until
    /// its chunk is filled and the counts sealed.
    pub(crate) fn reset(&mut self, n: usize, chunk: usize) {
        debug_assert!(chunk > 0, "chunks of no event");
        self.chunk = chunk;
        self.local.resize(n, 0);
        self.ends.clear();
    }

    // symbolic-eight-threads-wall.13 design-checked -- a part fills its chunk's counts through a slice of its own, one `Counts` a count, as the searches' parts fill their pieces, not writes through `Places` at the events' places, which are unsafe, nor one `Counts` of the four counts an event (not measured)
    /// The events' counts within their chunks, chunk by chunk, chunk c the
    /// events from c · `chunk` on, for the parts to fill.
    pub(crate) fn chunks_mut(&mut self) -> ChunksMut<'_, u64> {
        self.local.chunks_mut(self.chunk)
    }

    /// Fills `local`, a chunk's counts, from its events' own `counts` in
    /// order: each event's the sum of its own and those before it in the
    /// chunk.
    pub(crate) fn fill(local: &mut [u64], counts: impl IntoIterator<Item = u64>) {
        let (mut through, mut filled) = (0, 0);
        for (at, count) in local.iter_mut().zip(counts) {
            through += count;
            *at = through;
            filled += 1;
        }
        debug_assert_eq!(filled, local.len(), "a count for each event of the chunk");
    }

    /// Sums the filled chunks: each chunk's end the count of the call's
    /// events through its last.
    pub(crate) fn seal(&mut self) {
        let mut through = 0;
        self.ends.clear();
        // `chunks` makes no empty chunk.
        for chunk in self.local.chunks(self.chunk) {
            through += chunk[chunk.len() - 1];
            self.ends.push(through);
        }
    }

    /// The counts of `counts`, one an event, in chunks of `chunk`, filled
    /// and sealed.
    #[cfg(test)]
    pub(crate) fn of(counts: &[u64], chunk: usize) -> Counts {
        let mut c = Counts::default();
        c.reset(counts.len(), chunk);
        for (local, own) in c.chunks_mut().zip(counts.chunks(chunk)) {
            Counts::fill(local, own.iter().copied());
        }
        c.seal();
        c
    }

    /// The count of the events through event k, k below the events. The
    /// counts are sealed.
    pub(crate) fn through(&self, k: usize) -> u64 {
        debug_assert!(
            k < self.local.len(),
            "event {k} of {n}",
            n = self.local.len()
        );
        let c = k / self.chunk;
        let before = if c == 0 { 0 } else { self.ends[c - 1] };
        before + self.local[k]
    }

    /// The count of the events before event k, k at or below the events.
    /// The counts are sealed.
    pub(crate) fn before(&self, k: usize) -> u64 {
        if k == 0 { 0 } else { self.through(k - 1) }
    }

    // symbolic-eight-threads-wall.3 practice-checked: binary search -- the least event whose count through it passes a bound, found over the chunks' ends and then within the chunk, not each event's count read in turn
    /// The least event k at or past `from` whose count through it passes
    /// `bound`, else the events' count: a binary search over the chunks'
    /// ends from `from`'s chunk on, then over the counts within the chunk.
    /// The counts are sealed, and `from` lies at or below the events.
    pub(crate) fn first_past(&self, from: usize, bound: u64) -> usize {
        let n = self.local.len();
        debug_assert!(from <= n, "event {from} past the {n} events");
        let first = from / self.chunk;
        let c = first + self.ends[first..].partition_point(|&end| end <= bound);
        if c == self.ends.len() {
            return n;
        }
        // `before` passes the bound where `from`'s chunk is c and the chunk
        // before it ends past the bound: then `from` is the event.
        let before = if c == 0 { 0 } else { self.ends[c - 1] };
        let (lo, hi) = ((c * self.chunk).max(from), ((c + 1) * self.chunk).min(n));
        lo + self.local[lo..hi].partition_point(|&count| before + count <= bound)
    }
}

/// A chunk of a products call's events for its part to form (`Waves::form`):
/// its first event's index among them, its events, and its slices of the
/// events' counts within their chunks.
type FormPiece<'a> = (usize, &'a mut [Event], [&'a mut [u64]; 4]);

/// A products call's events from a source on, formed as the loop would meet
/// them (`Waves::form`), and their counts, `Event::counts` of each.
#[derive(Default)]
struct Formed {
    /// The source of the first event.
    from: usize,
    /// Whether the build held the matrix before as they were formed.
    held: bool,
    /// The events, their rows, places, and built rows' entries unset.
    events: Vec<Event>,
    /// The entries, the built rows' entries, the rows added, and the spans,
    /// at `ENTRIES`, `BUILT`, `ROWS`, and `SPANS`.
    counts: [Counts; 4],
}

impl Formed {
    /// Each count of the events before event k, k at or below the events.
    fn before(&self, k: usize) -> [u64; 4] {
        self.counts.each_ref().map(|c| c.before(k))
    }
}

/// The multiplier of `event`'s row as its lookups read it: the table's where
/// the row names one, else u over the reducer's leading monomial, formed in
/// `words`, which hold the format's words (symbolic-threads.10).
fn row_factor<'a, F: Field, M: Format, D: Module>(
    table: &'a Table<M>,
    basis: &Basis<F, D>,
    m: &Matrix,
    event: &Event,
    words: &'a mut [M::Word],
) -> Factor<'a, M::Word> {
    match event.source {
        Source::Given(r) => table.factor(m.rows[r].multiplier),
        Source::Found(u, hit) => match hit.multiplier {
            Lookup::Found(t) => table.factor(t),
            Lookup::Absent { .. } => table.form_quotient_into(u, basis.lead(hit.element), words),
        },
    }
}

/// The low halves of the keys of a product batch's candidates (`key`): its
/// event's multiplier, its signature product, and from `TERMS` on the
/// missed product of term k at `TERMS` + k.
const MULTIPLIER: u64 = 0;
const SIGNATURE: u64 = 1;
const TERMS: u64 = 2;

/// The key of a candidate of a product batch, a monomial the loop on one
/// thread stores or finds at the batch's event `event`: its place in the
/// loop's order of insertions, the event in the high 32 bits and `sub` in
/// the low, `MULTIPLIER`, `SIGNATURE`, or `TERMS` + k for term k's missed
/// product. The keys of a batch are unique, and the loop meets its
/// candidates in the order of their keys.
fn key(event: u32, sub: u64) -> u64 {
    debug_assert!(u32::try_from(sub).is_ok(), "sub-key {sub} past 32 bits");
    (u64::from(event) << u32::BITS) | sub
}

/// The bit of a record that marks a missed product.
const MISSED: u64 = 1 << 63;

// symbolic-threads.22 design-checked -- a routed entry's record is one word, its place q, a miss flag, and its monomial's id or its miss's index, not the entry's place, its id, and a flag in three words, as the records of a batch are its pending entries (not measured)
/// An entry of a product batch whose monomial the round did not hold as the
/// batch began, routed to the monomial's owner: its place q in bits 32 to
/// 62, and in bits 0 to 31 the monomial's id, or where bit 63 is set the
/// index of its miss among its owner's misses in its chunk, the product the
/// table lacked.
#[derive(Clone, Copy)]
struct Record(u64);

impl Record {
    fn found(q: usize, id: MonoId) -> Record {
        debug_assert!(q < PLACES, "place {q} past the records' bits");
        let q: u32 = q.narrow();
        Record((u64::from(q) << u32::BITS) | u64::from(id.raw()))
    }

    fn missed(q: usize, miss: usize) -> Record {
        debug_assert!(q < PLACES, "place {q} past the records' bits");
        let (q, miss): (u32, u32) = (q.narrow(), miss.narrow());
        Record(MISSED | (u64::from(q) << u32::BITS) | u64::from(miss))
    }

    /// Its place.
    fn q(self) -> usize {
        let q: u32 = ((self.0 & !MISSED) >> u32::BITS).narrow();
        q as usize
    }

    /// Its monomial's id: a found record's own, a missed one's from `ids`,
    /// the ids its owner gave its misses from its chunk's first on
    /// (`Owned::missed`).
    fn id(self, ids: &[u32]) -> MonoId {
        let low: u32 = (self.0 & u64::from(u32::MAX)).narrow();
        if self.0 & MISSED == 0 {
            MonoId::from_raw(low)
        } else {
            MonoId::from_raw(ids[low as usize])
        }
    }
}

// symbolic-eight-threads.9 design-checked -- a miss keeps its product's hash beside its event and term, not the hash formed again at the staging from the multiplier's and the term's, as the lookup computed it and the staging reads the term's words anyway in another array (not measured)
/// A product the table lacked at a batch's lookups: its event, its term in
/// the event's row, and its hash.
#[derive(Clone, Copy)]
struct Miss {
    event: u32,
    term: u32,
    hash: u64,
}

impl Miss {
    /// Its key (`key`).
    fn key(self) -> u64 {
        key(self.event, TERMS + u64::from(self.term))
    }
}

// symbolic-eight-threads.13 design-checked -- a chunk routes its misses to their owners, a list an owner as its records, each missed record the index of its miss in its owner's list, not one list of the chunk's misses, every owner's interleaved, which an owner's staging would reach through its records, the found ones among them (not measured)
/// What the lookups of one chunk of a product batch found: per owner the
/// records routed to it, in the order of their places, and its misses, the
/// products the table lacked, in the same order; and whether a product
/// passed the format's degree.
struct ChunkOut {
    lists: Vec<Vec<Record>>,
    misses: Vec<Vec<Miss>>,
    overflow: bool,
}

impl ChunkOut {
    fn new(owners: usize) -> ChunkOut {
        ChunkOut {
            lists: (0..owners).map(|_| Vec::new()).collect(),
            misses: (0..owners).map(|_| Vec::new()).collect(),
            overflow: false,
        }
    }

    fn clear(&mut self) {
        self.lists.iter_mut().for_each(Vec::clear);
        self.misses.iter_mut().for_each(Vec::clear);
        self.overflow = false;
    }
}

/// What a lacked entry of a product batch is to its event's reducer.
#[derive(Clone, Copy)]
enum Lack {
    /// Its multiplier u / lead.
    Multiplier,
    /// Its signature product σ·u/lead, σ the reducer's signature.
    Signature(Sig),
}

/// A multiplier or a signature product of a product batch's event that the
/// table lacked at its search, routed to the owner of its hash: the event,
/// the monomial u its reducer was found for and the reducer's leading
/// monomial, what it is, and the hash and the degree the search's lookup
/// gave.
#[derive(Clone, Copy)]
struct Lacked {
    event: u32,
    u: MonoId,
    lead: MonoId,
    lack: Lack,
    hash: u64,
    degree: u32,
}

impl Lacked {
    /// Its key (`key`).
    fn key(self) -> u64 {
        let sub = match self.lack {
            Lack::Multiplier => MULTIPLIER,
            Lack::Signature(_) => SIGNATURE,
        };
        key(self.event, sub)
    }
}

/// What the staging resolved a lacked entry to: a monomial of the table,
/// which an earlier batch or the loop between batches stored since its
/// search, or its owner's new monomial of that index.
#[derive(Clone, Copy)]
enum Resolved {
    Id(MonoId),
    New(u32),
}

/// An owner's new monomials of a product batch, in the order of their first
/// keys: per monomial its words, the format's, its degree, its hash, and
/// its first key. Alone on 128 bytes, as the crew's slots stand
/// (reduce-threads.20).
#[repr(align(128))]
#[derive(Default)]
struct News<W> {
    words: Vec<W>,
    degree: Vec<u32>,
    hash: Vec<u64>,
    keys: Vec<u64>,
}

impl<W: Copy + Eq> News<W> {
    fn len(&self) -> usize {
        self.keys.len()
    }

    fn clear(&mut self) {
        self.words.clear();
        self.degree.clear();
        self.hash.clear();
        self.keys.clear();
    }

    /// The words of new monomial i, `w` words a monomial.
    fn monomial(&self, i: usize, w: usize) -> &[W] {
        &self.words[i * w..(i + 1) * w]
    }

    // symbolic-eight-threads.4 design-checked -- an owner finds its duplicates by an open addressing of its own new monomials over the hash's low bits, and looks up in the table its lacked entries alone, not each candidate looked up again in the table as the loop's `Table::mul` and `Table::div` do, as the table lacked every miss at the batch's lookups and stores nothing until the stores, while a lacked entry may have been stored since its search (not measured)
    /// The index of the new monomial of the words `words`, of degree
    /// `degree` and of hash `hash`, among these, found through `set`, which
    /// holds a new monomial's index plus one, or 0 for none, at the slots
    /// probed linearly from the hash's low bits; where none is it, it is
    /// appended with its first key `key`. `set` holds a power of two of
    /// slots, more than the monomials it will hold.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the hash's low bits, masked by the set's size, a usize"
    )]
    fn intern(&mut self, set: &mut [u32], words: &[W], degree: u32, hash: u64, key: u64) -> u32 {
        let w = words.len();
        debug_assert!(
            set.len().is_power_of_two() && self.len() < set.len(),
            "{n} new monomials in a set of {slots}",
            n = self.len(),
            slots = set.len()
        );
        let last = set.len() - 1;
        let mut slot = hash as usize & last;
        loop {
            match set[slot] {
                0 => {
                    let i: u32 = self.len().narrow();
                    // hard-memory-ceiling.14: the stage checked every owner's growth.
                    blocks::announce(blocks::growth(&self.words, w));
                    blocks::announce(blocks::growth(&self.degree, 1));
                    blocks::announce(blocks::growth(&self.hash, 1));
                    blocks::announce(blocks::growth(&self.keys, 1));
                    self.words.extend_from_slice(words);
                    self.degree.push(degree);
                    self.hash.push(hash);
                    self.keys.push(key);
                    set[slot] = i + 1;
                    return i;
                }
                at => {
                    let i = at - 1;
                    if self.hash[i as usize] == hash && self.monomial(i as usize, w) == words {
                        return i;
                    }
                }
            }
            slot = (slot + 1) & last;
        }
    }
}

/// A monomial an owner entered into the round: its id, and the column slot
/// it held before the round.
#[derive(Clone, Copy)]
struct Fresh {
    id: MonoId,
    old: MonoId,
}

/// The monomials an owner entered into the round in a product batch, in the
/// order of the places where the batch first met each: those places, and
/// the monomials. Alone on 128 bytes, as the crew's slots stand
/// (reduce-threads.20).
#[repr(align(128))]
#[derive(Default)]
struct Entered {
    places: Vec<usize>,
    fresh: Vec<Fresh>,
}

/// An owner's state in a spread product batch, kept from batch to batch.
/// Alone on 128 bytes, as the crew's slots stand (reduce-threads.20).
#[repr(align(128))]
#[derive(Default)]
struct Owned<W> {
    /// The lacked entries routed to it, in the order of their keys, what
    /// the staging resolved each to, and their ids after the stores.
    lacked: Vec<Lacked>,
    resolved: Vec<Resolved>,
    ids: Vec<MonoId>,
    // symbolic-eight-threads.10 design-checked -- an owner keeps its misses' ids in an array of its own, in the order it walks them, which its missed records read, not each id written into its chunk's misses nor its missed records rewritten as found records (the plan's), so that the chunks' outputs stay as the lookups wrote them, read alone by every later run (not measured)
    /// Per miss routed to it, chunk by chunk in the order of their places:
    /// the index of its new monomial after the staging, and the monomial's
    /// id after the stores, which the records of its misses read
    /// (`Record::id`).
    missed: Vec<u32>,
    /// The open addressing of its new monomials (`News::intern`).
    set: Vec<u32>,
    /// The ranks of its new monomials among the batch's in the stores' run,
    /// and of its monomials new to the round among the batch's in the
    /// merge's (`ranks`).
    ranks: Vec<u32>,
    /// The words of a candidate formed, and of a row's multiplier formed.
    words: Vec<W>,
    factor: Vec<W>,
    /// Whether a candidate passed the format's degree.
    overflow: bool,
}

/// Where a product batch writes its built rows' entries: the column
/// vector's entries at its width, past its length up to its capacity
/// (`Columns::as_mut_ptr`).
#[derive(Clone, Copy)]
enum Dest {
    Narrow(*mut u16),
    Wide(*mut MonoId),
}

// SAFETY: the threads of a batch's step write through one `Dest` each at
// entries of its own, a held entry by the part that looks its piece up and a
// routed one by its monomial's owner, while no thread reads those entries and
// the vector neither grows nor moves (`Dest::write`).
unsafe impl Sync for Dest {}

impl Dest {
    fn of(cols: &mut Columns) -> Dest {
        if cols.is_narrow() {
            Dest::Narrow(cols.as_mut_ptr())
        } else {
            Dest::Wide(cols.as_mut_ptr())
        }
    }

    /// Writes `column` at entry i.
    ///
    /// # Safety
    ///
    /// Entry i lies within the capacity of the vector `of` took, which has
    /// not reallocated since, and nothing else reads or writes it meanwhile;
    /// a narrow vector's column lies below 2^16.
    unsafe fn write(self, i: usize, column: MonoId) {
        // SAFETY: the caller's guarantee.
        unsafe {
            match self {
                Dest::Narrow(p) => p.add(i).write(u16::of(column.index())),
                Dest::Wide(p) => p.add(i).write(column),
            }
        }
    }
}

/// The sink of one piece of a row, the terms of one event in one chunk: a
/// held entry of a built row written at its entry of the column vector, a
/// pending or missed one routed to its monomial's owner (`owner`).
struct Sink<'a> {
    /// The place of the piece's first term.
    q: usize,
    /// The entry of the piece's first term, for a built row, within the
    /// capacity the batch's room made.
    at: Option<usize>,
    dest: Dest,
    out: &'a mut ChunkOut,
    event: usize,
    /// The piece's first term in its row.
    term: usize,
    owners: usize,
}

// symbolic-threads.7 cited-checked: maier-2018 §5.5 -- a batch of insertions is integer sorted by the hash key and co-partitioned with the table into corresponding pieces, which circumvents contention
// symbolic-threads.23 practice-checked: hash partitioning -- the owner of a monomial is the thread of the top bits of its hash, not its id modulo the owners, as a missed product has no id before the insertions and its hash is the monomial's (not measured)
impl LookupSink for Sink<'_> {
    fn held(&mut self, k: usize, column: MonoId) {
        if let Some(at) = self.at {
            // SAFETY: a built row's entries lie within the capacity the
            // batch's room made, each is written by its piece alone, and a
            // narrow vector's round holds no local column past 2^16
            // (`Waves::cut`).
            unsafe { self.dest.write(at + k, column) };
        }
    }

    fn pending(&mut self, k: usize, id: MonoId, hash: u64) {
        self.out.lists[owner(hash, self.owners)].push(Record::found(self.q + k, id));
    }

    fn missed(&mut self, k: usize, hash: u64) {
        let o = owner(hash, self.owners);
        let misses = &mut self.out.misses[o];
        let miss = misses.len();
        misses.push(Miss {
            event: self.event.narrow(),
            term: (self.term + k).narrow(),
            hash,
        });
        self.out.lists[o].push(Record::missed(self.q + k, miss));
    }
}

/// Where the plan of a spread product batch goes, which the parts of its
/// lookups' run write past each vector's length (`Places`): the batch's
/// events, the rows it adds, their signatures in the signature run, and its
/// spans; the marks of the rows it takes from the matrix before, where the
/// build holds it; and the matrix's rows and the column vector's entries as
/// the batch began.
#[derive(Clone, Copy)]
struct Plan {
    events: Places<Event>,
    rows: Places<RowSource>,
    sigs: Option<Places<Sig>>,
    spans: Places<(usize, usize)>,
    marks: Option<Marks>,
    row: usize,
    at: usize,
}

/// What the plan and the lookups of a product batch read, which its parts
/// share: the table, the basis, the matrix, the formed events, the batch's
/// events among them from `lo` to `hi` and the counts of those before `lo`,
/// where its plan and its built rows' entries go, the round, the owners,
/// and the batch's chunks of `chunk` places over its `entries` entries.
struct Lookups<'a, F: Field, M: Format, D: Module> {
    table: &'a Table<M>,
    basis: &'a Basis<F, D>,
    m: &'a Matrix,
    formed: &'a Formed,
    lo: usize,
    hi: usize,
    before: [u64; 4],
    plan: Plan,
    dest: Dest,
    round: u32,
    owners: usize,
    chunk: usize,
    entries: usize,
}

impl<F: Field, M: Format, D: Module> Lookups<'_, F, M, D> {
    /// Count x of the batch's events before event k of `formed`, k from
    /// `lo` on.
    fn counted(&self, x: usize, k: usize) -> usize {
        (self.formed.counts[x].before(k) - self.before[x]).narrow()
    }

    /// The first of the batch's events whose first entry lies at place p
    /// or past it, else `hi`. Event k's first place is the batch's entries
    /// before it, so the event after the first whose entries through it
    /// reach p.
    fn first_at(&self, p: usize) -> usize {
        if p == 0 {
            return self.lo;
        }
        let past = self.before[ENTRIES] + (p - 1) as u64;
        (self.formed.counts[ENTRIES].first_past(self.lo, past) + 1).min(self.hi)
    }

    /// The plan and the lookups of chunk c into `out`, emptied first, with
    /// `words` of the format's words for a multiplier the table lacks: the
    /// plan of the batch's events whose first entry lies in the chunk, and
    /// in the last chunk of those past it (`plan`); then each piece of a row
    /// in the chunk looked up (`Table::row_lookups`,
    /// `Table::kept_lookups`), a built row's held entries written at their
    /// entries, and every other entry routed to its monomial's owner; a
    /// product past the format's degree marks `out`. The rows the plan took
    /// from the matrix before.
    fn chunk(&self, c: usize, out: &mut ChunkOut, words: &mut [M::Word]) -> usize {
        let Lookups {
            table,
            basis,
            m,
            formed,
            lo,
            hi,
            ..
        } = *self;
        out.clear();
        let (start, end) = (c * self.chunk, ((c + 1) * self.chunk).min(self.entries));
        let last = (c + 1) * self.chunk >= self.entries;
        let taken = self.plan(
            self.first_at(start),
            if last { hi } else { self.first_at(end) },
        );
        // The first event that reaches into the chunk, its first place, and
        // its built row's first entry past the batch's start.
        let first = formed.counts[ENTRIES].first_past(lo, self.before[ENTRIES] + start as u64);
        let (mut q, mut built) = (self.counted(ENTRIES, first), self.counted(BUILT, first));
        for (k, event) in formed.events.iter().enumerate().take(hi).skip(first) {
            if q >= end {
                break;
            }
            let (p, at) = (q, self.plan.at + built);
            q += event.len;
            built += event.built();
            let (k0, k1) = (start.max(p) - p, end.min(p + event.len) - p);
            if k0 == k1 {
                continue;
            }
            let mut sink = Sink {
                q: p + k0,
                at: None,
                dest: self.dest,
                out: &mut *out,
                event: k - lo,
                term: k0,
                owners: self.owners,
            };
            match event.kind {
                Kind::Built { .. } => {
                    sink.at = Some(at + k0);
                    let terms = &basis.element(event.source.element(m)).monomials[k0..k1];
                    let t = row_factor(table, basis, m, event, words);
                    // SAFETY: the element's monomials are ids of the run's
                    // table, and the multiplier, read from it or formed,
                    // holds the format's words.
                    let looked = unsafe { table.row_lookups(&t, terms, self.round, &mut sink) };
                    if looked.is_err() {
                        sink.out.overflow = true;
                    }
                }
                Kind::Taken(taken) => {
                    // SAFETY: the formation found the row in the matrix
                    // before, which no build drops between the formation and
                    // the batch save where it forms the events again, and k1
                    // lies within its entries.
                    let ids = unsafe { m.kept_monomials(taken, k0, k1) };
                    table.kept_lookups(ids, self.round, &mut sink);
                }
                Kind::Rejected => {}
            }
        }
        taken
    }

    // symbolic-eight-threads-wall.6 design-checked -- the lookups' parts write the plan of the events that start in their chunks at the places the counts' prefix sums give (gokavarapu-2026 §4.3, attributes the prefix sums to Blelloch 1990 [Blelloch90]), not the plan on the call's thread, nor a run of its own over the crew before the lookups (log 0234-3)
    /// Writes the plan of the batch's events from k0 to k1 of `formed`
    /// (`Plan`), the places from the counts of the events before k0 and
    /// each event's own after: each event at its index in the batch, with
    /// its place q, its row, and a built row's first entry; a found row's
    /// `RowSource`, a multiplier or a signature product the table lacks
    /// named `MonoId::NONE` until the seal (`Waves::name`), and its
    /// signature where the signature run gives one; a built or taken row's
    /// span; and a taken row's mark in the matrix before. The rows taken.
    fn plan(&self, k0: usize, k1: usize) -> usize {
        let Lookups {
            formed, lo, plan, ..
        } = *self;
        let (mut q, mut built) = (self.counted(ENTRIES, k0), self.counted(BUILT, k0));
        let (mut row, mut span) = (self.counted(ROWS, k0), self.counted(SPANS, k0));
        let mut taken = 0;
        let named = |lookup| match lookup {
            Lookup::Found(id) => id,
            Lookup::Absent { .. } => MonoId::NONE,
        };
        for (k, event) in formed.events.iter().enumerate().take(k1).skip(k0) {
            let mut event = *event;
            event.q = q;
            match event.source {
                Source::Given(r) => event.row = r,
                Source::Found(_, hit) => match event.kind {
                    Kind::Rejected => {}
                    Kind::Built { .. } | Kind::Taken(_) => {
                        event.row = plan.row + row;
                        // SAFETY: the row's place, its rows before it in the
                        // batch, is this event's alone and lies within the
                        // room the batch reserved for its rows.
                        unsafe {
                            plan.rows.write(
                                row,
                                RowSource {
                                    element: hit.element,
                                    multiplier: named(hit.multiplier),
                                },
                            );
                        }
                        match hit.sig {
                            SigFound::Below(sig, product) => {
                                debug_assert!(plan.sigs.is_some(), "a signature in the plain run");
                                if let Some(sigs) = plan.sigs {
                                    let sig = Sig {
                                        monomial: named(product),
                                        index: sig.index,
                                    };
                                    // SAFETY: as the row's, whose signature
                                    // it is.
                                    unsafe { sigs.write(row, sig) };
                                }
                            }
                            SigFound::Plain | SigFound::Above(..) | SigFound::Overflow => {}
                        }
                        row += 1;
                    }
                },
            }
            match event.kind {
                Kind::Built { .. } => {
                    let at = plan.at + built;
                    event.kind = Kind::Built { at };
                    // SAFETY: the span's place, the batch's spans before it,
                    // is this event's alone and lies within the room the
                    // batch reserved for its spans.
                    unsafe { plan.spans.write(span, (at, at + event.len)) };
                    span += 1;
                }
                Kind::Taken(t) => {
                    // SAFETY: as a built row's span.
                    unsafe { plan.spans.write(span, (t.from, t.to)) };
                    debug_assert!(plan.marks.is_some(), "a row taken from no matrix before");
                    if let Some(marks) = plan.marks {
                        // SAFETY: the formation found the row in the matrix
                        // before, which the build still holds, and each of
                        // its rows is taken by one event alone.
                        unsafe { marks.mark(t, event.row) };
                    }
                    span += 1;
                    taken += 1;
                }
                Kind::Rejected => {}
            }
            q += event.len;
            built += event.built();
            // SAFETY: the event's index in the batch is its alone and lies
            // within the room the batch reserved for its events.
            unsafe { plan.events.write(k - lo, event) };
        }
        taken
    }
}

/// What the staging of a product batch reads, which its parts share: the
/// table, the basis, the matrix, the batch's events, and its chunks'
/// outputs.
struct Staging<'a, F: Field, M: Format, D: Module> {
    table: &'a Table<M>,
    basis: &'a Basis<F, D>,
    m: &'a Matrix,
    events: &'a [Event],
    outs: &'a [ChunkOut],
}

/// The candidates of owner `o`, whose lacked entries are `lacked`, of the
/// chunks' outputs `outs`: its lacked entries and its misses, each a new
/// monomial at most.
fn candidates(lacked: &[Lacked], outs: &[ChunkOut], o: usize) -> usize {
    lacked.len() + outs.iter().map(|out| out.misses[o].len()).sum::<usize>()
}

/// The most bytes an owner's staging grows by a candidate of `w` words of
/// `W`: its news, which double, at twice its words, degree, hash, and key,
/// its resolution and its miss twice, and its set's four slots.
fn per_candidate<W>(w: usize) -> usize {
    let news = w * size_of::<W>() + size_of::<u32>() + 2 * size_of::<u64>();
    2 * (news + size_of::<Resolved>() + size_of::<u32>()) + 4 * size_of::<u32>()
}

impl<F: Field, M: Format, D: Module> Staging<'_, F, M, D> {
    /// The staging of owner o: its lacked entries and its misses, chunk by
    /// chunk, merged by their keys, each formed in `owned`'s words; a lacked
    /// one looked up in the table, and each the table lacks found among the
    /// owner's new monomials `news` or made the next of them
    /// (`News::intern`). A lacked entry's resolution joins `owned.resolved`,
    /// and a miss's new monomial `owned.missed`. Overflow, which ends the
    /// staging, where a candidate passes the format's degree.
    // symbolic-eight-threads.14 design-checked -- a miss of a row whose multiplier the table lacks forms the multiplier again at each miss, not once per event kept in a scratch of the owner's (the plan's), as such rows are few beside the misses (log 0202-1, _Step 1_)
    fn owner(
        &self,
        o: usize,
        owned: &mut Owned<M::Word>,
        news: &mut News<M::Word>,
    ) -> Result<(), Overflow> {
        let Staging {
            table,
            basis,
            m,
            events,
            outs,
        } = *self;
        let Owned {
            lacked,
            resolved,
            missed,
            set,
            words,
            factor,
            ..
        } = owned;
        let w = table.format().words();
        news.clear();
        resolved.clear();
        missed.clear();
        words.resize(w, M::Word::default());
        factor.resize(w, M::Word::default());
        let candidates = candidates(lacked, outs, o);
        set.clear();
        // hard-memory-ceiling.14: the stage checked every owner's growth.
        blocks::announce(blocks::growth(set, (2 * candidates).next_power_of_two()));
        set.resize((2 * candidates).next_power_of_two(), 0);
        let mut lacks = lacked.iter().copied().peekable();
        let mut misses = outs
            .iter()
            .flat_map(|out| &out.misses[o])
            .copied()
            .peekable();
        loop {
            let candidate = match (lacks.peek().copied(), misses.peek().copied()) {
                (None, None) => break,
                (Some(l), Some(miss)) if miss.key() < l.key() => Candidate::Miss(miss),
                (Some(l), Some(_) | None) => Candidate::Lacked(l),
                (None, Some(miss)) => Candidate::Miss(miss),
            };
            match candidate {
                Candidate::Lacked(l) => {
                    lacks.next();
                    let degree = match l.lack {
                        Lack::Multiplier => table.form_quotient_into(l.u, l.lead, words).degree,
                        Lack::Signature(sig) => form_sig_product(table, sig, l.lead, l.u, words)?.0,
                    };
                    debug_assert_eq!(degree, l.degree, "the degree the search gave");
                    blocks::announce(blocks::growth(resolved, 1));
                    resolved.push(match table.find_words(words, l.hash) {
                        Some(id) => Resolved::Id(id),
                        None => Resolved::New(news.intern(set, words, degree, l.hash, l.key())),
                    });
                }
                Candidate::Miss(miss) => {
                    misses.next();
                    let event = &events[miss.event as usize];
                    let t = row_factor(table, basis, m, event, factor);
                    let v = basis.element(m.rows[event.row].element).monomials[miss.term as usize];
                    let (dv, hv) = (table.degree(v), table.hash(v));
                    let degree =
                        table
                            .format()
                            .mul(t.words, t.degree, table.monomial(v), dv, words)?;
                    debug_assert_eq!(
                        miss.hash,
                        t.hash.wrapping_add(hv),
                        "the hash the lookup gave"
                    );
                    blocks::announce(blocks::growth(missed, 1));
                    missed.push(news.intern(set, words, degree, miss.hash, miss.key()));
                }
            }
        }
        Ok(())
    }
}

/// A candidate of an owner's staging: a lacked entry or a miss.
enum Candidate {
    Lacked(Lacked),
    Miss(Miss),
}

/// The lists `of` reads of every owner of `all` but o.
fn others<'k, T, K: 'k>(
    all: &'k [T],
    o: usize,
    of: impl Fn(&'k T) -> &'k [K],
) -> impl Iterator<Item = &'k [K]> {
    all.iter()
        .enumerate()
        .filter(move |&(p, _)| p != o)
        .map(move |(_, x)| of(x))
}

/// A build's state from wave to wave: its round, how its batches run, the
/// signatures of the rows it added, and the buffers of its batches, kept
/// from batch to batch.
struct Waves<W> {
    /// The round of the matrix the build makes (`Table::open`).
    round: u32,
    /// The owners a spread batch's steps run for: one on each of the call's
    /// threads, or in the test profile those `SYMBOLIC_OWNERS` names.
    owners: usize,
    /// Whether the build runs in batches: on more than one thread, and in
    /// the test profile under `SYMBOLIC_OWNERS`.
    batched: bool,
    /// Whether a spread batch's steps run over the call's crew: on more
    /// than one thread, save in the test profile under `SYMBOLIC_OWNERS`,
    /// which runs them on the call's thread.
    crewed: bool,
    /// The call's crew, from the build's first spread batch on where its
    /// steps run over it (`Budget::crew`).
    crew: Option<Arc<Crew>>,
    /// Whether every batch spreads, whatever its size (`SYMBOLIC_FORCED`).
    forced: bool,
    /// The entries of the column vector from which a batch spreads:
    /// `BUILD_MIN`, or in the test profile what `SYMBOLIC_BUILD_MIN` sets.
    build_min: usize,
    /// The most entries of a product batch beside its first row's, the most
    /// monomials of a search batch, the entries and the monomials of a
    /// chunk of each, and the sources of a chunk of a products call's
    /// events.
    batch: usize,
    search_batch: usize,
    chunk: usize,
    search_chunk: usize,
    event_chunk: usize,
    /// What the rows the build adds carry (`Search::ADDED`).
    added: Added,
    /// The signatures of the rows the build added, in the signature run.
    sigs: Vec<Sig>,
    /// The monomials of a search batch, and their finds.
    us: Vec<MonoId>,
    founds: Vec<Found>,
    /// The rows of a products call, their events from a source on, and the
    /// planned events of a spread product batch.
    sources: Vec<Source>,
    formed: Formed,
    events: Vec<Event>,
    /// The chunks' outputs; the batch's own are the first `used`.
    chunks: Vec<ChunkOut>,
    used: usize,
    /// Per owner, its lacked entries and the buffers of its steps, its new
    /// monomials, and the monomials it entered into the round.
    owned: Vec<Owned<W>>,
    news: Vec<News<W>>,
    entered: Vec<Entered>,
    /// The words a search of the loop forms; a spread step's parts form
    /// theirs in words of their own.
    words: Vec<W>,
}

impl<W: Copy + Default + Eq + Send + Sync> Waves<W> {
    /// The state of a build of round `round` under `budget`: its batches'
    /// owners the call's threads, and in the test profile what its thread's
    /// switches set.
    fn new(round: u32, budget: &Budget) -> Waves<W> {
        let threads = budget.threads().get();
        #[cfg(not(test))]
        let (owners, batched, crewed, forced, batch, chunks) =
            (threads, threads > 1, threads > 1, false, BATCH, None);
        #[cfg(test)]
        let (owners, batched, crewed, forced, batch, chunks) = {
            let owners = SYMBOLIC_OWNERS.get();
            (
                owners.unwrap_or(threads),
                owners.is_some() || threads > 1,
                owners.is_none() && threads > 1,
                SYMBOLIC_FORCED.get(),
                SYMBOLIC_BATCH.get().unwrap_or(BATCH),
                SYMBOLIC_CHUNK.get(),
            )
        };
        #[cfg(not(test))]
        let build_min = BUILD_MIN;
        #[cfg(test)]
        let build_min = SYMBOLIC_BUILD_MIN
            .get()
            .unwrap_or(if forced { 0 } else { BUILD_MIN });
        debug_assert!(
            owners > 0 && batch > 0 && chunks != Some(0),
            "{owners} owners, batches of {batch}, chunks of {chunks:?}"
        );
        Waves {
            round,
            owners,
            batched,
            crewed,
            crew: None,
            forced,
            build_min,
            batch,
            search_batch: SEARCH_BATCH.min(batch),
            chunk: chunks.unwrap_or(CHUNK.min(batch)),
            search_chunk: chunks.unwrap_or(SEARCH_CHUNK.min(batch)),
            event_chunk: chunks.unwrap_or(EVENT_CHUNK),
            added: Added::Plain,
            sigs: Vec::new(),
            us: Vec::new(),
            founds: Vec::new(),
            sources: Vec::new(),
            formed: Formed::default(),
            events: Vec::new(),
            chunks: Vec::new(),
            used: 0,
            owned: (0..owners).map(|_| Owned::default()).collect(),
            news: (0..owners).map(|_| News::default()).collect(),
            entered: (0..owners).map(|_| Entered::default()).collect(),
            words: Vec::new(),
        }
    }

    /// Whether a batch of `size` monomials or entries spreads, against the
    /// bound `min` of its kind, where the build's column vector holds
    /// `held` entries as the batch starts: where the build runs in batches,
    /// `held` reaches `build_min`, and every batch spreads or its size
    /// reaches the bound.
    // symbolic-rest-threads.3 tuned-checked -- a batch spreads only where the build's column vector holds BUILD_MIN, 2^16, entries as the batch starts, beside SEARCH_MIN and PRODUCT_MIN, not every build's batches spread, as a small build's batches each pay a crew run that their work does not earn back while a large build's come back to back: 2^16 ran faster than no bound, 2^18, and 2^20, and took the least sum of the three fields' mean d beside 2^15 and 2^17, within the noise of each other (log 0188-1, 0188-2)
    fn spreads(&self, size: usize, min: usize, held: usize) -> bool {
        self.batched && held >= self.build_min && (self.forced || size >= min)
    }

    /// Readies the crew a spread batch's steps run over, where they run over
    /// one: the call's, spawned at its first use (`Budget::crew`).
    /// `Halt::Threads` where the system refuses a helper.
    fn enlist(&mut self, budget: &mut Budget) -> Result<(), Halt> {
        if self.crewed && self.crew.is_none() {
            self.crew = Some(budget.crew()?);
        }
        Ok(())
    }

    /// Symbolic preprocessing of `m`, whose round's monomials from `leads`
    /// on are new to it, wave by wave: the given rows' products, then each
    /// wave's searches and the rows their finds give, in search batches of
    /// up to `search_batch` monomials that `search` searches. A search
    /// batch that does not spread runs the loop, each search followed by its
    /// row.
    fn preprocess<F: Field, M: Format<Word = W>, D: Module, S: Search<F, M, D>>(
        &mut self,
        table: &mut Table<M>,
        basis: &Basis<F, D>,
        m: &mut Matrix,
        budget: &mut Budget,
        search: &S,
        leads: usize,
    ) -> Result<(), Halt> {
        self.added = S::ADDED;
        self.sources.clear();
        blocks::room_for(&self.sources, m.given)?;
        self.sources.extend((0..m.given).map(Source::Given));
        self.products(table, basis, m, budget)?;
        // symbolic-threads.29 design-checked -- the monomials that wait for their search are the round's monomials themselves, read from a head, not a queue of their own beside them as the work stack is, since every monomial new to the round joins the round's monomials in the order it entered (`matrix::multiply`, `Matrix::take_kept`) (not measured)
        let mut head = leads;
        while head < m.monomials.len() {
            let end = m.monomials.len();
            let mut at = head;
            while at < end {
                self.us.clear();
                while at < end && self.us.len() < self.search_batch {
                    let u = m.monomials[at];
                    at += 1;
                    if search.searched(u) {
                        self.us.push(u);
                    }
                }
                if self.spreads(self.us.len(), SEARCH_MIN, m.cols.len()) {
                    self.searches(table, basis, budget, search)?;
                    self.products(table, basis, m, budget)?;
                } else {
                    for k in 0..self.us.len() {
                        let u = self.us[k];
                        let found = search.find(table, basis, u, &mut self.words);
                        if let Some((row, sig)) = apply(table, basis, &found, budget)? {
                            self.add(table, basis, m, budget, u, row, sig)?;
                        }
                    }
                }
            }
            head = end;
        }
        Ok(())
    }

    // symbolic-threads.6 design-checked -- each search of a batch reads the table alone and returns the units the loop spends for it, not the searches inside the rows' lookups, each new product searched where it is met (pearce-2026 §2.1), as a wave's waiting monomials are known as it starts and the searches take a large share of the builds' time (log 0186-1)
    /// The search batch `us`, each search reading the table alone, its
    /// chunks of `search_chunk` monomials taken by the parts over the crew
    /// where the build has one: the rows its finds give become the sources
    /// of the product batches, and the call's thread spends the searches'
    /// units after them. `Halt::Threads` where the system refuses a helper;
    /// a stop where the budget's check stops the call.
    fn searches<F: Field, M: Format<Word = W>, D: Module, S: Search<F, M, D>>(
        &mut self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        budget: &mut Budget,
        search: &S,
    ) -> Result<(), Halt> {
        spread();
        self.enlist(budget)?;
        let Waves {
            us,
            founds,
            sources,
            crew,
            search_chunk,
            ..
        } = self;
        founds.clear();
        blocks::room_for(founds, us.len())?;
        founds.extend(us.iter().map(|&u| Found {
            u,
            units: 0,
            hit: None,
        }));
        {
            let pieces: Vec<Mutex<&mut [Found]>> =
                founds.chunks_mut(*search_chunk).map(Mutex::new).collect();
            // symbolic-threads.16 cited-checked: pearce-2026 §2.2 -- threads acquire work from a global structure as opposed to being assigned work in advance, which is key to good timings on small problems and small steps
            let next = AtomicUsize::new(0);
            let part = |_: usize| {
                let mut words = Vec::new();
                while let Some(piece) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) {
                    for found in lock(piece).iter_mut() {
                        *found = search.find(table, basis, found.u, &mut words);
                    }
                }
            };
            let crew = crew.as_deref();
            run_parts(crew, parts(crew, pieces.len()), &part);
        }
        sources.clear();
        let mut units = 0;
        for found in founds.iter() {
            units += found.units;
            sources.extend(found.hit.map(|hit| Source::Found(found.u, hit)));
        }
        // symbolic-threads.18 design-checked -- the call's thread spends each spread step's units after the step, the searches' at Site::Divisors, the rows' ticks, and PRODUCT an entry at Site::Products, the units the loop spends, not units the helpers count for the call's thread during the step (reduce-threads.9), as a step's work is bounded (not measured)
        budget.spend(units, Site::Divisors)?;
        Ok(())
    }

    // symbolic-eight-threads-wall.2 design-checked -- the events of every source of a products call from the next unformed one on are formed at once and stay until the matrix before is dropped, a drop forming them again from the batch's first source on, as an event reads the table, the basis, and the matrix before, which the build writes between its formation and its batch only where it drops the matrix before, not the events of one batch formed per batch (not measured)
    // symbolic-eight-threads-wall.8 design-checked -- one path: the parts of a formation run one after another on the call's thread where it does not spread, and the batch's extent, its test of each event, and its plan on the call's thread go, not the old extent and plan kept for the builds that do not spread (not measured)
    /// The rows of `sources` in product batches, each of the rows from
    /// where the last ended that its cut takes (`cut`), their events formed
    /// first (`form`) and formed again from the batch's first source where
    /// the matrix before was dropped since: spread where its entries reach
    /// `PRODUCT_MIN` and the column vector's `build_min` (`spreads`), else
    /// the loop, row by row. A build that runs in no batches runs the loop
    /// over every row, with no events.
    fn products<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &mut Table<M>,
        basis: &Basis<F, D>,
        m: &mut Matrix,
        budget: &mut Budget,
    ) -> Result<(), Halt> {
        if !self.batched {
            for k in 0..self.sources.len() {
                let source = self.sources[k];
                self.serial(table, basis, m, budget, source)?;
            }
            return Ok(());
        }
        let mut next = 0;
        while next < self.sources.len() {
            if next == 0 || self.formed.held && !m.holds_before() {
                self.form(table, basis, m, budget, next)?;
            }
            let (end, entries) = self.cut(table, basis, m, budget, next)?;
            if self.spreads(entries, PRODUCT_MIN, m.cols.len()) {
                self.batch(table, basis, m, budget, next..end, entries)?;
            } else {
                for k in next..end {
                    let source = self.sources[k];
                    self.serial(table, basis, m, budget, source)?;
                }
            }
            next = end;
        }
        Ok(())
    }

    // symbolic-eight-threads-wall.1 cited-checked: gokavarapu-2026 §4.3, attributes the prefix sums to Blelloch 1990 [Blelloch90] -- dynamic growth is replaced by two-pass planning: per-row sizes are computed first, then global offsets by a prefix sum, then a fill into disjoint, contiguous segments
    /// Forms the events of the sources from `from` on into `formed`, each
    /// as the loop would meet it now (`Waves::event`), with their counts
    /// (`Event::counts`): parts take chunks of `event_chunk` sources from a
    /// counter and write each chunk's events and counts (`Counts::fill`),
    /// over the crew where the sources reach `EVENT_SPREAD` and the build's
    /// batches may spread (`spreads`), else one part on the call's thread;
    /// then the call's thread sums the chunks (`Counts::seal`).
    /// `Halt::Threads` where the system refuses a helper.
    fn form<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        m: &Matrix,
        budget: &mut Budget,
        from: usize,
    ) -> Result<(), Halt> {
        let n = self.sources.len() - from;
        let spread = self.spreads(n, EVENT_SPREAD, m.cols.len());
        if spread {
            self.enlist(budget)?;
        }
        let Waves {
            sources,
            formed,
            crew,
            event_chunk,
            ..
        } = self;
        let (sources, chunk) = (&sources[from..], *event_chunk);
        formed.from = from;
        formed.held = m.holds_before();
        // symbolic-eight-threads-wall.14 design-checked -- the formed events and their counts keep their vectors from one products call to the next, each cut or grown to the call's sources and every element written by the part that forms its chunk, not cleared and filled anew at each call, a second write of every event and count (not measured)
        blocks::room_for(&formed.events, n.saturating_sub(formed.events.len()))?;
        formed.events.resize(n, Event::UNFORMED);
        for counts in &mut formed.counts {
            counts.reset(n, chunk);
        }
        {
            let [entries, built, rows, spans] = &mut formed.counts;
            let pieces: Vec<Mutex<FormPiece<'_>>> = formed
                .events
                .chunks_mut(chunk)
                .zip(entries.chunks_mut())
                .zip(built.chunks_mut())
                .zip(rows.chunks_mut())
                .zip(spans.chunks_mut())
                .enumerate()
                .map(|(c, ((((events, e), b), r), s))| {
                    Mutex::new((c * chunk, events, [e, b, r, s]))
                })
                .collect();
            // symbolic-eight-threads-wall.10 cited-checked: pearce-2026 §2.2 -- threads acquire work from a global structure as opposed to being assigned work in advance, which is key to good timings on small problems and small steps
            let next = AtomicUsize::new(0);
            let part = |_: usize| {
                while let Some(piece) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut piece = lock(piece);
                    let (start, events, counts) = &mut *piece;
                    for (event, &source) in events.iter_mut().zip(&sources[*start..]) {
                        *event = Waves::event(table, basis, m, source);
                    }
                    for (x, local) in counts.iter_mut().enumerate() {
                        Counts::fill(local, events.iter().map(|event| event.counts()[x]));
                    }
                }
            };
            let crew = if spread { crew.as_deref() } else { None };
            run_parts(crew, parts(crew, pieces.len()), &part);
        }
        for counts in &mut formed.counts {
            counts.seal();
        }
        Ok(())
    }

    /// What the loop on one thread does for `source`: a given row
    /// multiplied, or a find's stores, its row, and the row taken or
    /// multiplied (`store`).
    fn serial<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &mut Table<M>,
        basis: &Basis<F, D>,
        m: &mut Matrix,
        budget: &mut Budget,
        source: Source,
    ) -> Result<(), Halt> {
        match source {
            Source::Given(r) => {
                let row = m.rows[r];
                matrix::multiply(table, basis, row, self.round, m, budget)
            }
            Source::Found(u, hit) => {
                let found = Found {
                    u,
                    units: 0,
                    hit: Some(hit),
                };
                match store(table, basis, &found, budget)? {
                    Some((row, sig)) => self.add(table, basis, m, budget, u, row, sig),
                    None => Ok(()),
                }
            }
        }
    }

    /// The loop's row `row` for the monomial u, with its signature where
    /// the signature run adds it: pushed, then taken from the matrix before
    /// or multiplied.
    #[allow(
        clippy::too_many_arguments,
        reason = "the table, basis, and matrix the row joins, the budget, and the row with its monomial and signature, none of which belongs with another"
    )]
    fn add<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &mut Table<M>,
        basis: &Basis<F, D>,
        m: &mut Matrix,
        budget: &mut Budget,
        u: MonoId,
        row: RowSource,
        sig: Option<Sig>,
    ) -> Result<(), Halt> {
        blocks::room_for(&m.rows, 1)?;
        blocks::room_for(&self.sigs, usize::from(sig.is_some()))?;
        m.rows.push(row);
        self.sigs.extend(sig);
        if !m.take_kept(table, u, row, self.round, budget)? {
            matrix::multiply(table, basis, row, self.round, m, budget)?;
        }
        Ok(())
    }

    /// The event of `source` as the loop would meet it now: a row built, a
    /// row taken, or a reducer rejected, and its entries. It reads alone. A
    /// multiplier the table lacked at the search is no row's of the matrix
    /// before, whose multipliers the table held as the build began.
    fn event<F: Field, M: Format<Word = W>, D: Module>(
        table: &Table<M>,
        basis: &Basis<F, D>,
        m: &Matrix,
        source: Source,
    ) -> Event {
        let built = |element: ElementId| {
            (
                Kind::Built { at: 0 },
                basis.element(element).monomials.len(),
            )
        };
        let (kind, len) = match source {
            Source::Given(r) => built(m.rows[r].element),
            Source::Found(u, hit) => match hit.sig {
                SigFound::Above(..) | SigFound::Overflow => (Kind::Rejected, 0),
                SigFound::Plain | SigFound::Below(..) => {
                    let taken = match hit.multiplier {
                        Lookup::Found(multiplier) => m.kept_row(
                            table,
                            u,
                            RowSource {
                                element: hit.element,
                                multiplier,
                            },
                        ),
                        Lookup::Absent { .. } => None,
                    };
                    match taken {
                        Some(taken) => (Kind::Taken(taken), taken.len()),
                        None => built(hit.element),
                    }
                }
            },
        };
        Event {
            source,
            kind,
            row: 0,
            q: 0,
            len,
        }
    }

    // symbolic-eight-threads-wall.3 practice-checked: binary search -- the batch ends at the first event whose count through it passes its bound, found over the chunks' counts and within the chunk, not each event asked in turn whether the batch takes it
    // symbolic-threads.14 design-checked -- a batch on a narrow vector holds no row whose entries, with the batch's before it and the round's monomials as the batch began, could pass the narrow bound, so that the vector widens at the row the loop widens it at, not the vector widened before a batch whose round's monomials and entries pass the bound (the plan's), under which a batch of BATCH entries would widen nearly every large matrix that one thread keeps narrow (not measured)
    // symbolic-threads.13 design-checked -- the plan reserves at each built row what the loop reserves there and checks the row's room at its place, a row before which the matrix before's rows would be dropped ending the batch, the drop at that row, not the reservation and the room checked once for the batch, as the room reads the vector's capacity and length and the rows taken depend on where the drop comes (not measured)
    /// The product batch of the sources from `next` on, whose events are
    /// formed: the end of its sources, and its entries. The first event's
    /// width and room are decided as the loop decides them, every row
    /// before it written (`fit`, `Matrix::room`), and where its room drops
    /// the matrix before the events are formed again from it (`form`). The
    /// batch ends at the first later event past a bound, by binary search
    /// over the events' counts (`Counts::first_past`): its entries counted
    /// from the first past `batch`, and on a narrow vector past the
    /// monomials the round may still take (`narrow_bound`), or its built
    /// rows' entries past the room the vector has before the matrix before
    /// drops (`Matrix::drop_bound`). A rejected reducer adds no entry and a
    /// taken row no built entry, so the batch ends at the row where the
    /// loop would widen the vector or drop the matrix before. Size where
    /// the first row's entries pass the places a batch numbers;
    /// `Halt::Threads` where the system refuses a helper; a stop where the
    /// budget's check stops the call.
    fn cut<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        m: &mut Matrix,
        budget: &mut Budget,
        next: usize,
    ) -> Result<(usize, usize), Halt> {
        let first = self.formed.events[next - self.formed.from];
        if first.len >= PLACES {
            return Err(Halt::Size);
        }
        match first.kind {
            Kind::Built { .. } => {
                fit(&mut m.cols, m.monomials.len(), first.len, budget)?;
                let held = m.holds_before();
                m.room(first.len, budget)?;
                if held && !m.holds_before() {
                    self.form(table, basis, m, budget, next)?;
                }
            }
            Kind::Taken(_) => fit(&mut m.cols, m.monomials.len(), first.len, budget)?,
            Kind::Rejected => {}
        }
        let formed = &self.formed;
        let lo = next - formed.from;
        let before = formed.before(lo);
        let mut entries = self.batch;
        if m.cols.is_narrow() {
            entries = entries.min(narrow_bound().saturating_sub(m.monomials.len()));
        }
        let mut hi = formed.counts[ENTRIES].first_past(lo + 1, before[ENTRIES] + entries as u64);
        if let Some(drop) = m.drop_bound() {
            let room = drop.saturating_sub(m.cols.len()) as u64;
            hi = hi.min(formed.counts[BUILT].first_past(lo + 1, before[BUILT] + room));
        }
        let entries = formed.counts[ENTRIES].before(hi) - before[ENTRIES];
        Ok((formed.from + hi, entries.narrow()))
    }

    // symbolic-threads.4 cited-checked: monagan-2015 §2.4 -- the parallel symbolic preprocessing's CPU time exploded by lock contention, the new monomials clustered near its start, an unsuccessful experiment
    // symbolic-eight-threads.1 cited-checked: maier-2018 §5.5 -- a batch processed in a globally synchronized way: the elements integer sorted by their hash key, the batch and the table co-partitioned into corresponding pieces, and each piece of the insertion array scanned sequentially by one thread
    /// The product batch of the sources `sources`, of `entries` entries,
    /// spread: the room the loop makes over its rows, made at the points
    /// where it changes the capacity (`matrix::replay_room`); the plan and
    /// the lookups; the rows' ticks; the lacked entries routed, the
    /// staging, the stores readied, the stores with the entering, the seal,
    /// and the merge with the patch, each over the events in order on the
    /// call's thread or one owner a part over the crew where the build has
    /// one, as a whole making what the loop on one thread makes over the
    /// same rows: its matrix, its table id by id, and its units. Overflow
    /// where a product passes the format; `Halt::Threads` where the system
    /// refuses a helper; a limit the stores reach, or a stop where the
    /// budget's check stops the call.
    fn batch<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &mut Table<M>,
        basis: &Basis<F, D>,
        m: &mut Matrix,
        budget: &mut Budget,
        sources: Range<usize>,
        entries: usize,
    ) -> Result<(), Halt> {
        spread();
        self.enlist(budget)?;
        let (lo, hi) = (
            sources.start - self.formed.from,
            sources.end - self.formed.from,
        );
        let (before, after) = (self.formed.before(lo), self.formed.before(hi));
        let (start, built): (usize, usize) =
            (m.cols.len(), (after[BUILT] - before[BUILT]).narrow());
        let (end, counts) = (start + built, &self.formed.counts[BUILT]);
        // symbolic-eight-threads-wall.5 design-checked -- a batch's room is made at the points where the loop's room changes the capacity alone, each found by binary search over the rows' ends, not the room made row by row, nor the batch's end reserved once, which leaves another capacity where the end passes twice the capacity (not measured)
        // symbolic-threads.12 cited-checked: gokavarapu-2026 §4.3 -- dynamic growth replaced by two-pass planning: per-row sizes, global offsets by a prefix sum, then a fill into disjoint, contiguous segments
        matrix::replay_room(&mut m.cols, start, hi - lo, |i| {
            let built: usize = (counts.through(lo + i) - before[BUILT]).narrow();
            start + built
        })?;
        let overflow = self.lookups(table, basis, m, lo..hi, entries)?;
        // symbolic-eight-threads-wall.7 design-checked -- the rows of a spread product batch tick in one step after its lookups, one full check where they reach the ticks left, not a tick per row in the batch's plan nor the ticks in a loop after the run (not measured)
        budget.ticks((after[ROWS] - before[ROWS]).narrow(), Site::Products)?;
        if overflow {
            return Err(Halt::Overflow);
        }
        budget.spend(entries * PRODUCT, Site::Products)?;
        self.lack(basis);
        self.stage(table, basis, m)?;
        // The owners' entered places and monomials new to the round, a place
        // and a monomial an entry at most, each doubling, checked before the
        // stores change the table.
        blocks::fits(entries.saturating_mul(2 * (size_of::<usize>() + size_of::<Fresh>())))?;
        let (len, w) = (table.len(), table.format().words());
        let stores = table.stores(self.news.iter().map(News::len).sum(), budget)?;
        #[cfg(test)]
        self.counted(stores.placing());
        self.store(&stores, len, w);
        // SAFETY: the stores' run stored each new monomial at its rank among
        // the batch's, the owners' ranks together each of 0 to the stores'
        // count less one once, and placed every old id where the stores
        // place them, each owner its share.
        unsafe { stores.seal() };
        self.name(m);
        self.merge_patch(table, m)?;
        // SAFETY: every entry before the batch's is written, and so is each
        // of its built rows' entries, a held one by its lookup and the rest by
        // the patch; the batch's room holds `end` entries.
        unsafe { m.cols.set_len(end) };
        Ok(())
    }

    // symbolic-threads.5 cited-checked: shun-2014 §1, via maier-2018 §2 -- a hash table's operations are separated into phases with synchronization in between, those that proceed concurrently within a phase of one type, as searches mixed with insertions do not commute, which makes the table deterministic and can make it more efficient
    /// The plan and the lookups of the batch of `formed`'s events `events`,
    /// of `entries` entries, chunk by chunk of `chunk` places and at least
    /// one chunk, reading the table alone, the chunks taken by the parts
    /// over the crew where the build has one (`Lookups::chunk`): the room
    /// for the batch's events, its rows, their signatures, and its spans
    /// reserved before, and their lengths and the rows taken counted after.
    /// Whether a product passed the format's degree; a stop where
    /// `blocks::room` refuses the room.
    fn lookups<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        m: &mut Matrix,
        events: Range<usize>,
        entries: usize,
    ) -> Result<bool, Stop> {
        let (lo, hi) = (events.start, events.end);
        let (before, after) = (self.formed.before(lo), self.formed.before(hi));
        let (rows, spans): (usize, usize) = (
            (after[ROWS] - before[ROWS]).narrow(),
            (after[SPANS] - before[SPANS]).narrow(),
        );
        let signed = match self.added {
            Added::Plain => false,
            Added::Signed => true,
        };
        self.events.clear();
        blocks::room_for(&self.events, hi - lo)?;
        blocks::room_for(&m.rows, rows)?;
        blocks::room_for(&m.spans, spans)?;
        if signed {
            blocks::room_for(&self.sigs, rows)?;
        }
        self.events.reserve(hi - lo);
        m.rows.reserve(rows);
        m.spans.reserve(spans);
        if signed {
            self.sigs.reserve(rows);
        }
        let plan = Plan {
            events: Places::of(&mut self.events),
            rows: Places::of(&mut m.rows),
            sigs: signed.then(|| Places::of(&mut self.sigs)),
            spans: Places::of(&mut m.spans),
            marks: m.marks(),
            row: m.rows.len(),
            at: m.cols.len(),
        };
        let dest = Dest::of(&mut m.cols);
        let taken = AtomicUsize::new(0);
        let Waves {
            formed,
            chunks,
            used,
            round,
            owners,
            chunk,
            crew,
            ..
        } = self;
        *used = entries.div_ceil(*chunk).max(1);
        if chunks.len() < *used {
            blocks::room_for(chunks, *used - chunks.len())?;
            chunks.resize_with(*used, || ChunkOut::new(*owners));
        }
        {
            let lookups = Lookups {
                table,
                basis,
                m,
                formed,
                lo,
                hi,
                before,
                plan,
                dest,
                round: *round,
                owners: *owners,
                chunk: *chunk,
                entries,
            };
            let outs: Vec<Mutex<&mut ChunkOut>> =
                chunks[..*used].iter_mut().map(Mutex::new).collect();
            // symbolic-threads.16 cited-checked: pearce-2026 §2.2 -- threads acquire work from a global structure as opposed to being assigned work in advance, which is key to good timings on small problems and small steps
            let next = AtomicUsize::new(0);
            let part = |_: usize| {
                let mut words = vec![W::default(); table.format().words()];
                let mut took = 0;
                loop {
                    let c = next.fetch_add(1, Ordering::Relaxed);
                    let Some(out) = outs.get(c) else {
                        break;
                    };
                    took += lookups.chunk(c, &mut lock(out), &mut words);
                }
                taken.fetch_add(took, Ordering::Relaxed);
            };
            let crew = crew.as_deref();
            run_parts(crew, parts(crew, outs.len()), &part);
        }
        // SAFETY: the chunks' plans partition the batch's events, so the run
        // wrote each of its events at its index, each row the batch adds and
        // in the signature run its signature at the rows before it, and each
        // span at the spans before it, within the room reserved; the run's
        // end joined every part.
        unsafe {
            self.events.set_len(hi - lo);
            m.rows.set_len(m.rows.len() + rows);
            m.spans.set_len(m.spans.len() + spans);
            if signed {
                self.sigs.set_len(self.sigs.len() + rows);
            }
        }
        m.took_rows(taken.into_inner());
        Ok(self.chunks[..self.used].iter().any(|out| out.overflow))
    }

    /// The lacked entries, on the call's thread, the events in order: each
    /// reducer's multiplier the table lacked at its search, and then its
    /// signature product so, a rejected reducer's among them, routed to the
    /// owner of its hash (`owner`), as the loop stores them.
    fn lack<F: Field, D: Module>(&mut self, basis: &Basis<F, D>) {
        let Waves {
            events,
            owned,
            owners,
            ..
        } = self;
        for owned in owned.iter_mut() {
            owned.lacked.clear();
        }
        for (e, event) in events.iter().enumerate() {
            match event.source {
                Source::Given(_) => {}
                Source::Found(u, hit) => {
                    let lead = basis.lead(hit.element);
                    let mut route = |lack, hash, degree| {
                        owned[owner(hash, *owners)].lacked.push(Lacked {
                            event: e.narrow(),
                            u,
                            lead,
                            lack,
                            hash,
                            degree,
                        });
                    };
                    match hit.multiplier {
                        Lookup::Found(_) => {}
                        Lookup::Absent { hash, degree } => route(Lack::Multiplier, hash, degree),
                    }
                    match hit.sig {
                        SigFound::Below(sig, Lookup::Absent { hash, degree })
                        | SigFound::Above(sig, Lookup::Absent { hash, degree }) => {
                            route(Lack::Signature(sig), hash, degree);
                        }
                        SigFound::Below(_, Lookup::Found(_))
                        | SigFound::Above(_, Lookup::Found(_))
                        | SigFound::Plain
                        | SigFound::Overflow => {}
                    }
                }
            }
        }
    }

    /// The staging, one owner a part, over the crew where the build has one
    /// (`Staging::owner`). Overflow where a candidate passes the format's
    /// degree, which the lookups' check of the products' degrees rules out.
    fn stage<F: Field, M: Format<Word = W>, D: Module>(
        &mut self,
        table: &Table<M>,
        basis: &Basis<F, D>,
        m: &Matrix,
    ) -> Result<(), Halt> {
        let Waves {
            events,
            chunks,
            used,
            owned,
            news,
            owners,
            crew,
            ..
        } = self;
        {
            let outs = &chunks[..*used];
            let all: usize = (0..*owners)
                .map(|o| candidates(&owned[o].lacked, outs, o))
                .sum();
            blocks::fits(all.saturating_mul(per_candidate::<W>(table.format().words())))?;
            let staging = Staging {
                table,
                basis,
                m,
                events,
                outs,
            };
            let parts: Vec<Mutex<(&mut Owned<W>, &mut News<W>)>> = owned
                .iter_mut()
                .zip(news.iter_mut())
                .map(Mutex::new)
                .collect();
            let part = |o: usize| {
                let mut guard = lock(&parts[o]);
                let (owned, news) = &mut *guard;
                owned.overflow = staging.owner(o, owned, news).is_err();
            };
            run_parts(crew.as_deref(), *owners, &part);
        }
        if owned.iter().any(|owned| owned.overflow) {
            return Err(Halt::Overflow);
        }
        Ok(())
    }

    /// Counts in the test profile whether the batch's stores grew the slot
    /// array (`STORES_GROWN`), and its lacked entries that a new monomial of
    /// the batch resolved whose first key lies below theirs, a candidate
    /// before them having made it (`STORES_SHARED`).
    #[cfg(test)]
    fn counted(&self, grown: bool) {
        STORES_GROWN.set(STORES_GROWN.get() + usize::from(grown));
        let shared: usize = self
            .owned
            .iter()
            .zip(&self.news)
            .map(|(owned, news)| {
                let made_before = |(l, r): (&Lacked, &Resolved)| match *r {
                    Resolved::Id(_) => false,
                    Resolved::New(i) => news.keys[i as usize] < l.key(),
                };
                owned
                    .lacked
                    .iter()
                    .zip(&owned.resolved)
                    .filter(|&p| made_before(p))
                    .count()
            })
            .sum();
        STORES_SHARED.set(STORES_SHARED.get() + shared);
    }

    /// The stores and the entering, one owner a part, over the crew where
    /// the build has one, on `stores` readied for the batch's new monomials
    /// past the table's `len` monomials of `w` words: each owner ranks its
    /// new monomials among the batch's by their first keys (`ranks`), places
    /// its share of the old ids where the slot array grew, stores each new
    /// monomial at the id len plus its rank, the id the loop on one thread
    /// gives it, and takes its lacked entries' and its misses' ids. Then it
    /// walks its records chunk by chunk, in the order of their places, and
    /// enters each monomial the round does not hold: its stamp takes the
    /// round, and the monomial, its first place, and its column slot before
    /// the round join the owner's `entered`. An owner reads and writes its
    /// own monomials' records alone.
    fn store<M: Format<Word = W>>(&mut self, stores: &Stores<'_, M>, len: usize, w: usize) {
        let Waves {
            chunks,
            used,
            owned,
            news,
            entered,
            round,
            owners,
            crew,
            ..
        } = self;
        let (outs, news, round, owners) = (&chunks[..*used], &news[..], *round, *owners);
        let cells = stores.seen_cells();
        let parts: Vec<Mutex<(&mut Owned<W>, &mut Entered)>> = owned
            .iter_mut()
            .zip(entered.iter_mut())
            .map(Mutex::new)
            .collect();
        let part = |o: usize| {
            let mut guard = lock(&parts[o]);
            let (owned, entered) = &mut *guard;
            let Owned {
                resolved,
                ids,
                missed,
                ranks: rank,
                ..
            } = &mut **owned;
            let own = &news[o];
            ranks(&own.keys, others(news, o, |n| &n.keys[..]), rank);
            stores.place(len * o / owners..len * (o + 1) / owners);
            for (i, &r) in rank.iter().enumerate() {
                // SAFETY: the ranks of the owners' new monomials together are
                // each of 0 to the stores' count less one once, so this owner
                // alone stores its rank r, once, from the format's words.
                unsafe { stores.store(r as usize, own.monomial(i, w), own.degree[i], own.hash[i]) };
            }
            let id = |i: u32| MonoId::at(len + rank[i as usize] as usize);
            ids.clear();
            ids.extend(resolved.iter().map(|&r| match r {
                Resolved::Id(id) => id,
                Resolved::New(i) => id(i),
            }));
            for miss in missed.iter_mut() {
                *miss = id(*miss).raw();
            }
            entered.places.clear();
            entered.fresh.clear();
            let mut from = &missed[..];
            for out in outs {
                for &record in &out.lists[o] {
                    let id = record.id(from);
                    // SAFETY: id is a monomial of the table or of the stores,
                    // its record this owner's alone, a new one's written by
                    // this owner's store above.
                    let (stamp, column) = unsafe { cells.get(id) };
                    if stamp != round {
                        // SAFETY: as above.
                        unsafe { cells.set(id, round, column) };
                        // hard-memory-ceiling.14: the batch checked every owner's growth.
                        blocks::announce(blocks::growth(&entered.places, 1));
                        blocks::announce(blocks::growth(&entered.fresh, 1));
                        entered.places.push(record.q());
                        entered.fresh.push(Fresh { id, old: column });
                    }
                }
                from = &from[out.misses[o].len()..];
            }
        };
        run_parts(crew.as_deref(), owners, &part);
    }

    /// The seal's names, on the call's thread: each lacked multiplier's id
    /// into its row where its event makes one, and each lacked signature
    /// product's into its row's signature, as the loop names them.
    fn name(&mut self, m: &mut Matrix) {
        for owned in &self.owned {
            for (lacked, &id) in owned.lacked.iter().zip(&owned.ids) {
                let event = self.events[lacked.event as usize];
                match event.kind {
                    Kind::Rejected => {}
                    // A reducer whose row joins lies below the largest
                    // reductant signature, so its signature product is the
                    // row's signature.
                    Kind::Built { .. } | Kind::Taken(_) => match lacked.lack {
                        Lack::Multiplier => m.rows[event.row].multiplier = id,
                        Lack::Signature(_) => self.sigs[event.row - m.given].monomial = id,
                    },
                }
            }
        }
    }

    // symbolic-threads.8 design-checked -- each owner keeps its new monomials with their first place and old column slot, and the new monomials are numbered in the order of their first places over every owner, and the owners then write the routed entries' columns, not local columns numbered per owner, owner by owner, nor the call's thread writing every routed entry, as numbering by first place gives the loop's local columns, `previous`, and next wave (not measured)
    // symbolic-eight-threads.8 design-checked -- the merge runs in the patch's run, each owner placing its own monomials new to the round at their ranks by first place and writing their columns before it patches its records, not the merge on the call's thread (symbolic-threads.8, .30), nor a merge over the crew in a run of its own, as the owner of a record's monomial is the owner that entered it, so its columns are its own before it patches (not measured)
    /// The merge and the patch, one owner a part, over the crew where the
    /// build has one: each owner ranks its monomials new to the round among
    /// the batch's by their first places (`ranks`), and its monomial of rank
    /// r takes the local column P + r, P the round's monomials before the
    /// batch, which its column slot takes and at which it joins the round's
    /// monomials, the next wave's, and `previous`, as `Table::enter` enters
    /// it. Then the owner writes, at each of its records of a built row, the
    /// local column of the record's monomial. A stop where `blocks::room`
    /// refuses the room of the round's monomials, before anything changes.
    fn merge_patch<M: Format<Word = W>>(
        &mut self,
        table: &mut Table<M>,
        m: &mut Matrix,
    ) -> Result<(), Stop> {
        let p = m.monomials.len();
        debug_assert_eq!(m.previous.len(), p, "a column slot per local column");
        let fresh: usize = self.entered.iter().map(|e| e.fresh.len()).sum();
        blocks::room_for(&m.monomials, fresh)?;
        blocks::room_for(&m.previous, fresh)?;
        m.monomials.reserve(fresh);
        m.previous.reserve(fresh);
        let (monomials, previous) = (Places::of(&mut m.monomials), Places::of(&mut m.previous));
        let dest = Dest::of(&mut m.cols);
        let cells = table.seen_cells();
        let Waves {
            events,
            chunks,
            used,
            owned,
            entered,
            round,
            owners,
            crew,
            ..
        } = self;
        let (events, outs, entered, round) = (&*events, &chunks[..*used], &entered[..], *round);
        let parts: Vec<Mutex<&mut Owned<W>>> = owned.iter_mut().map(Mutex::new).collect();
        let part = |o: usize| {
            let mut owned = lock(&parts[o]);
            let Owned {
                ranks: rank,
                missed,
                ..
            } = &mut **owned;
            let own = &entered[o];
            ranks(&own.places, others(entered, o, |e| &e.places[..]), rank);
            for (f, &r) in own.fresh.iter().zip(rank.iter()) {
                let r = r as usize;
                // SAFETY: the monomial is this owner's, its record this
                // owner's alone.
                unsafe { cells.set(f.id, round, MonoId::at(p + r)) };
                // SAFETY: the ranks of the owners' monomials new to the round
                // together are each of 0 to `fresh` less one once, within the
                // room reserved, so this owner alone writes place r.
                unsafe {
                    monomials.write(r, f.id);
                    previous.write(r, f.old);
                }
            }
            // The event of the record's place.
            let mut e = 0;
            let mut from = &missed[..];
            for out in outs {
                for &record in &out.lists[o] {
                    let q = record.q();
                    while events[e].q + events[e].len <= q {
                        e += 1;
                    }
                    match events[e].kind {
                        Kind::Built { at } => {
                            // SAFETY: the record's monomial is this owner's.
                            let (_, column) = unsafe { cells.get(record.id(from)) };
                            // SAFETY: a built row's entries lie within the
                            // capacity the plan reserved, each routed one is
                            // written by its owner alone, and a narrow
                            // vector's round holds no local column past 2^16.
                            unsafe { dest.write(at + q - events[e].q, column) };
                        }
                        Kind::Taken(_) | Kind::Rejected => {}
                    }
                }
                from = &from[out.misses[o].len()..];
            }
        };
        run_parts(crew.as_deref(), *owners, &part);
        // SAFETY: the run wrote every place below `fresh` past the round's
        // monomials and past `previous`, within the room reserved.
        unsafe {
            m.monomials.set_len(p + fresh);
            m.previous.set_len(p + fresh);
        }
        Ok(())
    }
}
