//! The monomial table: every monomial of a run's polynomials, or of its
//! cofactors, stored once and named by a `MonoId`, which names it until a
//! compaction renumbers the table (`Table::compact`).

#[cfg(test)]
use std::cell::Cell;
use std::cmp::Ordering;
use std::hint::select_unpredictable;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{self, AtomicU64};

use rand_core::Rng;

use crate::Stop;
use crate::blocks;
use crate::budget::{Budget, PROBE, Site};
use crate::columns::Columns;
use crate::id::{Column, MonoId};
use crate::monomial::{ANY, Format, Overflow};
use crate::narrow::{self, Narrow, Size};
use crate::order::Order;

/// The slot of no monomial. No stored slot equals it, as no id reaches
/// `u32::MAX` (`insert`), and no tag reaches its top 32 bits (`TAG`).
pub(crate) const EMPTY_SLOT: u64 = u64::MAX;

// gf2-symbolic-speculation-time.3 design-checked -- a slot's tag is the hash's low 31 bits, so that no tag equals the top 32 bits of the empty slot and the window's selection reads no test for the empty slot, not the low 32 bits beside an empty test per slot of the window, whose masks took prototype W's lookups more instructions than the branch's (log 0178-1)
/// The bits of a hash its slot keeps as the tag: the low 31, so that no
/// tag equals the top 32 bits of `EMPTY_SLOT`.
const TAG: u64 = (1 << 31) - 1;

// gf2-symbolic-speculation-time.2 tuned-checked -- a probe selects among 3 slots from the home slot on before it tests one, not 2, whose selection the build compiled to a branch that mispredicts as the probe loop's does, nor 4, which took more instructions a lookup for fewer mispredictions spared (log 0178-1)
/// The slots from the home slot on among which a probe selects its first
/// candidate (`probe`).
pub(crate) const WINDOW: usize = 3;

#[cfg(test)]
thread_local! {
    // gf2-symbolic-speculation-time.7 design-checked -- in the test profile a thread-local sends every probe of the table to the probe loop alone, so that test code compares a call with the window and without it, not a parameter of the table nor a second probe in the test code (not measured)
    /// The test profile's choice on this thread: whether every probe runs
    /// the probe loop alone, without the window (`probe`).
    pub(crate) static WINDOW_OFF: Cell<bool> = const { Cell::new(false) };
}
// threshold-recheck.14 design-checked -- the slot array starts at 2^10 slots, not 2^9 or 2^11; neither moved the time past the margin on the tuning set (`LEARNINGS.md`, _The engine's constants measured again on the tuning set of iterations 0067 on_) (log 0074-2)
/// The slot array's capacity at the start, a power of two.
const SLOTS: usize = 1 << 10;

/// The slots per monomial below which the slot array doubles
/// (threshold-recheck.15), and the slots per entry below which the
/// substitution's sums and the names' index double theirs.
pub(crate) const LOAD: usize = 2;

// call-stop-latency.7 design-checked -- a growth of the table places its ids PLACE, 2^14, at a time and spends PROBE units an id after each chunk, not the ids placed at once (log 0138-1)
/// Ids placed, and ids a compaction walks, between two spends of a growth
/// or a compaction.
pub(crate) const PLACE: usize = 1 << 14;

// call-stop-latency.44 tuned-checked -- the slots are appended and emptied FILL, 2^22, at a time, not PLACE, 2^14, at a time, under which the compactions of Geometry.Chou.337_1-p65521 ran slower, as a chunk below glibc's threshold for non-temporal stores goes through the caches (log 0138-2)
/// Slots a growth appends, or a growth or a compaction empties, between
/// two spends.
const FILL: usize = 1 << 22;

// wide-format-products-time.4 tuned-checked -- the supports and their check begin past eight words, where the copies end, not past four or sixteen (log 0132-1, 0132-2)
/// The most words a copy of `row_products_in` is compiled for. A table
/// whose format has more keeps each monomial's support (`Table::support`),
/// and its products are looked up per term by the support check.
pub(crate) const COPIED_WORDS: usize = 8;

// `by_words!` holds an arm for each word count from 1 to `COPIED_WORDS`, so
// a change of the constant changes the macro.
const _: () = assert!(
    COPIED_WORDS == 8,
    "by_words! holds an arm for each word count from 1 to COPIED_WORDS"
);

/// `$copy` with the constant `$w` bound to the word count `$words` where
/// it lies in 1 to `COPIED_WORDS`, else `$rest`: a row's products and its
/// lookups that store nothing each run the copy for their format's words.
macro_rules! by_words {
    ($words:expr, $w:ident => $copy:expr, _ => $rest:expr) => {
        match $words {
            1 => {
                const $w: usize = 1;
                $copy
            }
            2 => {
                const $w: usize = 2;
                $copy
            }
            3 => {
                const $w: usize = 3;
                $copy
            }
            4 => {
                const $w: usize = 4;
                $copy
            }
            // wide-format-products-time.1 tuned-checked -- a copy for every word count from one to eight, not one to four with the lookup per term past four (log 0132-1, 0132-2)
            5 => {
                const $w: usize = 5;
                $copy
            }
            6 => {
                const $w: usize = 6;
                $copy
            }
            7 => {
                const $w: usize = 7;
                $copy
            }
            8 => {
                const $w: usize = 8;
                $copy
            }
            _ => $rest,
        }
    };
}

// call-stop-latency.6 design-checked -- the table's limit gains Stop, and every insertion returns the limit, so that a growth that stops returns at once, not Halt returned by the table nor a stop the table keeps for its caller's next check (not measured)
/// Why the table names no monomial for a product or for exponents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Limit {
    /// Its degree passes the format, or a pair's sugar passes `u32::MAX`
    /// (`pairs::update`).
    Overflow,
    /// The table holds as many monomials as a u32 id numbers.
    Size,
    /// A bound stopped the call: where `blocks::room` refused the
    /// insertion's growth, the table as it was; where it stopped the
    /// growth of the slot array after the insertion, the table then holds
    /// the monomial, its slot array part placed: its lookups
    /// may miss what it holds, and the stopped call drops it. Stores that
    /// stop leave the table as it was (`Table::stores`).
    Stop(Stop),
}

impl From<Overflow> for Limit {
    fn from(_: Overflow) -> Limit {
        Limit::Overflow
    }
}

impl From<Size> for Limit {
    fn from(_: Size) -> Limit {
        Limit::Size
    }
}

impl From<Stop> for Limit {
    fn from(stop: Stop) -> Limit {
        Limit::Stop(stop)
    }
}

/// What a lookup that stores nothing finds for a monomial: its id where the
/// table holds it, else the hash and the degree the table would store it
/// under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lookup {
    Found(MonoId),
    Absent { hash: u64, degree: u32 },
}

// symbolic-threads.10 design-checked -- a row whose multiplier the table lacks forms its products from the multiplier's words, degree, and hash, u's less the lead's, not the batch ended at such a row and the row and the rest built on one thread (log 0186-1)
/// A row's multiplier as its lookups read it: its words, its degree, and
/// its hash. Read from the table (`Table::factor`), or formed where the
/// table lacks it (`Table::form_quotient_into`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Factor<'a, W> {
    pub(crate) words: &'a [W],
    pub(crate) degree: u32,
    pub(crate) hash: u64,
}

// symbolic-threads.28 design-checked -- a multiplier the table holds is read at its offset in the table's words, so that a lookup's check reads the three monomials from one array, not from a slice of its own, under which `mul_unchecked` spilled to the stack at every word of its check and executed more instructions a call (log 0186-2)
/// A multiplier's words as `Table::find_product` reads them: at an offset
/// of the table's words, where the table holds it, or in words of its own.
#[derive(Clone, Copy)]
enum FactorWords<'a, W> {
    At(usize),
    Own(&'a [W]),
}

impl<'a, W> FactorWords<'a, W> {
    /// The w words, from the table's words `words` where they lie there.
    ///
    /// # Safety
    ///
    /// An offset starts w words of `words`.
    #[inline(always)]
    unsafe fn of<'w>(self, words: &'w [W], w: usize) -> &'w [W]
    where
        'a: 'w,
    {
        match self {
            // SAFETY: the caller's guarantee.
            FactorWords::At(start) => unsafe { at(words, start, w) },
            FactorWords::Own(own) => own,
        }
    }
}

/// What a row's lookups that store nothing find, term by term, k the term's
/// index in the row (`Table::row_lookups`, `Table::kept_lookups`).
pub(crate) trait LookupSink {
    /// Term k's monomial bears the round: its local column.
    fn held(&mut self, k: usize, column: MonoId);
    /// Term k's monomial is in the table under `id`, of hash `hash`, and
    /// new to the round.
    fn pending(&mut self, k: usize, id: MonoId, hash: u64);
    /// Term k's monomial is not in the table; its hash.
    fn missed(&mut self, k: usize, hash: u64);
}

// f4-gfp.14 cited-checked: monagan-2015 §2.1 -- once created, a monomial persists over the whole computation; garbage collecting them did not improve the timings; the idea attributed to Magma [16], a private communication
/// The monomials of one run, or of its cofactors, in parallel arrays
/// indexed by the id. An id names its monomial until a compaction
/// renumbers the table (`compact`), which only the plain run's rounds call.
pub(crate) struct Table<M: Format> {
    format: M,
    /// The hash multipliers, one per variable.
    multipliers: Vec<u64>,
    /// The exponent words, `format.words()` per monomial, back to back.
    words: Vec<M::Word>,
    degree: Vec<u32>,
    hash: Vec<u64>,
    mask: Vec<u32>,
    // wide-format-products-time.2 cited-checked: bigatti-1997 §7.2.1 -- when the indeterminates are many, power-products hold several zero exponents, and a bit-support of each, compared by bitwise operations, often settles a test without the exponents
    // wide-format-products-time.6 design-checked -- a table of eight words or fewer keeps no supports, 8 bytes a monomial no lookup of it reads (log 0132-2)
    // wide-format-products-time.11 cited-checked: demin-2024 §4.1 -- sparse monomial representations were not effective for problems with close to a hundred variables due to costly sparse monomial arithmetic; when the number of variables is large, exponent vectors are used
    /// Per monomial its support: bit k set where group k of its words holds
    /// a nonzero word, `group` words to a group. Empty where the format has
    /// `COPIED_WORDS` words or fewer.
    support: Vec<u64>,
    // wide-format-products-time.5 design-checked -- a support bit stands for a group of ⌈words/64⌉ consecutive words, so that one u64 covers any format, not a bit per word with formats past 64 words left to the full compare, nor a list of nonzero word indices per monomial (log 0132-2)
    /// The words of a support's group, ⌈words/64⌉, at least 1; the last
    /// group may be shorter.
    group: usize,
    // f4-gfp.19 design-checked -- a monomial's column in the current matrix is a field of its table entry, not a map from monomial to column built per matrix (not measured)
    /// The round and the column slot of each monomial (`Seen`).
    seen: Vec<Seen>,
    /// The round of the last matrix a build opened in the table, 0 for
    /// none (`open`).
    round: u32,
    /// The ids by slot, each below its tag, the hash's low 31 bits (`TAG`):
    /// `tag << 32 | id`, `EMPTY_SLOT` where none.
    slots: Vec<u64>,
    /// 64 minus log2 of the slot count: the hash shifted right by it is a
    /// slot.
    shift: u32,
    /// Exponent words of a monomial being looked up.
    scratch: Vec<M::Word>,
    /// Exponent words of a quotient a test reads (`form_divided`).
    divided: Vec<M::Word>,
}

impl<M: Format> Table<M> {
    // f4-gfp.15 cited-checked: monagan-2015 §2.1 -- h = Σ r_i e_i with random integers chosen at the outset; adding hashes made monomial multiplication 20% faster; the idea attributed to Faugère and Magma [16], a private communication
    /// An empty table whose hash multipliers are drawn from `rng`.
    pub(crate) fn new(format: M, rng: &mut impl Rng) -> Table<M> {
        let multipliers = multipliers(format.variables(), rng);
        Table {
            format,
            multipliers,
            words: Vec::new(),
            degree: Vec::new(),
            hash: Vec::new(),
            mask: Vec::new(),
            support: Vec::new(),
            group: format.words().div_ceil(u64::BITS as usize).max(1),
            seen: Vec::new(),
            round: 0,
            slots: vec![EMPTY_SLOT; SLOTS],
            shift: shift_of(SLOTS),
            scratch: vec![M::Word::default(); format.words()],
            divided: vec![M::Word::default(); format.words()],
        }
    }

    pub(crate) fn format(&self) -> &M {
        &self.format
    }

    /// The number of monomials.
    pub(crate) fn len(&self) -> usize {
        self.degree.len()
    }

    /// Whether the table keeps its monomials' supports: where its format has
    /// more than `COPIED_WORDS` words.
    fn supports(&self) -> bool {
        keeps_supports(&self.format)
    }

    // table-read-time.1 design-checked -- the table's read accessors, and the writes of a column and a stamp, index their arrays with no bounds check outside the test profile, an id the table interned as their guarantee, not a bounds check per read (log 0045-1)
    // table-read-time.2 practice-checked: safe abstraction over unsafe code (Rust) -- the accessors stay safe functions whose bodies read unchecked, the table's invariant holding the id in range, not unsafe functions whose callers each guarantee the id (not measured)
    // table-read-time.3 practice-checked: debug assertions (debug_assert!) -- the test profile checks each unchecked read's index by a debug assertion, not one assert per call in every profile (log 0031-1)
    /// The words of `id`. Each accessor of an id reads with no bounds check
    /// outside the test profile, whose debug assertions check it: an id
    /// names a monomial the table holds, and the run that compacts the
    /// table gives every id it holds its new id (`compact`).
    pub(crate) fn monomial(&self, id: MonoId) -> &[M::Word] {
        let w = self.format.words();
        // SAFETY: an id of the table lies below len(), and `words` holds w
        // words per monomial.
        unsafe { at(&self.words, id.index() * w, w) }
    }

    pub(crate) fn exponent(&self, id: MonoId, i: usize) -> u32 {
        debug_assert!(
            i < self.format.variables(),
            "variable {i} of {n}",
            n = self.format.variables()
        );
        self.format.exponent(self.monomial(id), i)
    }

    /// The exponents of `id`, one per variable, to `out`, whose length is the
    /// number of variables.
    pub(crate) fn unpack(&self, id: MonoId, out: &mut [u32]) {
        self.format.unpack(self.monomial(id), out);
    }

    /// Appends the exponents of `id`, one per variable, to `out`.
    pub(crate) fn exponents(&self, id: MonoId, out: &mut Vec<u32>) {
        let at = out.len();
        out.resize(at + self.format.variables(), 0);
        self.unpack(id, &mut out[at..]);
    }

    pub(crate) fn degree(&self, id: MonoId) -> u32 {
        // SAFETY: an id of the table lies below len(), the length of
        // `degree`.
        unsafe { *entry(&self.degree, id, "degree") }
    }

    /// The hash multiplier of variable i: a monomial's hash is the sum of
    /// its exponents times their variables' multipliers (f4-gfp.15).
    pub(crate) fn multiplier(&self, i: usize) -> u64 {
        self.multipliers[i]
    }

    pub(crate) fn hash(&self, id: MonoId) -> u64 {
        // SAFETY: an id of the table lies below len(), the length of
        // `hash`.
        unsafe { *entry(&self.hash, id, "hash") }
    }

    pub(crate) fn mask(&self, id: MonoId) -> u32 {
        // SAFETY: an id of the table lies below len(), the length of
        // `mask`.
        unsafe { *entry(&self.mask, id, "mask") }
    }

    pub(crate) fn column(&self, id: MonoId) -> MonoId {
        // SAFETY: an id of the table lies below len(), the length of
        // `seen`.
        unsafe { entry(&self.seen, id, "column").column }
    }

    pub(crate) fn set_column(&mut self, id: MonoId, column: MonoId) {
        // SAFETY: an id of the table lies below len(), the length of
        // `seen`.
        unsafe { entry_mut(&mut self.seen, id, "column").column = column };
    }

    #[cfg(test)]
    pub(crate) fn stamp(&self, id: MonoId) -> u32 {
        // SAFETY: an id of the table lies below len(), the length of
        // `seen`.
        unsafe { entry(&self.seen, id, "stamp").stamp }
    }

    #[cfg(test)]
    pub(crate) fn set_stamp(&mut self, id: MonoId, round: u32) {
        // SAFETY: an id of the table lies below len(), the length of
        // `seen`.
        unsafe { entry_mut(&mut self.seen, id, "stamp").stamp = round };
    }

    // column-index-peak.19 design-checked -- the table numbers the rounds of its matrices itself, each build opening the one past the last, not the caller's count of its rounds, whose distinctness an assertion at each build would have to guard (not measured)
    /// Opens the next round of the table, the round of the matrix a build
    /// makes: one past the last a build opened, whatever the run counts
    /// its rounds by. No monomial bears its stamp before the build enters
    /// it (`enter_seen`). Size where the rounds would pass what a u32
    /// numbers.
    pub(crate) fn open(&mut self) -> Result<u32, Size> {
        self.round = narrow::id(self.round as usize + 1)?;
        Ok(self.round)
    }

    /// Enters `id` into the matrix of round `round`, with `fresh` and
    /// `previous` (`enter_seen`): its local column, or a stop where
    /// `blocks::room` refuses their growth.
    pub(crate) fn enter(
        &mut self,
        id: MonoId,
        round: u32,
        fresh: &mut Vec<MonoId>,
        previous: &mut Vec<MonoId>,
    ) -> Result<MonoId, Stop> {
        // SAFETY: an id of the table lies below len(), the length of
        // `seen`.
        let seen = unsafe { entry_mut(&mut self.seen, id, "record") };
        enter_seen(seen, id, round, fresh, previous)
    }

    /// The entries the growable arrays hold, which `shrink_to_fit` may copy.
    pub(crate) fn held(&self) -> usize {
        self.words.len()
            + self.degree.len()
            + self.hash.len()
            + self.mask.len()
            + self.support.len()
            + self.seen.len()
    }

    /// Gives back the slack of the growable arrays. The slot array stays.
    pub(crate) fn shrink_to_fit(&mut self) {
        self.words.shrink_to_fit();
        self.degree.shrink_to_fit();
        self.hash.shrink_to_fit();
        self.mask.shrink_to_fit();
        self.support.shrink_to_fit();
        self.seen.shrink_to_fit();
    }

    // call-stop-latency.4 design-checked -- every function that does work that grows with the input takes the call's budget, the table's insertions and compaction among them, not a second handle on the bounds held by the table nor the growth taken out of the insertions to points the run calls (not measured)
    /// The id of the monomial with these exponents, one per variable. An
    /// insertion that grows the table spends the growth on `budget`
    /// (`grow`), as every insertion below does.
    pub(crate) fn intern(
        &mut self,
        exponents: &[u32],
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        let degree = self.format.encode(exponents, &mut self.scratch)?;
        self.intern_scratch(degree, budget)
    }

    // gf2-input-time.1 design-checked -- a monomial given by the exponents of the variables a parsed term names is hashed and compared over those variables alone, and encoded only where it is new, not encoded, hashed, and compared over every variable of the format (log 0158-1, 0158-3)
    /// The id of the monomial whose exponents `exponents` holds, one per
    /// variable, every nonzero one at a variable of `touched`, which names
    /// each once: its degree and hash summed over `touched`, a candidate
    /// taken where its degree and its exponents there agree, which leaves
    /// its other exponents 0, and the exponents of `touched` encoded only
    /// where the monomial is new (`Format::encode_touched`). Overflow where
    /// the degree passes the format.
    pub(crate) fn intern_touched(
        &mut self,
        exponents: &[u32],
        touched: &[usize],
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        debug_assert_eq!(
            exponents.len(),
            self.format.variables(),
            "an exponent per variable"
        );
        let degree: u64 = touched.iter().map(|&i| u64::from(exponents[i])).sum();
        if degree > u64::from(M::MAX_DEGREE) {
            return Err(Limit::Overflow);
        }
        let degree: u32 = degree.narrow();
        let hash = sum_hash(
            &self.multipliers,
            touched.iter().map(|&i| (i, exponents[i])),
        );
        let w = self.format.words();
        let format = self.format;
        let degrees = &self.degree;
        let found = self.find(hash, |words, c| {
            let at = c.index() * w;
            degrees[c.index()] == degree
                && touched
                    .iter()
                    .all(|&i| format.exponent(&words[at..at + w], i) == exponents[i])
        });
        match found {
            Ok(id) => Ok(id),
            Err(slot) => {
                self.format
                    .encode_touched(exponents, touched, &mut self.scratch)?;
                self.insert(slot, hash, degree, budget)
            }
        }
    }

    // product-lookup-time.4 design-checked -- every caller but `matrix::multiply` takes this safe door, one assert on both ids and then the unchecked lookup, not `mul` itself an unsafe fn whose callers each guarantee their ids (not measured)
    /// The id of a·b, or the limit it reaches. Panics where a or b is no id
    /// of the table.
    pub(crate) fn mul(
        &mut self,
        a: MonoId,
        b: MonoId,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        // It holds: a caller's ids come from this table, and the cofactor
        // tracking interns a run's multiplier into its own table first.
        assert!(
            a.max(b).index() < self.len(),
            "ids {a} and {b} past the table's {len} monomials",
            len = self.len()
        );
        // SAFETY: both ids lie below len(), asserted above.
        unsafe { self.mul_unchecked(a, b, budget) }
    }

    // product-lookup-time.1 design-checked -- the lookup reads the factors' degrees, hashes, and words with no bounds check per read, the caller's guarantee in its place (log 0029-3, 0031-1)
    // product-lookup-time.7 cited-checked: drepper-2007 §6.2.2 -- inlining lets the compiler optimize larger chunks of code at a time, and code that a lopsided condition rarely runs is better moved out of the main code path, where it neither pollutes the instruction cache nor disturbs prefetching
    /// The id of a·b, or the limit it reaches. Its reads have no bounds
    /// check outside the test profile, whose debug assertions check them.
    ///
    /// # Safety
    ///
    /// a and b are ids of this table: both lie below `len()`.
    #[inline]
    pub(crate) unsafe fn mul_unchecked(
        &mut self,
        a: MonoId,
        b: MonoId,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        debug_assert!(
            a.max(b).index() < self.len(),
            "ids {a} and {b} past the table's {len} monomials",
            len = self.len()
        );
        let w = self.format.words();
        let (sa, sb) = (a.index() * w, b.index() * w);
        // SAFETY: a lies below len(), the length of `degree` and of `hash`,
        // by the caller's guarantee.
        let (da, ha) = unsafe {
            (
                *self.degree.get_unchecked(a.index()),
                *self.hash.get_unchecked(a.index()),
            )
        };
        // SAFETY: a lies below len(), the length of `support` in a table
        // that keeps supports, by the caller's guarantee.
        let support = || unsafe { *self.support.get_unchecked(a.index()) };
        // SAFETY: b lies below len() by the caller's guarantee, and a's w
        // words start at sa, below w·len().
        let (degree, hash, found) =
            unsafe { self.find_product((da, ha), FactorWords::At(sa), support, b) }?;
        match found {
            Ok(id) => Ok(id),
            Err(slot) => self.mul_miss(slot, hash, (sa, da), (sb, degree - da), budget),
        }
    }

    /// The lookup of t·u, storing nothing, t of degree `dt`, hash `ht`, and
    /// words `tw`: the product's degree, its hash, and its id where the
    /// table holds it, else the empty slot where it would stand. Overflow
    /// where the degree passes the format. In a table that keeps supports a
    /// candidate is checked by the support check on t's words, t's support
    /// what `support` gives, which no other table asks (`is_product_on`),
    /// else by `is_product`. `mul_unchecked` and the lookups per term take
    /// it.
    ///
    /// # Safety
    ///
    /// u is an id of this table, and `tw` names the format's words: at an
    /// offset that starts a monomial of the table, or of its own.
    #[inline(always)]
    unsafe fn find_product(
        &self,
        (dt, ht): (u32, u64),
        tw: FactorWords<'_, M::Word>,
        support: impl FnOnce() -> u64,
        u: MonoId,
    ) -> Result<(u32, u64, Result<MonoId, usize>), Overflow> {
        let w = self.format.words();
        debug_assert!(
            u.index() < self.len(),
            "id {u} past the table's {len} monomials",
            len = self.len()
        );
        let ui = u.index();
        // SAFETY: u lies below len(), the length of `degree` and of `hash`,
        // by the caller's guarantee.
        let (du, hu) = unsafe { (*self.degree.get_unchecked(ui), *self.hash.get_unchecked(ui)) };
        let degree = dt + du;
        if degree > M::MAX_DEGREE {
            return Err(Overflow);
        }
        let hash = ht.wrapping_add(hu);
        let su = ui * w;
        // wide-format-products-time.10 design-checked -- the check is chosen per table by its format's words, not per lookup by the joint support's bits against the word count, which the baseline x86-64 build counts without `popcnt` (log 0132-1, 0132-2)
        let found = if self.supports() {
            debug_assert_eq!(self.support.len(), self.len(), "a support per monomial");
            // SAFETY: u lies below len(), the length of `support` in a table
            // that keeps supports, by the caller's guarantee.
            let joint = support() | unsafe { *self.support.get_unchecked(ui) };
            self.find(hash, |words, c| {
                // SAFETY: u lies below len() by the caller's guarantee, so
                // its w words below w·len(), an offset of `tw` starts a
                // monomial's w words, and c is an id from a slot, below len()
                // (`find`).
                unsafe {
                    let (t, u) = (tw.of(words, w), at(words, su, w));
                    self.is_product_on(t, u, words, c, joint, degree)
                }
            })
        } else {
            self.find(hash, |words, c| {
                // SAFETY: u lies below len() by the caller's guarantee, an
                // offset of `tw` starts a monomial's w words, and c is an id
                // from a slot, below len() (`find`).
                let (t, u, c) = unsafe {
                    (
                        tw.of(words, w),
                        at(words, su, w),
                        at(words, c.index() * w, w),
                    )
                };
                self.format.is_product(t, u, c)
            })
        };
        Ok((degree, hash, found))
    }

    // wide-format-products-time.3 invented-checked -- a candidate c for a·b is accepted where its degree is the factors' sum and its words agree with a·b's on the groups the joint support marks, the words outside zero by the degrees, not by `is_product` over every word (log 0132-1, 0132-2)
    /// Whether c, the monomial of id `c` whose words lie in `words`, is the
    /// product of the monomials of words `tw` and `uw`, whose degrees sum to
    /// `degree` and whose supports join to `joint`. Outside the groups
    /// `joint` marks both factors hold zero words. Where c's degree is
    /// `degree` and its words on those groups are the product's, its lanes
    /// there sum to `degree`, so its lanes outside sum to 0 and, none being
    /// negative, are 0: c is the product (`Format`).
    ///
    /// # Safety
    ///
    /// `tw` and `uw` hold the format's words, `words` is the table's words,
    /// and c is an id of this table, which keeps supports.
    #[inline(always)]
    unsafe fn is_product_on(
        &self,
        tw: &[M::Word],
        uw: &[M::Word],
        words: &[M::Word],
        c: MonoId,
        joint: u64,
        degree: u32,
    ) -> bool {
        let (w, group) = (self.format.words(), self.group);
        let sc = c.index() * w;
        debug_assert!(
            self.supports() && tw.len() == w && uw.len() == w && sc + w <= words.len(),
            "factors of {la} and {lb} words and words {sc} of {w} in a table of {len} words",
            la = tw.len(),
            lb = uw.len(),
            len = words.len()
        );
        // SAFETY: sc starts the w words of an id of this table, by the
        // caller's guarantee.
        let full = || unsafe { self.format.is_product(tw, uw, at(words, sc, w)) };
        // SAFETY: c lies below len(), the length of `degree`, by the
        // caller's guarantee.
        if unsafe { *entry(&self.degree, c, "degree") } != degree {
            debug_assert!(!full(), "the degree refused the product, id {c}");
            return false;
        }
        let mut groups = joint;
        while groups != 0 {
            let k = groups.trailing_zeros() as usize;
            groups &= groups - 1;
            for i in k * group..((k + 1) * group).min(w) {
                // SAFETY: a group of a support lies below the w words, which
                // `tw` and `uw` hold and sc starts in `words`.
                let (of_a, of_b, of_c) = unsafe {
                    (
                        *tw.get_unchecked(i),
                        *uw.get_unchecked(i),
                        *words.get_unchecked(sc + i),
                    )
                };
                if M::mul_word(of_a, of_b) != of_c {
                    debug_assert!(!full(), "the support check refused the product, id {c}");
                    return false;
                }
            }
        }
        debug_assert!(full(), "the support check accepted id {c}, no product");
        true
    }

    // wide-format-products-time.8 design-checked -- a miss forms the product over every word, `Format::mul`, not the scratch zeroed and the joint support's words summed, as a miss comes once per new monomial (log 0132-1, 0132-2)
    /// The miss of `mul_unchecked` and of `row_products_in`: forms the
    /// product of the factors whose words start at the offsets given, of
    /// the degrees given, and stores it at the empty slot `slot`. In
    /// `mul_unchecked` only a miss computes the exponents.
    #[inline(never)]
    fn mul_miss(
        &mut self,
        slot: usize,
        hash: u64,
        (sa, da): (usize, u32),
        (sb, db): (usize, u32),
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        let w = self.format.words();
        self.format.mul(
            &self.words[sa..sa + w],
            da,
            &self.words[sb..sb + w],
            db,
            &mut self.scratch,
        )?;
        self.insert(slot, hash, da + db, budget)
    }

    // matrix-build-time.1 practice-checked: loop-invariant code motion (hoisting) -- a row's products are looked up by one method of the table, which reads the multiplier's degree, hash, and words once per row, not `mul_unchecked` per term, which reads them at every term (log 0037-1)
    /// The products of one row: t·u for each u of `monomials`, in order,
    /// each entered into the matrix of round `round` (`enter_seen`, with
    /// `fresh` and `previous`), and its local column appended to `cols`
    /// at the vector's width. Where `cols` is narrow, the caller keeps the
    /// round's local columns below 2^16, which the test profile asserts at
    /// each entry (`Column::of`). The limit where a product reaches one:
    /// `cols`, `fresh`, and `previous` then hold what the products before
    /// it gave, and the table stores nothing for it, save as `Limit::Stop`
    /// says. A stop where a product's entry into the round stops the call:
    /// `fresh` and `previous` then hold what the products before it gave,
    /// and `cols` none of the row's. The ids are those
    /// `mul` gives. Where t is the unit monomial, each product is u itself,
    /// entered with no lookup (`unit_row`).
    ///
    /// # Safety
    ///
    /// t and every u of `monomials` are ids of this table.
    #[allow(
        clippy::too_many_arguments,
        reason = "the row's multiplier and monomials, its round, the three vectors it fills, and the budget its growth spends on, none of which belongs with another"
    )]
    pub(crate) unsafe fn row_products(
        &mut self,
        t: MonoId,
        monomials: &[MonoId],
        round: u32,
        cols: &mut Columns,
        fresh: &mut Vec<MonoId>,
        previous: &mut Vec<MonoId>,
        budget: &mut Budget,
    ) -> Result<(), Limit> {
        // SAFETY: the caller's guarantee, and each copy writes at the
        // vector's width.
        unsafe {
            if cols.is_narrow() {
                self.row_products_as::<u16>(t, monomials, round, cols, fresh, previous, budget)
            } else {
                self.row_products_as::<MonoId>(t, monomials, round, cols, fresh, previous, budget)
            }
        }
    }

    /// `row_products` for columns of width `I`, the width of `cols`.
    ///
    /// # Safety
    ///
    /// As `row_products`, and `I` is the width of `cols`.
    #[inline(always)]
    #[allow(
        clippy::too_many_arguments,
        reason = "the row's multiplier and monomials, its round, the three vectors it fills, and the budget its growth spends on, none of which belongs with another"
    )]
    unsafe fn row_products_as<I: Column>(
        &mut self,
        t: MonoId,
        monomials: &[MonoId],
        round: u32,
        cols: &mut Columns,
        fresh: &mut Vec<MonoId>,
        previous: &mut Vec<MonoId>,
        budget: &mut Budget,
    ) -> Result<(), Limit> {
        // gf2-build-rest-time.1 design-checked -- a row whose multiplier is the unit monomial takes each of its monomials as its product, entered into the round with no lookup, not the lookup per term, which hashes, forms, probes, and compares a product equal to its factor (log 0161-1, 0161-2)
        if self.degree(t) == 0 {
            // SAFETY: the caller's guarantee, and `I` is the width of
            // `cols`.
            unsafe { self.unit_row::<I>(monomials, round, cols, fresh, previous)? };
            return Ok(());
        }
        // SAFETY: the caller's guarantee.
        unsafe {
            self.row_products_by_lookup::<I>(t, monomials, round, cols, fresh, previous, budget)
        }
    }

    /// `row_products_as` where t is not the unit monomial: each product
    /// looked up, by the copy for the format's word count.
    ///
    /// # Safety
    ///
    /// As `row_products_as`.
    // gf2-build-rest-time.3 design-checked -- the lookups' dispatch by the format's word count stands in a function of its own under #[inline(never)], not inlined into row_products_as beside its test of the unit monomial, where the lookup loop ran more instructions a term on every row (log 0161-2)
    #[inline(never)]
    #[allow(
        clippy::too_many_arguments,
        reason = "the row's multiplier and monomials, its round, the three vectors it fills, and the budget its growth spends on, none of which belongs with another"
    )]
    unsafe fn row_products_by_lookup<I: Column>(
        &mut self,
        t: MonoId,
        monomials: &[MonoId],
        round: u32,
        cols: &mut Columns,
        fresh: &mut Vec<MonoId>,
        previous: &mut Vec<MonoId>,
        budget: &mut Budget,
    ) -> Result<(), Limit> {
        // matrix-build-time.2 cited-checked: demin-2024 §4.1 -- the monomial representation is selected at the start of the computation, and the specialized functions that implement monomial arithmetic are then just-in-time compiled and inlined, which relocates the work from running time to compile time
        // SAFETY: the caller's guarantee, and each copy runs on the format
        // of its word count.
        unsafe {
            by_words!(
                self.format.words(),
                W => self.row_products_in::<W, I>(t, monomials, round, cols, fresh, previous, budget),
                _ => self.row_products_per_term::<I>(t, monomials, round, cols, fresh, previous, budget)
            )
        }
    }

    /// `row_products` where the multiplier is the unit monomial, into
    /// columns of width `I`: each u of `monomials` entered into the round
    /// as it stands (`enter`), its local column appended to `cols`.
    ///
    /// # Safety
    ///
    /// Every u of `monomials` is an id of this table, and `I` is the width
    /// of `cols`.
    unsafe fn unit_row<I: Column>(
        &mut self,
        monomials: &[MonoId],
        round: u32,
        cols: &mut Columns,
        fresh: &mut Vec<MonoId>,
        previous: &mut Vec<MonoId>,
    ) -> Result<(), Stop> {
        cols.reserve(monomials.len())?;
        let out = cols.as_mut_ptr::<I>();
        let mut len = cols.len();
        for &u in monomials {
            let column = self.enter(u, round, fresh, previous)?;
            // SAFETY: `len` lies below the length before the row plus the
            // row's terms, which `reserve` made room for, and `I` is the
            // vector's width.
            unsafe { out.add(len).write(I::of(column.index())) };
            len += 1;
        }
        // SAFETY: the entries before `len` are written, and `len` lies
        // within the capacity reserved.
        unsafe { cols.set_len(len) };
        Ok(())
    }

    // column-index-peak.20 design-checked -- the lookup per term writes its row through the column vector's writer, the row reserved once, not a push per term at the vector's width, which would be a second writer of the entries beside the copies' (not measured)
    /// `row_products` by `mul_unchecked` per term.
    ///
    /// # Safety
    ///
    /// As `row_products_as`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the row's multiplier and monomials, its round, the three vectors it fills, and the budget its growth spends on, none of which belongs with another"
    )]
    unsafe fn row_products_per_term<I: Column>(
        &mut self,
        t: MonoId,
        monomials: &[MonoId],
        round: u32,
        cols: &mut Columns,
        fresh: &mut Vec<MonoId>,
        previous: &mut Vec<MonoId>,
        budget: &mut Budget,
    ) -> Result<(), Limit> {
        cols.reserve(monomials.len())?;
        let out = cols.as_mut_ptr::<I>();
        let mut len = cols.len();
        for &u in monomials {
            // SAFETY: the caller's guarantee.
            let id = match unsafe { self.mul_unchecked(t, u, budget) } {
                Ok(id) => id,
                Err(limit) => {
                    // SAFETY: the entries before `len` are written, and
                    // `len` lies within the capacity reserved.
                    unsafe { cols.set_len(len) };
                    return Err(limit);
                }
            };
            let column = self.enter(id, round, fresh, previous)?;
            // SAFETY: `len` lies below the length before the row plus the
            // row's terms, which `reserve` made room for, and `I` is the
            // vector's width.
            unsafe { out.add(len).write(I::of(column.index())) };
            len += 1;
        }
        // SAFETY: as at the limit above.
        unsafe { cols.set_len(len) };
        Ok(())
    }

    /// `row_products` for a format of W words and columns of width `I`.
    ///
    /// # Safety
    ///
    /// As `row_products_as`, and the format has W words.
    #[inline(always)]
    #[allow(
        clippy::too_many_arguments,
        reason = "the row's multiplier and monomials, its round, the three vectors it fills, and the budget its growth spends on, none of which belongs with another"
    )]
    unsafe fn row_products_in<const W: usize, I: Column>(
        &mut self,
        t: MonoId,
        monomials: &[MonoId],
        round: u32,
        cols: &mut Columns,
        fresh: &mut Vec<MonoId>,
        previous: &mut Vec<MonoId>,
        budget: &mut Budget,
    ) -> Result<(), Limit> {
        debug_assert_eq!(self.format.words(), W);
        // matrix-build-time.5 practice-checked: loop-invariant code motion -- the table's arrays are read through pointers taken before the row's first term and taken again after each miss, not each read through the table's vectors by get_unchecked
        let mut a = self.arrays();
        let mut records = self.seen.as_mut_ptr();
        let t = t.index();
        debug_assert!(
            t < a.len,
            "id {t} past the table's {len} monomials",
            len = a.len
        );
        // SAFETY: t lies below len() by the caller's guarantee, and its W
        // words below the words' length, W·len().
        let (dt, ht, tw) = unsafe {
            (
                *a.degree.add(t),
                *a.hash.add(t),
                words_of::<_, W>(a.words, t),
            )
        };
        // matrix-build-time.6 practice-checked: preallocation (reserve capacity) -- the row's columns are reserved once, before its first term, and each entry written without a capacity check, not pushed per term (log 0037-1)
        cols.reserve(monomials.len())?;
        let out = cols.as_mut_ptr::<I>();
        let mut len = cols.len();
        for &u in monomials {
            let u = u.index();
            // SAFETY: `a` holds the arrays as the table stands, taken before
            // the row and again after each miss, and u is an id of the table
            // by the caller's guarantee.
            let Ok((du, hash, found)) = (unsafe { Self::product_in::<W>(&a, (tw, dt, ht), u) })
            else {
                // SAFETY: the ids before `len` are written, and `len` lies
                // within the capacity reserved.
                unsafe { cols.set_len(len) };
                return Err(Limit::Overflow);
            };
            let id = match found {
                Ok(id) => id,
                Err(slot) => {
                    let id = match self.mul_miss(slot, hash, (t * W, dt), (u * W, du), budget) {
                        Ok(id) => id,
                        Err(limit) => {
                            // SAFETY: as at the degree test above.
                            unsafe { cols.set_len(len) };
                            return Err(limit);
                        }
                    };
                    // The miss may have grown every array.
                    a = self.arrays();
                    records = self.seen.as_mut_ptr();
                    id
                }
            };
            // SAFETY: id lies below len(), the records' length, and no other
            // reference to the records is alive.
            let seen = unsafe { &mut *records.add(id.index()) };
            let column = enter_seen(seen, id, round, fresh, previous)?;
            // SAFETY: `len` lies below the length before the row plus the
            // row's terms, which `reserve` made room for, and `I` is the
            // vector's width.
            unsafe { out.add(len).write(I::of(column.index())) };
            len += 1;
        }
        // SAFETY: as at the degree test above.
        unsafe { cols.set_len(len) };
        Ok(())
    }

    /// The lookup of t·u by the copy for W words, through the arrays `a`,
    /// t of words `tw`, degree `dt`, and hash `ht`: u's degree, the
    /// product's hash, and the product's id where the table holds it, else
    /// the empty slot where it would stand. Overflow where the product
    /// passes the format's degree. `row_products_in` and `row_lookups_in`
    /// take it.
    ///
    /// # Safety
    ///
    /// `a` holds this table's arrays, taken since it last stored a
    /// monomial, the format has W words, and u is an id of the table.
    #[inline(always)]
    unsafe fn product_in<const W: usize>(
        a: &Arrays<M::Word>,
        (tw, dt, ht): ([M::Word; W], u32, u64),
        u: usize,
    ) -> Result<(u32, u64, Result<MonoId, usize>), Overflow> {
        debug_assert!(
            u < a.len,
            "id {u} past the table's {len} monomials",
            len = a.len
        );
        // SAFETY: u lies below len() by the caller's guarantee.
        let (du, hu) = unsafe { (*a.degree.add(u), *a.hash.add(u)) };
        if dt + du > M::MAX_DEGREE {
            return Err(Overflow);
        }
        let hash = ht.wrapping_add(hu);
        // matrix-build-time.4 practice-checked: loop-invariant code motion (hoisting) -- the product's words are formed once per term, each the sum of the factors' words, and each candidate's words compared with them, not `is_product` per candidate, which sums the factors' words again; bachmann-1998 §3, Lemma 1 (3) and `MonAdd`, forms a product's words as the word-wise sum and is silent on where a lookup forms the product (log 0037-1)
        // SAFETY: u lies below len(), so its W words below W·len().
        let uw = unsafe { words_of::<_, W>(a.words, u) };
        let product: [M::Word; W] = std::array::from_fn(|k| M::mul_word(tw[k], uw[k]));
        let home = home(hash, a.shift);
        let same = |c: MonoId| {
            debug_assert!(
                c.index() < a.len,
                "a slot holds id {c} past the table's {len} monomials",
                len = a.len
            );
            // SAFETY: a slot that is not EMPTY_SLOT holds an id below
            // len(), whose W words lie below W·len().
            let words = unsafe { words_of::<_, W>(a.words, c.index()) };
            words == product
        };
        // SAFETY: the slot array holds `last + 1` slots, a power of two,
        // the hash shifted right by `shift` lies below the count, and
        // every slot holds EMPTY_SLOT or an id below len() under its tag.
        let found = unsafe { probe(a.slots, a.last, home, tag_of(hash), same) };
        Ok((du, hash, found))
    }

    /// Pointers to the arrays `row_products_in` and `row_lookups_in` read,
    /// valid until the table next stores a monomial. Through them the
    /// records are only read: `row_products_in` reads and writes them
    /// through a pointer of its own.
    #[inline(always)]
    fn arrays(&self) -> Arrays<M::Word> {
        Arrays {
            degree: self.degree.as_ptr(),
            hash: self.hash.as_ptr(),
            words: self.words.as_ptr(),
            slots: self.slots.as_ptr(),
            seen: self.seen.as_ptr(),
            last: self.slots.len() - 1,
            shift: self.shift,
            len: self.degree.len(),
        }
    }

    // symbolic-threads.5 cited-checked: shun-2014 §1, via maier-2018 §2 -- a hash table's operations are separated into phases with synchronization in between, those that proceed concurrently within a phase of one type, as searches mixed with insertions do not commute, which makes the table deterministic and can make it more efficient
    // symbolic-threads.24 design-checked -- past COPIED_WORDS words a lookup checks each candidate by the support check on the multiplier's words, its support taken from its words once a row, not the product formed per term in a scratch of the sink (the plan's) (not measured)
    /// The lookups of one row's products, storing nothing: t·u for each u
    /// of `monomials`, in order, each found as `row_products` finds it, by
    /// the copy for the format's word count, and past `COPIED_WORDS` words
    /// by the support check on t's words; where t is the unit monomial,
    /// each product u itself, as `unit_row` takes it (`kept_lookups`). Per
    /// term it calls `sink.held` where the product bears the round `round`,
    /// `sink.pending` where the table holds it and it is new to the round,
    /// and `sink.missed` where the table lacks it. Overflow where a product
    /// passes the format's degree: the sink then holds the calls of the
    /// terms before it. The table is read alone, so that threads may look
    /// up rows in it at once while none writes it.
    ///
    /// # Safety
    ///
    /// Every u of `monomials` is an id of this table, and t holds the
    /// format's words.
    pub(crate) unsafe fn row_lookups(
        &self,
        t: &Factor<'_, M::Word>,
        monomials: &[MonoId],
        round: u32,
        sink: &mut impl LookupSink,
    ) -> Result<(), Overflow> {
        debug_assert_eq!(
            t.words.len(),
            self.format.words(),
            "a factor of the format's words"
        );
        if t.degree == 0 {
            self.kept_lookups(monomials.iter().copied(), round, sink);
            return Ok(());
        }
        // SAFETY: the caller's guarantee.
        unsafe { self.row_lookups_by_lookup(t, monomials, round, sink) }
    }

    /// `row_lookups` where t is not the unit monomial: each product looked
    /// up, by the copy for the format's word count.
    ///
    /// # Safety
    ///
    /// As `row_lookups`.
    // gf2-build-rest-time.3: a function of its own, as `row_products_by_lookup` is.
    #[inline(never)]
    unsafe fn row_lookups_by_lookup(
        &self,
        t: &Factor<'_, M::Word>,
        monomials: &[MonoId],
        round: u32,
        sink: &mut impl LookupSink,
    ) -> Result<(), Overflow> {
        // SAFETY: the caller's guarantee, and each copy runs on the format
        // of its word count.
        unsafe {
            by_words!(
                self.format.words(),
                W => self.row_lookups_in::<W>(t, monomials, round, sink),
                _ => self.row_lookups_per_term(t, monomials, round, sink)
            )
        }
    }

    /// `row_lookups` for a format of W words.
    ///
    /// # Safety
    ///
    /// As `row_lookups`, and the format has W words.
    #[inline(always)]
    unsafe fn row_lookups_in<const W: usize>(
        &self,
        t: &Factor<'_, M::Word>,
        monomials: &[MonoId],
        round: u32,
        sink: &mut impl LookupSink,
    ) -> Result<(), Overflow> {
        debug_assert_eq!(self.format.words(), W);
        let a = self.arrays();
        let tw: [M::Word; W] = std::array::from_fn(|k| t.words[k]);
        for (k, &u) in monomials.iter().enumerate() {
            // SAFETY: `a` holds the arrays as the table stands, which no
            // lookup changes, and u is an id of the table by the caller's
            // guarantee.
            let (_, hash, found) =
                unsafe { Self::product_in::<W>(&a, (tw, t.degree, t.hash), u.index()) }?;
            match found {
                // SAFETY: id lies below len(), the records' length.
                Ok(id) => found_term(sink, k, id, hash, unsafe { *a.seen.add(id.index()) }, round),
                Err(_) => sink.missed(k, hash),
            }
        }
        Ok(())
    }

    /// `row_lookups` by `find_product` per term, its candidates checked
    /// by the support check on t's words where the table keeps supports.
    ///
    /// # Safety
    ///
    /// As `row_lookups`.
    unsafe fn row_lookups_per_term(
        &self,
        t: &Factor<'_, M::Word>,
        monomials: &[MonoId],
        round: u32,
        sink: &mut impl LookupSink,
    ) -> Result<(), Overflow> {
        let support = if self.supports() {
            support_of(t.words, self.group)
        } else {
            0
        };
        for (k, &u) in monomials.iter().enumerate() {
            // SAFETY: the caller's guarantee.
            let (_, hash, found) = unsafe {
                self.find_product((t.degree, t.hash), FactorWords::Own(t.words), || support, u)
            }?;
            match found {
                // SAFETY: id lies below len(), the records' length.
                Ok(id) => found_term(
                    sink,
                    k,
                    id,
                    hash,
                    unsafe { *entry(&self.seen, id, "record") },
                    round,
                ),
                Err(_) => sink.missed(k, hash),
            }
        }
        Ok(())
    }

    /// The lookups of a row's monomials that the table holds, each id of
    /// `ids` in order, a row taken from the matrix before among them,
    /// storing nothing: per term `sink.held` where the monomial bears the
    /// round `round`, else `sink.pending`.
    pub(crate) fn kept_lookups(
        &self,
        ids: impl Iterator<Item = MonoId>,
        round: u32,
        sink: &mut impl LookupSink,
    ) {
        for (k, id) in ids.enumerate() {
            // SAFETY: an id of the table lies below len(), the length of
            // `seen`.
            let seen = unsafe { *entry(&self.seen, id, "record") };
            found_term(sink, k, id, self.hash(id), seen, round);
        }
    }

    /// The records of the table's monomials, their stamps and their column
    /// slots, for threads that each read and write the records of their
    /// own monomials while the table is borrowed (`SeenCells`).
    pub(crate) fn seen_cells(&mut self) -> SeenCells<'_> {
        SeenCells {
            seen: self.seen.as_mut_ptr(),
            len: self.seen.len(),
            records: PhantomData,
        }
    }

    /// The id of a / b, where b divides a.
    pub(crate) fn div(
        &mut self,
        a: MonoId,
        b: MonoId,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        let (degree, hash, found) = self.quotient(a, b);
        match found {
            Ok(id) => Ok(id),
            Err(slot) => {
                let w = self.format.words();
                let (sa, sb) = (a.index() * w, b.index() * w);
                self.format.div(
                    &self.words[sa..sa + w],
                    &self.words[sb..sb + w],
                    &mut self.scratch,
                );
                self.insert(slot, hash, degree, budget)
            }
        }
    }

    /// The search of `div` for a / b, where b divides a: the quotient's
    /// degree and hash, and its id where the table holds it, else the
    /// empty slot where it would stand.
    #[inline]
    fn quotient(&self, a: MonoId, b: MonoId) -> (u32, u64, Result<MonoId, usize>) {
        debug_assert!(self.divides(b, a), "{b} divides {a}");
        let (degree, hash) = self.quotient_key(a, b);
        let w = self.format.words();
        let (sa, sb) = (a.index() * w, b.index() * w);
        // c = a / b exactly where c·b = a.
        let found = self.find(hash, |words, c| {
            let c = c.index() * w;
            let (a, b, c) = (&words[sa..sa + w], &words[sb..sb + w], &words[c..c + w]);
            self.format.is_product(c, b, a)
        });
        (degree, hash, found)
    }

    /// The degree and the hash of a / b, where b divides a: the differences
    /// of a's and b's.
    fn quotient_key(&self, a: MonoId, b: MonoId) -> (u32, u64) {
        (
            self.degree(a) - self.degree(b),
            self.hash(a).wrapping_sub(self.hash(b)),
        )
    }

    /// `div`'s search for a / b, where b divides a, storing nothing: its id
    /// where the table holds it, else the hash and the degree `div` would
    /// store it under.
    pub(crate) fn find_quotient(&self, a: MonoId, b: MonoId) -> Lookup {
        match self.quotient(a, b) {
            (_, _, Ok(id)) => Lookup::Found(id),
            (degree, hash, Err(_)) => Lookup::Absent { hash, degree },
        }
    }

    /// a / b, where b divides a, formed in `out`, which holds the format's
    /// words, and stored nowhere: the factor of its words there, with the
    /// degree and the hash `div` would store it under (symbolic-threads.10).
    pub(crate) fn form_quotient_into<'o>(
        &self,
        a: MonoId,
        b: MonoId,
        out: &'o mut [M::Word],
    ) -> Factor<'o, M::Word> {
        debug_assert!(self.divides(b, a), "{b} divides {a}");
        self.format.div(self.monomial(a), self.monomial(b), out);
        let (degree, hash) = self.quotient_key(a, b);
        Factor {
            words: out,
            degree,
            hash,
        }
    }

    /// The factor of the monomial `id`: its words, its degree, and its
    /// hash.
    pub(crate) fn factor(&self, id: MonoId) -> Factor<'_, M::Word> {
        Factor {
            words: self.monomial(id),
            degree: self.degree(id),
            hash: self.hash(id),
        }
    }

    /// The id of lcm(a, b), or the limit it reaches.
    #[cfg(test)]
    pub(crate) fn lcm(
        &mut self,
        a: MonoId,
        b: MonoId,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        let w = self.format.words();
        let (sa, sb) = (a.index() * w, b.index() * w);
        let degree = self.format.lcm(
            &self.words[sa..sa + w],
            &self.words[sb..sb + w],
            &mut self.scratch,
        )?;
        self.intern_scratch(degree, budget)
    }

    /// The id of the monomial of these words, of degree `degree`, interned.
    pub(crate) fn intern_words(
        &mut self,
        words: &[M::Word],
        degree: u32,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        self.scratch.copy_from_slice(words);
        self.intern_scratch(degree, budget)
    }

    /// The id of the monomial of these words, of degree `degree` and of
    /// `hash`, its hash in this table, interned.
    pub(crate) fn intern_hashed(
        &mut self,
        words: &[M::Word],
        degree: u32,
        hash: u64,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        self.scratch.copy_from_slice(words);
        debug_assert_eq!(hash, self.scratch_hash(), "the hash of the words");
        self.intern_scratch_hashed(degree, hash, budget)
    }

    // table-read-time.9 design-checked -- the formed signature's factors, the reducer search's entries, the known syzygy signatures' ids, and the plain run's divisor search keep their bounds checks, not read unchecked as well (log 0045-1)
    /// Forms s·lcm(x, y)/x, of the monomials of these ids, in `out`, which
    /// holds the format's words: its degree, or Overflow where it passes the
    /// format.
    pub(crate) fn form_quotient_words(
        &self,
        s: MonoId,
        x: MonoId,
        y: MonoId,
        out: &mut [M::Word],
    ) -> Result<u32, Overflow> {
        let w = self.format.words();
        let (ss, sx, sy) = (s.index() * w, x.index() * w, y.index() * w);
        self.format.mul_quotient(
            &self.words[ss..ss + w],
            &self.words[sx..sx + w],
            &self.words[sy..sy + w],
            out,
        )
    }

    // bivium-gap.3 design-checked -- the quotient by an input's leading monomial is formed in words of its own, which `divided` reads and only this writes, not interned nor formed in the scratch words, which hold the formed signature it is taken of (log 0163-1, 0163-2)
    /// Forms m/d in the quotient's words, `divided`, d a divisor of m.
    pub(crate) fn form_divided(&mut self, m: MonoId, d: MonoId) {
        let w = self.format.words();
        let (sm, sd) = (m.index() * w, d.index() * w);
        let (of, by) = (&self.words[sm..sm + w], &self.words[sd..sd + w]);
        debug_assert!(
            self.format.divides(by, of),
            "the divisor divides the monomial"
        );
        self.format.div(of, by, &mut self.divided);
    }

    /// The quotient `form_divided` formed last.
    pub(crate) fn divided(&self) -> &[M::Word] {
        &self.divided
    }

    // f4-gfp.17 cited-checked: roune-2012 §4.2 -- the divmasks eliminate around 98% of all divisibility checks when using the monomial list; berthomieu-2021 §4.1 (2) -- a 32-bit divisor mask
    /// Whether a divides b, the masks compared before the exponents.
    pub(crate) fn divides(&self, a: MonoId, b: MonoId) -> bool {
        self.mask(a) & !self.mask(b) == 0 && self.format.divides(self.monomial(a), self.monomial(b))
    }

    /// The degree of lcm(a, b), which may pass the format.
    #[cfg(test)]
    pub(crate) fn lcm_degree(&self, a: MonoId, b: MonoId) -> u32 {
        self.format.lcm_degree(self.monomial(a), self.monomial(b))
    }

    /// Whether a and b share no variable (`coprime_masked`).
    pub(crate) fn coprime(&self, a: MonoId, b: MonoId) -> bool {
        coprime_masked::<ANY, M>(
            &self.format,
            self.mask(a),
            self.monomial(a),
            self.mask(b),
            self.monomial(b),
        )
    }

    pub(crate) fn cmp<O: Order<M>>(&self, order: &O, a: MonoId, b: MonoId) -> Ordering {
        order.cmp(
            &self.format,
            self.monomial(a),
            self.degree(a),
            self.monomial(b),
            self.degree(b),
        )
    }

    /// `order`'s key of the monomial `id` (`Order::key`).
    pub(crate) fn key<O: Order<M>>(&self, order: &O, id: MonoId) -> u128 {
        order.key(&self.format, self.monomial(id), self.degree(id))
    }

    /// `order`'s tie key of the monomial `id` over its first `below`
    /// variables, or over the variables the key does not hold where `below`
    /// is None (`Order::tie_key`).
    pub(crate) fn tie_key<O: Order<M>>(&self, order: &O, id: MonoId, below: Option<usize>) -> u128 {
        order.tie_key(&self.format, self.monomial(id), below)
    }

    // bivium-signature-gap.3 design-checked -- the hash of the scratch words sums the multipliers times the exponents of the variables of the words that hold one, each word's lanes by `Format::each_variable`, not every variable's exponent read through `Format::exponent`, which finds its word and lane again (log 0183-1)
    /// The hash of the exponents in `scratch`, as `sum_hash` sums it.
    fn scratch_hash(&self) -> u64 {
        self.words_hash(&self.scratch)
    }

    /// The hash of the monomial of these words, as `sum_hash` sums it.
    fn words_hash(&self, words: &[M::Word]) -> u64 {
        let mut hash = 0u64;
        for (j, &word) in words.iter().enumerate() {
            if word == M::Word::default() {
                continue;
            }
            self.format.each_variable(j, word, |i, e| {
                hash = hash_term(hash, &self.multipliers, i, e);
            });
        }
        hash
    }

    /// The id of the monomial in `scratch`, of degree `degree`.
    fn intern_scratch(&mut self, degree: u32, budget: &mut Budget) -> Result<MonoId, Limit> {
        let hash = self.scratch_hash();
        self.intern_scratch_hashed(degree, hash, budget)
    }

    /// The id of the monomial in `scratch`, of degree `degree` and of
    /// `hash`, its hash in this table.
    #[inline]
    fn intern_scratch_hashed(
        &mut self,
        degree: u32,
        hash: u64,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        match self.find_by_words(&self.scratch, hash) {
            Ok(id) => Ok(id),
            Err(slot) => self.insert(slot, hash, degree, budget),
        }
    }

    /// The id of the monomial of these words, which hold the format's,
    /// where the table holds it, its hash in this table `hash`; it stores
    /// nothing.
    pub(crate) fn find_words(&self, words: &[M::Word], hash: u64) -> Option<MonoId> {
        debug_assert_eq!(hash, self.words_hash(words), "the hash of the words");
        self.find_by_words(words, hash).ok()
    }

    /// The id of the monomial of these words and of hash `hash`, or the
    /// empty slot where it would stand.
    #[inline(always)]
    fn find_by_words(&self, words: &[M::Word], hash: u64) -> Result<MonoId, usize> {
        let w = self.format.words();
        debug_assert_eq!(words.len(), w, "the format's words");
        self.find(hash, |all, c| {
            let c = c.index() * w;
            all[c..c + w] == *words
        })
    }

    // f4-gfp.16 practice-checked: linear probing -- the table probes linearly in a power-of-two slot array, doubled at half load, not by quadratic probing
    // matrix-sort-time.8 cited-checked: bachmann-1998 §3, "Fourthly" -- monomial comparisons reduced to one inlined routine, in place of a function call each, gave a considerable efficiency gain
    // wide-format-products-time.9 design-checked -- the test takes the candidate's id, from which it reads the degree and computes the words' offset by a product, not the words' offset, from which the id is a division by the word count (log 0132-1, 0132-2)
    /// The id whose hash is `hash` and which `same`, given the words and the
    /// id, accepts; or the empty slot where it would stand. The slots' tags
    /// are compared before the words.
    #[inline(always)]
    fn find(&self, hash: u64, same: impl Fn(&[M::Word], MonoId) -> bool) -> Result<MonoId, usize> {
        let home = home(hash, self.shift);
        // SAFETY: the slot array holds a power of two of slots (`SLOTS`,
        // `grow`), the hash shifted right by `shift` lies below the count,
        // 2^(64 − shift), and every slot holds EMPTY_SLOT or an id below
        // len() under its tag.
        unsafe {
            probe(
                self.slots.as_ptr(),
                self.slots.len() - 1,
                home,
                tag_of(hash),
                |id| same(&self.words, id),
            )
        }
    }

    // matrix-slack.8 practice-checked: geometric growth -- the table's arrays grow by doubling, not each reserved at 2^23 entries at the table's 2^16th monomial
    /// Stores the monomial in `scratch` at the empty slot `slot`: its id.
    /// Where the monomial takes the table past its load, the slot array
    /// grows (`grow`), and a stop there is `Limit::Stop`.
    fn insert(
        &mut self,
        slot: usize,
        hash: u64,
        degree: u32,
        budget: &mut Budget,
    ) -> Result<MonoId, Limit> {
        let id = MonoId::new(self.degree.len())?;
        let (mask, support) = entries(&self.format, self.group, &self.scratch);
        blocks::room_for(&self.words, self.scratch.len())?;
        blocks::room_for(&self.degree, 1)?;
        blocks::room_for(&self.hash, 1)?;
        blocks::room_for(&self.mask, 1)?;
        if support.is_some() {
            blocks::room_for(&self.support, 1)?;
        }
        blocks::room_for(&self.seen, 1)?;
        self.words.extend_from_slice(&self.scratch);
        self.degree.push(degree);
        self.hash.push(hash);
        self.mask.push(mask);
        if let Some(support) = support {
            self.support.push(support);
        }
        self.seen.push(UNSEEN);
        self.slots[slot] = slot_of(hash, id);
        // threshold-recheck.15 design-checked -- the slot array doubles once its monomials pass half of its slots, not 4 or 6 in 10 of them; neither moved the time or the memory past the margin on the tuning set (`LEARNINGS.md`, _The engine's constants measured again on the tuning set of iterations 0067 on_) (log 0074-2)
        if self.len() >= doubles_at(self.slots.len()) {
            self.grow(budget)?;
        }
        Ok(id)
    }

    // call-stop-latency.7 design-checked -- a growth of the table places its ids PLACE, 2^14, at a time and spends PROBE units an id after each chunk, not the ids placed at once (log 0138-1)
    // call-stop-latency.36 design-checked -- a growth appends its new slots and empties the old ones a chunk at a time, a unit a slot spent after each chunk, not the slot array resized and emptied in one step before its placement (not measured)
    // call-stop-latency.37 design-checked -- a stop inside a growth or a compaction leaves no slot and no id past an array's end, the new slots dropped where the stop comes before they are all appended, a compaction's slots emptied before its moves and its degrees moved first, not the table left as the stop found it (not measured)
    /// Doubles the slot array and places every id again, chunk by chunk as
    /// `doubling` gives them, spent at `Site::Place` as it goes: the new
    /// slots appended, then the old ones emptied and every id placed. A stop
    /// while the new slots are appended leaves the slot array as it was; a
    /// stop after leaves it doubled and part placed. Either way each slot
    /// holds `EMPTY_SLOT` or an id of the table under its tag, at a slot
    /// count that is a power of two.
    fn grow(&mut self, budget: &mut Budget) -> Result<(), Stop> {
        let old = self.slots.len();
        blocks::room_exact_for(&self.slots, old)?;
        self.slots.reserve_exact(old);
        let (appended, placed) = doubling(old, self.len());
        if let Err(stop) = self.work(appended, Site::Place, budget) {
            self.slots.truncate(old);
            return Err(stop);
        }
        self.shift = shift_of(self.slots.len());
        self.work(placed, Site::Place, budget)
    }

    /// Works `chunks` in turn (`work_chunk`), each chunk's units spent at
    /// `site` after it (`Chunk::units`).
    fn work(
        &mut self,
        chunks: impl Iterator<Item = Chunk>,
        site: Site,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        for chunk in chunks {
            let units = chunk.units();
            self.work_chunk(chunk);
            budget.spend(units, site)?;
        }
        Ok(())
    }

    /// Works `chunk` on the slot array: its new slots appended, each
    /// `EMPTY_SLOT`; its slots emptied; or its ids placed by their hashes,
    /// with their tags, probing linearly from the home slot, into slots that
    /// hold none of them.
    fn work_chunk(&mut self, chunk: Chunk) {
        match chunk {
            Chunk::Append(new) => {
                debug_assert_eq!(new.start, self.slots.len(), "slots appended at the end");
                self.slots.resize(new.end, EMPTY_SLOT);
            }
            Chunk::Empty(slots) => self.slots[slots].fill(EMPTY_SLOT),
            Chunk::Place(ids) => {
                let last = self.slots.len() - 1;
                for (id, &hash) in ids.clone().zip(&self.hash[ids]) {
                    let mut slot = home(hash, self.shift);
                    while self.slots[slot] != EMPTY_SLOT {
                        slot = (slot + 1) & last;
                    }
                    self.slots[slot] = slot_of(hash, MonoId::at(id));
                }
            }
        }
    }

    // symbolic-eight-threads.5 cited-checked: maier-2018 §5.5 -- for a batch of b insertions into a table of a elements, a + b bounds the new table size, the table is grown to that size first, and the new elements are then inserted in parallel; pearce-2026 §2.2 -- the outer loop preallocates space for new rows and new monomials before the threads that process the rows are spawned
    // symbolic-eight-threads.6 design-checked -- the stores spend at Site::Place, before they change the table, what the loop's insertions of their monomials spend on the doublings they make, spend by spend, not the units of the one growth the stores make, so that a batch spends the loop's units and a stop leaves the table as the batch found it (not measured)
    /// Readies the table for `n` new monomials that threads store at once
    /// (`Stores`), at the ids from `len()` to `len() + n − 1`. It spends at
    /// `Site::Place`, spend by spend, what the loop's insertions of n
    /// monomials spend on the doublings of the slot array they make
    /// (`doublings`, `doubling`), and a stop there returns before the table
    /// changes. Where a doubling is due, the slot array takes at once the
    /// count those doublings reach, every slot empty, once `blocks::room`
    /// grants its bytes, a stop where it does not, and the stores place
    /// the old ids again (`Stores::place`). Every per-monomial array makes
    /// room for n more. `Limit::Size` where the last id would reach
    /// `u32::MAX`, the mark of no monomial.
    pub(crate) fn stores(&mut self, n: usize, budget: &mut Budget) -> Result<Stores<'_, M>, Limit> {
        let len = self.len();
        if n > 0 {
            MonoId::new(len.checked_add(n - 1).ok_or(Limit::Size)?)?;
        }
        let slots = self.slots.len();
        let mut grown = slots;
        for (before, at) in doublings(slots, len, n) {
            let (appended, placed) = doubling(before, at);
            for chunk in appended.chain(placed) {
                budget.spend(chunk.units(), Site::Place)?;
            }
            grown = 2 * before;
        }
        let placing = grown > slots;
        // hard-memory-ceiling.9 design-checked -- the room for the new slot array and for the per-monomial arrays' growth is asked before the table changes, the slot array whole while the old one stands, so that a stop leaves the table as it was, not the growth past the old array asked after the drop (not measured)
        if placing {
            blocks::room(grown.saturating_mul(size_of::<u64>()))?;
        }
        let w = self.format.words();
        blocks::room_for(&self.words, n * w)?;
        blocks::room_for(&self.degree, n)?;
        blocks::room_for(&self.hash, n)?;
        blocks::room_for(&self.mask, n)?;
        if self.supports() {
            blocks::room_for(&self.support, n)?;
        }
        blocks::room_for(&self.seen, n)?;
        if placing {
            // The old slot array is given back before the new one is taken,
            // so that the two never stand at once.
            drop(std::mem::take(&mut self.slots));
            self.slots = vec![EMPTY_SLOT; grown];
            self.shift = shift_of(grown);
        }
        self.words.reserve(n * w);
        self.degree.reserve(n);
        self.hash.reserve(n);
        self.mask.reserve(n);
        if self.supports() {
            self.support.reserve(n);
        }
        self.seen.reserve(n);
        Ok(Stores {
            words: self.words.as_mut_ptr(),
            degree: self.degree.as_mut_ptr(),
            hash: self.hash.as_mut_ptr(),
            mask: self.mask.as_mut_ptr(),
            support: self.support.as_mut_ptr(),
            seen: self.seen.as_mut_ptr(),
            slots: self.slots.as_mut_ptr(),
            len,
            n,
            placing,
            table: self,
        })
    }

    // dead-monomial-peak.2 practice-checked: sliding compaction -- the kept monomials move down in the table's arrays in the order of their ids, in place, not interned into a fresh table as the carry's (signature-run-losses.5), which stands beside the old one while it fills
    // dead-monomial-peak.5 design-checked -- the arrays keep their capacity and the slot array its size, emptied and every kept id placed again, not the arrays shrunk to the kept monomials and the slot array to the least that holds them, which the next rounds copy again as they grow them (log 0117-1)
    // call-stop-latency.8 design-checked -- a compaction spends its moves a unit a word, its slots emptied a unit each, and its ids placed PROBE units each, PLACE at a time, and the run's walks of the basis's and the buffers' ids a unit an id, not no spend (dead-monomial-peak.8) (log 0138-1)
    /// Keeps the monomials `live` marks and drops the rest: each kept one
    /// moves down to the id `live.id` names, in the order of the ids, with
    /// its words, degree, hash, mask, support, and record, and every kept id
    /// is placed again (`placed`). The arrays keep their capacity and the slot
    /// array its size. The hash multipliers and the round stay, so a kept
    /// monomial keeps its hash, its stamp, and its column slot. The count
    /// kept, or the stop where the budget's check stops the call: the work
    /// is spent at `Site::Compact` as it goes, the marks' words, the slots
    /// emptied, and the words moved a unit each and the ids placed `PROBE`
    /// units each. The slot array is emptied first and the degrees, whose
    /// length numbers the monomials, move before the other arrays, so that
    /// after a stop no slot and no id lies past an array's end.
    pub(crate) fn compact(&mut self, live: &mut Live, budget: &mut Budget) -> Result<usize, Stop> {
        debug_assert_eq!(
            live.len,
            self.len(),
            "the marks of this table's {len} monomials",
            len = self.len()
        );
        let kept = live.seal();
        budget.spend(live.bits.len(), Site::Compact)?;
        self.work(emptied(self.slots.len()), Site::Compact, budget)?;
        keep_marked(&mut self.degree, 1, live, kept, budget)?;
        keep_marked(&mut self.words, self.format.words(), live, kept, budget)?;
        keep_marked(&mut self.hash, 1, live, kept, budget)?;
        keep_marked(&mut self.mask, 1, live, kept, budget)?;
        if self.supports() {
            keep_marked(&mut self.support, 1, live, kept, budget)?;
        }
        keep_marked(&mut self.seen, 1, live, kept, budget)?;
        self.work(placed(self.len()), Site::Compact, budget)?;
        Ok(kept)
    }

    /// The slot array's length.
    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }
}

// symbolic-eight-threads.2 design-checked -- the stores' new monomial k takes the id len() + k, k the rank of the monomial among its batch's new monomials by the key of its first candidate, the id the loop on one thread gives it, not ids by owner, each owner a range of ids of its own, so that a batch makes the loop's table id by id, its units, and its path on every thread count (not measured)
/// A table readied for `n` new monomials that threads store at once
/// (`Table::stores`), new monomial k at the id `len` + k. Each store writes
/// its monomial's entries past the per-monomial arrays' lengths, within the
/// room `stores` made, and claims its slot by a compare and swap (`claim`);
/// where the slot array grew, the old ids claim theirs so too (`place`).
/// `seal` gives the arrays their new length. Stores dropped unsealed leave
/// the table its old monomials alone (`drop`).
pub(crate) struct Stores<'a, M: Format> {
    table: &'a mut Table<M>,
    /// The per-monomial arrays and the slot array, as `stores` readied
    /// them. The supports are written where the table keeps them.
    words: *mut M::Word,
    degree: *mut u32,
    hash: *mut u64,
    mask: *mut u32,
    support: *mut u64,
    seen: *mut Seen,
    slots: *mut u64,
    /// The monomials before the stores.
    len: usize,
    /// The new monomials.
    n: usize,
    /// Whether the slot array grew, so that the old ids are placed again.
    placing: bool,
}

// SAFETY: a store writes its new monomial's entries from one thread alone,
// at an id past the arrays' lengths that no thread reads while the stores
// last (`Stores::store`); the old ids' entries are only read; and the slots
// are read and written by atomic operations alone (`Stores::claim`).
unsafe impl<M: Format> Sync for Stores<'_, M> {}

impl<M: Format> Stores<'_, M> {
    /// Whether the slot array grew, so that the old ids are placed again
    /// (`place`).
    #[cfg(test)]
    pub(crate) fn placing(&self) -> bool {
        self.placing
    }

    /// Stores the new monomial k, of the words `words`, of degree `degree`
    /// and of hash `hash`, its hash in this table, at the id len + k: its
    /// words, degree, hash, mask, and support where the table keeps
    /// supports, as `Table::insert` stores them (`entries`), and a record of
    /// no round and no column; then it claims its slot (`claim`).
    ///
    /// # Safety
    ///
    /// k lies below the stores' count, `words` holds the format's words, and
    /// k is stored once, by one thread.
    pub(crate) unsafe fn store(&self, k: usize, words: &[M::Word], degree: u32, hash: u64) {
        debug_assert!(k < self.n, "new monomial {k} of {n}", n = self.n);
        let format = &self.table.format;
        let w = format.words();
        debug_assert_eq!(words.len(), w, "the format's words");
        debug_assert_eq!(hash, self.table.words_hash(words), "the hash of the words");
        let id = self.len + k;
        let (mask, support) = entries(format, self.table.group, words);
        // SAFETY: id lies below len + n, so its entries lie within the room
        // `stores` reserved in every per-monomial array, and no other thread
        // reads or writes them, by the caller's guarantee.
        unsafe {
            self.words
                .add(id * w)
                .copy_from_nonoverlapping(words.as_ptr(), w);
            self.degree.add(id).write(degree);
            self.hash.add(id).write(hash);
            self.mask.add(id).write(mask);
            if let Some(support) = support {
                self.support.add(id).write(support);
            }
            self.seen.add(id).write(UNSEEN);
        }
        self.claim(hash, MonoId::at(id));
    }

    /// Places the old ids of `ids` again, each claiming its slot as a new
    /// monomial does (`claim`), where the slot array grew (`placing`);
    /// nothing where it did not.
    pub(crate) fn place(&self, ids: Range<usize>) {
        if !self.placing {
            return;
        }
        for (id, &hash) in ids.clone().zip(&self.table.hash[ids]) {
            self.claim(hash, MonoId::at(id));
        }
    }

    // symbolic-eight-threads.7 practice-checked: lock-free linear probing -- a new monomial claims the first empty slot from its home slot on by a compare and swap that takes it only while it is empty, not each owner's slots limited to its own range of the slot array with the probes past its end left to the call's thread
    /// Claims for `id`, of hash `hash`, the first empty slot from its home
    /// slot on: a slot read empty takes the id under its tag by a compare and
    /// swap that takes it only while it is still empty, and a full slot, or
    /// one another thread claimed first, sends the probe on. The slots are
    /// read only once the threads that store have joined, which orders every
    /// claim before the reads, so the operations are relaxed. An empty slot
    /// stands to be found: the slot array holds the slots the loop's
    /// doublings reach for len + n monomials, `LOAD` a monomial at least.
    fn claim(&self, hash: u64, id: MonoId) {
        let last = self.table.slots.len() - 1;
        let claimed = slot_of(hash, id);
        let mut slot = home(hash, self.table.shift);
        loop {
            // SAFETY: the slot lies at or below `last`, as the home slot does
            // and each next one is masked; a slot is aligned as an
            // `AtomicU64`; and while the stores last every access to the
            // slot array is atomic.
            let cell = unsafe { AtomicU64::from_ptr(self.slots.add(slot)) };
            if cell.load(atomic::Ordering::Relaxed) == EMPTY_SLOT
                && cell
                    .compare_exchange(
                        EMPTY_SLOT,
                        claimed,
                        atomic::Ordering::Relaxed,
                        atomic::Ordering::Relaxed,
                    )
                    .is_ok()
            {
                return;
            }
            slot = (slot + 1) & last;
        }
    }

    /// The records of the len + n monomials, the new ones as their stores
    /// wrote them, for threads that each read and write the records of their
    /// own monomials (`SeenCells`).
    pub(crate) fn seen_cells(&self) -> SeenCells<'_> {
        SeenCells {
            seen: self.seen,
            len: self.len + self.n,
            records: PhantomData,
        }
    }

    /// Gives the per-monomial arrays their length len + n.
    ///
    /// # Safety
    ///
    /// Every k below the count was stored, and where the stores place the
    /// old ids, every old id was placed.
    pub(crate) unsafe fn seal(self) {
        let all = self.len + self.n;
        let w = self.table.format.words();
        let supports = self.table.supports();
        let table = &mut *self.table;
        // SAFETY: every array holds room for n more, as `stores` reserved,
        // and every entry from len to len + n was written by its store, by
        // the caller's guarantee.
        unsafe {
            table.words.set_len(all * w);
            table.degree.set_len(all);
            table.hash.set_len(all);
            table.mask.set_len(all);
            if supports {
                table.support.set_len(all);
            }
            table.seen.set_len(all);
        }
        std::mem::forget(self);
    }
}

// symbolic-eight-threads.12 design-checked -- stores dropped unsealed leave the table its old monomials alone, its slot array emptied and every old id placed again, not the table left with slots that name ids past its arrays' ends, or with its old ids unplaced in a grown slot array, which its next lookups would read (not measured)
impl<M: Format> Drop for Stores<'_, M> {
    /// Empties the slot array and places every old id again: the stores'
    /// claims are dropped with their monomials, whose entries lie past the
    /// arrays' lengths.
    fn drop(&mut self) {
        let table = &mut *self.table;
        for chunk in emptied(table.slots.len()).chain(placed(table.len())) {
            table.work_chunk(chunk);
        }
    }
}

// A slot is claimed through `AtomicU64::from_ptr`, which asks of the u64 it
// reads the alignment of an `AtomicU64`.
const _: () = assert!(
    align_of::<AtomicU64>() == align_of::<u64>(),
    "a slot is aligned as an AtomicU64"
);

/// The monomials at which the loop's insertions double a slot array of
/// `slots` slots (`Table::insert`): the first count of which `LOAD` times
/// passes the slots.
fn doubles_at(slots: usize) -> usize {
    slots / LOAD + 1
}

/// The doublings the loop's insertions make while a table whose slot array
/// holds `slots` slots goes from `len` to `len + n` monomials
/// (`Table::insert`): per doubling the slot count before it and the
/// monomials the table then holds.
fn doublings(slots: usize, len: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
    debug_assert!(
        len < doubles_at(slots),
        "{len} monomials past the load of {slots} slots"
    );
    std::iter::successors(Some(slots), |&s| Some(2 * s))
        .map(|s| (s, doubles_at(s)))
        .take_while(move |&(_, at)| at <= len + n)
}

/// A chunk of a growth's or a compaction's work on the slot array, after
/// which it spends the chunk's units (`Table::work`).
enum Chunk {
    /// The new slots of this range appended.
    Append(Range<usize>),
    /// The slots of this range emptied.
    Empty(Range<usize>),
    /// The ids of this range placed.
    Place(Range<usize>),
}

impl Chunk {
    /// The units spent after the chunk: a unit a slot appended or emptied,
    /// and `PROBE` an id placed.
    fn units(&self) -> usize {
        match self {
            Chunk::Append(slots) | Chunk::Empty(slots) => slots.len(),
            Chunk::Place(ids) => ids.len() * PROBE,
        }
    }
}

/// `range` in chunks of `size`, the last shorter where `size` does not
/// divide the range's length.
fn chunks(range: Range<usize>, size: usize) -> impl Iterator<Item = Range<usize>> {
    debug_assert!(size > 0, "a chunk of {size}");
    let end = range.end;
    range
        .step_by(size)
        .map(move |start| start..end.min(start + size))
}

/// The slots of a slot array of `slots` slots emptied, `FILL` at a time.
fn emptied(slots: usize) -> impl Iterator<Item = Chunk> {
    chunks(0..slots, FILL).map(Chunk::Empty)
}

/// The ids of a table of `len` monomials placed, `PLACE` at a time.
fn placed(len: usize) -> impl Iterator<Item = Chunk> {
    chunks(0..len, PLACE).map(Chunk::Place)
}

/// The chunks of a doubling of a slot array of `slots` slots, whose table
/// holds `len` monomials, in the order `Table::grow` works them: the new
/// slots appended, `FILL` at a time; then the old slots emptied and every id
/// placed.
fn doubling(
    slots: usize,
    len: usize,
) -> (impl Iterator<Item = Chunk>, impl Iterator<Item = Chunk>) {
    (
        chunks(slots..2 * slots, FILL).map(Chunk::Append),
        emptied(slots).chain(placed(len)),
    )
}

// dead-monomial-peak.3 practice-checked: rank on a bit vector -- a kept monomial's new id is the count of the kept ids before its old one, from a bit per id and a count per 64 ids, not a map of a 4-byte id per old id, which stands beside the table at its largest (not measured)
/// The monomials of a table that a compaction keeps (`Table::compact`): a
/// bit per id, bit `i % 64` of word `i / 64`, and once sealed, per word,
/// the kept ids before it. A kept id's new id is that count plus the kept
/// ids below it in its word.
pub(crate) struct Live {
    bits: Vec<u64>,
    /// Per word of `bits`, the kept ids before it; empty until `seal`.
    before: Vec<u32>,
    /// The monomials of the table the marks are for.
    len: usize,
}

impl Live {
    /// No monomial of a table of `len` monomials marked.
    pub(crate) fn new(len: usize) -> Live {
        Live {
            bits: vec![0; len.div_ceil(64)],
            before: Vec::new(),
            len,
        }
    }

    /// Marks the monomial `id` kept.
    #[inline]
    pub(crate) fn mark(&mut self, id: MonoId) {
        let i = id.index();
        debug_assert!(
            id != MonoId::NONE && i < self.len,
            "id {id} past the table's {len} monomials",
            len = self.len
        );
        self.bits[i / 64] |= 1 << (i % 64);
    }

    /// Whether the id of index `i` is marked.
    fn is_marked(&self, i: usize) -> bool {
        self.bits[i / 64] >> (i % 64) & 1 == 1
    }

    /// Counts the kept ids before each word into `before`: the count kept.
    fn seal(&mut self) -> usize {
        let mut count = 0;
        self.before = self
            .bits
            .iter()
            .map(|w| {
                let before = count;
                count += w.count_ones();
                before
            })
            .collect();
        count as usize
    }

    /// The new id of the kept monomial `id`, once sealed.
    #[inline]
    pub(crate) fn id(&self, id: MonoId) -> MonoId {
        let i = id.index();
        debug_assert_eq!(self.before.len(), self.bits.len(), "the marks sealed");
        debug_assert!(
            i < self.len && self.is_marked(i),
            "id {id} not kept of the table's {len} monomials",
            len = self.len
        );
        let below = self.bits[i / 64] & ((1 << (i % 64)) - 1);
        MonoId::at(self.before[i / 64] as usize + below.count_ones() as usize)
    }
}

/// The runs of `width` entries of `v` whose index `live` marks, moved down
/// in order, each only where its new place differs from its old, and `v`
/// truncated to `kept` runs at its capacity. The marks are read `PLACE` ids
/// at a time, each chunk spending a unit per word of the marks and per entry
/// of `v` kept at `Site::Compact`; a stop where the budget's check stops the
/// call, `v` then at its length, part moved.
fn keep_marked<T: Copy>(
    v: &mut Vec<T>,
    width: usize,
    live: &Live,
    kept: usize,
    budget: &mut Budget,
) -> Result<(), Stop> {
    debug_assert!(
        width > 0 && v.len() == live.len * width,
        "{len} entries for {n} monomials of {width}",
        len = v.len(),
        n = live.len
    );
    let per = PLACE / u64::BITS as usize;
    let mut to = 0;
    for (c, chunk) in live.bits.chunks(per).enumerate() {
        let from = to;
        for (j, &word) in chunk.iter().enumerate() {
            let mut marked = word;
            while marked != 0 {
                let i = (c * per + j) * 64 + marked.trailing_zeros() as usize;
                marked &= marked - 1;
                if to != i {
                    if width == 1 {
                        v[to] = v[i];
                    } else {
                        v.copy_within(i * width..(i + 1) * width, to * width);
                    }
                }
                to += 1;
            }
        }
        budget.spend(chunk.len() + (to - from) * width, Site::Compact)?;
    }
    debug_assert_eq!(to, kept, "the kept ids counted");
    v.truncate(kept * width);
    Ok(())
}

// many-variables-time.4 design-checked -- masks that share no bit mean no shared variable at any n, and masks that share a bit a shared variable up to 32 variables, past which the exponents decide, not a shared bit read as a shared variable at every n nor the exponents read at every test (not measured)
/// Whether the monomials a, of mask `mask_a` and words `a`, and b, of
/// `mask_b` and `b`, share no variable, for a format of N words
/// (`monomial::ANY`). Up to 32 variables a bit of the mask stands for one
/// variable, past 32 for several (`Format::mask`).
#[inline(always)]
pub(crate) fn coprime_masked<const N: usize, M: Format>(
    format: &M,
    mask_a: u32,
    a: &[M::Word],
    mask_b: u32,
    b: &[M::Word],
) -> bool {
    if mask_a & mask_b == 0 {
        return true;
    }
    format.variables() > u32::BITS as usize && format.coprime_n::<N>(a, b)
}

/// Masks tested at a time.
const BLOCK: usize = 8;

// call-stop-latency.71 design-checked -- a search by find_passing spends PROBE units per candidate its test ran on beside its blocks of masks, the candidates counted in the test's closure, not the blocks alone (.14), as on few variables most masks pass and each candidate's test reads its words at a random place (log 0138-8)
/// The units a search by `find_passing` over `masks` masks spends where
/// its test ran on `tested` candidates: a unit per block of `BLOCK` masks,
/// the blocks it tests where it finds none (call-stop-latency.14), and
/// `PROBE` units a candidate, whose test reads the candidate's words at a
/// random place (.71).
pub(crate) fn search_units(masks: usize, tested: usize) -> usize {
    masks.div_ceil(BLOCK) + tested * PROBE
}

// call-stop-latency.60 design-checked -- a monomial interned from its exponents spends MONOMIAL_PASSES, 3, units a variable and PROBE, its exponents written, encoded, and hashed and its slot probed, not a unit a term (log 0138-6)
/// Passes over a monomial's exponents that its interning from exponents
/// takes: the exponents written, encoded, and hashed.
pub(crate) const MONOMIAL_PASSES: usize = 3;

/// The units of work of interning a monomial of `n` variables from its
/// exponents: `MONOMIAL_PASSES` a variable and `PROBE`, its slot probed.
pub(crate) const fn monomial_units(n: usize) -> usize {
    MONOMIAL_PASSES * n + PROBE
}

// instance-read-peak.6 design-checked -- a monomial interned from the exponents of its touched variables spends, where it is new, a unit a word of the format, its words cleared and stored, not a unit a variable, which it no longer encodes (log 0175-1, 0175-2)
/// The units of work of interning a monomial from the exponents of its
/// `touched` variables, in a format of `words` words a monomial
/// (`Table::intern_touched`): `MONOMIAL_PASSES` a touched variable, its
/// exponent written, hashed, and compared, and `PROBE`, its slot probed;
/// and where it is new `words`, its words cleared and stored.
pub(crate) const fn touched_units(touched: usize, words: usize, new: bool) -> usize {
    MONOMIAL_PASSES * touched + PROBE + if new { words } else { 0 }
}

/// A hash multiplier per variable of `variables`, drawn from `rng`: a
/// table's (f4-gfp.15), and the parse's for the text's distinct monomials
/// (instance-read-peak.3).
pub(crate) fn multipliers(variables: usize, rng: &mut impl Rng) -> Vec<u64> {
    (0..variables).map(|_| rng.next_u64()).collect()
}

/// The hash of the monomial whose nonzero exponents `exponents` gives, each
/// variable once with its exponent: the sum of `r·e` over them, `r` the
/// variable's multiplier in `multipliers` (f4-gfp.15).
#[inline(always)]
pub(crate) fn sum_hash(multipliers: &[u64], exponents: impl Iterator<Item = (usize, u32)>) -> u64 {
    exponents.fold(0u64, |h, (i, e)| hash_term(h, multipliers, i, e))
}

/// The hash `h` with variable i's term at exponent e added: its multiplier
/// in `multipliers` times e, wrapping.
#[inline(always)]
fn hash_term(h: u64, multipliers: &[u64], i: usize, e: u32) -> u64 {
    debug_assert!(
        i < multipliers.len(),
        "variable {i} of {n}",
        n = multipliers.len()
    );
    h.wrapping_add(multipliers[i].wrapping_mul(u64::from(e)))
}

/// The first k, in increasing order, whose mask `masks[k]` passes `mask` —
/// a monomial of mask `masks[k]` may divide one of mask `mask` — and for
/// which `test` holds; None where none. The masks are tested eight at a
/// time, into a bit set of the candidates, before `test` runs on them.
/// The masks after the last whole block of eight are tested one at a time.
/// With both sides complemented the test reads the reverse inclusion, as
/// the plain run's B criterion asks it (plain-update-time.2).
#[inline(always)]
pub(crate) fn find_passing(
    masks: &[u32],
    mask: u32,
    mut test: impl FnMut(usize) -> bool,
) -> Option<usize> {
    let not_m = !mask;
    let (blocks, rest) = masks.as_chunks::<BLOCK>();
    let mut from = 0;
    while let Some((b, mut candidates)) = next_block(blocks, from, not_m) {
        while candidates != 0 {
            let k = b * BLOCK + candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            if test(k) {
                return Some(k);
            }
        }
        from = b + 1;
    }
    let start = blocks.len() * BLOCK;
    (start..)
        .zip(rest)
        .find(|&(k, &mask)| mask & not_m == 0 && test(k))
        .map(|(k, _)| k)
}

// divisibility-time.7 design-checked -- the scan for the next block of eight masks with a candidate stands in a function of its own that the compiler does not inline, and the caller's rule runs on that block's candidates, not the scan inlined with the rule into each search (log 0043-1)
// mask-scan-time.5 tuned-checked -- a step tests eight masks, not 32 masks by one OR of their four blocks' tests before the block's own (log 0073-1)
/// The first block from `from` on with a candidate, a mask that passes the
/// query's mask `!not_m`: a monomial of that mask may divide one of the
/// query's. The block and its candidates, bit k for its k-th mask; None
/// where no block from `from` on has one.
#[inline(never)]
fn next_block(blocks: &[[u32; BLOCK]], from: usize, not_m: u32) -> Option<(usize, u32)> {
    for (b, block) in blocks.iter().enumerate().skip(from) {
        let mut candidates = 0u32;
        for (k, &mask) in block.iter().enumerate() {
            candidates |= u32::from(mask & not_m == 0) << k;
        }
        if candidates != 0 {
            return Some((b, candidates));
        }
    }
    None
}

// column-index-peak.4 practice-checked: array of structures -- a monomial's stamp and its column slot stand in one record, which every product of a build reads, not in two arrays of their own
/// A monomial's round and column slot: the round of the last matrix it
/// entered, 0 for none (`Table::open`), and its column there,
/// `MonoId::NONE` for none; while that matrix builds, its local column
/// (`enter_seen`).
#[derive(Clone, Copy)]
#[repr(C)]
struct Seen {
    stamp: u32,
    column: MonoId,
}

/// The record of a monomial new to the table: no round and no column.
const UNSEEN: Seen = Seen {
    stamp: 0,
    column: MonoId::NONE,
};

// column-index-peak.3 design-checked -- the build gives each monomial new to the round its local column, the count of the round's monomials before it in the order met, and writes that for every product, which the numbering maps to the sorted columns through a permutation, not the monomial id written and mapped through the table's column slot (monagan-2015 §2.1), the columns narrowed after the numbering (session 0113-1), nor the rows encoded after symbolic preprocessing by a second multiplication (pearce-2026 §2.1) (not measured)
/// Enters the monomial `id`, whose record is `seen`, into the matrix of
/// round `round`: where it is new to the round, it takes the round's
/// stamp, its id is appended to `fresh` and its column slot's value to
/// `previous`, and the slot takes its local column, the count of the
/// round's monomials entered before it, `previous`' length before. Its
/// local column, or a stop where `blocks::room` refuses the growth of
/// `fresh` or `previous`.
#[inline(always)]
fn enter_seen(
    seen: &mut Seen,
    id: MonoId,
    round: u32,
    fresh: &mut Vec<MonoId>,
    previous: &mut Vec<MonoId>,
) -> Result<MonoId, Stop> {
    if seen.stamp != round {
        blocks::room_for(fresh, 1)?;
        blocks::room_for(previous, 1)?;
        seen.stamp = round;
        fresh.push(id);
        let local = MonoId::at(previous.len());
        previous.push(seen.column);
        seen.column = local;
    }
    Ok(seen.column)
}

/// What a lookup that stores nothing reports for term k, whose monomial
/// the table holds under `id`, of hash `hash` and record `seen`:
/// `sink.held` with its local column where it bears the round `round`,
/// else `sink.pending`.
#[inline(always)]
fn found_term(sink: &mut impl LookupSink, k: usize, id: MonoId, hash: u64, seen: Seen, round: u32) {
    if seen.stamp == round {
        sink.held(k, seen.column);
    } else {
        sink.pending(k, id, hash);
    }
}

/// A table's records, its monomials' stamps and column slots, behind a raw
/// pointer that threads share while the table is borrowed
/// (`Table::seen_cells`). Each thread reads and writes the records of its
/// own monomials alone, so that no two threads touch one record.
pub(crate) struct SeenCells<'a> {
    seen: *mut Seen,
    /// The records' count, for the test profile's checks.
    len: usize,
    records: PhantomData<&'a mut [Seen]>,
}

// SAFETY: the cells hand out the record of an id alone, and their callers
// keep each id to one thread at a time (`get`, `set`), so that no record is
// touched by two threads at once.
unsafe impl Send for SeenCells<'_> {}

// SAFETY: as for `Send`.
unsafe impl Sync for SeenCells<'_> {}

impl SeenCells<'_> {
    /// The stamp and the column slot of `id`.
    ///
    /// # Safety
    ///
    /// id is an id of the table, and no other thread writes its record
    /// while this reads it.
    pub(crate) unsafe fn get(&self, id: MonoId) -> (u32, MonoId) {
        debug_assert!(
            id.index() < self.len,
            "record of id {id} past the table's {len} monomials",
            len = self.len
        );
        // SAFETY: id lies below the records' length, and no thread writes
        // its record, by the caller's guarantee.
        let seen = unsafe { self.seen.add(id.index()).read() };
        (seen.stamp, seen.column)
    }

    /// Sets the stamp and the column slot of `id`.
    ///
    /// # Safety
    ///
    /// id is an id of the table, and no other thread reads or writes its
    /// record while this writes it.
    pub(crate) unsafe fn set(&self, id: MonoId, stamp: u32, column: MonoId) {
        debug_assert!(
            id.index() < self.len,
            "record of id {id} past the table's {len} monomials",
            len = self.len
        );
        // SAFETY: id lies below the records' length, and no other thread
        // touches its record, by the caller's guarantee.
        unsafe { self.seen.add(id.index()).write(Seen { stamp, column }) };
    }
}

/// Pointers to a table's arrays and the slot array's shape, as `arrays`
/// took them, to read.
struct Arrays<W> {
    degree: *const u32,
    hash: *const u64,
    words: *const W,
    slots: *const u64,
    seen: *const Seen,
    /// The slot count less one.
    last: usize,
    shift: u32,
    /// The number of monomials, for the test profile's checks.
    len: usize,
}

/// The W words of the monomial `id` in the words `words` points at, with
/// no bounds check.
///
/// # Safety
///
/// The words from `id`·W to (`id` + 1)·W lie in the array `words` points
/// into.
#[inline(always)]
unsafe fn words_of<T: Copy, const W: usize>(words: *const T, id: usize) -> [T; W] {
    // SAFETY: the caller's guarantee; an array of T has T's alignment.
    unsafe { words.add(id * W).cast::<[T; W]>().read() }
}

/// The support of a monomial's words: bit k set where words `k·group` to
/// `(k + 1)·group` hold a word other than the default, the word of zero
/// exponents.
fn support_of<W: Copy + Eq + Default>(words: &[W], group: usize) -> u64 {
    debug_assert!(
        group > 0 && words.len() <= group * u64::BITS as usize,
        "{len} words in groups of {group}",
        len = words.len()
    );
    words
        .chunks(group)
        .enumerate()
        .filter(|(_, g)| g.iter().any(|&x| x != W::default()))
        .fold(0, |s, (k, _)| s | 1 << k)
}

/// Whether a table of format `format` keeps its monomials' supports: where
/// the format has more than `COPIED_WORDS` words.
fn keeps_supports<M: Format>(format: &M) -> bool {
    format.words() > COPIED_WORDS
}

// wide-format-products-time.7 design-checked -- the support is computed from the words stored, where a monomial enters the table, not handed in by each caller that formed the monomial (log 0132-2)
/// The mask a new monomial of the words `words` takes in a table of format
/// `format`, and its support of groups of `group` words where the table
/// keeps supports (`Table::insert`, `Stores::store`).
fn entries<M: Format>(format: &M, group: usize, words: &[M::Word]) -> (u32, Option<u64>) {
    (
        format.mask(words),
        keeps_supports(format).then(|| support_of(words, group)),
    )
}

// f4-gfp.44 practice-checked: multiplicative hashing -- the slot is the hash's top bits, not its low bits
/// The home slot of the hash `hash` in a slot array of shift `shift`
/// (`shift_of`): the hash's top bits.
#[inline(always)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the shift keeps the slot below the table's size"
)]
pub(crate) fn home(hash: u64, shift: u32) -> usize {
    (hash >> shift) as usize
}

/// The shift of a slot array of `slots` slots, a power of two: 64 less
/// log2 of the count, so that a hash shifted right by it is a slot.
pub(crate) fn shift_of(slots: usize) -> u32 {
    debug_assert!(slots.is_power_of_two(), "{slots} slots");
    u64::BITS - slots.trailing_zeros()
}

/// The slot of the id `id` whose hash is `hash`: the tag, the hash's low
/// 31 bits (`TAG`), above the id.
pub(crate) fn slot_of(hash: u64, id: MonoId) -> u64 {
    ((hash & TAG) << u32::BITS) | u64::from(id.raw())
}

/// The tag of the hash `hash` (`TAG`).
pub(crate) fn tag_of(hash: u64) -> u32 {
    (hash & TAG).narrow()
}

/// The tag a slot holds above its id. The empty slot's is no hash's.
fn tag_in(slot: u64) -> u32 {
    (slot >> u32::BITS).narrow()
}

/// The id a slot that is not empty holds.
fn id_in(slot: u64) -> MonoId {
    MonoId::from_raw((slot & u64::from(u32::MAX)).narrow())
}

// product-lookup-time.5 design-checked -- the probe reads the slot array with no bounds check, by the table's invariants: the first slot is the hash's top bits, every next one is masked, and every slot holds EMPTY_SLOT or an id below len() (log 0031-1)
// product-lookup-time.6 cited-checked: maier-2018 §5.7 -- a signature of the key, hash bits not used to find its position in the table, is stored beside the reference to the key, and a search compares the signatures before a full key comparison that involves a costly pointer dereference
// gf2-symbolic-speculation-time.1 cited-checked: harvey-2014 §2 -- a conditional addition or subtraction whose condition holds with probability 50 % or about 25 % is done by a conditional move instruction rather than by a branch, which it is still reasonable to prefer
// gf2-symbolic-speculation-time.8 design-checked -- the window keeps its candidate by comparing each slot's tag and moving the whole slot, not each slot tested for its tag and for the empty slot into a mask and the first match chosen by the masks, which took more instructions a lookup than the mispredictions they spared (log 0178-1)
// gf2-symbolic-speculation-time.9 design-checked -- the window reads the slots of the slot array itself, not a control byte a slot beside the slot array, eight of them compared as one word, which spared the mispredictions at more instructions a lookup and lost where the lookups probe few slots past the home slot (log 0178-1)
// gf2-symbolic-speculation-time.4 design-checked -- where the window passes the slot array's end, the probe loop runs alone, not the slot array padded with WINDOW − 1 slots that mirror its first ones (log 0178-1)
// gf2-symbolic-speculation-time.5 design-checked -- where the window's candidate is not the hash's monomial, the probe loop runs from the home slot, not from the slot past the window, which would need the window's test for the empty slot (log 0178-1)
// gf2-symbolic-speculation-time.6 design-checked -- every lookup of the table probes by this one function, the copies' products, the lookups per term, the interns, and the quotients alike, not the copies' products alone (log 0178-1)
/// The probe of the slot array at `slots`, of `last + 1` slots, for the
/// tag `tag` from the home slot `home` on: the first id under that tag
/// that `same` accepts, or the first empty slot, where the id would stand.
/// The `WINDOW` slots from the home slot on are read first, and the first
/// of them whose tag is `tag` is kept without a branch a slot. Where `same`
/// accepts it, the probe ends there; otherwise the probe loop tests each
/// slot from the home slot on, as it does alone where the window passes
/// the array's end and, in the test profile, under `WINDOW_OFF`.
///
/// # Safety
///
/// `slots` points at `last + 1` slots, a power of two, `home` lies at or
/// below `last`, every slot holds `EMPTY_SLOT` or an id under its tag that
/// `same` may be asked of, and an id `same` accepts stands at or before the
/// first empty slot from the home slot on, where linear probing places it.
#[inline(always)]
pub(crate) unsafe fn probe(
    slots: *const u64,
    last: usize,
    home: usize,
    tag: u32,
    mut same: impl FnMut(MonoId) -> bool,
) -> Result<MonoId, usize> {
    debug_assert!(!slots.is_null(), "a slot array");
    debug_assert!(last.wrapping_add(1).is_power_of_two(), "{last} + 1 slots");
    debug_assert!(home <= last, "slot {home} past the {last} + 1 slots");
    debug_assert!(u64::from(tag) <= TAG, "tag {tag} past the hash's bits");
    let windowed = home + WINDOW <= last + 1;
    #[cfg(test)]
    let windowed = windowed && !WINDOW_OFF.get();
    if windowed {
        // SAFETY: the WINDOW slots from the home slot on lie at or below
        // `last`.
        let mut candidate = unsafe { *slots.add(home + WINDOW - 1) };
        for k in (0..WINDOW - 1).rev() {
            // SAFETY: as above.
            let s = unsafe { *slots.add(home + k) };
            candidate = select_unpredictable(tag_in(s) == tag, s, candidate);
        }
        if tag_in(candidate) == tag {
            let id = id_in(candidate);
            if same(id) {
                return Ok(id);
            }
        }
    }
    let mut slot = home;
    loop {
        // SAFETY: the home slot lies at or below `last`, by the caller's
        // guarantee, and every next slot is masked by `last`.
        let s = unsafe { *slots.add(slot) };
        if s == EMPTY_SLOT {
            return Err(slot);
        }
        if tag_in(s) == tag && same(id_in(s)) {
            return Ok(id_in(s));
        }
        slot = (slot + 1) & last;
    }
}

/// The entry of monomial `id` in the per-monomial array `array`, named
/// `what`, with no bounds check outside the test profile, whose debug
/// assertions check it.
///
/// # Safety
///
/// `id` lies below `array.len()`.
#[inline(always)]
unsafe fn entry<'a, T>(array: &'a [T], id: MonoId, what: &str) -> &'a T {
    debug_assert!(
        id.index() < array.len(),
        "{what} of id {id} past the table's {len} monomials",
        len = array.len()
    );
    // SAFETY: the caller's guarantee.
    unsafe { array.get_unchecked(id.index()) }
}

/// The entry of monomial `id` in the per-monomial array `array`, named
/// `what`, to write, with no bounds check outside the test profile, whose
/// debug assertions check it.
///
/// # Safety
///
/// `id` lies below `array.len()`.
#[inline(always)]
unsafe fn entry_mut<'a, T>(array: &'a mut [T], id: MonoId, what: &str) -> &'a mut T {
    debug_assert!(
        id.index() < array.len(),
        "{what} of id {id} past the table's {len} monomials",
        len = array.len()
    );
    // SAFETY: the caller's guarantee.
    unsafe { array.get_unchecked_mut(id.index()) }
}

/// The `w` words from `start`, with no bounds check outside the test
/// profile, whose debug assertions check it.
///
/// # Safety
///
/// `start + w` lies at or below `words.len()`.
#[inline(always)]
unsafe fn at<W>(words: &[W], start: usize, w: usize) -> &[W] {
    debug_assert!(
        start + w <= words.len(),
        "words {start} to {end} past the table's {len}",
        end = start + w,
        len = words.len()
    );
    // SAFETY: the caller's guarantee.
    unsafe { words.get_unchecked(start..start + w) }
}

#[cfg(test)]
mod tests {
    use rand_core::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    use super::*;
    use crate::monomial::Dense16;
    use crate::order::Grevlex;

    fn table(n: usize) -> Table<Dense16> {
        Table::new(Dense16::new(n), &mut Xoshiro256PlusPlus::seed_from_u64(7))
    }

    fn exponents(t: &Table<Dense16>, id: MonoId) -> Vec<u32> {
        (0..t.format().variables())
            .map(|i| t.exponent(id, i))
            .collect()
    }

    /// Products, quotients, and lcms of pairs of 1728 monomials, every
    /// seventh against every eleventh, find the id the exponents intern to,
    /// across many doublings of the slot array, and ids never move.
    #[test]
    fn operations_agree_with_interning() {
        let mut t = table(3);
        let mut ids = Vec::new();
        for a in 0..12 {
            for b in 0..12 {
                for c in 0..12 {
                    ids.push((
                        (a, b, c),
                        t.intern(&[a, b, c], &mut Budget::unbounded()).unwrap(),
                    ));
                }
            }
        }
        assert_eq!(t.len(), 12 * 12 * 12);
        for &((a, b, c), id) in &ids {
            assert_eq!(t.intern(&[a, b, c], &mut Budget::unbounded()), Ok(id));
            assert_eq!(exponents(&t, id), [a, b, c]);
            assert_eq!(t.degree(id), a + b + c);
        }
        for &((a, b, c), x) in ids.iter().step_by(7) {
            for &((d, e, f), y) in ids.iter().step_by(11) {
                let p = t.mul(x, y, &mut Budget::unbounded()).unwrap();
                assert_eq!(exponents(&t, p), [a + d, b + e, c + f]);
                assert_eq!(
                    t.intern(&[a + d, b + e, c + f], &mut Budget::unbounded()),
                    Ok(p)
                );
                assert_eq!(t.div(p, y, &mut Budget::unbounded()), Ok(x));
                assert_eq!(t.div(p, x, &mut Budget::unbounded()), Ok(y));
                let l = t.lcm(x, y, &mut Budget::unbounded()).unwrap();
                assert_eq!(exponents(&t, l), [a.max(d), b.max(e), c.max(f)]);
                assert_eq!(
                    t.intern(&[a.max(d), b.max(e), c.max(f)], &mut Budget::unbounded()),
                    Ok(l)
                );
                assert!(t.divides(x, l) && t.divides(y, l));
                assert_eq!(t.divides(x, y), a <= d && b <= e && c <= f);
            }
        }
        // ids interned first still name their monomials
        for &((a, b, c), id) in &ids {
            assert_eq!(exponents(&t, id), [a, b, c]);
        }
    }

    #[test]
    fn products_past_the_format_overflow() {
        let mut t = table(2);
        let x = t.intern(&[20000, 0], &mut Budget::unbounded()).unwrap();
        let y = t.intern(&[0, 15000], &mut Budget::unbounded()).unwrap();
        let len = t.len();
        assert_eq!(t.mul(x, y, &mut Budget::unbounded()), Err(Limit::Overflow));
        assert_eq!(t.lcm(x, y, &mut Budget::unbounded()), Err(Limit::Overflow));
        assert_eq!(t.len(), len, "an overflow stores nothing");
        let z = t.intern(&[12767, 0], &mut Budget::unbounded()).unwrap();
        let p = t.mul(x, z, &mut Budget::unbounded()).unwrap();
        assert_eq!(exponents(&t, p), [32767, 0]);
    }

    #[test]
    fn columns_stamps_and_order() {
        let mut t = table(2);
        let x = t.intern(&[1, 0], &mut Budget::unbounded()).unwrap();
        let y = t.intern(&[0, 1], &mut Budget::unbounded()).unwrap();
        assert_eq!((t.column(x), t.stamp(x)), (MonoId::NONE, 0));
        t.set_column(x, MonoId::at(3));
        t.set_stamp(y, 5);
        assert_eq!((t.column(x), t.stamp(y)), (MonoId::at(3), 5));
        assert_eq!(t.cmp(&Grevlex, x, y), Ordering::Greater);
        assert_eq!(t.cmp(&Grevlex, y, y), Ordering::Equal);
    }
}
