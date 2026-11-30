//! Cofactor tracking: for every element g of the basis the cofactors `c_j`
//! with g = Σ `c_j·f_j` over the instance's generators `f_j` (`OBJECTIVES.md`,
//! _Call parameters_). `Tracked` tracks them, in a build with the feature
//! `cofactors` alone. `NoCofactors` tracks nothing, and with it the hooks
//! compile to nothing.
//!
//! The trait is the crate's own: its hooks name the engine's monomial table
//! and its budget.

#[cfg(feature = "cofactors")]
use rand_core::Rng;

use crate::Stop;
#[cfg(feature = "cofactors")]
use crate::blocks;
use crate::budget::Budget;
#[cfg(feature = "cofactors")]
use crate::budget::Site;
use crate::field::Field;
use crate::halt::Halt;
use crate::id::{KeepId, MonoId, RowId, RowSource};
#[cfg(feature = "cofactors")]
use crate::module::Rank1;
use crate::monomial::Format;
#[cfg(feature = "cofactors")]
use crate::narrow::{self, Narrow};
use crate::order::Order;
use crate::poly::Sparse;
#[cfg(feature = "cofactors")]
use crate::poly::{Exponents, Poly};
#[cfg(feature = "cofactors")]
use crate::sort::{KEY, RUN, payload, same_key, sort_runs};
use crate::table::Table;
#[cfg(feature = "cofactors")]
use crate::table::monomial_units;
use crate::terms;
#[cfg(feature = "cofactors")]
use crate::text::{write_basis_line, write_poly};

// text-stop-latency.5 design-checked -- each entry of a cofactor text, over GF(p) and over Q, spends ENTRY, 16, units beside its terms, not a tick per entry nor nothing (not measured)
/// Units an entry spends beside its terms: an entry of a cofactor text or
/// of a replay's cofactor image, and an entry a composition or a lift
/// reads.
pub(crate) const ENTRY: usize = 16;

// cofactor-stop-latency.3 tuned-checked -- a composition and a lift spend TERM, 64, units a term after each chunk of TERMS, 2^12, terms of an entry, not a spend per entry of its whole length nor 16 units a term (log 0058-1)
/// Units of work per term of a composition or a lift: one product in the
/// cofactor table, summed.
#[cfg(feature = "cofactors")]
pub(crate) const TERM: usize = 64;

/// The terms of an entry a composition or a lift sums between two spends.
#[cfg(feature = "cofactors")]
pub(crate) const TERMS: usize = 1 << 12;

/// A quotient of a division by a basis: the index of the basis element,
/// and the quotient's terms, (monomial of the run's table, coefficient).
pub(crate) type Quotient<F> = (u32, Vec<(MonoId, <F as Field>::Coef)>);

/// What a run tells its cofactor tracking. A matrix's rows are t·g for
/// elements g of the basis. The reduction of a row subtracts multiples of
/// pivots from it, each a row of the matrix or a row kept before, and a row
/// that is kept becomes a new element.
pub(crate) trait Cofactors<F: Field, M: Format> {
    /// The cofactors of an element on its way into the basis.
    type Element;

    // fglm-lex.14 design-checked -- the division and the composition run where the cofactor tracking keeps cofactors, Cofactors::TRACKS, a constant of the trait, not a runtime flag or a division in every lex call (not measured)
    /// Whether the tracking keeps cofactors: false for `NoCofactors`.
    const TRACKS: bool;

    /// The element made from generator j, made monic by the factor s. Its
    /// entries spend a unit of `budget` a generator. A stop where the
    /// budget's check stops the call, and `Halt::Size` where the steps
    /// pass what a `u32` numbers.
    fn input(&mut self, j: usize, s: F::Coef, budget: &mut Budget) -> Result<Self::Element, Halt>;
    /// What makes the cofactors of an element whose cofactors are not
    /// tracked: Some for `NoCofactors`, None for a tracking that keeps
    /// them, which has no such element. A carry to the plain run takes one
    /// for each element it carries (signature-run-losses.1).
    fn untracked() -> Option<fn() -> Self::Element>;
    /// The next element of the basis, in the order made, has these
    /// cofactors.
    fn push(&mut self, element: Self::Element);
    /// A matrix of `rows` rows is reduced next, and the rows kept so far are
    /// forgotten.
    fn matrix(&mut self, rows: usize);
    /// The reduction of row r begins. A row begun before and not kept
    /// reduced to zero.
    fn start(&mut self, r: RowId);
    // call-stop-latency.66 design-checked -- the hooks input, start_kept, sub_kept, and keep take the call's budget and return its stop, which NoCofactors' Ok(()) compiles to nothing, not each hook returning the units it walked for its caller to spend (log 0138-7)
    /// The row being reduced begins as kept row k. Kept row k is read no
    /// more: the row replaces it once kept. Spends a unit of `budget` per
    /// row of k's combination; a stop where the budget's check stops the
    /// call.
    fn start_kept(&mut self, k: KeepId, budget: &mut Budget) -> Result<(), Stop>;
    /// The row being reduced loses v times row q of the matrix.
    fn sub_row(&mut self, q: RowId, v: F::Coef);
    /// The row being reduced loses v times kept row k. Spends a unit of
    /// `budget` per row of k's combination; a stop where the budget's check
    /// stops the call.
    fn sub_kept(&mut self, k: KeepId, v: F::Coef, budget: &mut Budget) -> Result<(), Stop>;
    /// The row being reduced is multiplied by s.
    fn scale(&mut self, s: F::Coef);
    /// The row being reduced is kept, as the next kept row. Spends a unit
    /// of `budget` per row its combination touched; a stop where the
    /// budget's check stops the call.
    fn keep(&mut self, budget: &mut Budget) -> Result<(), Stop>;
    /// The cofactors of kept row k, from those of the elements its matrix's
    /// rows `rows` multiply, over the run's table `table`. Each row of the
    /// combination spends what its multiplier's interning spends,
    /// `table::monomial_units`, and `ENTRY` units of `budget` per
    /// generator, and `TERM` units a term of the entry it reads, after each
    /// `TERMS` of them. A stop where the budget's check stops the call.
    fn compose(
        &mut self,
        k: KeepId,
        rows: &[RowSource],
        table: &Table<M>,
        budget: &mut Budget,
    ) -> Result<Self::Element, Halt>;
    /// The cofactors of `Σ_u` `q_u·g_u`: `quotients` holds per element u, by
    /// index into `elements`, the terms of `q_u`, monomials of the run's table
    /// `table`; `elements[u]` holds `g_u`'s cofactors. Each term of a
    /// quotient spends what its monomial's interning spends,
    /// `table::monomial_units`, and `ENTRY` units of `budget` per
    /// generator, and `TERM` units a term of the entry it reads, after each
    /// `TERMS` of them. A stop where the budget's check stops the call.
    fn lift(
        &mut self,
        quotients: &[Quotient<F>],
        elements: &[Self::Element],
        table: &Table<M>,
        budget: &mut Budget,
    ) -> Result<Self::Element, Halt>;
    // text-stop-latency.1 design-checked -- every text spends a unit of work a byte on the call's budget as it is written, and a writer stops where the budget's check stops the call, not a tick per polynomial or entry nor one full check after each text (log 0057-1)
    /// Writes the cofactor text of these elements, in this order, with the
    /// instance's variable names. Each entry spends `ENTRY` units of
    /// `budget`, its sort what `sort_ids` spends and `KEY` units a term
    /// gathered, and its text what `write_poly` spends. A stop where the
    /// budget's check stops the call, the text then cut short.
    fn write<O: Order<M>>(
        &self,
        out: &mut String,
        names: &[&str],
        order: &O,
        elements: &[Self::Element],
        budget: &mut Budget,
    ) -> Result<(), Stop>;
    /// The cofactors of these elements, in this order, as terms, each entry
    /// in the order its text writes it; None for `NoCofactors`. Each entry
    /// spends as `write` says but for its text, and then what
    /// `terms::Residues::push` spends. A stop where the budget's check stops
    /// the call.
    fn terms<O: Order<M>>(
        &self,
        order: &O,
        elements: &[Self::Element],
        budget: &mut Budget,
    ) -> Result<Option<terms::Cofactors>, Stop>;
    /// Writes the derivation text of these elements, in this order, with the
    /// instance's variable names (`OBJECTIVES.md`, _Derivation_): the steps
    /// they need, in the order made and numbered from 0, each summand of a
    /// step grouped with those of its source, and the `basis:` line. A
    /// step whose summands all name such steps, or that has none, is left
    /// out with them, save an element's own, written as `(0)*f[0]`. Each
    /// group spends `ENTRY` units of `budget`, and its
    /// multiplier what `write_poly` spends. A stop where the budget's check
    /// stops the call, the text then cut short.
    fn derivation(
        &self,
        out: &mut String,
        names: &[&str],
        elements: &[Self::Element],
        budget: &mut Budget,
    ) -> Result<(), Stop>;
    /// The derivation of these elements, in this order, as the lift reads
    /// it: the steps `derivation` writes, each coefficient a residue; None
    /// for `NoCofactors`. A unit of `budget` a summand walked and one an
    /// exponent copied; a stop where the budget's check stops the call.
    fn derivation_image(
        &self,
        elements: &[Self::Element],
        budget: &mut Budget,
    ) -> Result<Option<DerivationImage>, Stop>;
    /// Per element, per generator, its cofactor as the lift reads it, the
    /// terms in decreasing order of `order`; empty for `NoCofactors`. Each
    /// entry spends `ENTRY` units of `budget`, its sort what `sort_ids`
    /// spends, and `KEY` units and its variables a term gathered. A stop
    /// where the budget's check stops the call.
    fn image<O: Order<M>>(
        &self,
        order: &O,
        elements: &[Self::Element],
        budget: &mut Budget,
    ) -> Result<Vec<Vec<Sparse>>, Stop>;
}

// f4-gfp.25 practice-checked: monomorphization -- the cofactor tracking is a type parameter of run, and its empty implementation a zero-sized type with empty methods, not a runtime flag tested at each hook
/// No cofactors: every hook is empty.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoCofactors;

impl<F: Field, M: Format> Cofactors<F, M> for NoCofactors {
    type Element = ();

    const TRACKS: bool = false;

    #[inline(always)]
    fn input(&mut self, _: usize, _: F::Coef, _: &mut Budget) -> Result<(), Halt> {
        Ok(())
    }

    fn untracked() -> Option<fn()> {
        Some(|| ())
    }

    #[inline(always)]
    fn push(&mut self, (): ()) {}

    #[inline(always)]
    fn matrix(&mut self, _: usize) {}

    #[inline(always)]
    fn start(&mut self, _: RowId) {}

    #[inline(always)]
    fn start_kept(&mut self, _: KeepId, _: &mut Budget) -> Result<(), Stop> {
        Ok(())
    }

    #[inline(always)]
    fn sub_row(&mut self, _: RowId, _: F::Coef) {}

    #[inline(always)]
    fn sub_kept(&mut self, _: KeepId, _: F::Coef, _: &mut Budget) -> Result<(), Stop> {
        Ok(())
    }

    #[inline(always)]
    fn scale(&mut self, _: F::Coef) {}

    #[inline(always)]
    fn keep(&mut self, _: &mut Budget) -> Result<(), Stop> {
        Ok(())
    }

    #[inline(always)]
    fn compose(
        &mut self,
        _: KeepId,
        _: &[RowSource],
        _: &Table<M>,
        _: &mut Budget,
    ) -> Result<(), Halt> {
        Ok(())
    }

    #[inline(always)]
    fn lift(
        &mut self,
        _: &[Quotient<F>],
        _: &[()],
        _: &Table<M>,
        _: &mut Budget,
    ) -> Result<(), Halt> {
        Ok(())
    }

    #[inline(always)]
    fn write<O: Order<M>>(
        &self,
        _: &mut String,
        _: &[&str],
        _: &O,
        _: &[()],
        _: &mut Budget,
    ) -> Result<(), Stop> {
        Ok(())
    }

    #[inline(always)]
    fn terms<O: Order<M>>(
        &self,
        _: &O,
        _: &[()],
        _: &mut Budget,
    ) -> Result<Option<terms::Cofactors>, Stop> {
        Ok(None)
    }

    #[inline(always)]
    fn derivation(&self, _: &mut String, _: &[&str], _: &[()], _: &mut Budget) -> Result<(), Stop> {
        Ok(())
    }

    #[inline(always)]
    fn derivation_image(&self, _: &[()], _: &mut Budget) -> Result<Option<DerivationImage>, Stop> {
        Ok(None)
    }

    fn image<O: Order<M>>(
        &self,
        _: &O,
        _: &[()],
        _: &mut Budget,
    ) -> Result<Vec<Vec<Sparse>>, Stop> {
        Ok(Vec::new())
    }
}

/// What a summand of a derivation's step multiplies: generator j of the
/// instance, zero ones counted, or an earlier step.
#[cfg(feature = "cofactors")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Generator(u32),
    Step(u32),
}

/// One summand c·t·r of a step: its source r, its multiplier t, a monomial
/// of the cofactor table, and its coefficient c.
#[cfg(feature = "cofactors")]
type Summand<F> = (Source, MonoId, <F as Field>::Coef);

// derivation.1 design-checked -- every element made, an input, a composition, or a lift, is a step of the derivation, recorded as it is made, not the elements of the reduced basis alone traced back once the run ends (not measured)
/// The derivation of every element made so far (`OBJECTIVES.md`,
/// _Derivation_): step k is the sum of its summands c·t·r, its summands
/// back to back.
#[cfg(feature = "cofactors")]
struct Derivation<F: Field> {
    /// Step k's summands end at `ends[k]`.
    ends: Vec<u32>,
    summands: Vec<Summand<F>>,
}

#[cfg(feature = "cofactors")]
impl<F: Field> Derivation<F> {
    fn new() -> Derivation<F> {
        Derivation {
            ends: Vec::new(),
            summands: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    fn step(&self, k: usize) -> &[Summand<F>] {
        let start = if k == 0 { 0 } else { self.ends[k - 1] };
        &self.summands[start as usize..self.ends[k] as usize]
    }

    /// Records the next step, its summands those pushed since the last:
    /// its number.
    fn close(&mut self) -> Result<u32, Halt> {
        blocks::reserve(&mut self.ends, 1)?;
        self.ends.push(narrow::id(self.summands.len())?);
        Ok(narrow::id(self.ends.len() - 1)?)
    }
}

/// The steps a derivation text holds (`Cofactors::derivation`), numbered as
/// written: each step's summands back to back, sorted by source, a source
/// a generator or a written step; and the written step of each element.
#[cfg(feature = "cofactors")]
struct Written<F: Field> {
    ends: Vec<u32>,
    summands: Vec<Summand<F>>,
    basis: Vec<u32>,
}

#[cfg(feature = "cofactors")]
impl<F: Field> Written<F> {
    fn step(&self, k: usize) -> &[Summand<F>] {
        let start = if k == 0 { 0 } else { self.ends[k - 1] };
        &self.summands[start as usize..self.ends[k] as usize]
    }
}

/// A run's derivation of its basis as the lift reads it: the steps its
/// text holds, numbered as written, each step's summands back to back.
/// A summand's source is generator j, 2j, or written step i, 2i + 1; its
/// multiplier n exponents; its coefficient a residue per lane of the run's
/// field, every summand's at the first lane's prime, then at the next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DerivationImage {
    pub(crate) ends: Vec<u32>,
    pub(crate) sources: Vec<u64>,
    pub(crate) exponents: Vec<u32>,
    pub(crate) coefs: Vec<u64>,
    /// The written step of each element of the basis, in the image's order.
    pub(crate) basis: Vec<u32>,
}

impl DerivationImage {
    /// Whether `other` has the same steps, sources, and multipliers, and
    /// the same written step for each element of the basis.
    pub(crate) fn fits(&self, other: &DerivationImage) -> bool {
        self.ends == other.ends
            && self.sources == other.sources
            && self.exponents == other.exponents
            && self.basis == other.basis
    }
}

/// The cofactors of one element: per generator j its cofactor, as terms
/// (monomial of the cofactor table, nonzero coefficient) in no order, and
/// the step of the derivation that made it. The cofactors are empty where
/// the tracking composes none (`Tracked::composing`).
#[cfg(feature = "cofactors")]
pub(crate) struct CofactorRow<F: Field> {
    terms: Vec<(MonoId, F::Coef)>,
    /// Generator j's terms end at `ends[j]`.
    ends: Vec<u32>,
    step: u32,
}

#[cfg(feature = "cofactors")]
impl<F: Field> CofactorRow<F> {
    fn entry(&self, j: usize) -> &[(MonoId, F::Coef)] {
        let start = if j == 0 { 0 } else { self.ends[j - 1] };
        &self.terms[start as usize..self.ends[j] as usize]
    }
}

// f4-gfp.23 design-checked -- cofactors are tracked by combinations, a row being reduced keeping the sparse combination of the matrix's rows it is made of and a new element's cofactors composed once from it, not every row operation applied to cofactor polynomials as it happens (log 0004-4)
/// Cofactors tracked by combinations: a row being reduced keeps the
/// combination of its matrix's rows it is made of, dense over them, a kept
/// row keeps it sparse, and a new element's
/// cofactors are composed once, from its combination and the cofactors of
/// the elements those rows multiply.
#[cfg(feature = "cofactors")]
pub struct Tracked<F: Field, M: Format> {
    field: F,
    /// The cofactors' monomials, and the sum of a cofactor composed.
    sums: Sums<F, M>,
    /// The monomial 1 of the cofactor table.
    one: MonoId,
    /// How many generators the instance has, zero ones included.
    generators: usize,
    /// The cofactors of every element of the basis, in the order made.
    elements: Vec<CofactorRow<F>>,
    // f4-gfp.46 cited-checked: gilbert-1988 §2 -- u_j is computed as a dense n-vector, so that a multiple of a column is subtracted from it in constant time per nonzero in that column
    /// The combination of the row being reduced, dense over the matrix's
    /// rows. `touched` holds every row where it may be nonzero, some twice.
    comb: Vec<F::Coef>,
    touched: Vec<RowId>,
    /// What the row being reduced is multiplied by, the combination aside.
    factor: F::Coef,
    /// The combination of each row kept from the current matrix: (row of the
    /// matrix, nonzero coefficient).
    kept: Vec<Vec<(RowId, F::Coef)>>,
    /// The multipliers of a combination's rows, or a quotient's monomials,
    /// in the cofactor table.
    multipliers: Vec<MonoId>,
    /// Every step made, in the order made.
    derivation: Derivation<F>,
    /// Whether a composition and a lift compose the element's cofactors
    /// beside its step.
    composes: bool,
}

/// The cofactor table, and the cofactor of one generator while `compose`
/// or `lift` sums it.
#[cfg(feature = "cofactors")]
struct Sums<F: Field, M: Format> {
    // f4-gfp.24 design-checked -- cofactor monomials have a table of their own, of the same format, not the engine's (not measured)
    /// The cofactors' monomials.
    table: Table<M>,
    // f4-gfp.47 practice-checked: sparse accumulator -- a cofactor is summed into an array over the cofactor table's monomial ids with a list of the ids touched, not into a map keyed by monomial
    /// One generator's cofactor while it is summed, dense over `table`,
    /// and every monomial where it may be nonzero, some twice.
    sum: Vec<F::Coef>,
    summed: Vec<MonoId>,
    /// The exponents of a monomial on its way into `table`.
    exponents: Vec<u32>,
}

#[cfg(feature = "cofactors")]
impl<F: Field, M: Format> Sums<F, M> {
    /// The monomial `t` of the run's table `from` in the cofactor table:
    /// `table::monomial_units` units of `budget`, and a growth of the table
    /// spent there.
    #[inline(always)]
    fn intern(&mut self, from: &Table<M>, t: MonoId, budget: &mut Budget) -> Result<MonoId, Halt> {
        for (i, e) in self.exponents.iter_mut().enumerate() {
            *e = from.exponent(t, i);
        }
        // call-stop-latency.65 design-checked -- a multiplier of a composition or a quotient's monomial of a lift, interned into the cofactor table, spends table::monomial_units, as the parse's monomials, not unspent beside the ENTRY units per generator its row spends (log 0138-7)
        budget.spend(monomial_units(self.exponents.len()), Site::Cofactors)?;
        Ok(self.table.intern(&self.exponents, budget)?)
    }

    /// Adds the terms `entry` times c·s to the sum, s a monomial of the
    /// cofactor table: `ENTRY` units of `budget` for the entry, and `TERM`
    /// units a term after each `TERMS` of them.
    #[inline(always)]
    fn add(
        &mut self,
        field: F,
        s: MonoId,
        c: F::Coef,
        entry: &[(MonoId, F::Coef)],
        budget: &mut Budget,
    ) -> Result<(), Halt> {
        let zero = F::Coef::default();
        // cofactor-stop-latency.2 design-checked -- a composition and a lift spend ENTRY, 16, units per entry they read, in place of the tick per row and generator, and per term of a quotient and generator, not the tick kept beside the spends (not measured)
        budget.spend(ENTRY, Site::Cofactors)?;
        for chunk in entry.chunks(TERMS) {
            for &(t, a) in chunk {
                // The product's degree is checked against the format.
                let st = self.table.mul(s, t, budget)?;
                if st.index() >= self.sum.len() {
                    let more = self.table.len() - self.sum.len();
                    blocks::reserve(&mut self.sum, more)?;
                    self.sum.resize(self.table.len(), zero);
                }
                let x = &mut self.sum[st.index()];
                if *x == zero {
                    blocks::reserve(&mut self.summed, 1)?;
                    self.summed.push(st);
                }
                *x = field.add(*x, field.mul(c, a));
            }
            // cofactor-stop-latency.3 tuned-checked -- a composition and a lift spend TERM, 64, units a term after each chunk of TERMS, 2^12, terms of an entry, not a spend per entry of its whole length nor 16 units a term (log 0058-1)
            budget.spend(TERM * chunk.len(), Site::Cofactors)?;
        }
        Ok(())
    }

    /// Moves the sum's nonzero terms to `out` as its next generator's
    /// cofactor, and leaves the sum 0.
    #[inline(always)]
    fn drain(&mut self, out: &mut CofactorRow<F>) -> Result<(), Halt> {
        let zero = F::Coef::default();
        for &u in &self.summed {
            // A monomial summed twice is read once: the first read clears
            // it.
            let x = std::mem::take(&mut self.sum[u.index()]);
            if x != zero {
                blocks::reserve(&mut out.terms, 1)?;
                out.terms.push((u, x));
            }
        }
        self.summed.clear();
        blocks::reserve(&mut out.ends, 1)?;
        out.ends.push(narrow::id(out.terms.len())?);
        Ok(())
    }
}

#[cfg(feature = "cofactors")]
impl<F: Field, M: Format> Tracked<F, M> {
    /// Tracking for an instance of `generators` generators, whose cofactor
    /// table draws its hash multipliers from `rng`.
    pub(crate) fn new(field: F, format: M, generators: usize, rng: &mut impl Rng) -> Tracked<F, M> {
        let mut table = Table::new(format, rng);
        #[allow(clippy::expect_used, reason = "the table is new, and 1 has degree 0")]
        let one = table
            .intern(&vec![0; format.variables()], &mut Budget::unbounded())
            .expect("the monomial 1 fits every format and the empty table, which it does not grow");
        Tracked {
            field,
            sums: Sums {
                table,
                sum: Vec::new(),
                summed: Vec::new(),
                exponents: vec![0; format.variables()],
            },
            one,
            generators,
            elements: Vec::new(),
            comb: Vec::new(),
            touched: Vec::new(),
            factor: field.coef(1),
            kept: Vec::new(),
            multipliers: Vec::new(),
            derivation: Derivation::new(),
            composes: true,
        }
    }

    // derivation.3 design-checked -- the tracking records the derivation always and composes the cofactors only where the call asks for them, a choice made when the tracking is made, not the cofactors composed later from the derivation, where a cofactor table past its format could no longer start the call over (monomial-formats.9) (not measured)
    /// The tracking, composing each element's cofactors beside its step
    /// where `composes`, and its step alone where not.
    pub(crate) fn composing(mut self, composes: bool) -> Tracked<F, M> {
        self.composes = composes;
        self
    }

    /// Entry j of `element` into `entry`, its terms in decreasing order of
    /// `order`, gathered through `terms`. Spends `ENTRY` units of `budget`,
    /// and what `sort_terms` spends; a stop where the budget's check stops
    /// the call.
    fn sorted_entry<O: Order<M>>(
        &self,
        element: &CofactorRow<F>,
        j: usize,
        order: &O,
        terms: &mut Vec<(MonoId, F::Coef)>,
        entry: &mut Poly<F, Rank1>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(j < self.generators, "generator {j} past the instance's");
        // text-stop-latency.5 design-checked -- each entry of a cofactor text, over GF(p) and over Q, spends ENTRY, 16, units beside its terms, not a tick per entry nor nothing (not measured)
        budget.spend(ENTRY, Site::Cofactors)?;
        terms.clear();
        terms.extend_from_slice(element.entry(j));
        // f4-gfp.48 design-checked -- an element's cofactors stay in the order summed and are sorted when the cofactor text is written, not after each composition (not measured)
        sort_terms(&self.sums.table, order, terms, budget)?;
        entry.monomials.clear();
        entry.coefs.clear();
        for &(u, c) in terms.iter() {
            entry.monomials.push(u);
            entry.coefs.push(c);
        }
        Ok(())
    }

    /// Adds c to the combination at row q.
    #[inline]
    fn add(&mut self, q: RowId, c: F::Coef) {
        let zero = F::Coef::default();
        let x = &mut self.comb[q.index()];
        if *x == zero {
            self.touched.push(q);
        }
        *x = self.field.add(*x, c);
    }

    /// Clears the combination.
    fn clear(&mut self) {
        for &q in &self.touched {
            self.comb[q.index()] = F::Coef::default();
        }
        self.touched.clear();
    }

    // derivation.2 transferred-checked: compilers, dead-code elimination -- carried into the derivation text, which holds the steps the elements written need, numbered again from 0, not every step the run made (not measured)
    /// The steps the derivation of `elements` needs, as written: a step
    /// whose summands all name void steps, or that has none, is void and
    /// left out with the summands that name it, save a step an element is,
    /// written with no summand; a step that is 1·e[i] alone
    /// is written as e[i]; the steps left, in the order made, numbered from
    /// 0. A unit of `budget` a summand walked.
    fn written(
        &self,
        elements: &[CofactorRow<F>],
        budget: &mut Budget,
    ) -> Result<Written<F>, Stop> {
        let made = &self.derivation;
        let n = made.len();
        // `void` and `needed`, then `same`, `number`, and `stack`.
        blocks::room_of::<bool>(n)?;
        blocks::room_of::<bool>(n)?;
        blocks::room_of::<u32>(n)?;
        blocks::room_of::<u32>(n)?;
        blocks::room_of::<u32>(elements.len())?;
        // A placeholder of a replay (q-replay-reduction-time.4) has no
        // summand, and adds nothing to the steps that name it.
        let mut void = vec![false; n];
        for k in 0..n {
            void[k] = made.step(k).iter().all(|&(r, _, _)| match r {
                Source::Generator(_) => false,
                Source::Step(i) => void[i as usize],
            });
        }
        // derivation.8 design-checked -- a step that is 1·e[i] alone, as the inter-reduction makes of an element it leaves as it is, is written as e[i], not as a step of its own (not measured)
        let one = self.field.coef(1);
        let mut same: Vec<u32> = Vec::with_capacity(n);
        for k in 0..n {
            let stands = match made.step(k) {
                &[(Source::Step(i), t, c)] if t == self.one && c == one && !void[i as usize] => {
                    same[i as usize]
                }
                _ => Narrow::<u32>::narrow(k),
            };
            same.push(stands);
        }
        let alias = |r: Source| match r {
            Source::Step(i) => Source::Step(same[i as usize]),
            Source::Generator(j) => Source::Generator(j),
        };
        let mut needed = vec![false; n];
        let mut stack: Vec<u32> = elements.iter().map(|e| same[e.step as usize]).collect();
        while let Some(k) = stack.pop() {
            let k = k as usize;
            if needed[k] {
                continue;
            }
            needed[k] = true;
            budget.spend(1 + made.step(k).len(), Site::Cofactors)?;
            for &(r, _, _) in made.step(k) {
                match alias(r) {
                    Source::Step(i) if !void[i as usize] && !needed[i as usize] => {
                        blocks::reserve(&mut stack, 1)?;
                        stack.push(i);
                    }
                    Source::Step(_) | Source::Generator(_) => {}
                }
            }
        }
        let mut number = vec![u32::MAX; n];
        for (next, k) in (0..n).filter(|&k| needed[k]).enumerate() {
            // A step's number is below the steps made, which `close` keeps
            // below u32::MAX.
            number[k] = Narrow::<u32>::narrow(next);
        }
        blocks::room_of::<u32>(elements.len())?;
        let mut written = Written {
            ends: Vec::new(),
            summands: Vec::new(),
            basis: elements
                .iter()
                .map(|e| number[same[e.step as usize] as usize])
                .collect(),
        };
        for k in (0..n).filter(|&k| needed[k]) {
            let start = written.summands.len();
            blocks::reserve(&mut written.summands, made.step(k).len())?;
            written.summands.extend(
                made.step(k)
                    .iter()
                    .filter(|(r, _, _)| match r {
                        Source::Step(i) => !void[*i as usize],
                        Source::Generator(_) => true,
                    })
                    .map(|&(r, t, c)| match alias(r) {
                        Source::Step(i) => (Source::Step(number[i as usize]), t, c),
                        generator @ Source::Generator(_) => (generator, t, c),
                    }),
            );
            written.summands[start..].sort_by_key(|&(r, _, _)| r);
            blocks::reserve(&mut written.ends, 1)?;
            written
                .ends
                .push(Narrow::<u32>::narrow(written.summands.len()));
        }
        Ok(written)
    }

    /// Cofactors with no terms, one empty entry per generator, of the step
    /// `step`.
    fn empty(&self, step: u32) -> CofactorRow<F> {
        CofactorRow {
            terms: Vec::new(),
            ends: vec![0; self.generators],
            step,
        }
    }
}

#[cfg(feature = "cofactors")]
impl<F: Field, M: Format> Cofactors<F, M> for Tracked<F, M> {
    type Element = CofactorRow<F>;

    const TRACKS: bool = true;

    fn input(&mut self, j: usize, s: F::Coef, budget: &mut Budget) -> Result<CofactorRow<F>, Halt> {
        let ends = (0..self.generators).map(|i| u32::from(i >= j)).collect();
        // call-stop-latency.33 design-checked -- the cofactor tracking spends the combinations its kept rows' walks pass, a unit a row, a unit a generator of an input's entries, and a term an image gathers its variables beside KEY, not the reducer's spends of the row's entries alone (log 0138-7)
        budget.spend(self.generators, Site::Cofactors)?;
        blocks::reserve(&mut self.derivation.summands, 1)?;
        self.derivation
            .summands
            .push((Source::Generator(narrow::id(j)?), self.one, s));
        let step = self.derivation.close()?;
        Ok(CofactorRow {
            terms: vec![(self.one, s)],
            ends,
            step,
        })
    }

    fn untracked() -> Option<fn() -> CofactorRow<F>> {
        None
    }

    fn push(&mut self, element: CofactorRow<F>) {
        self.elements.push(element);
    }

    fn matrix(&mut self, rows: usize) {
        self.clear();
        self.comb.clear();
        self.comb.resize(rows, F::Coef::default());
        self.kept.clear();
    }

    fn start(&mut self, r: RowId) {
        self.clear();
        self.factor = self.field.coef(1);
        self.add(r, self.field.coef(1));
    }

    // order-family.21 design-checked -- start_kept moves kept row k's combination into the row being reduced, not a copy that leaves it in place (not measured)
    fn start_kept(&mut self, k: KeepId, budget: &mut Budget) -> Result<(), Stop> {
        self.clear();
        self.factor = self.field.coef(1);
        // Nothing reads kept row k again.
        let kept = std::mem::take(&mut self.kept[k.index()]);
        for &(q, c) in &kept {
            self.add(q, c);
        }
        // call-stop-latency.33 design-checked -- the cofactor tracking spends the combinations its kept rows' walks pass, a unit a row, a unit a generator of an input's entries, and a term an image gathers its variables beside KEY, not the reducer's spends of the row's entries alone (log 0138-7)
        budget.spend(kept.len(), Site::Cofactors)
    }

    fn sub_row(&mut self, q: RowId, v: F::Coef) {
        self.add(q, self.field.neg(v));
    }

    fn sub_kept(&mut self, k: KeepId, v: F::Coef, budget: &mut Budget) -> Result<(), Stop> {
        let f = self.field;
        let minus = f.neg(v);
        // The kept rows stay as they are while the row is reduced.
        let kept = std::mem::take(&mut self.kept[k.index()]);
        for &(q, c) in &kept {
            self.add(q, f.mul(minus, c));
        }
        let walked = kept.len();
        self.kept[k.index()] = kept;
        // call-stop-latency.33 design-checked -- the cofactor tracking spends the combinations its kept rows' walks pass, a unit a row, a unit a generator of an input's entries, and a term an image gathers its variables beside KEY, not the reducer's spends of the row's entries alone (log 0138-7)
        budget.spend(walked, Site::Cofactors)
    }

    fn scale(&mut self, s: F::Coef) {
        self.factor = self.field.mul(self.factor, s);
    }

    fn keep(&mut self, budget: &mut Budget) -> Result<(), Stop> {
        let f = self.field;
        let zero = F::Coef::default();
        let mut combination = Vec::new();
        for &q in &self.touched {
            // A row touched twice is read once: the first read clears it.
            let x = std::mem::take(&mut self.comb[q.index()]);
            if x != zero {
                blocks::reserve(&mut combination, 1)?;
                combination.push((q, f.mul(x, self.factor)));
            }
        }
        let walked = self.touched.len();
        self.touched.clear();
        blocks::reserve(&mut self.kept, 1)?;
        self.kept.push(combination);
        // call-stop-latency.33 design-checked -- the cofactor tracking spends the combinations its kept rows' walks pass, a unit a row, a unit a generator of an input's entries, and a term an image gathers its variables beside KEY, not the reducer's spends of the row's entries alone (log 0138-7)
        budget.spend(walked, Site::Cofactors)
    }

    fn compose(
        &mut self,
        k: KeepId,
        rows: &[RowSource],
        table: &Table<M>,
        budget: &mut Budget,
    ) -> Result<CofactorRow<F>, Halt> {
        let combination = &self.kept[k.index()];
        // Each row's multiplier, a monomial of the run's table, in the
        // cofactor table.
        self.multipliers.clear();
        blocks::reserve(&mut self.multipliers, combination.len())?;
        for &(q, _) in combination {
            let t = rows[q.index()].multiplier;
            self.multipliers.push(self.sums.intern(table, t, budget)?);
        }
        blocks::reserve(&mut self.derivation.summands, combination.len())?;
        for (&(q, c), &t) in combination.iter().zip(&self.multipliers) {
            let source = self.elements[rows[q.index()].element.index()].step;
            self.derivation.summands.push((Source::Step(source), t, c));
        }
        let step = self.derivation.close()?;
        if !self.composes {
            return Ok(self.empty(step));
        }
        blocks::room_of::<u32>(self.generators)?;
        let mut out = CofactorRow {
            terms: Vec::new(),
            ends: Vec::with_capacity(self.generators),
            step,
        };
        for j in 0..self.generators {
            for (&(q, c), &t) in combination.iter().zip(&self.multipliers) {
                let element = &self.elements[rows[q.index()].element.index()];
                self.sums.add(self.field, t, c, element.entry(j), budget)?;
            }
            self.sums.drain(&mut out)?;
        }
        Ok(out)
    }

    fn lift(
        &mut self,
        quotients: &[Quotient<F>],
        elements: &[CofactorRow<F>],
        table: &Table<M>,
        budget: &mut Budget,
    ) -> Result<CofactorRow<F>, Halt> {
        // Each quotient's monomials, of the run's table, in the cofactor
        // table, one after the other.
        self.multipliers.clear();
        let terms = quotients.iter().map(|(_, q)| q.len()).sum();
        blocks::reserve(&mut self.multipliers, terms)?;
        for (_, q) in quotients {
            for &(s, _) in q {
                self.multipliers.push(self.sums.intern(table, s, budget)?);
            }
        }
        blocks::reserve(&mut self.derivation.summands, terms)?;
        let mut multipliers = self.multipliers.iter();
        for (u, q) in quotients {
            let source = Source::Step(elements[*u as usize].step);
            for (&(_, c), &s) in q.iter().zip(&mut multipliers) {
                self.derivation.summands.push((source, s, c));
            }
        }
        let step = self.derivation.close()?;
        if !self.composes {
            return Ok(self.empty(step));
        }
        blocks::room_of::<u32>(self.generators)?;
        let mut out = CofactorRow {
            terms: Vec::new(),
            ends: Vec::with_capacity(self.generators),
            step,
        };
        for j in 0..self.generators {
            let mut multipliers = self.multipliers.iter();
            for (u, q) in quotients {
                let entry = elements[*u as usize].entry(j);
                for (&(_, c), &s) in q.iter().zip(&mut multipliers) {
                    self.sums.add(self.field, s, c, entry, budget)?;
                }
            }
            self.sums.drain(&mut out)?;
        }
        Ok(out)
    }

    fn write<O: Order<M>>(
        &self,
        out: &mut String,
        names: &[&str],
        order: &O,
        elements: &[CofactorRow<F>],
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        out.push('[');
        let mut entry: Poly<F, Rank1> = Poly {
            monomials: Vec::new(),
            coefs: Vec::new(),
            position: (),
        };
        let mut terms: Vec<(MonoId, F::Coef)> = Vec::new();
        for (i, element) in elements.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            out.push('[');
            for j in 0..self.generators {
                if j > 0 {
                    out.push(',');
                }
                self.sorted_entry(element, j, order, &mut terms, &mut entry, budget)?;
                // text-stop-latency.1 design-checked -- every text spends a unit of work a byte on the call's budget as it is written, and a writer stops where the budget's check stops the call, not a tick per polynomial or entry nor one full check after each text (log 0057-1)
                write_poly(out, names, &self.sums.table, &self.field, &entry, budget)?;
            }
            out.push(']');
        }
        out.push_str("]:\n");
        Ok(())
    }

    fn terms<O: Order<M>>(
        &self,
        order: &O,
        elements: &[CofactorRow<F>],
        budget: &mut Budget,
    ) -> Result<Option<terms::Cofactors>, Stop> {
        let count = elements
            .iter()
            .map(|e| {
                (0..self.generators)
                    .map(|j| e.entry(j).len())
                    .sum::<usize>()
            })
            .sum();
        let n = self.sums.table.format().variables();
        let mut entries = terms::Residues::new(n, count)?;
        let mut entry: Poly<F, Rank1> = Poly {
            monomials: Vec::new(),
            coefs: Vec::new(),
            position: (),
        };
        let mut terms: Vec<(MonoId, F::Coef)> = Vec::new();
        for element in elements {
            for j in 0..self.generators {
                self.sorted_entry(element, j, order, &mut terms, &mut entry, budget)?;
                entries.push(&self.sums.table, &self.field, &entry, budget)?;
            }
        }
        Ok(Some(terms::Cofactors::new(
            elements.len(),
            self.generators,
            entries.finish(),
        )))
    }

    fn derivation(
        &self,
        out: &mut String,
        names: &[&str],
        elements: &[CofactorRow<F>],
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let written = self.written(elements, budget)?;
        let mut entry: Poly<F, Rank1> = Poly {
            monomials: Vec::new(),
            coefs: Vec::new(),
            position: (),
        };
        for k in 0..written.ends.len() {
            out.push_str("e[");
            out.push_str(&k.to_string());
            out.push_str("] = ");
            let step = written.step(k);
            // Only an element that is a void step comes here empty, and the
            // checker rules on it.
            if step.is_empty() {
                out.push_str("(0)*f[0]\n");
                continue;
            }
            for (g, run) in step.chunk_by(|a, b| a.0 == b.0).enumerate() {
                budget.spend(ENTRY, Site::Cofactors)?;
                if g > 0 {
                    out.push_str(" + ");
                }
                entry.monomials.clear();
                entry.coefs.clear();
                for &(_, t, c) in run {
                    entry.monomials.push(t);
                    entry.coefs.push(c);
                }
                out.push('(');
                write_poly(out, names, &self.sums.table, &self.field, &entry, budget)?;
                out.push_str(")*");
                let (letter, index) = match run[0].0 {
                    Source::Generator(j) => ('f', j),
                    Source::Step(i) => ('e', i),
                };
                out.push(letter);
                out.push('[');
                out.push_str(&index.to_string());
                out.push(']');
            }
            out.push('\n');
        }
        write_basis_line(out, written.basis.iter().map(|&k| k as usize), budget)
    }

    fn derivation_image(
        &self,
        elements: &[CofactorRow<F>],
        budget: &mut Budget,
    ) -> Result<Option<DerivationImage>, Stop> {
        let written = self.written(elements, budget)?;
        let n = self.sums.table.format().variables();
        let summands = written.summands.len();
        blocks::room_of::<u32>(written.ends.len())?;
        blocks::room_of::<u32>(written.basis.len())?;
        blocks::room_of::<u64>(summands)?;
        blocks::room_of::<u32>(summands.saturating_mul(n))?;
        blocks::room_of::<u64>(summands.saturating_mul(F::LANES))?;
        let mut image = DerivationImage {
            ends: written.ends.clone(),
            sources: Vec::with_capacity(written.summands.len()),
            exponents: Vec::with_capacity(written.summands.len() * n),
            coefs: Vec::with_capacity(written.summands.len() * F::LANES),
            basis: written.basis.clone(),
        };
        let mut term = vec![0; n];
        for chunk in written.summands.chunks(RUN) {
            budget.spend(chunk.len() * (1 + n), Site::Cofactors)?;
            for &(r, t, _) in chunk {
                image.sources.push(match r {
                    Source::Generator(j) => u64::from(j) << 1,
                    Source::Step(i) => u64::from(i) << 1 | 1,
                });
                self.sums.table.unpack(t, &mut term);
                image.exponents.extend_from_slice(&term);
            }
        }
        for k in 0..F::LANES {
            for chunk in written.summands.chunks(RUN) {
                budget.spend(chunk.len(), Site::Cofactors)?;
                image
                    .coefs
                    .extend(chunk.iter().map(|&(_, _, c)| self.field.lane(c, k)));
            }
        }
        Ok(Some(image))
    }

    fn image<O: Order<M>>(
        &self,
        order: &O,
        elements: &[CofactorRow<F>],
        budget: &mut Budget,
    ) -> Result<Vec<Vec<Sparse>>, Stop> {
        let n = self.sums.table.format().variables();
        let mut image = Vec::with_capacity(elements.len());
        let mut ids: Vec<MonoId> = Vec::new();
        let mut term = vec![0; n];
        for element in elements {
            let mut row = Vec::with_capacity(self.generators);
            for j in 0..self.generators {
                // cofactor-stop-latency.4 design-checked -- a replay's cofactor image sorts each entry by sort_ids and gathers its terms RUN at a time, spending ENTRY an entry and KEY a term, not one comparison sort per entry and one pass, unspent (log 0055-2, 0058-1)
                budget.spend(ENTRY, Site::Cofactors)?;
                let entry = element.entry(j);
                ids.clear();
                ids.extend(entry.iter().map(|t| t.0));
                // As `write` sorts them (f4-gfp.48).
                let at = sort_ids(&self.sums.table, order, &ids, budget)?;
                let mut sparse = Sparse {
                    exponents: Exponents::with_capacity(entry.len() * n),
                    coefs: Vec::with_capacity(entry.len()),
                };
                for chunk in at.chunks(RUN) {
                    for &i in chunk {
                        let (u, c) = entry[i as usize];
                        // result-time.1 design-checked -- the writers of a result read a monomial's exponents from its whole words, lane after lane, not one variable at a time through `exponent` (log 0033-1, 0042-1)
                        self.sums.table.unpack(u, &mut term);
                        sparse.exponents.extend_from_slice(&term);
                        sparse.coefs.push(self.field.value(c));
                    }
                    // call-stop-latency.33 design-checked -- the cofactor tracking spends the combinations its kept rows' walks pass, a unit a row, a unit a generator of an input's entries, and a term an image gathers its variables beside KEY, not the reducer's spends of the row's entries alone (log 0138-7)
                    budget.spend(chunk.len() * (KEY + n), Site::Cofactors)?;
                }
                row.push(sparse);
            }
            image.push(row);
        }
        Ok(image)
    }
}

// text-stop-latency.9 design-checked -- the sort orders the entry's monomial ids and the terms follow by a gather, the keys' decreasing sort one function for every format and order, not the terms sorted with their coefficients (log 0057-1)
/// Sorts the terms by decreasing monomial: their monomial ids by
/// `sort_ids`, then the terms gathered in that order, `RUN` at a time, each
/// spending `KEY` units a term. A stop where the budget's check stops the
/// call, the terms then as they were.
#[cfg(feature = "cofactors")]
fn sort_terms<M: Format, O: Order<M>, C: Copy>(
    table: &Table<M>,
    order: &O,
    terms: &mut Vec<(MonoId, C)>,
    budget: &mut Budget,
) -> Result<(), Stop> {
    let ids: Vec<MonoId> = terms.iter().map(|t| t.0).collect();
    let at = sort_ids(table, order, &ids, budget)?;
    let mut sorted: Vec<(MonoId, C)> = Vec::with_capacity(terms.len());
    // text-stop-latency.8 design-checked -- the runs of equal keys are sorted through sort_runs, and the keys built and the terms gathered RUN at a time, each spent, not the ties sorted as sort::ties sorts them nor the keys and the gather in one pass each, unspent (log 0057-1)
    for chunk in at.chunks(RUN) {
        sorted.extend(chunk.iter().map(|&i| terms[i as usize]));
        budget.spend(chunk.len() * KEY, Site::Cofactors)?;
    }
    *terms = sorted;
    Ok(())
}

/// The indices of `ids`, distinct monomials, in decreasing order of their
/// monomials, the order `sort_unstable_by` returns on them. In a keyed
/// order they are sorted by their keys, built `RUN` at a time and spending
/// `KEY` units a key, and each run of equal keys by the order's comparison;
/// in any other order by the comparison. Each sort is `sort_runs`'s. A stop
/// where the budget's check stops the call.
#[cfg(feature = "cofactors")]
pub(crate) fn sort_ids<M: Format, O: Order<M>>(
    table: &Table<M>,
    order: &O,
    ids: &[MonoId],
    budget: &mut Budget,
) -> Result<Vec<u32>, Stop> {
    // text-stop-latency.6 design-checked -- a cofactor entry over GF(p) is sorted in runs past RUN elements by sort_runs, not one sort spent after it (log 0057-1)
    if !O::KEYED {
        let mut at: Vec<u32> = (0..ids.len().narrow()).collect();
        let cmp = |&a: &u32, &b: &u32| table.cmp(order, ids[b as usize], ids[a as usize]);
        sort_runs(&mut at, cmp, budget, Site::Cofactors)?;
        return Ok(at);
    }
    // text-stop-latency.7 cited-checked: bachmann-1998 §4, attributes it to Macaulay [4] -- a monomial is compared by its rank, one integer whose order is the monomial order
    // matrix-sort-time.5 design-checked -- an element of a keyed sort is one u128, the key's first 96 bits above a 32-bit payload, the id or the row, not the key's first 128 bits beside the payload in 24 bytes (log 0032-1)
    // Here the payload is the term's index in `ids`.
    let mut keyed: Vec<u128> = Vec::with_capacity(ids.len());
    // text-stop-latency.8 design-checked -- the runs of equal keys are sorted through sort_runs, and the keys built and the terms gathered RUN at a time, each spent, not the ties sorted as sort::ties sorts them nor the keys and the gather in one pass each, unspent (log 0057-1)
    for (k, chunk) in ids.chunks(RUN).enumerate() {
        let start = k * RUN;
        let keys = chunk.iter().enumerate();
        keyed.extend(keys.map(|(i, &u)| table.key(order, u) | (start + i) as u128));
        budget.spend(chunk.len() * KEY, Site::Cofactors)?;
    }
    decreasing(&mut keyed, budget)?;
    // matrix-sort-time.6 design-checked -- elements whose first 96 bits agree are sorted by the order's comparison, not by the key's next 96 bits built for their run (log 0032-1)
    for run in keyed.chunk_by_mut(|&a, &b| same_key(a, b)) {
        if run.len() > 1 {
            let cmp = |&a: &u128, &b: &u128| {
                table.cmp(order, ids[payload(b) as usize], ids[payload(a) as usize])
            };
            sort_runs(run, cmp, budget, Site::Cofactors)?;
        }
    }
    Ok(keyed.iter().map(|&k| payload(k)).collect())
}

// text-stop-latency.9 design-checked -- the sort orders the entry's monomial ids and the terms follow by a gather, the keys' decreasing sort one function for every format and order, not the terms sorted with their coefficients (log 0057-1)
/// Sorts the keyed elements into decreasing order by `sort_runs`. A stop
/// where the budget's check stops the call.
#[cfg(feature = "cofactors")]
#[inline(never)]
fn decreasing(keyed: &mut [u128], budget: &mut Budget) -> Result<(), Stop> {
    sort_runs(keyed, |a, b| b.cmp(a), budget, Site::Cofactors)
}
