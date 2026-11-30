//! The entry into a run, for a call over GF(p) (`call::call`) and for the
//! lift over Q: picks the monomorphization of the run, the order's and the
//! monomial format's, and hands the result to the checker
//! where the call asks for it. A run whose degree passes its format
//! starts over in the next wider,
//! and a signature run that hands over goes on in the plain run from its
//! work, or starts over there (`f4::run_sig`). A run
//! for the lift over Q returns its result as an image (`Image`), or
//! over a field of more than one lane, without cofactors, an image per
//! lane for a learn run and a pair image (`PairImage`) for a replay.
//! Where the call asks for the call report, this module
//! writes its lines of the call, of each run's start, inputs, echelon, and
//! end, and of the image, the texts, FGLM, and the checker.

use std::fmt;
use std::num::NonZeroUsize;

use rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::blocks;
use crate::budget::{Budget, PROBE, Site, trim_before_texts};
#[cfg(test)]
use crate::budget::{TRIAL_FORCED, WORK_FORCED};
#[cfg(feature = "checker")]
use crate::checker::Mode;
#[cfg(feature = "cofactors")]
use crate::cofactors::Tracked;
use crate::cofactors::{Cofactors, DerivationImage, NoCofactors};
use crate::f4::{Carried, HANDOVER, SigEnd};
use crate::fglm;
use crate::field::{Field, GF8_BOUND, Gf2};
use crate::halt::Halt;
use crate::id::MonoId;
use crate::matrix;
use crate::module::Rank1;
use crate::monomial::{Dense4, Dense8, Dense16, Dense32, Format, WIDTHS, Width};
use crate::narrow;
use crate::order::{Block, Deglex, Grevlex, Lex, MonomialOrder, Order};
use crate::poly::{Elements, Exponents, Poly, Sparse};
use crate::report::{Opt, Or, Secs, Stage, cpu, cpu_id, on, os, simd};
use crate::shape::{Built, Kept, Shape, Shaping};
use crate::sig::Pairs;
use crate::sort::RUN;
use crate::table::Table;
use crate::terms;
use crate::text::{Header, Unread, write_basis};
use crate::trace::{Learner, Record, Trace};
use crate::{CheckerMode, Ended, Error, Output, Params, Stats, Stop, Threads, VERSION};

/// The call report's `call` line, where `budget` holds the report: the
/// crate version, the parameters as the call reads them, the entry point `entry`, whether the
/// trace listens, the processor's name, id, and extensions, and the operating
/// system and the pointer width.
pub(crate) fn report_call(budget: &mut Budget, params: &Params, entry: &str, listens: bool) {
    let Some(report) = budget.report() else {
        return;
    };
    let threads = match params.options.threads {
        Threads::All => "all".to_string(),
        Threads::Count(k) => k.to_string(),
    };
    let (checker, error) = params.options.checker.map_or(("off", None), checker_fields);
    let deadline = params.options.deadline.map(|d| d.as_millis());
    report.line(
        "call",
        format_args!(
            " version={version} entry={entry} order={order} seed={seed} threads={threads} \
             signatures={signatures} echelon={echelon} cofactors={cofactors} \
             checker={checker}{error} deadline={deadline} memory={memory} \
             cancel={cancel} trace={trace} cpu={cpu} cpu-id={cpu_id} simd={simd} \
             os={os} bits={bits}",
            version = VERSION,
            order = params.order,
            seed = params.options.seed,
            signatures = on(params.options.signatures),
            echelon = on(params.options.echelon),
            cofactors = on(params.options.cofactors),
            error = Opt("error", error),
            deadline = Or(deadline, "none"),
            memory = Or(params.options.memory, "none"),
            cancel = on(params.options.cancel.is_some()),
            trace = if listens { "listens" } else { "off" },
            cpu = Or(cpu(), "none"),
            cpu_id = Or(cpu_id(), "none"),
            simd = Or(simd(), "none"),
            os = Or(os(), "none"),
            bits = usize::BITS,
        ),
    );
}

// reduce-threads.11 design-checked -- every call counts its threads after its read line, and its budget holds them for the rounds' reductions and the lift's replays, not a run over GF(p) on one thread whatever threads allows (f4-gfp.30), nor the threads counted over Q alone (q-replays-threads.18) (not measured)
/// What a call does once its header is read: the call report's `read`
/// line, the header as read and the field it decided, `gf2`, `gf8`,
/// `gf31`, `gf64`, or `q`; then the threads the call may use counted, `threads`,
/// and set in `budget` (`Budget::set_threads`). The count, or
/// `Error::Threads` where the system does not tell it.
pub(crate) fn header_read(
    budget: &mut Budget,
    header: &Header,
    field: &str,
    threads: Threads,
) -> Result<NonZeroUsize, Error> {
    if let Some(report) = budget.report() {
        report.line(
            "read",
            format_args!(
                " variables={variables} characteristic={characteristic} field={field}",
                variables = header.variables,
                characteristic = header.characteristic
            ),
        );
    }
    let threads = threads.count()?;
    budget.set_threads(threads);
    Ok(threads)
}

// call-report.10 design-checked -- call::call puts the report into the outcome, once, at the end, not each site that builds an outcome (not measured)
/// `outcome` with the call report where `budget` holds one: its `stop`
/// line where a bound stopped the call, then its `end` line, and the
/// report taken out of the budget into `Ended::report`.
pub(crate) fn report_end(budget: &mut Budget, mut outcome: Ended) -> Ended {
    if let Some(report) = budget.report() {
        // Not read off `basis`, which a call of terms leaves None.
        let result = match outcome.stopped {
            Some(stop) => {
                let bound = stop.name();
                report.line("stop", format_args!(" bound={bound}"));
                "stopped"
            }
            None => "basis",
        };
        let bytes = outcome.basis.as_ref().map(String::len);
        let time = Secs(report.since_start());
        // report-peak-inherited.4 design-checked -- where the resident set or the peak cannot be read the end line carries no process-rss field, not zeros, mimalloc's figures, or an error
        let rss = report.rss();
        report.line(
            "end",
            format_args!(
                " result={result}{bytes} time={time}{start}{peak}{grown}",
                bytes = Opt("bytes", bytes),
                start = Opt("process-rss-start", rss.map(|(s, _)| s)),
                peak = Opt("process-rss-peak", rss.map(|(_, p)| p)),
                grown = Opt("process-rss-grown", rss.map(|(s, p)| p.saturating_sub(s))),
            ),
        );
    }
    if let Some(report) = budget.take_report() {
        let (text, sink_error) = report.finish();
        outcome.report = Some(text);
        outcome.sink_error = sink_error;
    }
    outcome
}

/// The outcome of a call in the field `field`: what `call::call` did after it
/// read the header (gfp-large-primes.3).
#[allow(
    clippy::too_many_arguments,
    reason = "the field, the instance and what was read of it, the call's parameters, record, and order, and the budget, trace, and learner the run borrows, none of which belongs with another"
)]
pub(crate) fn call_in<F: Field, T: Trace, L: Learner>(
    field: F,
    params: &Params,
    record: Option<&Record>,
    widths: (Width, Width),
    named: &MonomialOrder,
    header: &Header,
    budget: &mut Budget,
    trace: &mut T,
    learner: &mut L,
) -> Result<Ended, Error> {
    let made = run_in(
        field, params, record, widths, false, named, header, budget, trace, learner, None,
    )?;
    match made {
        Made::Outcome(outcome) => Ok(outcome),
        #[allow(
            clippy::unreachable,
            reason = "`finish` makes an image only where `image` holds, false here, and every call over GF(p) meets this match in the tests"
        )]
        Made::Image(_) | Made::Lanes(_) | Made::Pair(_) => {
            unreachable!("a run asked for no image made one")
        }
    }
}

// q-lift.29 design-checked -- a run's result reaches the lift as an image, exponent vectors and residues read from the run's tables, not the run's canonical basis text and cofactor text read back (not measured)
/// One run's result over one prime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Image {
    /// The leading monomials of the reduced basis, by increasing leading
    /// monomial, n exponents each.
    pub(crate) leads: Vec<u32>,
    /// The reduced basis, each element monic, by increasing leading
    /// monomial, without its leading term.
    pub(crate) basis: Vec<Sparse>,
    /// Per element, per generator of the instance, the cofactor; empty
    /// where the run composed none (`Run::composes`).
    pub(crate) cofactors: Vec<Vec<Sparse>>,
    /// The derivation of the basis, where the run's parameters ask for it
    /// (`Options::derivation`) and it tracked.
    pub(crate) derivation: Option<Box<DerivationImage>>,
    pub(crate) stats: Stats,
}

// q-lift-rest-time.1 cited-checked: dekleine-2001 §2, §1 -- a polynomial mapped to Z_p1 × … × Z_pb[x] is stored as its monomials once, each with its coefficients at the b primes beside it, and the polynomial operations are done on the b primes at once to amortize the monomial cost over the arithmetic
/// A pair replay's reduced basis at its two primes, without cofactors:
/// per element its terms but the leading one, once, with their
/// coefficients at the first prime, a coefficient 0 where the residue
/// there is 0, and their coefficients at the second beside.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PairImage {
    /// As `Image::leads`: at both primes.
    pub(crate) leads: Vec<u32>,
    /// Per element, its terms and their coefficients at the first prime.
    pub(crate) first: Vec<Sparse>,
    /// Per element, the coefficients of `first`'s terms at the second
    /// prime.
    pub(crate) second: Vec<Vec<u64>>,
    /// As `Image::derivation`: at both primes.
    pub(crate) derivation: Option<Box<DerivationImage>>,
    pub(crate) stats: Stats,
}

/// A run's result for the lift: its image, or the outcome of a run a
/// bound stopped.
pub(crate) enum Imaged {
    Image(Image),
    /// A learn run over a field of more than one lane: an image per lane,
    /// in lane order (q-later-runs-time.1).
    Lanes(Vec<Image>),
    /// A replay over two primes at once: its basis at both, on one list of
    /// terms (q-lift-rest-time.1).
    Pair(PairImage),
    Stopped(Ended),
}

/// A run in the field `field` as `call_in` runs it, the widths `WIDTHS`,
/// whose reduced basis, and cofactors where `params` asks for cofactors,
/// become an `Image`, or over a field of more than one lane, without
/// cofactors, an image per lane for a learn run and a `PairImage` for a
/// replay; `params.options.checker` is not read. A replay where there is
/// a record, else a run that tells `learner` what it records. A replay
/// that tracks no cofactors, where `kept` is Some, runs from the shape kept
/// there, or keeps the shape of what it builds where none is kept.
#[allow(
    clippy::too_many_arguments,
    reason = "the field, the instance and its header, the call's parameters, record, and order, the budget, trace, and learner the run borrows, and the kept shape, none of which belongs with another"
)]
pub(crate) fn image_in<F: Field, T: Trace, L: Learner>(
    field: F,
    params: &Params,
    record: Option<&Record>,
    named: &MonomialOrder,
    header: &Header,
    budget: &mut Budget,
    trace: &mut T,
    learner: &mut L,
    kept: Option<&mut Kept>,
) -> Result<Imaged, Error> {
    let made = run_in(
        field, params, record, WIDTHS, true, named, header, budget, trace, learner, kept,
    )?;
    Ok(match made {
        Made::Image(image) => Imaged::Image(image),
        Made::Lanes(images) => Imaged::Lanes(images),
        Made::Pair(image) => Imaged::Pair(image),
        // A run that makes an image returns an outcome where a bound
        // stopped it alone.
        Made::Outcome(outcome) => Imaged::Stopped(outcome),
    })
}

/// The narrowest width a run over the field `F` takes: `W4` where the
/// field starts narrow (gf2-monomial-time.2), else `W8`.
fn narrowest<F: Field>() -> Width {
    if F::STARTS_NARROW {
        Width::W4
    } else {
        Width::W8
    }
}

/// What `call_in` and `image_in` run: the run in the field `field`, which
/// makes an image where `image` is true, and a replay's shape in `kept`. It
/// takes the widths from `first` to `last`, neither below the field's
/// narrowest width (`narrowest`).
#[allow(
    clippy::too_many_arguments,
    reason = "the field, the instance and what was read of it, the call's parameters, record, and order, whether it makes an image, the budget, trace, and learner the run borrows, and the kept shape, none of which belongs with another"
)]
#[allow(
    clippy::expect_used,
    reason = "Ran::Done(None) comes only from a run whose basis FGLM changes, and run_in runs none"
)]
fn run_in<F: Field, T: Trace, L: Learner>(
    field: F,
    params: &Params,
    record: Option<&Record>,
    (first, last): (Width, Width),
    image: bool,
    named: &MonomialOrder,
    header: &Header,
    budget: &mut Budget,
    trace: &mut T,
    learner: &mut L,
    kept: Option<&mut Kept>,
) -> Result<Made, Error> {
    let refused = || Error::Order {
        name: params.order.to_string(),
    };
    // The checker reads the instance as terms, made once for the run.
    let instance = match checker_instance(header, params, image, budget) {
        Ok(instance) => instance,
        Err(Unread::Error(error)) => return Err(error),
        Err(Unread::Stop(why)) => return Ok(Made::Outcome(stopped(why, Stats::default()))),
    };
    let run = Run {
        instance: instance.as_ref(),
        params,
        variables: header.variables,
        names: &header.names,
        field,
        record,
        named,
        change: false,
        image,
        // gf2-monomial-time.8 design-checked -- a run raises both ends of the widths it is given to its field's narrowest width, so that a run over GF(p) asked for `W4` runs in `W8`, not an error where a caller names a width below the field's narrowest (log 0136-2)
        first: first.max(narrowest::<F>()),
        last: last.max(narrowest::<F>()),
        order: (),
    };
    // order-family.4 practice-checked: monomorphization -- the entry point matches the order once and runs a copy of the run compiled for Grevlex, Deglex, Lex, or Block, not one order type that holds which of them it is and matches at each comparison
    let made = match named {
        MonomialOrder::Grevlex => {
            run.with(Grevlex)
                .widening(header, trace, learner, budget, kept, Why::Start)?
        }
        // deglex-order.1 design-checked -- a deglex call runs F4 in deglex from its input, as a grevlex call does, not the grevlex basis changed to deglex by FGLM where the ideal is zero-dimensional, as a lex call does (log 0157-1)
        MonomialOrder::Deglex => {
            run.with(Deglex)
                .widening(header, trace, learner, budget, kept, Why::Start)?
        }
        MonomialOrder::Lex => return run.lex(header, trace, learner, budget, kept),
        // fglm-lex.19 design-checked -- FGLM is wired for lex alone, and a block order keeps F4 in the block order, not FGLM for every order of the family but grevlex where the ideal is zero-dimensional (log 0011-2)
        MonomialOrder::Block(sizes) => {
            let block = Block::new(sizes, header.variables).ok_or_else(refused)?;
            run.with(block)
                .widening(header, trace, learner, budget, kept, Why::Start)?
        }
    };
    Ok(made.expect("a run whose basis FGLM does not change returns an outcome"))
}

/// What a call reads besides its monomorphized parts, and its field and
/// order.
struct Run<'a, F, O> {
    /// The instance as terms, where the call asks for the checker and the
    /// run makes a result.
    instance: Option<&'a terms::Instance>,
    params: &'a Params,
    variables: usize,
    /// The names the texts write; none for an instance of terms.
    names: &'a [&'a str],
    field: F,
    /// The record a replay replays, None for a run.
    record: Option<&'a Record>,
    /// The order as the call named it.
    named: &'a MonomialOrder,
    /// Whether the run is a lex call's grevlex run, whose basis FGLM
    /// changes to lex.
    change: bool,
    /// Whether the run makes an image for the lift in place of the texts.
    image: bool,
    /// The narrowest width the run may take, where it starts, save a replay
    /// from a kept shape, which starts in the shape's width (q-replay-time.10).
    first: Width,
    /// The widest width the run may take.
    last: Width,
    order: O,
}

impl<'a, F: Field> Run<'a, F, ()> {
    /// The run in the order `order`.
    fn with<O>(&self, order: O) -> Run<'a, F, O> {
        Run {
            instance: self.instance,
            params: self.params,
            variables: self.variables,
            names: self.names,
            field: self.field,
            record: self.record,
            named: self.named,
            change: self.change,
            image: self.image,
            first: self.first,
            last: self.last,
            order,
        }
    }

    // fglm-lex.1 cited-checked: eder-2013a §5 -- in such cases it is more efficient to compute a Gröbner basis w.r.t. the graded reverse-lexicographical ordering and then to use a Gröbner conversion via FGLM; faugere-1993 §1 and abstract -- for the lexicographical basis it is usually much faster to compute the basis for the degree ordering and to use the algorithm than a direct computation by Buchberger's algorithm
    // fglm-lex.15 design-checked -- a record of a lex call whose basis FGLM changed holds the grevlex run's steps and says so, and its replay replays them in grevlex and changes the replayed basis, not a lex call in trace mode running F4 in lex so that the record's steps are lex's (not measured)
    /// A lex call: the grevlex run, or the replay of a changed record's
    /// grevlex steps, and its basis changed to lex by FGLM where the ideal is
    /// zero-dimensional and its staircase holds at most
    /// `fglm::MAX_STAIRCASE` monomials.
    /// Otherwise a run starts over in lex, a changed record does not fit
    /// (fglm-lex.20), and a record not changed replays in lex.
    #[allow(
        clippy::expect_used,
        reason = "Ran::Done(None) comes only from a run whose basis FGLM changes, and the widening here runs none"
    )]
    fn lex<T: Trace, L: Learner>(
        &self,
        header: &Header,
        trace: &mut T,
        learner: &mut L,
        budget: &mut Budget,
        mut kept: Option<&mut Kept>,
    ) -> Result<Made, Error> {
        let mut why = Why::Start;
        if self.record.is_none_or(Record::changed) {
            let grevlex = Run {
                change: true,
                ..self.with(Grevlex)
            };
            let made = grevlex.widening(
                header,
                trace,
                learner,
                budget,
                kept.as_deref_mut(),
                Why::Start,
            )?;
            if let Some(made) = made {
                return Ok(made);
            }
            // fglm-lex.20 design-checked -- a changed record whose replayed grevlex basis is not zero-dimensional, or whose staircase passes the bound, does not fit at the step one past the record's last, not a panic (not measured)
            if let Some(record) = self.record {
                return Err(Error::Misfit {
                    step: narrow::id(record.steps.len()).map_err(|_| Error::Size)? + 1,
                });
            }
            why = Why::Lex;
        }
        // fglm-lex.3 design-checked -- a lex call on an ideal that is not zero-dimensional returns its reduced lex basis, not an error (not measured)
        // fglm-lex.4 design-checked -- that basis comes from F4 in lex, not from the Gröbner walk from the grevlex basis (not measured)
        // fglm-lex.5 design-checked -- the lex run starts from the instance's generators, the call started over, not F4 in lex from the grevlex basis just computed (not measured)
        // fglm-lex.27 design-checked -- the lex run starts once the grevlex run has returned and given back its table, basis, and cofactors, not from inside the grevlex run's solve with them still held (not measured)
        // monomial-formats.13 design-checked -- the lex run picks its format from the input afresh and starts at the narrowest width, not in the width the grevlex run ended in (not measured)
        let made = self
            .with(Lex)
            .widening(header, trace, learner, budget, kept, why)?;
        Ok(made.expect("a run whose basis FGLM does not change returns an outcome"))
    }
}

impl<F: Field, O: Order<Dense4> + Order<Dense8> + Order<Dense16> + Order<Dense32>> Run<'_, F, O> {
    // monomial-formats.5 cited-checked: monagan-2007 §2.1 -- it is especially easy to determine an optimal packing for these orders using bounds on the total degree; demin-2024 §4.1 -- the monomial representation is selected at the beginning of the computation
    // monomial-formats.6 design-checked -- the run finds its format by reading the input in each format in turn from the narrowest, the reader's overflow naming a term past it, not a pass over the text for its largest term degree before the read (not measured)
    // monomial-formats.7 cited-checked: bachmann-1998 §3 -- ideally switch dynamically from one exponent size to the next larger one whenever it becomes necessary; with Singular this cannot be done yet
    // monomial-formats.8 design-checked -- the run starts over from its input in the wider format, under the same seed and the budget it has left, not its state converted to the wider format and continued from where it overflowed (log 0013-1)
    // monomial-formats.12 cited-checked: demin-2024 §4.1 -- the monomial representation is selected at the beginning of the computation, then the specialized functions that implement monomial arithmetic are just-in-time compiled and inlined, which relocates the work from running time to compile time; bachmann-1998 §3 -- the versions differ only in comparisons realized by function pointers, each a function call, instead of one inlined routine
    /// The run in the widths from `first` to `last`, each width a copy of
    /// the run compiled for its format: it starts in `first`, and where it
    /// returns `Error::Overflow`, from its input or from the run, over in
    /// the next wider width. In `last`, its `Error::Overflow` is returned.
    /// Where the signature run hands over and does not carry its work to
    /// the plain run (`f4::run_sig`), the call starts over in the plain run
    /// in the same width, and every later start is the plain run's. Where
    /// a run passes its turn's bound on its row work (`Ran::Outworked`),
    /// the call starts over in the other engine's next turn in the same
    /// width (`After::Outworked`, gf2-bounded-run-losses.1), and a start in
    /// a wider width stays in its turn. A
    /// replay that tracks no cofactors, where `kept` is Some,
    /// starts in the width of the shape kept there where that is wider, and
    /// where its terms differ from the shape's, over in `first` without the
    /// shape. None as `Ran::Done` holds it. The first start is for `why`,
    /// and each later one for what ended the start before it.
    fn widening<T: Trace, L: Learner>(
        &self,
        header: &Header,
        trace: &mut T,
        learner: &mut L,
        budget: &mut Budget,
        kept: Option<&mut Kept>,
        mut why: Why,
    ) -> Result<Option<Made>, Error> {
        // q-replay-time.7 design-checked -- only a replay without cofactors keeps a shape or runs from one, and a replay that tracks cofactors builds its matrices from the record, not the cofactor tracking's matrices and table kept as well (not measured)
        let mut kept = kept.filter(|_| self.record.is_some() && !self.tracks());
        // q-replay-time.10 design-checked -- a replay where a shape is kept starts in the shape's width, not the widening from the narrowest width that every run starts (monomial-formats.6) (not measured)
        let mut width = kept
            .as_ref()
            .and_then(|k| k.width())
            .filter(|&w| self.first < w && w <= self.last)
            .unwrap_or(self.first);
        let mut after = After::Start;
        loop {
            let shape = kept.as_deref_mut();
            let got = match width {
                // gf2-monomial-time.6 design-checked -- the run's copy for `Dense4` stands under the field's constant `STARTS_NARROW`, so that a field that starts in `Dense8` compiles none, not a copy in every field's run, which grew the release CLI's text several times as much as GF(2)'s copy alone (log 0136-1, 0136-2)
                Width::W4 if F::STARTS_NARROW => self.start::<Dense4, T, L>(
                    header, after, trace, learner, budget, shape, width, why,
                ),
                #[allow(
                    clippy::unreachable,
                    reason = "a run starts in its field's narrowest width or wider (`run_in`), and widths only widen from there"
                )]
                Width::W4 => unreachable!("a run in W4 over a field that starts in W8"),
                Width::W8 => self.start::<Dense8, T, L>(
                    header, after, trace, learner, budget, shape, width, why,
                ),
                Width::W16 => self.start::<Dense16, T, L>(
                    header, after, trace, learner, budget, shape, width, why,
                ),
                Width::W32 => self.start::<Dense32, T, L>(
                    header, after, trace, learner, budget, shape, width, why,
                ),
            };
            match got {
                // gfp-unsolved.16 design-checked -- a handover the signature run does not carry (signature-run-losses.1) starts the call over from its input in the plain run, a new table and cofactor tracking, the same seed, and the budget left, not the plain run from the signature run's basis (log 0014-1)
                // q-learn-time.13 design-checked -- a pair learn that hands over runs its plain run over both lanes, each row on its own or ruled zero by a test (learn-zero-time.1), not the pair learn halting at the handover with the plain run at p alone and the verification's run at a fresh prime (log 0052-1)
                Ok(Ran::Handover) => (after, why) = (After::Handover, Why::Handover),
                // gf2-signature-losses.2 design-checked -- a run past its bound on the row work starts the call over from its input in the signature run, a new table, the same seed, and the budget left, not the run to its end, its elements carried into the signature run, nor both engines run in turns (log 0129-1)
                // gf2-bounded-run-losses.1 transferred-checked: computability theory, dovetailing -- carried into the choice of engine: a run past its turn's bound starts the call over from its input in the other engine's next turn, as gf2-signature-losses.2 starts it over, each turn's run alone holding its state, not both engines' states kept and run in turns (log 0237-1)
                Ok(Ran::Outworked) => {
                    let turn = after.passed().saturating_add(1);
                    (after, why) = (After::Outworked(turn), Why::Outworked);
                }
                // q-replay-time.5 design-checked -- a replay whose terms differ from the shape starts over at its prime as a full replay, from its input, in a new table, not the full replay continued from the step where the terms differed, nor the prime dropped as a misfit (not measured)
                // q-replay-time.6 design-checked -- the full replay that a difference started keeps what it builds, and its shape replaces the kept one, not the kept shape kept and the full replay keeping nothing (not measured)
                Ok(Ran::Refit) => {
                    if let Some(kept) = kept.as_deref_mut() {
                        kept.clear();
                    }
                    (width, why) = (self.first, Why::Refit);
                }
                Ok(Ran::Done(made)) => return Ok(made),
                Err(e @ Error::Overflow { .. }) => {
                    match width.wider().filter(|&w| w <= self.last) {
                        Some(wider) => (width, why) = (wider, Why::Wider),
                        None => return Err(e),
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    // f4-gfp.38 design-checked -- the hash multipliers come from rand_xoshiro's Xoshiro256PlusPlus seeded by seed_from_u64, not from a generator written for the engine (not measured)
    /// An empty table of the format `format` whose hash multipliers are the
    /// first draws of the call's generator, seeded by the call's seed, and
    /// the generator after them.
    fn table<M: Format>(&self, format: M) -> (Table<M>, Xoshiro256PlusPlus) {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(self.params.options.seed);
        let table = Table::new(format, &mut rng);
        (table, rng)
    }

    /// Whether the run tracks cofactors: where the call asks for cofactors
    /// or the derivation, or for the checker in a run that makes no image.
    fn tracks(&self) -> bool {
        self.params.options.cofactors
            || self.params.options.derivation
            || (!self.image && self.params.options.checker.is_some())
    }

    /// Whether a run that tracks composes each element's cofactors beside its
    /// step of the derivation (`Tracked::composing`): where the call asks
    /// for cofactors.
    fn composes(&self) -> bool {
        self.params.options.cofactors
    }

    // input-redundancy-time.8 design-checked -- the echelon is a parameter of the call, on by default, that a run follows where it tracks no cofactors and, over a field that packs, where it is no bounded or plain run (gf2-echelon-losses.1), a replay as its record says, and the lift turns off for all its runs where the call asks for cofactors or the checker, not each run deciding by its own cofactor tracking (log 0068-1)
    // gf2-echelon-losses.1 design-checked -- where the rounds reduce in packed rows, a run in the bounded or the plain engine takes its generators as read, without the substitution and the echelon, and the signature run takes them as over the other fields, not every run as read, the substitution or the echelon alone left out, nor the linear generators' echelon alone (log 0173-1, 0173-2)
    // gf2-echelon-losses.3 design-checked -- the rule asks `Field::PACKS`, the constant the packed reduction asks, not the characteristic 2 read at run time nor a parameter of the call (not measured)
    // gf2-echelon-losses.4 design-checked -- the plain engine takes its generators as read in every order over such a field, in a block order and in a lex call's F4 in lex too, not in the graded orders alone (not measured)
    /// Whether the run in the engine `engine` takes its generators in
    /// reduced row echelon form (`echelon`): where the engine is no bounded
    /// or plain run over a field that packs (`Field::PACKS`), the run tracks
    /// no cofactors, and its record, or where it has none `Options::echelon`,
    /// asks for it.
    fn echelons(&self, engine: Engine<'_>) -> bool {
        let packed = match engine {
            Engine::Bounded | Engine::Plain => F::PACKS,
            Engine::Signature | Engine::Replay(_) => false,
        };
        !packed
            && !self.tracks()
            && self
                .record
                .map_or(self.params.options.echelon, |r| r.echelon)
    }

    /// Reads the generators into a table of the format `M`, of the width
    /// `width`, in the run's order, takes them in reduced row echelon form
    /// where the run does (`echelons`), and solves, with the cofactor tracking
    /// where the run tracks cofactors (`tracks`), in the engine that follows
    /// `after` (`engine`). Where `kept` is Some, the run is a replay: where a
    /// shape is kept there in `M`, the generators are read into its table
    /// and the replay runs from it. Otherwise a replay that tracks no
    /// cofactors keeps what it builds, and its shape is put there where it
    /// returns an image; one that tracks cofactors keeps nothing, so no
    /// shape is kept for it to run from. `Error::Overflow` where a degree passes
    /// `M`. The run starts for `why`, which its line in the call report
    /// names.
    #[allow(
        clippy::too_many_arguments,
        reason = "the header, the run's kind, width, and cause, the trace, learner, and budget it borrows, and the kept shape, none of which belongs with another"
    )]
    fn start<M: Format, T: Trace, L: Learner>(
        &self,
        header: &Header,
        after: After,
        trace: &mut T,
        learner: &mut L,
        budget: &mut Budget,
        mut kept: Option<&mut Kept>,
        width: Width,
        why: Why,
    ) -> Result<Ran, Error>
    where
        O: Order<M>,
    {
        if let Some(kept) = kept.as_deref_mut()
            && let Some(Shape { table, built }) = kept.get::<M>()
        {
            self.report_run::<M, NoCofactors, T, L>(budget, after, width, why, Some("use"));
            // q-replay-time.3 cited-checked: parisse-2013 §4, steps 5 and 6 -- the lists of all possible monomials are recorded for further primes during the first prime's computation, and a row holds monomial indices relative to that ordered list
            let generators = match self.read(header, table, budget) {
                Ok(generators) => generators,
                Err(unread) => return unread_ran(unread),
            };
            let engine = self.engine::<M>(after);
            let generators = match self.echelon(table, generators, engine, learner, budget) {
                Ok(generators) => generators,
                Err(halt) => return halted(halt, Stats::default()),
            };
            // A replay draws no combination.
            let ran = self.solve(
                table,
                generators,
                after,
                &mut NoCofactors,
                trace,
                learner,
                budget,
                0,
                Shaping::Use(built),
                width,
            );
            match ran {
                Ok(Ran::Refit) => {}
                Ok(Ran::Done(_) | Ran::Handover | Ran::Outworked) | Err(_) => kept.used += 1,
            }
            return ran;
        }
        let format = M::new(self.variables);
        let (mut table, mut rng) = self.table(format);
        // A replay that tracks no cofactors where a shape may be kept keeps
        // what it builds.
        let shape = self.record.map(|_| {
            if kept.is_some() && !self.tracks() {
                "take"
            } else {
                "off"
            }
        });
        #[cfg(not(feature = "cofactors"))]
        debug_assert!(
            !self.tracks(),
            "call::built refuses the cofactors and the checker in a build without them"
        );
        if self.tracks() {
            #[cfg(feature = "cofactors")]
            self.report_run::<M, Tracked<F, M>, T, L>(budget, after, width, why, shape);
        } else {
            self.report_run::<M, NoCofactors, T, L>(budget, after, width, why, shape);
        }
        // order-family.13 cited-checked: faugere-1999 §2.5 -- to homogenize the list of polynomials is not efficient for big systems since parasite solutions are also computed; giovini-1991 §3 -- the strategy of homogenizing the basis is never very good
        // The run computes on the generators, not homogenized, in the call's order.
        let generators = match self.read(header, &mut table, budget) {
            Ok(generators) => generators,
            Err(unread) => return unread_ran(unread),
        };
        let engine = self.engine::<M>(after);
        let generators = match self.echelon(&mut table, generators, engine, learner, budget) {
            Ok(generators) => generators,
            Err(halt) => return halted(halt, Stats::default()),
        };
        // gfp-unsolved.7 design-checked -- a combination's coefficients are uniform in [1, p), from a Xoshiro256PlusPlus seeded by the call's generator after its other draws, not a generator of its own seeded by a constant or coefficients in [0, p) (not measured)
        #[cfg(feature = "cofactors")]
        if self.tracks() {
            // monomial-formats.9 design-checked -- the cofactor tracking's table takes the run's format, and an overflow in either table starts the call over, not a format of its own for the cofactor table widened apart from the run's (log 0013-1)
            let mut cof = Tracked::new(self.field, format, generators.len(), &mut rng)
                .composing(self.composes());
            let combine = rng.next_u64();
            return self.solve(
                &mut table,
                generators,
                after,
                &mut cof,
                trace,
                learner,
                budget,
                combine,
                Shaping::Off,
                width,
            );
        }
        if let Some(kept) = kept {
            let combine = rng.next_u64();
            let mut built = Built::default();
            // q-replay-time.2 design-checked -- the shape comes from the first replay of a record, which keeps the matrices it builds, not the learn run's matrices with the rows the record leaves out taken out of them (log 0022-3)
            let ran = self.solve(
                &mut table,
                generators,
                after,
                &mut NoCofactors,
                trace,
                learner,
                budget,
                combine,
                Shaping::Take(&mut built),
                width,
            )?;
            match &ran {
                Ran::Done(Some(made @ (Made::Image(_) | Made::Lanes(_) | Made::Pair(_)))) => {
                    if let Err(why) = kept.put(width, Shape { table, built }, budget) {
                        return halted(Halt::Stop(why), made.stats());
                    }
                }
                Ran::Done(None | Some(Made::Outcome(_)))
                | Ran::Handover
                | Ran::Outworked
                | Ran::Refit => {}
            }
            Ok(ran)
        } else {
            let combine = rng.next_u64();
            self.solve(
                &mut table,
                generators,
                after,
                &mut NoCofactors,
                trace,
                learner,
                budget,
                combine,
                Shaping::Off,
                width,
            )
        }
    }

    // input-redundancy-time.9 design-checked -- the echelon has a line of the call report and a stage of its own, not its figures on the inputs line and its time in the read's (not measured)
    // gf2-echelon-losses.2 design-checked -- the run's engine, from `start`'s `after`, comes in for `echelons` to decide by, not a test of its own at `start`'s calls of the echelon (not measured)
    /// The generators of the run in the engine `engine` in reduced row
    /// echelon form where `echelons` holds for it, else as read; `learner`
    /// hears which. Before its echelon such a run substitutes its linear
    /// generators' pivots in its other generators (`substitute`). A replay
    /// follows its record's leading monomials (`echelon::replay`), and any
    /// other run chooses its pivots (`echelon::echelon`). Over GF(2), in a
    /// run that neither learns nor replays, the rows that are the squares
    /// of linear rows less their tails' field equations leave as zero
    /// (`echelon::squares_out`). The call report
    /// gets the `echelon` line, or where the echelon halts the run's `ran`
    /// line.
    fn echelon<M: Format, L: Learner>(
        &self,
        table: &mut Table<M>,
        generators: Vec<Poly<F, Rank1>>,
        engine: Engine<'_>,
        learner: &mut L,
        budget: &mut Budget,
    ) -> Result<Vec<Poly<F, Rank1>>, Halt>
    where
        O: Order<M>,
    {
        let echelons = self.echelons(engine);
        learner.echelon(echelons);
        if !echelons {
            return Ok(generators);
        }
        // ccode-newton-gap.17 design-checked -- the substitution runs at each start of a run, as the read and the echelon do, after a handover that starts over and in a wider format among them, not the substitutes kept across a start over at the same prime (log 0118-1)
        let generators = if crate::substitute::substitutes() {
            self.substitute(table, generators, budget)?
        } else {
            generators
        };
        budget.open();
        let before = budget.counts().0;
        let count = generators.len();
        let (field, order) = (&self.field, &self.order);
        let echelon = match self.record {
            // run-generators-time.5 design-checked -- a replay whose record's learn took the echelon follows the record, the generators it names nonzero the pivot rows of their recorded leading monomials' columns and the others zero, not the pivot chosen again at each prime by `echelon`'s rule (log 0087-3, 0087-4)
            Some(record) => {
                crate::echelon::replay(field, table, order, generators, &record.inputs, budget)
            }
            None => crate::echelon::echelon(field, table, order, generators, budget),
        };
        // bivium-rest-gap.8 design-checked -- the squares' rule runs where the run neither learns nor replays, not in every run over GF(2), where a learn records the rows it left out as zero rows of the echelon, which the replay's echelon cannot make zero, so the replay of the record misfits (log 0181-2)
        let leaves = field.characteristic() == Gf2::P
            && !L::LISTENS
            && self.record.is_none()
            && crate::echelon::squares_out_on();
        let echelon = echelon.and_then(|mut e| {
            let squares = if leaves {
                crate::echelon::squares_out(table, &mut e.rows, budget)?
            } else {
                0
            };
            Ok((e, squares))
        });
        budget.mark(Stage::Echelon);
        let subtracted = budget.counts().0 - before;
        match echelon {
            // bivium-rest-gap.4 design-checked -- the echelon's line counts the rows the squares' rule left out, `squares`, and its rows are the nonzero rows the run takes, not the rank before the rule nor the rows left out unreported (not measured)
            Ok((e, squares)) => {
                if let Some(report) = budget.report() {
                    let rows = e.rows.iter().filter(|g| !g.is_zero()).count();
                    let time = Secs(report.time(Stage::Echelon));
                    report.line(
                        "echelon",
                        format_args!(
                            " generators={count} rows={rows} squares={squares} \
                             columns={columns} subtracted={subtracted} time={time}",
                            columns = e.columns
                        ),
                    );
                }
                Ok(e.rows)
            }
            Err(halt) => {
                let step = match halt {
                    Halt::Misfit(step) => Some(step),
                    Halt::Overflow
                    | Halt::Size
                    | Halt::Stop(_)
                    | Halt::Handover
                    | Halt::Outworked
                    | Halt::Threads => None,
                };
                let at = Some("echelon");
                report_ran(
                    budget,
                    halt_name(halt),
                    at,
                    step,
                    None,
                    &Stats::default(),
                    None,
                    None,
                );
                Err(halt)
            }
        }
    }

    // ccode-newton-gap.10 design-checked -- the substitution runs where the run takes its echelon (Run::echelons), with no parameter of its own, not a Params field and a record flag of its own (not measured)
    // ccode-newton-gap.11 design-checked -- the call report writes a substitute line after inputs where the run substituted a pivot, its time in a stage of its own, and a halt in it writes ran with at=substitute, not the figures on the echelon line and the time in the echelon's stage (not measured)
    /// The generators with the linear generators' pivots substituted in the
    /// others (`substitute::substitute`). The call report gets the
    /// `substitute` line where a pivot was substituted, or where the
    /// substitution halts the run's `ran` line.
    fn substitute<M: Format>(
        &self,
        table: &mut Table<M>,
        generators: Vec<Poly<F, Rank1>>,
        budget: &mut Budget,
    ) -> Result<Vec<Poly<F, Rank1>>, Halt>
    where
        O: Order<M>,
    {
        budget.open();
        let substituted =
            crate::substitute::substitute(&self.field, table, &self.order, generators, budget);
        budget.mark(Stage::Substitute);
        match substituted {
            Ok(s) => {
                if s.pivots > 0
                    && let Some(report) = budget.report()
                {
                    let time = Secs(report.time(Stage::Substitute));
                    report.line(
                        "substitute",
                        format_args!(
                            " linear={linear} pivots={pivots} changed={changed} stayed={stayed} \
                             terms={terms} after={after} time={time}",
                            linear = s.linear,
                            pivots = s.pivots,
                            changed = s.changed,
                            stayed = s.stayed,
                            terms = s.terms,
                            after = s.after
                        ),
                    );
                }
                Ok(s.generators)
            }
            Err(halt) => {
                let step = match halt {
                    Halt::Misfit(step) => Some(step),
                    Halt::Overflow
                    | Halt::Size
                    | Halt::Stop(_)
                    | Halt::Handover
                    | Halt::Outworked
                    | Halt::Threads => None,
                };
                report_ran(
                    budget,
                    halt_name(halt),
                    Some("substitute"),
                    step,
                    None,
                    &Stats::default(),
                    None,
                    None,
                );
                Err(halt)
            }
        }
    }

    /// The generators read into `table` in the run's order, the read spent
    /// on `budget` (`Header::generators`) and timed for the call report: its
    /// `inputs` line, or where the read overflows the format, meets a
    /// denominator that is 0 mod p, or stops, the run's `ran` line.
    fn read<M: Format>(
        &self,
        header: &Header,
        table: &mut Table<M>,
        budget: &mut Budget,
    ) -> Result<Vec<Poly<F, Rank1>>, Unread>
    where
        O: Order<M>,
    {
        budget.open();
        let read = header.generators(&self.field, table, &self.order, budget);
        budget.mark(Stage::Read);
        let at = Some("read");
        match &read {
            Ok(generators) => {
                if let Some(report) = budget.report() {
                    let nonzero = generators.iter().filter(|g| !g.is_zero()).count();
                    let terms: usize = generators.iter().map(Poly::len).sum();
                    let time = Secs(report.time(Stage::Read));
                    report.line(
                        "inputs",
                        format_args!(
                            " generators={generators} nonzero={nonzero} terms={terms} read={time}",
                            generators = generators.len()
                        ),
                    );
                }
            }
            Err(Unread::Error(Error::Overflow { .. })) => {
                report_ran(
                    budget,
                    "overflow",
                    at,
                    None,
                    None,
                    &Stats::default(),
                    None,
                    None,
                );
            }
            Err(Unread::Error(Error::NoInverse { .. })) => {
                report_ran(
                    budget,
                    "denominator",
                    at,
                    None,
                    None,
                    &Stats::default(),
                    None,
                    None,
                );
            }
            Err(Unread::Stop(_)) => {
                report_ran(
                    budget,
                    "stop",
                    at,
                    None,
                    None,
                    &Stats::default(),
                    None,
                    None,
                );
            }
            Err(Unread::Error(
                Error::Syntax { .. }
                | Error::UnknownVariable { .. }
                | Error::RepeatedVariable { .. }
                | Error::Characteristic { .. }
                | Error::Size
                | Error::Order { .. }
                | Error::Memory
                | Error::Clock
                | Error::Misfit { .. }
                | Error::Drops { .. }
                | Error::NotBuilt { .. }
                | Error::Unsupported { .. }
                | Error::Threads
                | Error::Stopped { .. }
                | Error::Rejected { .. }
                | Error::Ring { .. },
            )) => {}
        }
        read
    }

    // order-family.14 cited-checked: eder-2013a §4 -- ordering critical pairs by sugar degree, signature-based computations slow down by a large factor; §5 -- signature-based computations w.r.t. not degree compatible orderings are rather inefficient in sorting critical pairs, and grevlex followed by FGLM or a Gröbner walk is more efficient
    // fglm-lex.2 design-checked -- the grevlex run of a lex call runs as a grevlex call's, the signature run where `Params::signatures` is on, not f4-gfp's engine whatever `signatures` says, as order-family.14 has it in an order that is not graded (log 0012-2)
    // gf2-signature-losses.1 design-checked -- over a field that packs, a call that tracks no cofactors and asks for signatures in a graded order starts in the plain run under a bound on its row work, not the signature run first as over the other fields, nor the plain run first over every field (log 0129-1, 0129-3)
    // gf2-signature-losses.8 design-checked -- a run that composes cofactors starts in the signature run, not the bounded run there too (not measured)
    // gf2-bounded-run-losses.1 transferred-checked: computability theory, dovetailing -- carried into the choice of engine: the plain run and the signature run take turns from the input under bounds on their row work that grow, and the first to end within its bound gives the basis, not `PLAIN_WORK` raised, nor the signature run unbounded after the plain run's first bound, nor the plain run unbounded after one bounded signature run, nor both engines' states kept and run in turns (log 0237-1)
    /// The engine of a run in the format `M` that follows `after`: the
    /// replay where there is a record; else, where the call asks for
    /// signatures and the order is graded, the bounded run where nothing
    /// came before, the field packs (`Field::PACKS`), and the run composes
    /// no cofactors (`composes`), and in the even turns after it; the signature
    /// run where nothing came before otherwise, and in the odd turns after
    /// the bounded run's first (`After::Outworked`); and the plain run after
    /// a handover; else the plain run. A lex call's grevlex run is a run in
    /// grevlex.
    fn engine<M: Format>(&self, after: After) -> Engine<'_>
    where
        O: Order<M>,
    {
        if let Some(record) = self.record {
            return Engine::Replay(record);
        }
        if !(self.params.options.signatures && <O as Order<M>>::GRADED) {
            return Engine::Plain;
        }
        // derivation.6 design-checked -- a run that records the derivation alone starts in the bounded run over a field that packs, as a run that tracks nothing does, and only a run that composes cofactors keeps gf2-signature-losses.8 (not measured)
        match after {
            After::Start if F::PACKS && !(self.tracks() && self.composes()) => Engine::Bounded,
            After::Outworked(turn) if turn.is_multiple_of(2) => Engine::Bounded,
            After::Start | After::Outworked(_) => Engine::Signature,
            After::Handover => Engine::Plain,
        }
    }

    // call-report.11 design-checked -- the run line names the reduction's mode and what decided it, from functions the engine decides by too, not the mode stated per round nor the engine writing a line of its own (not measured)
    /// The call report's `run` line of a run in the format `M`, of the
    /// width `width`, with the cofactor tracking `C`, in the engine that
    /// follows `after`, started for `why`; `shape` is a replay's, `use`,
    /// `take`, or `off`. The run's role, its engine and the reduction's mode
    /// each with what decided it, by the functions the engine decides by
    /// (`engine`, `f4::combines`, `f4::plain_combines`, `f4::learn_tests`,
    /// `matrix::tests_rows`, `matrix::zero_combinations`).
    fn report_run<M: Format, C: Cofactors<F, M>, T: Trace, L: Learner>(
        &self,
        budget: &mut Budget,
        after: After,
        width: Width,
        why: Why,
        shape: Option<&str>,
    ) where
        O: Order<M>,
    {
        let Some(report) = budget.report() else {
            return;
        };
        let role = if self.record.is_some() {
            "replay"
        } else if L::LISTENS {
            "learn"
        } else if self.image {
            "verify"
        } else {
            "call"
        };
        let engine = self.engine::<M>(after);
        // call-report.21 design-checked -- where signatures are off and the order is not graded, the run line names signatures-off, the condition `Run::engine` tests first, not order (not measured)
        let (name, by) = match engine {
            Engine::Replay(_) => ("replay", "record"),
            Engine::Signature => ("signature", "signatures"),
            Engine::Bounded => ("plain", "field"),
            Engine::Plain => match after {
                After::Handover => ("plain", "handover"),
                After::Start | After::Outworked(_) if !self.params.options.signatures => {
                    ("plain", "signatures-off")
                }
                After::Start | After::Outworked(_) => ("plain", "order"),
            },
        };
        let field = &self.field;
        let p = field.characteristic();
        // call-report.20 design-checked -- a run line reads each lane's prime from the residue of −1 there, p − 1, not a method added to the field contract for the report (not measured)
        let minus_one = field.neg(field.coef(1));
        let primes: Vec<String> = (0..F::LANES)
            .map(|k| (field.lane(minus_one, k) + 1).to_string())
            .collect();
        // `Gf2` takes the prime 2, `Gf8` the other primes below 2^8, `Gf31`
        // and `Gf31Pair` the other primes below 2^31, and the others those
        // above (`text::Prime`, `lift::Primes`).
        let small = p < 1 << 31;
        let kind = match (F::LANES, small) {
            // gf2-reduction-time.18 design-checked -- the run line's field kind is gf2 where the field has one lane and its prime is 2, as text::Prime takes Gf2 for it, not a name added to the field contract for the report (not measured)
            (1, true) if p == Gf2::P => "gf2",
            (1, true) if p < GF8_BOUND => "gf8",
            (1, true) => "gf31",
            (1, false) => "gf64",
            (_, true) => "gf31pair",
            (_, false) => "gf64pair",
        };
        let order = match self.named {
            _ if self.change => "grevlex",
            MonomialOrder::Grevlex => "grevlex",
            MonomialOrder::Deglex => "deglex",
            MonomialOrder::Lex => "lex",
            MonomialOrder::Block(_) => "block",
        };
        let rules_zero = crate::f4::rules_zero::<F, M, C, T, L>();
        // A plain run that rules rows zero and neither combines them nor
        // takes sketches tests them, a learn's or one that tracks.
        let tests = crate::f4::learn_tests::<F, M, C, T, L>() || rules_zero;
        let (reduce, reduce_by) = match engine {
            Engine::Replay(_) => ("rows", Some("record")),
            Engine::Signature | Engine::Plain | Engine::Bounded
                if self.params.options.exact_reduction =>
            {
                ("rows", Some("exact-reduction"))
            }
            Engine::Signature if rules_zero && matrix::tests_rows::<F>(p) => ("tests", None),
            Engine::Plain | Engine::Bounded if crate::f4::plain_combines::<F, M, C, T, L>(p) => {
                ("combinations", None)
            }
            // gf2-forced-zeros-time.13 design-checked -- the run line names `reduce=sketches` where the plain run over GF(2) may take them, from the function the reduction's arm agrees with, not `reduce=rows reduce-by=prime` (not measured)
            Engine::Plain | Engine::Bounded if crate::f4::plain_sketches::<F, M, C, T, L>() => {
                ("sketches", None)
            }
            // q-zero-work-time.5 design-checked -- the run line names a learn's plain run that takes tests `reduce=tests`, from the function `f4::run` decides by, not `reduce=rows reduce-by=learner` as for a learn's signature run (not measured)
            Engine::Plain | Engine::Bounded if tests && matrix::zero_combinations(p).is_some() => {
                ("tests", None)
            }
            Engine::Signature | Engine::Plain | Engine::Bounded => {
                let lanes = engine.signature() && F::LANES > 1;
                // q-zero-work-time.6 design-checked -- the learner is a reason for rows in a learn's signature run alone (learn-zero-time.3), and a learn's plain run at p = 2 or 3 names the prime, not the learner as the first reason in every learn run (not measured)
                let learner = L::LISTENS && engine.signature();
                let by = [
                    (T::LISTENS, "trace"),
                    (learner, "learner"),
                    (C::TRACKS, "cofactors"),
                    (lanes, "lanes"),
                ]
                .into_iter()
                .find_map(|(holds, by)| holds.then_some(by));
                ("rows", Some(by.unwrap_or("prime")))
            }
        };
        // gfp-unsolved.17 design-checked -- a call that tracks cofactors does not hand over: the signature run computes it to the end, not the handover with cofactors (log 0014-1)
        // derivation.5 design-checked -- a run that records the derivation alone hands over as a run that tracks nothing does, and only a run that composes cofactors keeps gfp-unsolved.17 (not measured)
        let handover = engine
            .signature()
            .then_some(on(!(C::TRACKS && self.composes())));
        report.run(format_args!(
            " role={role} engine={name} engine-by={by} field={kind} primes={primes} width={width} \
             order={order} cofactors={cofactors} reduce={reduce}{reduce_by}{handover}{shape} \
             why={why}",
            primes = primes.join(","),
            width = width.bits(),
            cofactors = on(C::TRACKS),
            reduce_by = Opt("reduce-by", reduce_by),
            handover = Opt("handover", handover),
            shape = Opt("shape", shape),
            why = why.name(),
        ));
    }

    /// Runs F4 in the engine that follows `after` (`engine`), the bounded
    /// run and the signature run of a turn after the bounded run's first
    /// under the turn's bound on their row work (`Budget::bound_turn`,
    /// `units_of`), lifted once the run returns, or replays the record
    /// where there is one, under `shaping`, changes the basis to lex where
    /// the run is a lex call's grevlex run, and finishes the outcome;
    /// `combine` draws the combinations of the
    /// plain run and of the signature run. Where the signature run carries
    /// its work at a handover, the plain run goes on from it (`carried`),
    /// and the outcome counts the rounds of both. `Ran::Refit` where a replay from
    /// a shape meets an element whose terms differ from the shape's. The
    /// call report gets the run's `ran` line, the carried run's `run` and
    /// `ran` lines, and a lex call's grevlex run its `fglm` line. `width` is
    /// the run's, which a carried run's `run` line names.
    #[allow(
        clippy::too_many_arguments,
        reason = "the table, generators, and cofactors of the run, its kind, the trace, learner, and budget it borrows, its combinations' seed, and its shaping, none of which belongs with another"
    )]
    fn solve<M: Format, C: Cofactors<F, M>, T: Trace, L: Learner>(
        &self,
        table: &mut Table<M>,
        generators: Vec<Poly<F, Rank1>>,
        after: After,
        cof: &mut C,
        trace: &mut T,
        learner: &mut L,
        budget: &mut Budget,
        combine: u64,
        shaping: Shaping<'_>,
        width: Width,
    ) -> Result<Ran, Error>
    where
        O: Order<M>,
    {
        let mut stats = Stats::default();
        let field = &self.field;
        let order = &self.order;
        let draws = (!self.params.options.exact_reduction).then_some(combine);
        let engine = self.engine::<M>(after);
        // The signature run's S-pairs.
        let mut fates = Pairs::new(true);
        // The signature run's counts where the plain run carried on from it.
        let mut before = None;
        // A bounded run's row work and bound (gf2-bound-losses.7).
        let mut worked = None;
        let run = match engine {
            Engine::Replay(record) => {
                // order-family.15 design-checked -- a record holds the order it was learned in, and a replay under another order does not fit, not a replay that runs in the record's order whatever the call names (not measured)
                // input-redundancy-time.8 design-checked -- the echelon is a parameter of the call, on by default, that a run follows where it tracks no cofactors, a replay as its record says, and the lift turns off for all its runs where the call asks for cofactors or the checker, not each run deciding by its own cofactor tracking (log 0068-1)
                if record.order == *self.named && !(record.echelon && C::TRACKS) {
                    let replayed = crate::f4::replay(
                        field, table, order, generators, record, cof, trace, budget, &mut stats,
                        shaping,
                    );
                    if let Some(run) = replayed.transpose() {
                        run
                    } else {
                        report_ran(budget, "refit", None, None, None, &stats, None, None);
                        return Ok(Ran::Refit);
                    }
                } else {
                    Err(Halt::Misfit(0))
                }
            }
            Engine::Signature => {
                // gfp-unsolved.17 design-checked -- a call that tracks cofactors does not hand over: the signature run computes it to the end, not the handover with cofactors (log 0014-1)
                // derivation.5 design-checked -- a run that records the derivation alone hands over as a run that tracks nothing does, and only a run that composes cofactors keeps gfp-unsolved.17 (not measured)
                let handover = (!(C::TRACKS && self.composes())).then_some(HANDOVER);
                // A signature run takes a bound in the turns after the
                // bounded run's first alone.
                let turn = Some(after.passed()).filter(|&turn| turn > 0);
                let from = budget.row_work();
                let threads = budget.threads();
                let bound = turn.map(|turn| budget.bound_turn(turn, units_of(turn, threads)));
                let ended = crate::f4::run_sig(
                    field, table, order, generators, cof, trace, budget, &mut stats, learner,
                    handover, &mut fates, draws,
                );
                // The plain run that goes on from a carry runs unbounded.
                budget.unbound();
                worked = bound.map(|bound| Worked {
                    work: budget.row_work() - from,
                    bound,
                });
                match ended {
                    Ok(SigEnd::Basis(elements)) => Ok(elements),
                    // signature-run-losses.9 design-checked -- the outcome counts the rounds of the signature run and of the plain run that carried on from it, and each run's `ran` line its own, not the plain run's rounds alone as after a start over (not measured)
                    Ok(SigEnd::Carry(carried)) => {
                        report_ran(
                            budget,
                            "carry",
                            None,
                            None,
                            None,
                            &stats,
                            None,
                            Some(&fates),
                        );
                        before = Some(std::mem::take(&mut stats));
                        self.carried(
                            table, carried, cof, trace, learner, budget, &mut stats, combine, width,
                        )
                    }
                    Err(halt) => Err(halt),
                }
            }
            Engine::Plain => crate::f4::run(
                field, table, order, generators, cof, trace, budget, &mut stats, learner, draws,
            ),
            Engine::Bounded => {
                let turn = after.passed();
                let from = budget.row_work();
                let bound = budget.bound_turn(turn, units_of(turn, budget.threads()));
                let run = crate::f4::run(
                    field, table, order, generators, cof, trace, budget, &mut stats, learner, draws,
                );
                budget.unbound();
                worked = Some(Worked {
                    work: budget.row_work() - from,
                    bound,
                });
                run
            }
        };
        if budget.report().is_some() {
            let (outcome, at, step, elements, worked) = match &run {
                Ok(elements) => ("basis", None, None, Some(elements.len()), None),
                Err(Halt::Handover) => ("handover", None, None, None, None),
                // gf2-signature-losses.9 design-checked -- the bounded run's run line names engine=plain engine-by=field, its ran line outcome=outworked, and the next run line why=outworked, not a line of its own for the bound (not measured)
                // gf2-bound-losses.7 design-checked -- the outworked run's ran line names the row work the run spent and its bound, work= and bound=, so that a halt by the projection reads work at most the bound, not a field that names the rule that halted it, nor no field (not measured)
                // gf2-bounded-run-losses.9 design-checked -- a signature turn that passes its bound has a ran line with outcome=outworked, work=, and bound=, as the bounded run's, not the outcome alone, so that the report shows each turn's units and spend alike (not measured)
                Err(Halt::Outworked) => ("outworked", None, None, None, worked),
                Err(Halt::Overflow) => ("overflow", Some("run"), None, None, None),
                Err(Halt::Size) => ("size", None, None, None, None),
                Err(Halt::Stop(_)) => ("stop", None, None, None, None),
                Err(Halt::Misfit(step)) => ("misfit", None, Some(*step), None, None),
                Err(Halt::Threads) => ("threads", None, None, None, None),
            };
            let fates = (engine.signature() && before.is_none()).then_some(&fates);
            report_ran(budget, outcome, at, step, worked, &stats, elements, fates);
        }
        if let Some(before) = before {
            stats = before.and(stats);
        }
        let elements = match run {
            Ok(elements) => elements,
            Err(halt) => return halted(halt, stats),
        };
        if !self.change {
            let made = self.finish(table, elements, order, cof, stats, budget);
            return Ok(Ran::Done(Some(made)));
        }
        let leads: Vec<MonoId> = elements.iter().map(|(g, _)| g.lead()).collect();
        budget.open();
        let found = fglm::staircase(table, order, &leads, budget);
        budget.mark(Stage::Find);
        let staircase = match found {
            Ok(Some(staircase)) => staircase,
            Ok(None) => {
                if budget.report().is_some() {
                    let verdict = match fglm::zero_dimensional(table, &leads, budget) {
                        Ok(true) => "past-bound",
                        Ok(false) => "positive-dimensional",
                        Err(why) => {
                            report_fglm(budget, halt_name(Halt::Stop(why)), None);
                            return halted(Halt::Stop(why), stats);
                        }
                    };
                    report_fglm(budget, verdict, None);
                }
                return Ok(Ran::Done(None));
            }
            Err(halt) => {
                report_fglm(budget, halt_name(halt), None);
                return halted(halt, stats);
            }
        };
        let changed = fglm::change(field, table, order, &Lex, &staircase, elements, cof, budget);
        budget.mark(Stage::Change);
        let verdict = changed
            .as_ref()
            .map_or_else(|&h| halt_name(h), |_| "change");
        report_fglm(budget, verdict, Some(staircase.len()));
        let elements = match changed {
            Ok(elements) => elements,
            Err(halt) => return halted(halt, stats),
        };
        learner.changed();
        // fglm-lex.18 design-checked -- a lex call's stats are those of the run that made its basis, the grevlex run's where FGLM changed it, not the sum of both runs where the call started over (not measured)
        let made = self.finish(table, elements, &Lex, cof, stats, budget);
        Ok(Ran::Done(Some(made)))
    }

    // signature-run-losses.8 design-checked -- the call takes the signature run's carry, writes the run lines, makes the fresh table, and runs the plain run from it, not the signature run calling the plain run from inside (not measured)
    /// The plain run from the signature run's carry `carried`, which `table`
    /// holds (signature-run-losses.1): the carried elements move into a
    /// fresh table that takes `table`'s place, drawn as `start` draws a
    /// run's (signature-run-losses.5); the call report gets the plain run's
    /// `run` line; and the plain run goes on from the carry
    /// (`f4::run_carried`), its rounds counted in `stats`, its combinations
    /// drawn by `combine`. `width` is the run's.
    #[allow(
        clippy::too_many_arguments,
        reason = "the table, carry, and cofactors of the run, the trace, learner, and budget it borrows, its counts, its seed, and its width, none of which belongs with another"
    )]
    fn carried<M: Format, C: Cofactors<F, M>, T: Trace, L: Learner>(
        &self,
        table: &mut Table<M>,
        mut carried: Carried<F, Rank1, C::Element>,
        cof: &mut C,
        trace: &mut T,
        learner: &mut L,
        budget: &mut Budget,
        stats: &mut Stats,
        combine: u64,
        width: Width,
    ) -> Result<Elements<F, Rank1, C::Element>, Halt>
    where
        O: Order<M>,
    {
        let (mut fresh, _) = self.table(*table.format());
        crate::f4::carry_table(table, &mut fresh, &mut carried, budget)?;
        *table = fresh;
        self.report_run::<M, C, T, L>(budget, After::Handover, width, Why::Carry, None);
        crate::f4::run_carried(
            &self.field,
            table,
            &self.order,
            carried,
            cof,
            trace,
            budget,
            stats,
            learner,
            (!self.params.options.exact_reduction).then_some(combine),
        )
    }

    /// The outcome of the reduced basis `elements`: the basis text and the
    /// cofactor text, each written in `texts`, the call's order, and the
    /// checker's verdict where the call asks for it. Where the run makes an image, the image of
    /// `elements` in `texts` in place of the outcome, or over a field of
    /// more than one lane, without cofactors, an image per lane for a learn
    /// run and a pair image for a replay (`pair_image`). The texts
    /// spend units of `budget` as they are written (`write_basis`,
    /// `Cofactors::write`), and the image's cofactors as they are sorted
    /// (`Cofactors::image`); where the budget's check stops the call, the
    /// outcome is the stop, with no text and no image. The call report
    /// gets the image's line, or a line per text and the checker's.
    #[allow(
        clippy::too_many_arguments,
        reason = "the table, elements, and cofactors of the run, the order of its texts, its counts, and the budget, none of which belongs with another"
    )]
    fn finish<M: Format, P: Order<M>, C: Cofactors<F, M>>(
        &self,
        table: &Table<M>,
        elements: Elements<F, Rank1, C::Element>,
        texts: &P,
        cof: &C,
        stats: Stats,
        budget: &mut Budget,
    ) -> Made {
        let (polys, rows): (Vec<_>, Vec<_>) = elements.into_iter().unzip();
        budget.open();
        if self.image {
            return match self.image_of(table, &polys, &rows, texts, cof, stats, budget) {
                Ok(made) => made,
                Err(why) => Made::Outcome(stopped(why, stats)),
            };
        }
        // freed-heap-text-peak.1 design-checked -- once a call's result is complete, before its basis text, the call gives the allocators' free memory back, not at no point, which leaves what the run freed resident beside the text, nor at every step of the call (log 0116-1)
        // freed-heap-text-peak.5 design-checked -- the basis elements stay until the basis text is written, not each dropped after its text with the free memory given back each 8 MiB dropped (log 0116-1)
        trim_before_texts();
        // call-stop-latency.73 design-checked -- the trim before the texts is followed by a full check at Site::Text, so that the allocator's trim ends the stretch it falls in, not the trim left between the result's last spend and the texts' first check (log 0138-8)
        if let Err(why) = budget.check(|| {}, Site::Text) {
            return Made::Outcome(stopped(why, stats));
        }
        match self.params.output {
            Output::Text => {}
            Output::Terms => {
                let basis = match terms::of_polys(table, &self.field, polys.iter(), budget) {
                    Ok(basis) => basis,
                    Err(why) => return Made::Outcome(stopped(why, stats)),
                };
                budget.mark(Stage::Text);
                let mut cofactor_terms = None;
                if self.tracks() && self.params.options.cofactors {
                    budget.open();
                    cofactor_terms = match cof.terms(texts, &rows, budget) {
                        Ok(terms) => terms,
                        Err(why) => return Made::Outcome(stopped(why, stats)),
                    };
                    budget.mark(Stage::Text);
                }
                let mut derivation_terms_of_run = None;
                if self.tracks() && self.params.options.derivation {
                    budget.open();
                    let n = self.variables;
                    derivation_terms_of_run = match derivation_terms(cof, &rows, n, budget) {
                        Ok(derivation) => derivation.map(Box::new),
                        Err(why) => return Made::Outcome(stopped(why, stats)),
                    };
                    budget.mark(Stage::Text);
                }
                let checked = self.certify(&basis, &rows, cof, budget);
                let flaw = match checked {
                    Ok(flaw) => flaw,
                    Err(why) => return Made::Outcome(stopped(why, stats)),
                };
                return Made::Outcome(Ended {
                    basis: None,
                    terms: Some(basis),
                    stopped: None,
                    cofactors: None,
                    cofactor_terms,
                    derivation: None,
                    derivation_terms: derivation_terms_of_run,
                    flaw,
                    stats,
                    report: None,
                    sink_error: None,
                });
            }
        }
        // text-stop-latency.1 design-checked -- every text spends a unit of work a byte on the call's budget as it is written, and a writer stops where the budget's check stops the call, not a tick per polynomial or entry nor one full check after each text (log 0057-1)
        let mut basis = String::new();
        let written = write_basis(
            &mut basis,
            self.names,
            table,
            &self.field,
            polys.iter(),
            budget,
        );
        if let Err(why) = written {
            return Made::Outcome(stopped(why, stats));
        }
        budget.mark(Stage::Text);
        report_text(budget, "basis", basis.len(), None, Stage::Text);
        let params = self.params;
        let mut cofactors = None;
        if self.tracks() && params.options.cofactors {
            budget.open();
            let mut text = String::new();
            if let Err(why) = cof.write(&mut text, self.names, texts, &rows, budget) {
                return Made::Outcome(stopped(why, stats));
            }
            budget.mark(Stage::Text);
            report_text(budget, "cofactors", text.len(), None, Stage::Text);
            cofactors = Some(text);
        }
        let mut derivation = None;
        if self.tracks() && params.options.derivation {
            budget.open();
            let mut text = String::new();
            if let Err(why) = cof.derivation(&mut text, self.names, &rows, budget) {
                return Made::Outcome(stopped(why, stats));
            }
            budget.mark(Stage::Text);
            report_text(budget, "derivation", text.len(), None, Stage::Text);
            derivation = Some(text);
        }
        // text-stop-latency.11 design-checked -- no full check of the texts' own follows the last text, not a full check after the texts (not measured)
        // The checker, where the call asks for it, comes after the texts
        // and ticks the budget as it polls: a stop there drops them.
        let checked = if params.options.checker.is_some() {
            match terms::of_polys(table, &self.field, polys.iter(), budget) {
                Ok(terms) => self.certify(&terms, &rows, cof, budget),
                Err(why) => Err(why),
            }
        } else {
            Ok(None)
        };
        let flaw = match checked {
            Ok(flaw) => flaw,
            Err(why) => return Made::Outcome(stopped(why, stats)),
        };
        Made::Outcome(Ended {
            basis: Some(basis),
            terms: None,
            stopped: None,
            cofactors: if params.options.cofactors {
                cofactors
            } else {
                None
            },
            cofactor_terms: None,
            derivation: if params.options.derivation {
                derivation
            } else {
                None
            },
            derivation_terms: None,
            flaw,
            stats,
            report: None,
            sink_error: None,
        })
    }

    // call-stop-latency.28 design-checked -- the images of a run's result spend a unit per term and exponent they read and write, PROBE a monomial read from the table, each lane's copy of the leads a unit a word, and a kept shape's copy a unit an entry, as they go, not unspent before the lift's next check (log 0138-6)
    /// The image of the reduced basis `polys`, with the cofactors `rows` in
    /// `texts`, or over a field of more than one lane, without cofactors, an
    /// image per lane for a learn run and a pair image for a replay
    /// (`pair_image`). Spent at `Site::Images` as `leads`, `sparse`,
    /// `sparse_lanes`, and `pair_image` say, each lane's copy of the
    /// leading monomials a unit an exponent, and the cofactors as
    /// `Cofactors::image` spends. The stop where the budget's check stops
    /// the call.
    #[allow(
        clippy::too_many_arguments,
        reason = "the table, the elements and their cofactors, the order of the cofactors' image, the tracking, the counts, and the budget, none of which belongs with another"
    )]
    fn image_of<M: Format, P: Order<M>, C: Cofactors<F, M>>(
        &self,
        table: &Table<M>,
        polys: &[Poly<F, Rank1>],
        rows: &[C::Element],
        texts: &P,
        cof: &C,
        stats: Stats,
        budget: &mut Budget,
    ) -> Result<Made, Stop> {
        // derivation.12 design-checked -- a replay over Q images its derivation beside its basis, the steps the basis needs with their residues, and the lift reconstructs their coefficients, not the cofactors composed at each prime and lifted (not measured)
        let derivation = if self.params.options.derivation {
            cof.derivation_image(rows, budget)?.map(Box::new)
        } else {
            None
        };
        if F::LANES > 1 {
            // A run of several lanes is a replay or a learn run, neither of
            // which composes cofactors, and a learn run records no derivation
            // (q-later-runs-time.6, q-lift.12).
            debug_assert!(!self.composes(), "no cofactors over several lanes");
            let leads = leads(table, polys, budget)?;
            if self.record.is_some() {
                debug_assert_eq!(F::LANES, 2, "a pair replay runs over two primes");
                let mut image = pair_image(table, &self.field, polys, leads, stats, budget)?;
                image.derivation = derivation;
                budget.mark(Stage::Image);
                report_image(budget, polys.len());
                return Ok(Made::Pair(image));
            }
            debug_assert!(derivation.is_none(), "a learn run records no derivation");
            blocks::room_of::<Sparse>(polys.len())?;
            let mut lanes: Vec<Vec<Sparse>> = vec![Vec::with_capacity(polys.len()); F::LANES];
            for g in polys {
                let sparse = sparse_lanes(table, &self.field, g, budget)?;
                for (k, sparse) in sparse.into_iter().enumerate() {
                    blocks::room_for(&lanes[k], 1)?;
                    lanes[k].push(sparse);
                }
            }
            let mut images = Vec::with_capacity(F::LANES);
            for basis in lanes {
                images.push(Image {
                    leads: leads.clone(),
                    basis,
                    cofactors: Vec::new(),
                    derivation: None,
                    stats,
                });
                budget.spend(leads.len(), Site::Images)?;
            }
            budget.mark(Stage::Image);
            report_image(budget, polys.len());
            return Ok(Made::Lanes(images));
        }
        blocks::room_of::<Sparse>(polys.len())?;
        let mut basis = Vec::with_capacity(polys.len());
        for g in polys {
            basis.push(sparse(table, &self.field, g, budget)?);
        }
        // cofactor-stop-latency.1 design-checked -- every stage that works on cofactors spends units of work on the call's budget as it works, the absorb's merge and append over Q among them, and a stage stops where the budget's check stops the call, not the ticks per row and generator and per part, and nothing for the image and the merge (log 0058-1)
        let cofactors = if self.composes() {
            cof.image(texts, rows, budget)?
        } else {
            Vec::new()
        };
        budget.mark(Stage::Image);
        report_image(budget, polys.len());
        Ok(Made::Image(Image {
            leads: leads(table, polys, budget)?,
            basis,
            cofactors,
            derivation,
            stats,
        }))
    }
}

// result-time.7 design-checked -- the image carries each element's leading monomial apart from its other terms, and the lift takes the other terms as they are, not the whole element, whose exponents and coefficients the lift moves down by the leading term (log 0033-1, 0042-1)
// q-image-exponents-peak.9 design-checked -- the leading monomials stay in `u32`, one per element against a part's many terms, not in bytes too (not measured)
/// The leading monomials of the reduced basis `polys`, n exponents each,
/// spent at `Site::Images` `PROBE` units and its exponents a unit each an
/// element, `sort::RUN` elements at a time. A stop where the budget's
/// check stops the call.
fn leads<F: Field, M: Format>(
    table: &Table<M>,
    polys: &[Poly<F, Rank1>],
    budget: &mut Budget,
) -> Result<Vec<u32>, Stop> {
    let n = table.format().variables();
    let mut leads = Vec::with_capacity(polys.len() * n);
    for chunk in polys.chunks(RUN) {
        for g in chunk {
            // result-time.1 design-checked -- the writers of a result read a monomial's exponents from its whole words, lane after lane, not one variable at a time through `exponent` (log 0033-1, 0042-1)
            table.exponents(g.monomials[0], &mut leads);
        }
        budget.spend(chunk.len() * (PROBE + n), Site::Images)?;
    }
    Ok(leads)
}

/// The units of work an image spends per term on `n` variables: its
/// monomial read from the table, `PROBE`, and its exponents written and
/// copied, a unit each.
fn term_units(n: usize) -> usize {
    PROBE + 2 * n
}

// result-time.8 design-checked -- the image hands over exponents, unpacked from the run's words, not the run's monomial ids with the lift reading exponents only where an image's terms differ from a part's (log 0042-1)
/// The monic polynomial `poly` of the run's table `table` as the lift reads
/// it: its terms but the leading one (result-time.7). Each term spends
/// `term_units` and a unit for its coefficient at `Site::Images`,
/// `sort::RUN` terms at a time. A stop where the budget's check stops the
/// call.
fn sparse<F: Field, M: Format>(
    table: &Table<M>,
    field: &F,
    poly: &Poly<F, Rank1>,
    budget: &mut Budget,
) -> Result<Sparse, Stop> {
    debug_assert_eq!(
        field.value(poly.coefs[0]),
        1,
        "an element of the image is monic"
    );
    let n = table.format().variables();
    Exponents::room((poly.len() - 1) * n)?;
    blocks::room_of::<u64>(poly.len() - 1)?;
    let mut exponents = Exponents::with_capacity((poly.len() - 1) * n);
    let mut coefs = Vec::with_capacity(poly.len() - 1);
    let mut term = vec![0; n];
    let terms = poly.monomials[1..]
        .chunks(RUN)
        .zip(poly.coefs[1..].chunks(RUN));
    for (ms, cs) in terms {
        for &m in ms {
            // result-time.1 design-checked -- the writers of a result read a monomial's exponents from its whole words, lane after lane, not one variable at a time through `exponent` (log 0033-1, 0042-1)
            table.unpack(m, &mut term);
            exponents.extend_from_slice(&term);
        }
        coefs.extend(cs.iter().map(|&c| field.value(c)));
        budget.spend(ms.len() * (1 + term_units(n)), Site::Images)?;
    }
    Ok(Sparse { exponents, coefs })
}

// q-lift-rest-time.1 cited-checked: dekleine-2001 §2, §1 -- a polynomial mapped to Z_p1 × … × Z_pb[x] is stored as its monomials once, each with its coefficients at the b primes beside it, and the polynomial operations are done on the b primes at once to amortize the monomial cost over the arithmetic
/// The reduced basis `polys` of a pair replay, each element monic at both
/// lanes of `field`, with its leading monomials `leads`, as the lift reads
/// it: per element its terms but the leading one, each term's exponents
/// read from the table and written once, with its residue at the first
/// lane, 0 among them, and at the second beside.
/// Each term spends `term_units` and a unit for each lane's coefficient at
/// `Site::Images`, `sort::RUN` terms at a time. A stop where the budget's
/// check stops the call.
fn pair_image<F: Field, M: Format>(
    table: &Table<M>,
    field: &F,
    polys: &[Poly<F, Rank1>],
    leads: Vec<u32>,
    stats: Stats,
    budget: &mut Budget,
) -> Result<PairImage, Stop> {
    debug_assert_eq!(F::LANES, 2, "a pair image holds two lanes");
    let n = table.format().variables();
    blocks::room_of::<Sparse>(polys.len())?;
    blocks::room_of::<Vec<u64>>(polys.len())?;
    let mut first = Vec::with_capacity(polys.len());
    let mut second = Vec::with_capacity(polys.len());
    let mut term = vec![0; n];
    for poly in polys {
        debug_assert!(
            (0..F::LANES).all(|k| field.lane(poly.coefs[0], k) == 1),
            "an element of the image is monic at each lane"
        );
        let terms = poly.len() - 1;
        Exponents::room(terms * n)?;
        blocks::room_of::<u64>(2 * terms)?;
        let mut exponents = Exponents::with_capacity(terms * n);
        let mut coefs = Vec::with_capacity(terms);
        let mut at_second = Vec::with_capacity(terms);
        let chunks = poly.monomials[1..]
            .chunks(RUN)
            .zip(poly.coefs[1..].chunks(RUN));
        for (ms, cs) in chunks {
            for (&m, &c) in ms.iter().zip(cs) {
                // result-time.1 design-checked -- the writers of a result read a monomial's exponents from its whole words, lane after lane, not one variable at a time through `exponent` (log 0033-1, 0042-1)
                table.unpack(m, &mut term);
                exponents.extend_from_slice(&term);
                coefs.push(field.lane(c, 0));
                at_second.push(field.lane(c, 1));
            }
            budget.spend(ms.len() * (F::LANES + term_units(n)), Site::Images)?;
        }
        first.push(Sparse { exponents, coefs });
        second.push(at_second);
    }
    Ok(PairImage {
        leads,
        first,
        second,
        derivation: None,
        stats,
    })
}

// q-later-runs-time.11 design-checked -- a pair's images read each term's exponents from the table once for every lane, and each leaves out the terms whose residue at its prime is 0, not each lane's image read from the table on its own (log 0039-1)
/// The polynomial `poly`, monic at each lane of `field`, as the lift reads
/// it at each lane: per lane its terms but the leading one whose residue
/// there is not 0, each term's exponents read from the table once for
/// every lane. The learn at two primes makes its images so. Each term
/// spends `term_units` and per further lane its exponents' copy and its
/// coefficient, a unit each, at `Site::Images`, `sort::RUN` terms at a
/// time. A stop where the budget's check stops the call.
fn sparse_lanes<F: Field, M: Format>(
    table: &Table<M>,
    field: &F,
    poly: &Poly<F, Rank1>,
    budget: &mut Budget,
) -> Result<Vec<Sparse>, Stop> {
    debug_assert!(
        (0..F::LANES).all(|k| field.lane(poly.coefs[0], k) == 1),
        "an element of the image is monic at each lane"
    );
    let n = table.format().variables();
    for _ in 0..F::LANES {
        Exponents::room((poly.len() - 1) * n)?;
        blocks::room_of::<u64>(poly.len() - 1)?;
    }
    let mut lanes: Vec<Sparse> = (0..F::LANES)
        .map(|_| Sparse {
            exponents: Exponents::with_capacity((poly.len() - 1) * n),
            coefs: Vec::with_capacity(poly.len() - 1),
        })
        .collect();
    let mut term = vec![0u32; n];
    let chunks = poly.monomials[1..]
        .chunks(RUN)
        .zip(poly.coefs[1..].chunks(RUN));
    for (ms, cs) in chunks {
        for (&m, &c) in ms.iter().zip(cs) {
            // result-time.1 design-checked -- the writers of a result read a monomial's exponents from its whole words, lane after lane, not one variable at a time through `exponent` (log 0033-1, 0042-1)
            table.unpack(m, &mut term);
            for (k, lane) in lanes.iter_mut().enumerate() {
                let v = field.lane(c, k);
                if v != 0 {
                    lane.exponents.extend_from_slice(&term);
                    lane.coefs.push(v);
                }
            }
        }
        let lanes = F::LANES * (1 + n) - n;
        budget.spend(ms.len() * (lanes + term_units(n)), Site::Images)?;
    }
    Ok(lanes)
}

/// The instance as terms for the checker, where the call asks for it and
/// the run makes a result and not an image; none otherwise.
#[cfg(feature = "checker")]
pub(crate) fn checker_instance(
    header: &Header,
    params: &Params,
    image: bool,
    budget: &mut Budget,
) -> Result<Option<terms::Instance>, Unread> {
    if image || params.options.checker.is_none() {
        return Ok(None);
    }
    header.instance(budget).map(Some)
}

/// A build without the feature `checker` makes no instance for it, since
/// `call::built` refuses a call that asks for the checker.
#[cfg(not(feature = "checker"))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the build with the checker returns the reading's error and stop"
)]
pub(crate) fn checker_instance(
    _header: &Header,
    params: &Params,
    _image: bool,
    _budget: &mut Budget,
) -> Result<Option<terms::Instance>, Unread> {
    debug_assert!(
        params.options.checker.is_none(),
        "call::built refuses the checker in a build without it"
    );
    Ok(None)
}

/// The checker's verdict on `basis` with the derivation `derivation` of the
/// instance `instance`, in the order `named` on n variables, in the mode
/// `mode`: its flaw where it rejected the result, as `Ended` holds it, with
/// the checker's stage and its line of the call report, or the bound that
/// stopped the check. `Run::certify` calls it, and so does the lift.
#[cfg(feature = "checker")]
#[allow(
    clippy::too_many_arguments,
    reason = "the instance, basis, and derivation, the order and its count of variables, the checker's mode, and the budget, none of which belongs with another"
)]
pub(crate) fn check(
    instance: &terms::Instance,
    basis: &terms::Basis,
    derivation: &terms::Derivation,
    named: &MonomialOrder,
    n: usize,
    mode: CheckerMode,
    budget: &mut Budget,
) -> Result<Option<String>, Stop> {
    budget.open();
    let (verdict, flaw) = certify(instance, basis, derivation, named, n, mode, budget)?;
    budget.mark(Stage::Check);
    report_check(budget, mode, verdict);
    Ok(flaw)
}

/// The derivation of a run's elements `rows` on `n` variables over GF(p),
/// as terms; None where `cof` tracks nothing. A stop where the budget's
/// check stops the call.
fn derivation_terms<F: Field, M: Format, C: Cofactors<F, M>>(
    cof: &C,
    rows: &[C::Element],
    n: usize,
    budget: &mut Budget,
) -> Result<Option<terms::Derivation>, Stop> {
    cof.derivation_image(rows, budget)?
        .map(|image| terms::Derivation::of_image(image, n))
        .transpose()
}

#[cfg(feature = "checker")]
impl<F: Field, O> Run<'_, F, O> {
    /// The checker's verdict on `basis` where the call asks for it, with
    /// the derivation of the run's `rows` (`check`); None where it asks for
    /// none.
    fn certify<M: Format, C: Cofactors<F, M>>(
        &self,
        basis: &terms::Basis,
        rows: &[C::Element],
        cof: &C,
        budget: &mut Budget,
    ) -> Result<Option<String>, Stop> {
        let Some(mode) = self.params.options.checker else {
            return Ok(None);
        };
        let n = self.variables;
        #[allow(
            clippy::expect_used,
            reason = "a call with the checker has its instance (`run_in`), and a run that makes a result tracks the derivation (`Run::tracks`)"
        )]
        let (instance, derivation) = (
            self.instance.expect("the checker's instance"),
            derivation_terms(cof, rows, n, budget)?.expect("the checker's derivation"),
        );
        check(instance, basis, &derivation, self.named, n, mode, budget)
    }
}

/// A build without the feature `checker` certifies nothing: None, since
/// `call::built` refuses a call that asks for the checker.
#[cfg(not(feature = "checker"))]
impl<F: Field, O> Run<'_, F, O> {
    #[allow(
        clippy::unnecessary_wraps,
        reason = "the build with the checker returns the bound that stopped it"
    )]
    fn certify<M: Format, C: Cofactors<F, M>>(
        &self,
        _basis: &terms::Basis,
        _rows: &[C::Element],
        _cof: &C,
        _budget: &mut Budget,
    ) -> Result<Option<String>, Stop> {
        debug_assert!(
            self.params.options.checker.is_none(),
            "call::built refuses the checker in a build without it"
        );
        Ok(None)
    }
}

/// The checker's verdict on `basis` and `derivation` of the instance
/// `instance`, in the order `named` on n variables, in the mode `mode`:
/// whether it certified the result, and its flaw where it did not, or the
/// bound that stopped the check.
#[cfg(feature = "checker")]
#[allow(
    clippy::too_many_arguments,
    reason = "the instance, basis, and derivation, the order and its count of variables, the checker's mode, and the budget, none of which belongs with another"
)]
fn certify(
    instance: &terms::Instance,
    basis: &terms::Basis,
    derivation: &terms::Derivation,
    named: &MonomialOrder,
    n: usize,
    mode: CheckerMode,
    budget: &mut Budget,
) -> Result<(bool, Option<String>), Stop> {
    let order = checker_order(named, n, budget)?;
    // f4-gfp.26 practice-checked: cooperative cancellation -- the checker calls a poll between its steps and stops where it answers true, not run on a thread of its own that is abandoned at the deadline
    let mut why = None;
    let mut poll = || match budget.tick(Site::Checker) {
        Ok(()) => false,
        Err(stop) => {
            why = Some(stop);
            true
        }
    };
    // derivation.9 design-checked -- a bounded checker draws its own seed, never the call's, so that its bound holds over the draws (OBJECTIVES.md, _Checker_) (not measured)
    let verdict = match mode {
        CheckerMode::Exact => crate::checker::check_polled(
            instance,
            basis,
            derivation,
            &order,
            Mode::Exact,
            &mut poll,
        ),
        CheckerMode::Bounded(bound) => crate::checker::certify_polled(
            instance,
            basis,
            derivation,
            &order,
            bound.error(),
            &mut poll,
        ),
    };
    if let Some(why) = why {
        return Err(why);
    }
    // f4-gfp.35 design-checked -- a result the checker rejects is the error Error::Rejected with its flaw, which the call returns without the basis, not the basis returned with certified false and the flaw (not measured)
    Ok(match verdict {
        Ok(Some(v)) => {
            let flaws: Vec<String> = [("groebner", v.groebner), ("reduced", v.reduced)]
                .into_iter()
                .filter_map(|(verdict, r)| r.err().map(|f| format!("{verdict}: {f:?}")))
                .collect();
            let flaw = (!flaws.is_empty()).then(|| flaws.join("; "));
            (flaws.is_empty(), flaw)
        }
        #[allow(
            clippy::unreachable,
            reason = "`check_polled` returns `Ok(None)` only where `poll` returned true, which set `why`, and debug-asserts it"
        )]
        Ok(None) => unreachable!("the checker stopped where the budget did not"),
        Err(e) => (
            false,
            Some(format!("the checker cannot rule on the result: {e:?}")),
        ),
    })
}

/// What a run that returns makes: the outcome, or the image where the run
/// makes one: over a field of more than one lane an image per lane for a
/// learn run, and a pair image for a replay.
enum Made {
    Outcome(Ended),
    Image(Image),
    Lanes(Vec<Image>),
    Pair(PairImage),
}

impl Made {
    /// The counts of the run that made it, which each lane's image holds
    /// alike.
    fn stats(&self) -> Stats {
        match self {
            Made::Outcome(outcome) => outcome.stats,
            Made::Image(image) => image.stats,
            Made::Lanes(images) => {
                debug_assert!(!images.is_empty(), "an image per lane");
                images.first().map_or_else(Stats::default, |i| i.stats)
            }
            Made::Pair(image) => image.stats,
        }
    }
}

/// Why a run starts, as its line in the call report names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    /// The call's first run, or over ℚ the lift's run at a prime.
    Start,
    /// The run before passed its width.
    Wider,
    /// The signature run before handed over.
    Handover,
    /// The run before passed the bound on its row work.
    Outworked,
    /// The signature run before handed over its work, which the plain run
    /// goes on from (signature-run-losses.1).
    Carry,
    /// The replay before ran from a kept shape and met other terms.
    Refit,
    /// The grevlex run before was a lex call's whose basis FGLM does not
    /// change.
    Lex,
}

impl Why {
    fn name(self) -> &'static str {
        match self {
            Why::Start => "start",
            Why::Wider => "wider",
            Why::Handover => "handover",
            Why::Outworked => "outworked",
            Why::Carry => "carry",
            Why::Refit => "refit",
            Why::Lex => "lex",
        }
    }
}

// gf2-signature-losses.7 design-checked -- the bound holds for the run that starts the call alone, and what came before persists over the widening's later starts, so that a start in a wider format after the bound runs the signature run and the plain run after a handover runs without the bound, not each start bounded afresh, nor the bound kept over the plain run after a handover (not measured); the turns of gf2-bounded-run-losses.1 bound every run until one ends, a turn's bound over its starts in wider widths by gf2-bounded-run-losses.4
/// What came before a run's start in the widening, which decides its
/// engine with the call (`Run::engine`). It persists over the widening's
/// later starts.
#[derive(Clone, Copy, Debug)]
enum After {
    /// Nothing: the run is the call's first engine.
    Start,
    /// The signature run handed over: the plain run.
    Handover,
    /// The runs of the call's turns before passed their bounds on their row
    /// work, as many as the turn's number, at least 1: the turn's run, the
    /// signature run's where the number is odd and the bounded run's where
    /// it is even (gf2-bounded-run-losses.1).
    Outworked(u32),
}

impl After {
    /// The runs of the call's turns before the start that passed their
    /// bounds: the turn's number, and 0 where none did or the signature run
    /// handed over, after which no run is bounded.
    fn passed(self) -> u32 {
        match self {
            After::Outworked(turn) => turn,
            After::Start | After::Handover => 0,
        }
    }
}

// gf2-signature-losses.4 tuned-checked -- the bounded run halts once its row work passes 2^32, not 2^31 or 2^33 (log 0129-1, 0129-3)
/// The row work (`Budget::bound_turn`) past which the bounded run halts in
/// its first turn on a call of one thread, done or projected over a round
/// in sparse rows (`Budget::projected_past`), and the call starts over in
/// the signature run: 2^32. A call of more threads takes `PLAIN_SPREAD`
/// times it (`plain_units`). In session 0129-3 the
/// three bounds differed on the two calls of the tuning set whose plain
/// run passes them alone, where 2^33 took more time and 2^31 less, by
/// less than the runs' seeds moved the mean; 2^31 lies within a few
/// percent of the most row work a plain run spent where it took less time
/// than the signature run.
pub(crate) const PLAIN_WORK: u64 = 1 << 32;

// plain-work-thread-count.2 tuned-checked -- the bounded run's turns on a call of more than one thread take 2 times their units on one, not 4, which gained less over the long calls the thread list rules on eight threads and lost more over the short ones, nor 1, under which those long calls' plain runs pass their first turn's bound and their calls take the turns (log 0241-1)
/// The factor of the bounded run's turns' units on a call of more than one
/// thread over those on one (`plain_units`): 2.
pub(crate) const PLAIN_SPREAD: u64 = 2;

// plain-work-thread-count.1 design-checked -- the bounded run's turns on a call of more than one thread take `PLAIN_SPREAD` times their units on one thread, and the signature run's turns the same units on every thread count, as the plain run's rounds gain more from the threads than the signature run's, not `PLAIN_WORK` raised on every thread count, which slows the short calls on one thread, nor the bound on the row work done raised above the projection's, under which a round in sparse rows halts a long plain run by its projection, nor both engines' turns scaled, which leaves the turns' balance in row work as it stands (log 0241-1)
// plain-work-thread-count.3 design-checked -- the factor holds on every thread count past one, by the threads the call may use (`Budget::threads`), not a factor that grows with the thread count or its logarithm (log 0241-1)
// plain-work-thread-count.4 design-checked -- a call on one thread keeps its base, `PLAIN_WORK`, not 2^31, whose gain on one thread lay on two calls alone and under which a plain run of a size between the family's sizes the tuning set holds, whose row work grows several times a variable, would take the turns (log 0241-1)
/// The units of the bounded run's first turn on a call of `threads`
/// threads from the base `plain`: `plain` on one thread, and `PLAIN_SPREAD`
/// times it on more, saturating at `u64::MAX`. The later turns grow from
/// it (`turn_units`).
pub(crate) fn plain_units(threads: NonZeroUsize, plain: u64) -> u64 {
    if threads.get() > 1 {
        plain.saturating_mul(PLAIN_SPREAD)
    } else {
        plain
    }
}

// gf2-bounded-run-losses.5 tuned-checked -- the signature run's first turn is 2^30 units of row work, not 2^28, under which bivium-114-p2's and bivium-115-p2's signature runs passed it and their calls took the plain run's second turn and more time, nor 2^31 or 2^32, under which mqc4-14-p2's signature turn ran longer before the plain run's second turn and its call took more time (log 0237-1)
/// The row work past which the signature run halts in its first turn,
/// after the bounded run's first turn passed its bound: 2^30. On the
/// tuning set the signature runs that end their calls spend less than it,
/// and those of the calls whose plain run returns the basis in less time
/// spend more.
pub(crate) const TRIAL_WORK: u64 = 1 << 30;

// gf2-bounded-run-losses.6 design-checked -- an engine's turn after its first takes 4 times the units of its turn before, not 2, so that the plain run's second turn holds the plain runs that passed its first and the restarts repeat at most a third of the last turn's units (log 0237-1)
/// The factor from an engine's turn to its next (`turn_units`).
pub(crate) const GROWTH: u64 = 4;

// gf2-bounded-run-losses.7 design-checked -- a turn's units saturate at `u64::MAX`, past which no row work passes the bound, and a base of 0 grows from 1, so that the turns end without a count of their own, not a cap on the turns after which the last engine runs unbounded (not measured)
/// The units of row work of the call's turn `turn` (gf2-bounded-run-losses.1):
/// the plain run's where `turn` is even, from `plain`, and the signature
/// run's where it is odd, from `trial`. An engine's first turn takes its
/// base, and each later one `GROWTH` times its turn before, a base of 0
/// growing from 1, saturating at `u64::MAX`.
pub(crate) fn turn_units(turn: u32, plain: u64, trial: u64) -> u64 {
    let base = if turn.is_multiple_of(2) { plain } else { trial };
    let later = turn / 2;
    if later == 0 {
        return base;
    }
    base.max(1).saturating_mul(GROWTH.saturating_pow(later))
}

/// The units of the call's turn `turn` (`turn_units`) on `threads`
/// threads, from `plain_units` of `PLAIN_WORK` and from `TRIAL_WORK`, in
/// the test profile `budget::WORK_FORCED` and `budget::TRIAL_FORCED` in
/// their places where they hold a value.
fn units_of(turn: u32, threads: NonZeroUsize) -> u64 {
    #[cfg(test)]
    let (plain, trial) = (
        WORK_FORCED.get().unwrap_or(PLAIN_WORK),
        TRIAL_FORCED.get().unwrap_or(TRIAL_WORK),
    );
    #[cfg(not(test))]
    let (plain, trial) = (PLAIN_WORK, TRIAL_WORK);
    turn_units(turn, plain_units(threads, plain), trial)
}

// rule-breaches.16 practice-checked: make illegal states unrepresentable -- the replay engine holds the record it replays, and a match on the engine names each engine once, not a match on the engine and the record whose arm for a replay without a record no run reaches (not measured)
/// The engine a run computes with (`Run::engine`).
#[derive(Clone, Copy, Debug)]
enum Engine<'a> {
    /// The replay of this record.
    Replay(&'a Record),
    Signature,
    Plain,
    /// The plain run under its turn's bound on its row work
    /// (`turn_units`), in the call's first `plain_units` of `PLAIN_WORK`
    /// on the call's threads.
    Bounded,
}

impl Engine<'_> {
    /// Whether the engine is the signature run.
    fn signature(self) -> bool {
        match self {
            Engine::Signature => true,
            Engine::Replay(_) | Engine::Plain | Engine::Bounded => false,
        }
    }
}

/// The call report's `ran` line, where `budget` holds the report: the run
/// ended by `outcome`, where it overflowed or met a denominator 0 mod p
/// `at` the read or in the run, or where the echelon or the substitution
/// ended it `at` the echelon or the substitution, at
/// `step` where it did not fit, a bounded run's row work and bound
/// `worked` where its row work halted it, with its `stats`, the elements
/// of its basis where it made one, and the signature run's S-pairs
/// `fates`, and its time since its `run` line.
#[allow(
    clippy::too_many_arguments,
    reason = "the budget, the outcome, where and at which step the run ended, the row work that halted it, its counts, its elements, and the S-pairs' fates, each a field of the line of its own"
)]
fn report_ran(
    budget: &mut Budget,
    outcome: &str,
    at: Option<&str>,
    step: Option<u32>,
    worked: Option<Worked>,
    stats: &Stats,
    elements: Option<usize>,
    fates: Option<&Pairs>,
) {
    let Some(report) = budget.report() else {
        return;
    };
    let number = report.runs();
    let time = Secs(report.since_run());
    report.line(
        "ran",
        format_args!(
            " number={number} outcome={outcome}{at}{step}{work}{bound} rounds={rounds} \
             reduced={reduced} zero={zero}{elements} time={time}{fates}",
            at = Opt("at", at),
            step = Opt("step", step),
            work = Opt("work", worked.map(|w| w.work)),
            bound = Opt("bound", worked.map(|w| w.bound)),
            rounds = stats.rounds,
            reduced = stats.reduced,
            zero = stats.zero,
            elements = Opt("elements", elements),
            fates = Fates(fates),
        ),
    );
}

/// A bounded run's row work and the units of its bound that its start
/// had left (`Budget::bound_turn`), both from the run's start, which its
/// `ran` line names where the run halted outworked (gf2-bound-losses.7,
/// gf2-bounded-run-losses.9).
#[derive(Clone, Copy, Debug)]
struct Worked {
    work: u64,
    bound: u64,
}

// call-report.13 design-checked -- the signature run's S-pair fates, sig::Pairs, are reported once, on its ran line, not per round (not measured)
/// The signature run's S-pairs as its `ran` line writes them: what became
/// of each S-pair over the run (`sig::Pairs`), `overflow` as
/// `past-format`. Nothing for another engine's run.
struct Fates<'a>(Option<&'a Pairs>);

impl fmt::Display for Fates<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(p) = self.0 else {
            return Ok(());
        };
        write!(
            f,
            " considered={considered} equal={equal} high={high} low={low} syzygy={syzygy} \
             koszul={koszul} queued={queued} past-format={past_format}",
            considered = p.considered,
            equal = p.equal,
            high = p.high,
            low = p.low,
            syzygy = p.syzygy,
            koszul = p.koszul,
            queued = p.queued,
            past_format = p.overflow
        )
    }
}

/// The call report's `fglm` line of a lex call's grevlex basis: the
/// verdict, the staircase's size where it was found, and the times of
/// the staircase and, where it was found, of the change.
fn report_fglm(budget: &mut Budget, verdict: &str, staircase: Option<usize>) {
    let Some(report) = budget.report() else {
        return;
    };
    let find = Secs(report.time(Stage::Find));
    let change = staircase.map(|_| Secs(report.time(Stage::Change)));
    report.line(
        "fglm",
        format_args!(
            " verdict={verdict}{staircase} find={find}{change}",
            staircase = Opt("staircase", staircase),
            change = Opt("change", change)
        ),
    );
}

/// What the call report calls a halt: `overflow`, `size`, `stop`,
/// `misfit`, `handover`, `outworked`, or `threads`.
fn halt_name(halt: Halt) -> &'static str {
    match halt {
        Halt::Overflow => "overflow",
        Halt::Size => "size",
        Halt::Stop(_) => "stop",
        Halt::Misfit(_) => "misfit",
        Halt::Handover => "handover",
        Halt::Outworked => "outworked",
        Halt::Threads => "threads",
    }
}

/// The call report's `image` line: a run's image of `elements` elements,
/// with its time.
fn report_image(budget: &mut Budget, elements: usize) {
    if let Some(report) = budget.report() {
        let time = Secs(report.time(Stage::Image));
        report.line("image", format_args!(" elements={elements} time={time}"));
    }
}

// q-text-threads.12 design-checked -- the basis text over ℚ's `text` line names the pieces it was cut into, and where the call may use more than one thread whether it spread over the crew, not no figure nor the helpers that took a piece, so that a reader and the test code tell into how many pieces a text was cut and whether it spread (not measured)
/// The call report's `text` line: the text of `kind`, `basis`,
/// `cofactors`, or `derivation`, written in `bytes` bytes, with its time,
/// that of `stage`.
/// The basis text over ℚ gives its pieces and, where the call may use more
/// than one thread, whether it spread over the call's crew.
pub(crate) fn report_text(
    budget: &mut Budget,
    kind: &str,
    bytes: usize,
    pieces: Option<(usize, Option<bool>)>,
    stage: Stage,
) {
    if let Some(report) = budget.report() {
        let time = Secs(report.time(stage));
        let fanned = pieces.and_then(|(_, fanned)| fanned).map(u8::from);
        report.line(
            "text",
            format_args!(
                " kind={kind} bytes={bytes}{pieces}{fanned} time={time}",
                pieces = Opt("pieces", pieces.map(|(pieces, _)| pieces)),
                fanned = Opt("fanned", fanned)
            ),
        );
    }
}

/// The call report's `check` line: the checker in `mode` ruled, and
/// certified the result where `certified`, with its time.
#[cfg(feature = "checker")]
fn report_check(budget: &mut Budget, mode: CheckerMode, certified: bool) {
    if let Some(report) = budget.report() {
        let (name, error) = checker_fields(mode);
        let verdict = if certified { "certified" } else { "rejected" };
        let time = Secs(report.time(Stage::Check));
        report.line(
            "check",
            format_args!(
                " mode={name}{error} verdict={verdict} time={time}",
                error = Opt("error", error)
            ),
        );
    }
}

/// The checker's mode as the call report names it, with its error bound in
/// exponent notation.
fn checker_fields(mode: CheckerMode) -> (&'static str, Option<String>) {
    match mode {
        CheckerMode::Exact => ("exact", None),
        CheckerMode::Bounded(bound) => {
            ("bounded", Some(format!("{error:e}", error = bound.error())))
        }
    }
}

/// How a run in one format ends where no error ends the call.
enum Ran {
    /// The outcome or the image, None where the run is a lex call's
    /// grevlex run whose basis FGLM does not change: the ideal is not
    /// zero-dimensional, or its staircase holds more than
    /// `fglm::MAX_STAIRCASE` monomials.
    Done(Option<Made>),
    /// The signature run handed the call over to the plain run.
    Handover,
    /// The run passed the bound on its row work (`Halt::Outworked`).
    Outworked,
    /// A replay from a kept shape met an element whose terms differ from
    /// the shape's.
    Refit,
}

/// The checker's name for the call's order on n variables
/// (checker-orders.2, .3): deglex by its matrix, a row of ones, then 1 at the
/// first variable, at the second, and so on to the one before the last; a
/// block order by its matrix, for each block in
/// turn the rows of grevlex as monagan-2007 §2.1 writes them, placed in the
/// block's columns: a row of ones, then −1 at the block's last variable, at
/// the one before it, and so on to its second. Each row spends a unit an
/// entry at `Site::Checker`; a stop where the budget's check stops the
/// call.
#[cfg(feature = "checker")]
fn checker_order(
    named: &MonomialOrder,
    n: usize,
    budget: &mut Budget,
) -> Result<crate::checker::Order, Stop> {
    Ok(match named {
        MonomialOrder::Grevlex => crate::checker::Order::Grevlex,
        // deglex-order.3 design-checked -- the checker takes deglex as the matrix order of a row of ones and the unit rows of the first n − 1 variables, as it takes a block order, not an order of the checker's own for deglex (log 0157-1)
        MonomialOrder::Deglex => {
            let mut rows = Vec::with_capacity(n);
            rows.push(vec![1; n]);
            budget.spend(n, Site::Checker)?;
            for i in 0..n.saturating_sub(1) {
                let mut row = vec![0; n];
                row[i] = 1;
                rows.push(row);
                budget.spend(n, Site::Checker)?;
            }
            crate::checker::Order::Matrix(rows)
        }
        MonomialOrder::Lex => crate::checker::Order::Lex,
        MonomialOrder::Block(sizes) => {
            #[allow(
                clippy::expect_used,
                reason = "run_in took the same sizes for the same n"
            )]
            let block = Block::new(sizes, n).expect("a block order's sizes are fitted");
            let mut rows = Vec::with_capacity(n);
            for (s, e) in block.blocks(n) {
                let mut ones = vec![0; n];
                ones[s..e].fill(1);
                rows.push(ones);
                budget.spend(n, Site::Checker)?;
                for i in (s + 1..e).rev() {
                    let mut row = vec![0; n];
                    row[i] = -1;
                    rows.push(row);
                    budget.spend(n, Site::Checker)?;
                }
            }
            crate::checker::Order::Matrix(rows)
        }
    })
}

/// What a run that halted made, with the counts of the rounds whose
/// matrices it reduced:
/// a handover, a run past the bound on its row work, an error, or the
/// outcome of a run a bound stopped.
fn halted(halt: Halt, stats: Stats) -> Result<Ran, Error> {
    match halt {
        Halt::Overflow => Err(Error::Overflow { at: None }),
        Halt::Size => Err(Error::Size),
        Halt::Stop(why) => Ok(Ran::Done(Some(Made::Outcome(stopped(why, stats))))),
        Halt::Misfit(step) => Err(Error::Misfit { step }),
        Halt::Handover => Ok(Ran::Handover),
        Halt::Outworked => Ok(Ran::Outworked),
        Halt::Threads => Err(Error::Threads),
    }
}

/// What a run whose read returned no generators made: the text's error,
/// or the outcome of a run the read's stop stopped, before any round.
fn unread_ran(unread: Unread) -> Result<Ran, Error> {
    match unread {
        Unread::Error(error) => Err(error),
        Unread::Stop(why) => halted(Halt::Stop(why), Stats::default()),
    }
}

/// The outcome of a run a bound stopped, with the counts of the rounds
/// whose matrices it reduced.
pub(crate) fn stopped(why: Stop, stats: Stats) -> Ended {
    Ended {
        basis: None,
        terms: None,
        stopped: Some(why),
        cofactors: None,
        cofactor_terms: None,
        derivation: None,
        derivation_terms: None,
        flaw: None,
        stats,
        report: None,
        sink_error: None,
    }
}
