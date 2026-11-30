//! The lift over Q: a call over Q runs the engine over primes, one run at
//! a time on each of its threads. A learn run over two primes below 2^31 at
//! once records the rows
//! that counted at the first, and returns the reduced basis at the second,
//! the verification's prime. Replays of the record at further primes, of
//! [2^61, 2^62), return the reduced basis there, and its cofactors where
//! the call tracks them. Each open coefficient keeps its image at every
//! prime, and an attempt converts its images to its residue modulo the
//! product of the primes by the Chinese remainder theorem, in their mixed
//! radix, and reconstructs it as a rational, element by element. An
//! attempt takes the open elements in groups, the first open one alone and
//! then windows of `WINDOW`, every element of a group attempted whatever
//! the others return, until a group holds an element that fails. On more
//! than one thread a window of enough work spreads its elements over the
//! call's crew (`spread`), and the groups are those of one thread. Once a
//! coefficient of an element has fitted in an attempt, a further
//! coefficient of a part that holds a rational is first converted and
//! reconstructed modulo the product of the first primes its part needs. A
//! kept element is neither checked nor combined at the primes after its
//! keep, and its images there are not read. A replay that tracks no
//! cofactors, of a record FGLM did not change, runs over two primes of
//! [2^61, 2^62) at once, and its image holds each term once with its
//! coefficients at both: the lift merges it once, absorbs the first prime
//! without an attempt, and attempts at the second, at the next turn of its
//! loop. Once every element is reconstructed, the learn
//! run's basis at its second prime verifies the result, which is written as
//! the canonical basis text over Q. A learn run whose two primes disagree,
//! or whose read meets a denominator 0 at either, falls back to its first
//! prime alone, and its verification is a run at a fresh prime, as it is
//! where the second prime divides a denominator of the lifted basis. Where
//! the verification finds an element that differs, the lift learns afresh.
//! Where the lift has dropped `DROPS` records in the call, at misfits or at
//! verifications alike, the call returns `Error::Drops`.
//! The replays of a record run as jobs on the call's threads at once, each
//! worker from a shape of its own, and the lift takes their images in the
//! order it drew their primes (`Jobs`). Below `WORKERS_REPLAY` threads the
//! call's thread runs its share of the jobs, and from it on a record's
//! first job alone, the workers every later one, with more jobs issued
//! ahead of their take the more the lift has taken (`issued`). On more
//! than one thread an absorb that would attempt defers its attempt where
//! the next job's image has come back from its worker already and the
//! job's number is no multiple of the threads (`Jobs::behind`). The learn
//! runs and the verification's runs at a fresh prime run on the call's
//! thread, and their rounds share their long sweeps over the call's
//! threads (`matrix::reduce`); the replays share none.
//! Where the call asks for the call report, the lift writes what became of
//! each prime, in the order of use, and the lines of its texts and checker.
//! A pair's second prime whose image the lift never takes, where the first
//! ends the lift or drops the record, stands on no line of its own: on the
//! pair's `run` line, and on its `pair` line where the pair fell back.

#[cfg(test)]
use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::ops::Range;
use std::panic;
use std::sync::atomic::{self, AtomicBool, AtomicUsize};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Scope, ScopedJoinHandle};

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Zero};
use rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::blocks;
use crate::budget::{Budget, INVERSE, PROBE, Site, Spend, Spent, Units, trim_before_texts};
#[cfg(test)]
use crate::budget::{extend_checked, take_checked};
#[cfg(test)]
use crate::cofactors::DerivationImage;
use crate::cofactors::ENTRY;
use crate::crew::{Crew, Flag, Wait, lock, spawn_scoped};
use crate::derivation_lift::Lifted;
#[cfg(feature = "checker")]
use crate::entry::check;
use crate::entry::{Image, Imaged, PairImage, checker_instance, image_in, report_text, stopped};
#[cfg(test)]
use crate::entry::{header_read, report_call, report_end};
use crate::field::{Field, Gf31, Gf31Pair, Gf64, Gf64Pair, is_prime_64, mul_mod, shoup_factor};
#[cfg(test)]
use crate::lehmer::Wang;
use crate::lehmer::{First, Mqrr, Scaled, gcd};
use crate::monomial::{Dense32, Format};
use crate::narrow::Narrow;
use crate::numerators::{Numerators, Run};
use crate::order::{Block, Deglex, Grevlex, Lex, MonomialOrder, Order};
use crate::pieces::{self, Pieces};
use crate::poly::{Exponents, Sparse};
use crate::rational::{
    Converted, Crt, CrtStep, Radix, Rational, cofactor_term_bound_q, residue, scale_images,
    term_bound_q, write_cofactor_q, write_poly_q,
};
use crate::report::{self as call_report, Opt, Secs, Stage, on};
use crate::shape::Kept;
use crate::sort::RUN;
use crate::terms;
use crate::text::{
    Header, Unread, bits_limbs, decimal_units, limbs, monomial_longest, reservation,
    write_basis_line,
};
use crate::trace::{NoLearner, NoTrace, Record, Recording, Trace};
#[cfg(test)]
use crate::waves::SPREAD;
use crate::{Cancel, Ended, Error, Options, Output, Params, Stats, Stop};

#[cfg(all(test, feature = "checker"))]
#[path = "rationals_take_tests.rs"]
mod take_tests;

#[cfg(test)]
thread_local! {
    // symbolic-rest-threads.5 design-checked -- in the test profile the lift counts the jobs the call's thread runs beside a worker and the batches spread on the call's thread while it runs one, not a field of the report's run line, as no report line shows that the call's thread ran a job and spread nothing in it (not measured)
    /// The replay jobs this thread ran as the call's thread while the jobs
    /// had a worker.
    pub(crate) static CALL_JOBS: Cell<usize> = const { Cell::new(0) };
    /// The batches spread on this thread while it ran one of those jobs, the
    /// rise of `waves::SPREAD` across each.
    pub(crate) static JOB_SPREAD: Cell<usize> = const { Cell::new(0) };
    // q-combine-threads.13 design-checked -- in the test profile a thread-local switch spreads every window that may spread, whatever its estimated work, so that the test code spreads the windows of small systems, not a parameter of the call nor ATTEMPT_WORK lowered (not measured)
    /// Whether every window of the lift's attempts on this thread that may
    /// spread over the call's crew does, whatever its estimated work
    /// (`spreads`).
    pub(crate) static ATTEMPT_FORCED: Cell<bool> = const { Cell::new(false) };
    // q-combine-threads.17 design-checked -- in the test profile a thread-local switch sets the open elements a window holds in place of WINDOW, so that the test code's systems of a few dozen elements hold several windows, not systems of several times WINDOW variables, which take seconds a call (not measured)
    /// The open elements a window holds on this thread, where it is set,
    /// in place of `WINDOW` (`window_size`).
    pub(crate) static WINDOW_FORCED: Cell<Option<usize>> = const { Cell::new(None) };
    // q-text-threads.13 design-checked -- in the test profile a thread-local sets the estimated work at which a piece of the basis text over Q ends, in place of TEXT_PIECE_WORK, so that the test code cuts the texts of small systems into many pieces, not a parameter of the call nor the constant lowered (not measured)
    /// The estimated work at which a piece of the basis text over Q ends on
    /// this thread, where it is set, in place of `TEXT_PIECE_WORK`
    /// (`text_piece_work`).
    pub(crate) static TEXT_PIECE_FORCED: Cell<Option<u64>> = const { Cell::new(None) };
    // q-text-threads.13 design-checked -- in the test profile a thread-local switch spreads every basis text over Q that may spread, whatever its estimated work, so that the test code spreads the texts of small systems, not a parameter of the call nor the constants lowered (not measured)
    /// Whether every basis text over Q on this thread that may spread over
    /// the call's crew does, whatever its estimated work (`text_spreads`).
    pub(crate) static TEXT_FORCED: Cell<bool> = const { Cell::new(false) };
    // q-combine-eight-threads.3 design-checked -- in the test profile a thread-local says how the call's thread reads itself behind its replays, never by default, so that the earlier items' test code keeps on more than one thread the path of one thread, and behind at every worker's job or by the workers' channels where a test sets it, not the channels' readiness the test profile's default with every earlier test that asserts a path set to never, nor a parameter of the call (not measured)
    /// How the call's thread reads itself behind its replays on this
    /// thread (`Jobs::behind`).
    pub(crate) static BEHIND_FORCED: Cell<Behind> = const { Cell::new(Behind::Never) };
    /// Whether a replay worker panics at its first job: set on the call's thread, whose jobs
    /// hand it to each worker's thread (`Jobs::spawn`), which reads it there.
    pub(crate) static WORKER_PANICS: Cell<bool> = const { Cell::new(false) };
}

// q-combine-eight-threads.3 design-checked -- in the test profile a thread-local says how the call's thread reads itself behind its replays, never by default, so that the earlier items' test code keeps on more than one thread the path of one thread, and behind at every worker's job or by the workers' channels where a test sets it, not the channels' readiness the test profile's default with every earlier test that asserts a path set to never, nor a parameter of the call (not measured)
/// How the call's thread reads itself behind its replays in the test
/// profile (`BEHIND_FORCED`).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Behind {
    /// Never behind: every absorb attempts, as on one thread.
    Never,
    /// Behind wherever the next job's number is no multiple of the
    /// threads, whatever its worker has sent, so that the thread count
    /// alone sets the deferrals.
    Worker,
    /// Behind where the next job's number is no multiple of the threads
    /// and its worker has sent its result, as outside the test profile.
    Ready,
}

// The lift's matches on `Imaged`, and its pair learn's `[Image; 2]`, take
// these lanes: `image_in` makes an image per lane for a learn run over a
// field of more than one, and a pair image for a replay over `Gf64Pair`.
const _: () = assert!(
    Gf31::LANES == 1 && Gf64::LANES == 1 && Gf31Pair::LANES == 2 && Gf64Pair::LANES == 2,
    "the lift's fields have the lanes its matches take"
);

// q-lift.6 cited-checked: pauer-1992 §4, example 4 -- for every set {p_1, …, p_k} of positive primes there is an F ⊆ Z[x, y] with lc(F) = {1} whose set of unlucky positive primes is {p_1, …, p_k}, F = {x + p_1⋯p_k, xy}
// q-lift.7 practice-checked: random prime by incremental search -- a prime is the least prime at or above a uniform draw from its range, [2^30, 2^31) or [2^61, 2^62), drawn again where none lies below the range's top or it was used, the draws from Xoshiro256PlusPlus seeded by seed_from_u64, not a uniform draw among the primes by odd numbers drawn until one is prime
// q-lift.36 design-checked -- the lift takes a crate-internal list of primes that come first, and reports what it did with each prime, not unlucky primes met by drawn primes alone (not measured)
/// Where the lift's primes come from: the forced primes first, in order,
/// then draws.
pub(crate) struct Primes {
    rng: Xoshiro256PlusPlus,
    /// The forced primes not yet taken, the next one last.
    forced: Vec<u64>,
    /// Every prime taken.
    used: BTreeSet<u64>,
}

impl Primes {
    /// Draws from `Xoshiro256PlusPlus` seeded by `seed_from_u64(seed)`;
    /// `forced` are primes below 2^62, and those `next` takes below 2^31.
    pub(crate) fn new(seed: u64, mut forced: Vec<u64>) -> Primes {
        forced.reverse();
        Primes {
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
            forced,
            used: BTreeSet::new(),
        }
    }

    // q-lift.5 design-checked -- the primes lie below 2^31, in Gf31, not Gf64's primes past 2^31, 63 bits each (log 0015-1, 0036-1)
    // q-lift.8 design-checked -- the lift tests a candidate prime by gfp-large-primes.10's strong probable-prime test and builds its field without testing it again, not Gf31::new's trial division at each candidate and each run (log 0016-2)
    // q-zero-denominator.4 design-checked -- next draws until an unused prime turns up, with no bound, as only a prime that divides a nonzero denominator, of the text or at a verification of the lifted basis, is skipped, not an error, None, or a budget check once every prime of the range is used (not measured)
    // q-modulus-time.2 design-checked -- the learn run and the verification's run keep their primes from [2^30, 2^31), in Gf31Pair or Gf31, as their images are not combined, not every run of the lift at a prime from [2^61, 2^62) (log 0036-1)
    /// The next forced prime, else the least prime at or above a uniform
    /// draw from [2^30, 2^31), drawn again where there is none below 2^31
    /// or it was used before: the prime of a learn run and of a
    /// verification. A forced prime here lies below 2^31.
    pub(crate) fn next(&mut self) -> u64 {
        if let Some(p) = self.forced.pop() {
            debug_assert!(p < 1 << 31 && is_prime_64(p), "{p} is a prime below 2^31");
            self.used.insert(p);
            return p;
        }
        loop {
            // The top 30 of 64 bits, past 2^30. No even number past 2 is
            // prime.
            let draw = (1 << 30) | (self.rng.next_u64() >> 34);
            let mut n = draw | 1;
            while n < 1 << 31 && !is_prime_64(n) {
                n += 2;
            }
            if n < 1 << 31 && self.used.insert(n) {
                return n;
            }
        }
    }

    // q-modulus-time.1 tuned-checked -- every replay of the lift takes a prime from [2^61, 2^62), in Gf64, not every prime below 2^31, in Gf31 (q-lift.5) (log 0036-1)
    // q-modulus-time.4 tuned-checked -- the replays' primes lie below 2^62, a quarter of the word, not primes from [2^62, 2^63), one bit more each, with the correction per product (log 0036-1)
    /// The next forced prime, else the least prime at or above a uniform
    /// draw from [2^61, 2^62), drawn again where there is none below 2^62
    /// or it was used before: the prime of a replay. A forced prime here
    /// lies below 2^62.
    pub(crate) fn wide(&mut self) -> u64 {
        if let Some(p) = self.forced.pop() {
            debug_assert!(p < 1 << 62 && is_prime_64(p), "{p} is a prime below 2^62");
            self.used.insert(p);
            return p;
        }
        loop {
            // The top 61 of 64 bits, past 2^61.
            let draw = (1 << 61) | (self.rng.next_u64() >> 3);
            let mut n = draw | 1;
            while n < 1 << 62 && !is_prime_64(n) {
                n += 2;
            }
            if n < 1 << 62 && self.used.insert(n) {
                return n;
            }
        }
    }
}

/// What the lift did with each prime, in order of use (q-lift.36), and
/// counts of its work. A pair replay's second prime is in no list where the
/// lift never takes its image: its image goes unused, or its replay alone
/// never runs. A pair learn's second prime is in `unpaired` where the pair
/// fell back, in `skipped` or `verified` once the verification reaches it,
/// and in no list where the record is dropped before.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Report {
    /// The primes of the learn runs that made a record.
    pub(crate) learned: Vec<u64>,
    /// The primes whose replay was combined.
    pub(crate) combined: Vec<u64>,
    /// The primes whose replay did not fit.
    pub(crate) misfit: Vec<u64>,
    /// The primes skipped: a denominator of the input, or of the lifted
    /// basis at a verification, is 0 mod p.
    pub(crate) skipped: Vec<u64>,
    /// The verification primes, each with whether the lifted basis
    /// passed there.
    pub(crate) verified: Vec<(u64, bool)>,
    // q-learn-time.12 design-checked -- the report lists the pair learns that fell back, each (p, q), not the fallbacks counted in misfit or skipped (not measured)
    /// The pair learns that fell back to their first prime alone, each as
    /// (p, q): their lanes disagreed, or a denominator of the input is 0
    /// at p or at q.
    pub(crate) unpaired: Vec<(u64, u64)>,
    // q-reconstruct-time.11 design-checked -- the report counts every rational reconstruction the lift runs, so that the test code bounds the work exactly, not the test code timing the call (not measured)
    /// Every rational reconstruction the lift ran, one per coefficient
    /// tried, whatever it returned, by the scaled residue, by MQRR, or by
    /// Wang's reconstruction.
    pub(crate) reconstructed: u64,
    // q-rational-time.8 design-checked -- the report counts the coefficients tried that ran the Euclidean algorithm, and a test switch makes a lift run Wang's reconstruction on every coefficient, so that the test code compares the two lifts exactly, not the test code timing the call or counts frozen in it (not measured)
    /// The coefficients tried that ran the Euclidean algorithm: MQRR's first
    /// pass under `Reconstruct::Chain`, and Wang's reconstruction under
    /// `Reconstruct::Wang`.
    pub(crate) euclid: u64,
    // q-replay-time.12 design-checked -- Kept counts the replays that ran from a shape and the shapes taken, and the report carries the counts, not the test code timing the call (not measured)
    // q-later-runs-time.10 design-checked -- the report counts a pair replay once in shaped and in reshaped, which count runs, not a count per prime (not measured)
    /// The replays that ran from a kept shape (`Kept::used`), a pair
    /// replay once.
    pub(crate) shaped: u64,
    /// The replays that kept a shape (`Kept::taken`), a pair replay once.
    pub(crate) reshaped: u64,
    // q-crt-time.9 design-checked -- the report counts the images the lift appends, one per open coefficient and prime, not the test code timing the call (not measured)
    /// Every image appended: one per open coefficient and prime.
    pub(crate) steps: u64,
    // q-combine-eight-threads.4 design-checked -- the report counts the absorbs that deferred their attempt, and the combine line names deferred=<0|1> where the call may use more than one thread, so that the test code sees a call defer and a reader of the call report tells a deferred attempt from one that reconstructed nothing, not no figure nor a line of its own per deferral (not measured)
    /// The absorbs that deferred their attempt, the call's thread behind
    /// its replays (`Jobs::behind`).
    pub(crate) deferred: u64,
}

// q-rational-time.8 design-checked -- the report counts the coefficients tried that ran the Euclidean algorithm, and a test switch makes a lift run Wang's reconstruction on every coefficient, so that the test code compares the two lifts exactly, not the test code timing the call or counts frozen in it (not measured)
/// How an attempt reconstructs a coefficient. The test code compares the
/// lift over the chain with the lift of `Wang::reconstruct` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reconstruct {
    /// The scaled residue over the part's chain denominator, or over that
    /// of the element before the element's group at a part's first
    /// coefficient at every other attempt, and MQRR where it is not small.
    Chain,
    /// `Wang::reconstruct` on every coefficient.
    #[cfg(test)]
    Wang,
}

// q-later-runs-time.9 design-checked -- the lift takes how its replays run, in pairs or one prime at a time, as a crate-internal parameter beside Reconstruct, the call running pairs and the test code comparing the two lifts, not the test code timing the call or counts frozen in it (not measured)
/// How the lift runs a replay that tracks no cofactors, of a record FGLM
/// did not change: two primes at once, or one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Replays {
    /// Two primes of [2^61, 2^62) at once, in `Gf64Pair`.
    Pairs,
    /// One prime at a time.
    #[cfg(test)]
    Alone,
}

// q-learn-time.11 design-checked -- the lift takes how it learns as a crate-internal parameter beside Replays, the call learning in pairs and the test code of earlier items, through lift_text and lift_text_with, alone, not the forced primes of the earlier test code reordered for the pair (not measured)
/// How the lift learns its record: over two primes at once, the second
/// the verification's, or at one prime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Learns {
    /// The learn prime and the verification's prime of [2^30, 2^31) at
    /// once, in `Gf31Pair`.
    Pairs,
    /// One prime, and the verification's run at a fresh prime.
    #[cfg(test)]
    Alone,
}

#[cfg(test)]
thread_local! {
    /// The replay primes whose images the lifts on this thread take with leading monomials
    /// other than the replay's: a replay that fits its record and still leads otherwise is not
    /// known to occur, so this is what runs the lift's way past one.
    pub(crate) static LEADS_SKEWED: std::cell::RefCell<Vec<u64>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// The replay primes whose images the lifts on this thread take with a derivation of other
    /// multipliers than the replay's, which is not known to occur either.
    pub(crate) static DERIVATION_SKEWED: std::cell::RefCell<Vec<u64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Skews `leads` where one of `primes` is in `LEADS_SKEWED`, and `derivation` where one is in
/// `DERIVATION_SKEWED`.
#[cfg(test)]
fn skew(primes: &[u64], leads: &mut Vec<u32>, derivation: Option<&mut DerivationImage>) {
    let listed = |s: &Vec<u64>| primes.iter().any(|p| s.contains(p));
    if LEADS_SKEWED.with_borrow(listed) {
        leads.push(u32::MAX);
    }
    if DERIVATION_SKEWED.with_borrow(listed)
        && let Some(derivation) = derivation
    {
        derivation.exponents.push(u32::MAX);
    }
}

/// What the lift takes next at its replays' primes.
enum Next {
    /// The second prime of a pair that did not fit, whose text has a
    /// denominator 0 at either prime, or whose primes are not both of
    /// [2^61, 2^62): it replays alone.
    Alone(u64),
    /// The second prime of a pair image the lift merged and absorbed at its
    /// first: per element, its coefficients there, aligned with its part's
    /// terms, none for an element kept before.
    Second(u64, Vec<Vec<u64>>),
    /// The second prime of a pair image that is a misfit at its first, its
    /// leading monomials not the learn run's or its derivation not the
    /// record's: a misfit there too, for the same reason.
    Misfit(u64, &'static str),
}

/// What a turn of the lift's loop absorbs at its prime.
enum Absorb {
    /// A replay's image at the prime alone.
    Image(Image),
    /// A pair image, absorbed at its first prime; its second, q, waits.
    First(PairImage, u64),
    /// A pair's coefficients at its second prime (`Next::Second`).
    Second(Vec<Vec<u64>>),
}

impl Absorb {
    /// The image's elements, and the parts of each: the basis polynomial,
    /// and a cofactor per generator where the replay tracked them. A pair
    /// replay tracks none.
    fn shape(&self) -> (usize, usize) {
        match self {
            Absorb::Image(image) => (
                image.basis.len(),
                1 + image.cofactors.first().map_or(0, Vec::len),
            ),
            Absorb::First(image, _) => (image.first.len(), 1),
            Absorb::Second(coefs) => (coefs.len(), 1),
        }
    }
}

/// The record the replays replay, which the record's workers share
/// (`Jobs`), and what its learn run returned.
struct Learned {
    record: Arc<Record>,
    /// The leading monomials of its basis, n exponents each.
    leads: Vec<u32>,
    stats: Stats,
}

impl Learned {
    fn new(record: Record, image: Image) -> Learned {
        Learned {
            record: Arc::new(record),
            leads: image.leads,
            stats: image.stats,
        }
    }
}

// lift-misfit-loop.4 design-checked -- DROPS is 4: the tuning set's calls over Q dropped no record (log 0069-1, _Step 3_), so four drops at random primes are improbable, not 2 or 3, the error sooner under a defect, nor 8 or more (log 0069-1)
/// The records a call's lift drops before it returns `Error::Drops`.
const DROPS: u32 = 4;

/// The misfits in a row that drop a record (q-lift.20).
const MISFITS: u32 = 2;

/// Why the lift dropped a record, as the call report's `drop` line names
/// it.
#[derive(Clone, Copy)]
enum Why {
    /// Two misfits in a row (q-lift.20).
    Misfits,
    /// A verification whose leading monomials differ (q-later-runs-time.8).
    Leads,
    /// A verification at which an element differs (result-time.16).
    Verification,
}

impl Why {
    /// The word of the `drop` line.
    fn name(self) -> &'static str {
        match self {
            Why::Misfits => "misfits",
            Why::Leads => "leads",
            Why::Verification => "verification",
        }
    }
}

// lift-misfit-loop.2 design-checked -- every drop counts, after two misfits in a row and at a verification whose leading monomials or an element differ, and a skip at a denominator or a pair learn that falls back drops nothing, not the drops at misfits alone nor every learn run (not measured)
// lift-misfit-loop.3 design-checked -- the count is the call's and never resets, not the drops in a row of records that combined no image, nor a count reset where a replay's image is combined (not measured)
/// The records the lift dropped in the call, by why.
#[derive(Default)]
struct Drops {
    misfits: u32,
    leads: u32,
    verification: u32,
}

impl Drops {
    /// One drop more for `why`: `Error::Drops` where the drops reach
    /// `DROPS`.
    fn count(&mut self, why: Why) -> Result<(), Error> {
        let Drops {
            misfits,
            leads,
            verification,
        } = self;
        debug_assert!(
            *misfits + *leads + *verification < DROPS,
            "the call returned at the drop that reached DROPS"
        );
        match why {
            Why::Misfits => *misfits += 1,
            Why::Leads => *leads += 1,
            Why::Verification => *verification += 1,
        }
        if *misfits + *leads + *verification < DROPS {
            return Ok(());
        }
        Err(Error::Drops {
            misfits: *misfits,
            leads: *leads,
            verification: *verification,
        })
    }
}

/// What every replay of the lift reads beside its record: the instance, the
/// replays' parameters, the call's order, and the header.
#[derive(Clone, Copy)]
struct Instance<'a, 't> {
    params: &'a Params,
    named: &'a MonomialOrder,
    header: &'a Header<'t>,
}

// q-replays-threads.13 design-checked -- a job is a replay as the loop draws it, a pair or one prime, so that the replays with cofactors and those of a record FGLM changed run on the workers too, not the pair replays alone on the workers (not measured)
/// The primes of a job, as the lift's loop draws them.
#[derive(Clone, Copy)]
enum Work {
    /// Two primes at once, in `Gf64Pair`, where both lie in [2^61, 2^62).
    Pair(u64, u64),
    /// One prime.
    Alone(u64),
}

/// What a job returned.
enum Replayed {
    /// The replay at a pair's two primes, None where they are not both of
    /// [2^61, 2^62) and the job replayed nothing.
    Pair(u64, u64, Option<Result<Imaged, Error>>),
    /// The replay at one prime.
    Alone(u64, Result<Imaged, Error>),
    /// A worker's full check before the replay stopped the job.
    Stopped(Stop),
}

/// The replay of `work`, as `replay_at` or `replay_pair_at` runs it, from
/// the shape in `kept` or keeping one there.
fn replay_job<T: Trace>(
    work: Work,
    on: Instance<'_, '_>,
    record: &Record,
    budget: &mut Budget,
    trace: &mut T,
    kept: &mut Kept,
) -> Replayed {
    match work {
        Work::Pair(p, q) => {
            // q-later-runs-time.3 design-checked -- the pair's primes both lie in [2^61, 2^62), each lane computing as Gf64 below 2^62, not pairs of any two primes with each lane in the row operation of its range or in Gf31 (not measured)
            let wide = |r: u64| (1 << 61..1 << 62).contains(&r);
            let both =
                (wide(p) && wide(q)).then(|| replay_pair_at(p, q, on, record, budget, trace, kept));
            Replayed::Pair(p, q, both)
        }
        Work::Alone(p) => Replayed::Alone(p, replay_at(p, on, record, budget, trace, kept)),
    }
}

/// A job a worker runs: its primes, and the budget it runs on
/// (`Budget::job`).
struct Job {
    work: Work,
    budget: Budget,
}

/// What a worker sends back of a job: what it returned, its report where
/// the call's report is on, what it added to the worker's counts of the
/// replays from a shape and of the shapes taken (`Kept`), and in the test
/// profile the sites of its full checks.
struct Done {
    replayed: Replayed,
    report: Option<call_report::Report>,
    shapes: (u64, u64),
    #[cfg(test)]
    sites: Vec<Site>,
}

/// One worker of a record's jobs: the sender of its jobs, the receiver of
/// what they returned, its thread, and the result of its next job where
/// the call's thread received it before the job's take.
struct Worker<'scope> {
    jobs: Sender<Job>,
    done: Receiver<Done>,
    thread: Option<ScopedJoinHandle<'scope, ()>>,
    // q-combine-eight-threads.2 design-checked -- the call's thread is behind its replays where the next job it takes is a worker's whose result has come back, read by one receive that does not wait and held by the worker for the job's take, and never where the next job's number is a multiple of T, so that it attempts at least once in T jobs, not behind only where every job of the window has returned or where two or more have, nor by the time it waited at its last take (not measured)
    /// The result of the worker's next job, received by `Jobs::behind`
    /// before the job's take.
    early: Option<Done>,
}

impl Worker<'_> {
    // q-replays-threads.10 design-checked -- a panic of a worker's replay ends the worker and closes its channels, and the call's thread, where it takes the worker's job or sends it one, joins the worker and resumes its panic, and a panic no take meets makes the scope panic at its end, not the panic caught on the worker and sent as the job's result, which a job abandoned drops unread (not measured)
    /// Resumes on the call's thread the panic that ended the worker, whose
    /// channels closed.
    #[allow(
        clippy::unreachable,
        reason = "a worker returns where its record's jobs end alone (`Jobs`'s drop), and the call's thread resumes it once, as it diverges"
    )]
    fn resume(&mut self) -> ! {
        match self.thread.take().map(ScopedJoinHandle::join) {
            Some(Err(payload)) => panic::resume_unwind(payload),
            Some(Ok(())) | None => unreachable!("a worker of a live record ended in a panic"),
        }
    }
}

// q-combine-beside-replays.2 tuned-checked -- the workers alone run a record's jobs after its first from WORKERS_REPLAY, 6, threads on, not from 4, 5, 7, or 8 threads on nor on every count from 2 on (log 0248-1, 0248-2)
/// The threads of a call from which a record's jobs after its first run on
/// the workers alone (`Jobs::thread_of`), and the lift keeps more jobs
/// issued the more it has taken (`issued`).
pub(crate) const WORKERS_REPLAY: usize = 6;

// q-combine-beside-replays.4 design-checked -- the window holds at most the call's own job and AHEAD, 4, jobs a worker, as the results that wait for their take are images the call holds, not a window bounded by the share of the jobs taken alone nor 2 jobs a worker (log 0229-2, 0248-1, 0248-2)
/// The most jobs a worker that the lift keeps issued and not taken
/// (`issued`).
const AHEAD: usize = 4;

// q-combine-beside-replays.3 design-checked -- from WORKERS_REPLAY threads on the lift keeps T jobs issued and not taken, or 15 % of the jobs taken where that is more, the cap of demin-2024 §4.3's batches of images, not T jobs throughout, nor 1 + 4(T − 1) or 1 + 2(T − 1) jobs from a record's first job (log 0248-1, 0248-2)
/// The share of the jobs taken that the lift keeps issued and not taken, a
/// numerator and its denominator: 15 % (`issued`).
const ISSUED_SHARE: (usize, usize) = (3, 20);

/// The jobs the lift on `threads` threads keeps issued and not taken once
/// it has taken `taken` jobs of its record. Below `WORKERS_REPLAY` threads
/// that is a job a thread (q-replays-threads.3 and .4). From it on it is a
/// job a thread too, so that a record's first issue gives every thread a
/// job, or `ISSUED_SHARE` of the jobs taken where that is more, and at most
/// the call's own job and `AHEAD` jobs a worker. It never falls as `taken`
/// grows, so the window never holds more jobs than `Jobs::issue` may keep.
pub(crate) fn issued(threads: usize, taken: usize) -> usize {
    debug_assert!(threads > 0, "the call's thread is one of the threads");
    if threads < WORKERS_REPLAY {
        return threads;
    }
    let (share, of) = ISSUED_SHARE;
    (taken.saturating_mul(share) / of).clamp(threads, 1 + AHEAD * (threads - 1))
}

// q-replays-threads.1 cited-checked: idrees-2011 §2, Remark 2.3 -- the standard bases G_p are computed in parallel; parisse-2019 §2, independently -- several primes computed in parallel give the best speed-up, and 1-prime parallelism is not as efficient; demin-2024 §4.5, independently -- over the rationals the multi-modular runs are parallelized, and the linear algebra is not
/// The jobs of a record's replays. A job is a replay of the record at a
/// prime or at a pair, numbered from 0 in the order the lift draws its
/// primes. Thread 0 is the call's, which runs its jobs as it takes them,
/// each beside the workers on one thread as a worker runs its own
/// (`Budget::alone`), and threads 1 to T − 1 are workers. Below
/// `WORKERS_REPLAY` threads job j runs on thread j mod T, and from it on a
/// record's job 0 runs on the call's thread and every later job on a
/// worker (`thread_of`). The lift takes every job's result in the order of
/// the jobs. Dropped, the jobs abandon the jobs in flight, and the workers
/// end once theirs have.
struct Jobs<'scope> {
    workers: Vec<Worker<'scope>>,
    /// The record's abandon flag, which every worker's job reads at its full
    /// checks (`Budget::job`).
    abandon: Cancel,
    /// The primes of the jobs issued and not taken, job `taken` first.
    window: VecDeque<Work>,
    /// The jobs taken.
    taken: usize,
}

impl<'scope> Jobs<'scope> {
    // q-replays-threads.15 cited-checked: martani-2012 §Using a thread pool -- threads created at the beginning of the computation keep waiting for tasks, which avoids the overhead of thread creation and destruction
    /// The jobs of `record` on `threads` threads, the call's among them:
    /// `threads` − 1 workers spawned in `scope`, each with a channel of its
    /// own. `Error::Threads` where the system refuses one.
    fn spawn<'env, 't: 'env>(
        scope: &'scope Scope<'scope, 'env>,
        threads: usize,
        on: Instance<'env, 't>,
        record: &Arc<Record>,
    ) -> Result<Jobs<'scope>, Error> {
        debug_assert!(threads > 0, "the call's thread runs jobs");
        // q-replays-threads.17 design-checked -- a worker watches its requests for the call's report on the sink the call's thread watches for, so that a worker's large or refused request is a line of the report too, not a worker whose requests no report hears (not measured)
        let watched = blocks::watched();
        let workers = (1..threads)
            .map(|_| {
                let (jobs, received) = mpsc::channel();
                let (sent, done) = mpsc::channel();
                let (record, watched) = (Arc::clone(record), watched.clone());
                #[cfg(test)]
                let panics = WORKER_PANICS.get();
                let thread = spawn_scoped(scope, move || {
                    #[cfg(test)]
                    WORKER_PANICS.set(panics);
                    work(&received, &sent, on, &record, watched);
                })
                .map_err(|_| Error::Threads)?;
                Ok(Worker {
                    jobs,
                    done,
                    thread: Some(thread),
                    early: None,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Jobs {
            workers,
            abandon: Cancel::new(),
            window: VecDeque::with_capacity(threads),
            taken: 0,
        })
    }

    // q-replays-threads.2 practice-checked: static round-robin (cyclic) scheduling -- below WORKERS_REPLAY threads job j runs on thread j mod T, thread 0 the call's, which runs its jobs at their turn, so that T replays run at once on T threads and a worker's shape is taken by its first job whatever the schedule, not T − 1 workers beside a call's thread that only takes, T workers beside it, nor jobs from a queue any worker takes, and from WORKERS_REPLAY threads on q-combine-beside-replays.1 holds (log 0184-1)
    // q-combine-beside-replays.1 practice-checked: the master–worker scheme -- from WORKERS_REPLAY threads on a record's job 0 runs on the call's thread and job j from 1 on on worker (j − 1) mod (T − 1), so that no replay of the call's thread holds the images that come back while it runs, not job j on thread j mod T on every thread count
    // q-combine-beside-replays.6 design-checked -- a record's job 0 stays on the call's thread, so that a lift that ends within its first T jobs runs as it does below WORKERS_REPLAY threads, not every job on a worker and a call's thread that replays nothing (log 0248-1, 0248-2)
    // q-combine-beside-replays.7 practice-checked: static scheduling -- each job keeps the thread its number gives it, and each worker its channel, so that a worker's first replay and the report's lines are the same under every schedule, not one queue the workers take from as they come free with the call's thread running the earliest job not begun where the job it takes next has not come back (log 0200-1, 0248-1, 0248-2)
    // q-combine-beside-replays.8 design-checked -- the workers run every job from a record's job 1 on, not the threads of q-replays-threads.2 until the call's thread, at the take of a job of its own, finds the next worker's result come back (log 0248-1, 0248-2)
    /// The thread job `job` of the record runs on, 0 the call's: below
    /// `WORKERS_REPLAY` threads `job` mod T, and from it on the call's for
    /// job 0 and a worker's for every later job, thread
    /// 1 + (`job` − 1) mod (T − 1).
    fn thread_of(&self, job: usize) -> usize {
        let threads = self.workers.len() + 1;
        if threads < WORKERS_REPLAY {
            job % threads
        } else {
            job.checked_sub(1)
                .map_or(0, |later| 1 + later % (threads - 1))
        }
    }

    // q-replays-threads.3 design-checked -- the lift keeps the jobs of its window issued (`issued`), below WORKERS_REPLAY threads the jobs [taken, taken + T) and from it on those of q-combine-beside-replays.3, issued at the top of a turn that takes a job, after its budget's check, their primes drawn then, so that the draws depend on the takes alone and on one thread stand where they stood, not a batch of T jobs drawn and waited for whole, nor jobs issued as workers come free (log 0184-1)
    // q-replays-threads.4 design-checked -- below WORKERS_REPLAY threads the window is T jobs from a record's first job, not batches of at most 15% of the images so far (demin-2024 §4.3) nor a first window of one job, and from WORKERS_REPLAY threads on q-combine-beside-replays.3 holds (log 0184-1)
    /// Issues every job of the window not issued yet, the jobs from `taken`
    /// on that the lift keeps issued (`issued`), its primes drawn from
    /// `primes`, two where `pairs`, else one. A worker's job goes to it with
    /// a budget made from `budget` (`Budget::job`), behind the worker's jobs
    /// issued before it.
    fn issue(&mut self, primes: &mut Primes, pairs: bool, budget: &Budget) {
        let window = issued(self.workers.len() + 1, self.taken);
        while self.window.len() < window {
            let work = if pairs {
                Work::Pair(primes.wide(), primes.wide())
            } else {
                Work::Alone(primes.wide())
            };
            let thread = self.thread_of(self.taken + self.window.len());
            if let Some(w) = thread.checked_sub(1) {
                let job = Job {
                    work,
                    budget: budget.job(&self.abandon),
                };
                let worker = &mut self.workers[w];
                if worker.jobs.send(job).is_err() {
                    worker.resume();
                }
            }
            self.window.push_back(work);
        }
    }

    // q-replays-threads.9 design-checked -- the lift takes every job's result at the job's turn, its image, misfit, skip, stop, or error, as the loop takes a replay's on one thread, so that every image, skip, misfit, and drop comes at the same prime in the same order whatever the schedule, not each image absorbed as it arrives (not measured)
    /// Takes job `taken`, which `issue` issued. The call's own job runs here
    /// on `budget`, `trace`, and `kept` (`replay_job`). Where the jobs have
    /// a worker, `budget` counts one thread while it runs (`Budget::alone`),
    /// and in the test profile the job counts in `CALL_JOBS` and
    /// `JOB_SPREAD`. A worker's comes from the worker once it has returned,
    /// or as `behind` received it: its report's lines are appended to the
    /// call's (`Budget::append`), its counts of shapes are added to `kept`'s,
    /// and in the test profile its sites to this thread's
    /// (`extend_checked`). A worker's panic resumes here.
    #[allow(
        clippy::expect_used,
        reason = "the turn that takes a job issues the window first, which holds the job taken"
    )]
    fn take<T: Trace>(
        &mut self,
        on: Instance<'_, '_>,
        record: &Record,
        budget: &mut Budget,
        trace: &mut T,
        kept: &mut Kept,
    ) -> Replayed {
        let thread = self.thread_of(self.taken);
        let work = self
            .window
            .pop_front()
            .expect("the window holds the job taken");
        self.taken += 1;
        let Some(w) = thread.checked_sub(1) else {
            if self.workers.is_empty() {
                return replay_job(work, on, record, budget, trace, kept);
            }
            #[cfg(test)]
            let spread = SPREAD.get();
            // symbolic-rest-threads.2 cited-checked: martani-2012 §3.8.2 -- inner loops run by several threads inside an outer parallel loop did not bring more efficiency, with OpenMP's nested parallelism or a thread pool, whose threads endured a context switch each time they could not reach its queue; demin-2024 §4.5 -- over the rationals the multi-modular runs are parallelized and the linear algebra is not
            let replayed = budget.alone(|budget| replay_job(work, on, record, budget, trace, kept));
            #[cfg(test)]
            {
                CALL_JOBS.set(CALL_JOBS.get() + 1);
                JOB_SPREAD.set(JOB_SPREAD.get() + (SPREAD.get() - spread));
            }
            return replayed;
        };
        let worker = &mut self.workers[w];
        // q-combine-eight-threads.2 design-checked -- the call's thread is behind its replays where the next job it takes is a worker's whose result has come back, read by one receive that does not wait and held by the worker for the job's take, and never where the next job's number is a multiple of T, so that it attempts at least once in T jobs, not behind only where every job of the window has returned or where two or more have, nor by the time it waited at its last take (not measured)
        let done = match worker.early.take() {
            Some(done) => done,
            None => worker.done.recv().unwrap_or_else(|_| worker.resume()),
        };
        if let Some(report) = done.report {
            budget.append(report);
        }
        kept.used += done.shapes.0;
        kept.taken += done.shapes.1;
        #[cfg(test)]
        extend_checked(done.sites);
        done.replayed
    }

    // q-combine-eight-threads.2 design-checked -- the call's thread is behind its replays where the next job it takes is a worker's whose result has come back, read by one receive that does not wait and held by the worker for the job's take, and never where the next job's number is a multiple of T, so that it attempts at least once in T jobs, not behind only where every job of the window has returned or where two or more have, nor by the time it waited at its last take (not measured)
    /// Whether the call's thread is behind its replays: the next job it
    /// takes, job `taken`, is a worker's, and the worker has sent its
    /// result, which a receive that does not wait takes and the worker holds
    /// for the job's take. Never where the next job's number is a multiple
    /// of T, which below `WORKERS_REPLAY` threads are the call's own jobs,
    /// nor where the jobs have no worker. In the test profile
    /// `BEHIND_FORCED` says how it reads. A worker's panic resumes here.
    fn behind(&mut self) -> bool {
        // q-combine-beside-replays.5 design-checked -- the call's thread is never behind at a job whose number is a multiple of T, so that from WORKERS_REPLAY threads on, where no job after a record's first is the call's own, an attempt still follows at least once in T jobs and the lift ends, not behind wherever the next job's worker has sent its result (log 0229-2, 0248-1, 0248-2)
        if self.taken.is_multiple_of(self.workers.len() + 1) {
            return false;
        }
        let Some(w) = self.thread_of(self.taken).checked_sub(1) else {
            return false;
        };
        debug_assert!(!self.window.is_empty(), "the window holds the next job");
        #[cfg(test)]
        match BEHIND_FORCED.get() {
            Behind::Never => return false,
            Behind::Worker => return true,
            Behind::Ready => {}
        }
        let worker = &mut self.workers[w];
        if worker.early.is_some() {
            return true;
        }
        match worker.done.try_recv() {
            Ok(done) => {
                worker.early = Some(done);
                true
            }
            Err(TryRecvError::Empty) => false,
            Err(TryRecvError::Disconnected) => worker.resume(),
        }
    }
}

impl Drop for Jobs<'_> {
    // q-replays-threads.8 practice-checked: cooperative cancellation -- the jobs in flight where the lift drops the record, completes it, or returns are abandoned by the record's flag, which each job's full checks read, and their results are dropped unread, not the jobs run to their end nor the workers joined before the verification and the text (log 0184-1)
    fn drop(&mut self) {
        self.abandon.set();
    }
}

// q-replays-threads.5 design-checked -- each worker keeps a shape of its own, taken by its first replay of the record, not one shape shared by every worker, whose replays write its table (log 0184-1)
/// A worker's loop over the jobs of `record` it receives: each runs on its
/// budget from the worker's shape (`replay_job`), and what it returned is
/// sent back, until its record's jobs end (`Jobs`'s drop). Where the call's
/// thread watches its requests for the call report, `watched`, the
/// worker's are watched for it too (`blocks::watch`).
fn work(
    jobs: &Receiver<Job>,
    done: &Sender<Done>,
    on: Instance<'_, '_>,
    record: &Record,
    watched: Option<blocks::Watched>,
) {
    let _watch = watched.map(blocks::watch);
    let mut kept = Kept::default();
    while let Ok(Job { work, mut budget }) = jobs.recv() {
        #[cfg(test)]
        assert!(!WORKER_PANICS.get(), "a worker's replay panics");
        let before = (kept.used, kept.taken);
        // q-replay-time.8 design-checked -- the full check before each prime gives the shape back where the allocator's count passes the ceiling, and the next replay builds it again (not measured)
        let replayed = match budget.check(|| kept.clear(), Site::Prime) {
            Ok(()) => replay_job(work, on, record, &mut budget, &mut NoTrace, &mut kept),
            Err(why) => Replayed::Stopped(why),
        };
        let sent = done.send(Done {
            replayed,
            report: budget.take_report(),
            shapes: (kept.used - before.0, kept.taken - before.1),
            #[cfg(test)]
            sites: take_checked(),
        });
        // The call's thread dropped the record's jobs, and their receiver.
        if sent.is_err() {
            return;
        }
    }
}

/// The outcome of a call over Q: the lift of the instance `text`. `named`
/// and `header` are the call's, read; every prime's run takes `budget` and
/// tells `trace` its matrices. `primes` gives the primes, and `report`
/// hears what the lift did with each. An attempt reconstructs as `how`
/// says, a replay that tracks no cofactors, of a record FGLM did not
/// change, runs as `replays` says, and a learn run as `learns` says. A
/// replay runs from the shape the record's last full replay kept, until the
/// record is dropped or the verification runs. The replays of a record run
/// as jobs on the threads the call may use (`Budget::threads`) at once,
/// the call's own among them, where
/// the trace does not listen (`Jobs`), and on the call's thread alone where
/// it does; every worker replays from a shape of its own. The call report
/// gets the `lift` line first, and after each prime's run what became of
/// the prime, save a pair's second prime whose image it never takes.
/// `Error::Threads` where the system refuses a worker.
#[allow(
    clippy::too_many_arguments,
    reason = "the instance, its parameters, order, and header, the budget, trace, primes, and report the lift borrows, and its choices of the reconstruction, the replays, and the learn runs, none of which belongs with another"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the loop over the primes in one piece, until a split of it is measured"
)]
pub(crate) fn lift<T: Trace>(
    params: &Params,
    named: &MonomialOrder,
    header: &Header,
    budget: &mut Budget,
    trace: &mut T,
    primes: &mut Primes,
    how: Reconstruct,
    replays: Replays,
    learns: Learns,
    report: &mut Report,
) -> Result<Ended, Error> {
    let n = header.variables;
    // The checker reads the instance as terms, made once for the call.
    let checked = match checker_instance(header, params, false, budget) {
        Ok(checked) => checked,
        Err(Unread::Error(error)) => return Err(error),
        Err(Unread::Stop(why)) => return Ok(stopped(why, Stats::default())),
    };
    let lifts_derivation = lifts_derivation(params);
    let with_cofactors = lifts_cofactors(params) || lifts_derivation;
    // q-lift.12 design-checked -- the learn runs track no cofactors, and the replays track them where the call asks for cofactors or the checker, not learn runs with cofactors (log 0014-3, 0016-1)
    // q-lift.28 design-checked -- every prime's run takes the call's seed, not a seed per prime from the lift's generator (not measured)
    // input-redundancy-time.8 design-checked -- the echelon is a parameter of the call, on by default, that a run follows where it tracks no cofactors, a replay as its record says, and the lift turns off for all its runs where the call asks for cofactors or the checker, not each run deciding by its own cofactor tracking (log 0068-1)
    let echelon = params.options.echelon && !with_cofactors;
    let learn = Params {
        options: Options {
            cofactors: false,
            derivation: false,
            checker: None,
            echelon,
            ..params.options.clone()
        },
        ..params.clone()
    };
    let replay = Params {
        options: Options {
            cofactors: lifts_cofactors(params),
            derivation: lifts_derivation,
            checker: None,
            echelon,
            ..params.options.clone()
        },
        ..params.clone()
    };
    let instance = Instance {
        params: &replay,
        named,
        header,
    };
    // q-replays-threads.11 design-checked -- the replays run on the call's thread alone where the trace listens, as it hears every matrix of every run in turn (q-lift.31), not workers wherever the call allows more than one thread (not measured)
    let threads = if T::LISTENS {
        1
    } else {
        budget.threads().get()
    };
    let mut learned: Option<Learned> = None;
    // The pair learn's image at its second prime, with that prime, until
    // the verification takes it.
    let mut second: Option<(u64, Image)> = None;
    // q-teardown-stop-latency.4 design-checked -- the lifting's drop spends no units and makes no check, not a unit a numerator at a site of its own, as it frees a few blocks a part and a stop inside it would free the rest all the same (not measured)
    // q-teardown-stop-latency.5 design-checked -- the lifting stays until the lift returns, not an element's numerators freed as its texts are written (not measured)
    // q-teardown-stop-latency.6 design-checked -- the lifting is freed on the call's thread before the lift returns, not by a thread that frees it after the call has returned (not measured)
    let mut lifting: Option<Lifting> = None;
    // The derivation the replays of the record lifted, dropped with the
    // lifting.
    let mut derivation: Option<Lifted> = None;
    let mut misfits = 0;
    // q-replay-time.8 design-checked -- the lift keeps one shape, with its record, dropped where the record is dropped or replaced and given back by the full check before each prime where the allocator's count passes the ceiling, not a shape kept past its record or held through a memory stop (not measured)
    let mut kept = Kept::default();
    // q-later-runs-time.5 design-checked -- the second prime's image of a pair waits and is taken at the next turn of the loop, after the budget's check, as a replay's image is, and a record dropped drops it, not both images taken at once before the test of completion (log 0039-1)
    let mut pending: VecDeque<Next> = VecDeque::new();
    // q-later-runs-time.6 design-checked -- a replay that tracks cofactors, and the replay of a record FGLM changed, run one prime at a time, not pairs there too with the cofactor tracking's rows and images per lane and FGLM's matrices over the pair (not measured)
    // derivation.17 design-checked -- a replay that records the derivation and composes no cofactors runs in pairs, each step's coefficients at both primes in one run, not alone as one that composes cofactors (not measured)
    let pairs = match replays {
        Replays::Pairs => !lifts_cofactors(params),
        #[cfg(test)]
        Replays::Alone => false,
    };
    let learn_pairs = match learns {
        Learns::Pairs => true,
        #[cfg(test)]
        Learns::Alone => false,
    };
    let runs = |two: bool| if two { "pairs" } else { "alone" };
    // call-report.24 design-checked -- the lift line's replays names how the lift runs the replays of a record FGLM did not change, in pairs where the call's parameter asks for pairs and no cofactors are tracked, not the parameter as passed (not measured)
    line(
        budget,
        "lift",
        format_args!(
            " learns={learns} replays={replays} track={track}",
            learns = runs(learn_pairs),
            replays = runs(pairs),
            track = on(with_cofactors)
        ),
    );
    // lift-misfit-loop.1 design-checked -- the lift counts the records it drops in the call, and the drop that brings the count to DROPS returns Error::Drops after its entries in the report and its drop line, not the budget bounding the learn runs alone (q-lift.26, withdrawn) (log 0068-1)
    let mut drops = Drops::default();
    thread::scope(|scope| {
        // The jobs of the record's replays, from its first job until the
        // record is dropped or complete.
        let mut jobs: Option<Jobs<'_>> = None;
        'turns: loop {
            // q-lift.33 design-checked -- the budget is checked in full before each prime, and the work on the images between two primes ticks it (q-lift.42), not a check between primes alone (not measured)
            // q-replay-time.8 design-checked -- the full check before each prime gives the shape back where the allocator's count passes the ceiling, and the next replay builds it again (not measured)
            if let Err(why) = budget.check(|| kept.clear(), Site::Prime) {
                let stats = learned.as_ref().map_or(Stats::default(), |l| l.stats);
                return Ok(stopped(why, stats));
            }
            let Some(current) = &learned else {
                let p = primes.next();
                if learn_pairs {
                    // q-learn-time.9 design-checked -- the pair's second prime is the next prime of the lift's Primes, drawn right after the first, forced primes included, not a generator of its own for the verification's primes (not measured)
                    let q = primes.next();
                    // q-replay-reduction-time.6 design-checked -- the lift's learns cut their records, and grobx::learn returns its record whole, so that a replay of it checks every counted row, not every record cut
                    let mut recording = Recording::cutting();
                    // q-learn-time.1 cited-checked: graebe-1993 §4, via demin-2026 §4.2 -- a bimodular arithmetic adds almost nothing to the computing time of the single modular case and ends with high probability at two lucky primes; dekleine-2001 §1 and §3, independently, via demin-2026 §4.2 -- computing over Z_p1 × … × Z_pb amortizes the monomial cost over the arithmetic of the primes
                    // q-lift.31 design-checked -- a call over Q tells its trace every matrix of every run in turn, not the learn run's matrices alone (not measured)
                    let got = image_in(
                        Gf31Pair::primes(p, q),
                        &learn,
                        None,
                        named,
                        header,
                        budget,
                        trace,
                        &mut recording,
                        None,
                    );
                    match got {
                        // q-denominator-line.2 design-checked -- a read's NoInverse at the generator of the parse's NoInverse, the denominator 0 the parse stopped at, is the call's error, not a second read at a fresh prime whose NoInverse at the same generator would be; at any other generator the pair falls back (q-learn-time.6)
                        Err(Error::NoInverse { at })
                            if header.zero_denominator() == Some(at.index) =>
                        {
                            return Err(Error::NoInverse { at });
                        }
                        // q-learn-time.6 design-checked -- a pair learn that halts on a disagreement, or whose read meets a denominator 0 at p or q in a generator other than that of the text's first denominator 0, falls back to the learn run at p alone, and the verification's run at a fresh prime follows the lift, not both primes dropped and a new pair learned, nor the prime whose lane was 0 dropped and the learn run at the other (not measured)
                        Err(Error::Misfit { .. }) => {
                            report_unpaired(budget, report, (p, q), "disagree");
                        }
                        Err(Error::NoInverse { .. }) => {
                            report_unpaired(budget, report, (p, q), "denominator");
                        }
                        Err(e) => return Err(e),
                        Ok(Imaged::Stopped(outcome)) => return Ok(outcome),
                        Ok(Imaged::Lanes(images)) => {
                            #[allow(
                                clippy::expect_used,
                                reason = "`image_in` makes an image per lane, and `Gf31Pair` has two as the assert at the top checks"
                            )]
                            let [first, image]: [Image; 2] =
                                images.try_into().expect("an image per prime of the pair");
                            let record = recording.finish(named.clone());
                            let skipped = record.skipped();
                            learned = Some(Learned::new(record, first));
                            second = Some((q, image));
                            report_learn(
                                budget,
                                Lanes(p, Some(q)),
                                "recorded",
                                None,
                                Some(skipped),
                            );
                            report.learned.push(p);
                            misfits = 0;
                            continue;
                        }
                        #[allow(
                            clippy::unreachable,
                            reason = "`image_in` makes an image per lane for a learn run over `Gf31Pair`, of two lanes as the assert at the top checks"
                        )]
                        Ok(Imaged::Image(_) | Imaged::Pair(_)) => {
                            unreachable!("the pair learn at ({p}, {q}) made no image per lane")
                        }
                    }
                }
                // q-replay-reduction-time.6 design-checked -- the lift's learns cut their records, and grobx::learn returns its record whole, so that a replay of it checks every counted row, not every record cut
                let mut recording = Recording::cutting();
                // q-lift.4 cited-checked: berthomieu-2021 §4.3 and §4.5 -- learn from the first computation modulo p₀ with exact linear algebra, and apply the trace learnt from p₀ for the other primes; parisse-2013 §3, independently -- learning from the first prime discards for the next primes the s-polys that reduced to 0; traverso-1989 §The Gröbner trace modular algorithm, steps (2) and (7), via demin-2024 §4.4, independently -- the Gröbner basis modulo p₀ is computed with its trace, and the basis modulo every other prime using the trace
                // q-lift.31 design-checked -- a call over Q tells its trace every matrix of every run in turn, not the learn run's matrices alone (not measured)
                let got = image_in(
                    Gf31::prime(p),
                    &learn,
                    None,
                    named,
                    header,
                    budget,
                    trace,
                    &mut recording,
                    None,
                );
                match got {
                    // q-denominator-line.2 design-checked -- a read's NoInverse at the generator of the parse's NoInverse, the denominator 0 the parse stopped at, is the call's error, and one at any other generator skips the prime, not a second read at a fresh prime whose NoInverse at the same generator would be the call's error
                    // A replay and the verification read a text this read took
                    // whole, which holds no denominator 0, so they keep their skips.
                    Err(Error::NoInverse { at }) if header.zero_denominator() == Some(at.index) => {
                        return Err(Error::NoInverse { at });
                    }
                    // q-lift.21 cited-checked: boehm-2015 §3 -- a bad prime of type-1, where the reduction of the input is not defined, e.g. at the prime factors of a denominator, is detected and rejected from the beginning; idrees-2011 §1 -- I_p is written for a p that divides no denominator of the coefficients
                    Err(Error::NoInverse { .. }) => {
                        report_learn(budget, Lanes(p, None), "skipped", Some("denominator"), None);
                        report.skipped.push(p);
                    }
                    Err(e) => return Err(e),
                    Ok(Imaged::Stopped(outcome)) => return Ok(outcome),
                    Ok(Imaged::Image(image)) => {
                        let record = recording.finish(named.clone());
                        let skipped = record.skipped();
                        learned = Some(Learned::new(record, image));
                        report_learn(budget, Lanes(p, None), "recorded", None, Some(skipped));
                        report.learned.push(p);
                        misfits = 0;
                    }
                    #[allow(
                        clippy::unreachable,
                        reason = "`image_in` makes one image over `Gf31`, of one lane as the assert at the top checks"
                    )]
                    Ok(Imaged::Lanes(_) | Imaged::Pair(_)) => {
                        unreachable!("the learn run at {p} made more than one image")
                    }
                }
                continue;
            };
            // q-lift.4 cited-checked: berthomieu-2021 §4.3 and §4.5 -- learn from the first computation modulo p₀ with exact linear algebra, and apply the trace learnt from p₀ for the other primes
            // q-lift.31 design-checked -- a call over Q tells its trace every matrix of every run in turn, not the learn run's matrices alone (not measured)
            let record = &current.record;
            let alone = |p: u64, budget: &mut Budget, trace: &mut T, kept: &mut Kept| {
                replay_at(p, instance, record, budget, trace, kept)
            };
            // What the turn absorbs at p, or why p is a misfit: the replay did
            // not fit the record, its derivation is not the one the record's
            // replays lifted, or its leading monomials are not the learn
            // run's.
            let (p, image) = 'took: {
                let (p, got) = match pending.pop_front() {
                    // q-lift-rest-time.2 design-checked -- the lift merges a pair image once for both primes and appends the first prime's coefficients without an attempt, the attempt running at the second prime, from M·p, not an attempt at each prime of a pair (log 0088-1)
                    Some(Next::Second(q, coefs)) => break 'took (q, Ok(Absorb::Second(coefs))),
                    Some(Next::Misfit(q, why)) => break 'took (q, Err(why)),
                    Some(Next::Alone(p)) => (p, alone(p, budget, trace, &mut kept)),
                    None => {
                        let jobs = match jobs.take() {
                            Some(taken) => jobs.insert(taken),
                            None => jobs.insert(Jobs::spawn(scope, threads, instance, record)?),
                        };
                        jobs.issue(primes, pairs && !record.changed(), budget);
                        match jobs.take(instance, record, budget, trace, &mut kept) {
                            Replayed::Stopped(why) => return Ok(stopped(why, current.stats)),
                            Replayed::Alone(p, got) => (p, got),
                            Replayed::Pair(p, q, both) => 'pair: {
                                #[cfg(test)]
                                let mut both = both;
                                #[cfg(test)]
                                match &mut both {
                                    Some(Ok(Imaged::Pair(image))) => {
                                        skew(
                                            &[p, q],
                                            &mut image.leads,
                                            image.derivation.as_deref_mut(),
                                        );
                                    }
                                    Some(
                                        Ok(
                                            Imaged::Image(_)
                                            | Imaged::Lanes(_)
                                            | Imaged::Stopped(_),
                                        )
                                        | Err(_),
                                    )
                                    | None => {}
                                }
                                let why = match both {
                                    // A pair's derivation is that of both its primes.
                                    Some(Ok(Imaged::Pair(image)))
                                        if lifts_derivation
                                            && Lifted::misfits(
                                                derivation.as_ref(),
                                                image.derivation.as_deref(),
                                            ) =>
                                    {
                                        pending.push_back(Next::Misfit(q, "derivation"));
                                        break 'took (p, Err("derivation"));
                                    }
                                    Some(Ok(Imaged::Pair(image)))
                                        if image.leads == current.leads =>
                                    {
                                        break 'took (p, Ok(Absorb::First(image, q)));
                                    }
                                    // A pair's leading monomials are those of both its
                                    // primes.
                                    Some(Ok(Imaged::Pair(_))) => {
                                        pending.push_back(Next::Misfit(q, "leads"));
                                        break 'took (p, Err("leads"));
                                    }
                                    // q-later-runs-time.4 design-checked -- a pair fits only where every leading coefficient the replay inverts, of a pivot of the generators' echelon form or, where the record took none, of a nonzero generator, and every counted row's leading entry is a unit at both primes, and where it does not, or a denominator of the text is 0 at either prime, each prime replays alone, the second after the lift has taken the first's image, not the pair a misfit at both primes nor the lane that fits taken from the pair's run (not measured)
                                    None => "range",
                                    Some(Err(Error::Misfit { .. })) => "misfit",
                                    Some(Err(Error::NoInverse { .. })) => "denominator",
                                    Some(other) => break 'pair (p, other),
                                };
                                line(
                                    budget,
                                    "pair",
                                    format_args!(
                                        " primes={lanes} outcome=alone why={why}",
                                        lanes = Lanes(p, Some(q))
                                    ),
                                );
                                pending.push_back(Next::Alone(q));
                                // q-replays-threads.14 design-checked -- a pair that falls back replays its first prime on the call's thread at its take, and its second at the next turn, as on one thread, not the fallbacks as jobs of their own (not measured)
                                (p, alone(p, budget, trace, &mut kept))
                            }
                        }
                    }
                };
                #[cfg(test)]
                let mut got = got;
                #[cfg(test)]
                match &mut got {
                    Ok(Imaged::Image(image)) => {
                        skew(&[p], &mut image.leads, image.derivation.as_deref_mut());
                    }
                    Ok(Imaged::Lanes(_) | Imaged::Pair(_) | Imaged::Stopped(_)) | Err(_) => {}
                }
                let image = match got {
                    // q-lift.21 cited-checked: boehm-2015 §3 -- a bad prime of type-1, where the reduction of the input is not defined, e.g. at the prime factors of a denominator, is detected and rejected from the beginning
                    Err(Error::NoInverse { .. }) => {
                        line(budget, "skip", format_args!(" prime={p} why=denominator"));
                        report.skipped.push(p);
                        continue 'turns;
                    }
                    Err(Error::Misfit { .. }) => Err("record"),
                    Err(e) => return Err(e),
                    Ok(Imaged::Stopped(outcome)) => return Ok(outcome),
                    // derivation.14 design-checked -- a replay whose derivation has other steps, sources, multipliers, or written steps of the basis's elements than the record's first replay's is a misfit, as one whose leading monomials differ, not its derivation's coefficients taken where they line up (not measured)
                    Ok(Imaged::Image(image))
                        if lifts_derivation
                            && Lifted::misfits(
                                derivation.as_ref(),
                                image.derivation.as_deref(),
                            ) =>
                    {
                        Err("derivation")
                    }
                    Ok(Imaged::Image(image)) if image.leads == current.leads => {
                        Ok(Absorb::Image(image))
                    }
                    Ok(Imaged::Image(_)) => Err("leads"),
                    #[allow(
                        clippy::unreachable,
                        reason = "`alone` replays over `Gf31` or `Gf64`, of one lane as the assert at the top checks, and a pair's image is taken above"
                    )]
                    Ok(Imaged::Lanes(_) | Imaged::Pair(_)) => {
                        unreachable!("the replay at {p} made more than one image")
                    }
                };
                (p, image)
            };
            // A replay that skips its prime stops at its read, before it uses or
            // keeps a shape.
            report.shaped = kept.used;
            report.reshaped = kept.taken;
            let image = match image {
                Ok(image) => image,
                Err(why) => {
                    // q-lift.19 cited-checked: boehm-2015 §3 -- for a bad prime of type-2 the computation in characteristic p cannot be carried through; detected before the Chinese remainder step, it does not influence the final lifting
                    line(budget, "misfit", format_args!(" prime={p} why={why}"));
                    report.misfit.push(p);
                    misfits += 1;
                    // q-lift.20 design-checked -- two misfits in a row drop the record and what its replays lifted, and the next prime learns afresh, not a new learn run at the first misfit nor never (not measured)
                    if misfits == MISFITS {
                        (learned, lifting, derivation, misfits) = (None, None, None, 0);
                        kept.clear();
                        pending.clear();
                        jobs = None;
                        // q-learn-time.8 design-checked -- the second lane's image is kept beside the lift from the learn until the verification, and dropped wherever the record is dropped, not only its leading monomials kept and the verification's run at q once the lift is complete (log 0052-1)
                        second = None;
                        drop_record(budget, &mut drops, Why::Misfits)?;
                    }
                    continue;
                }
            };
            misfits = 0;
            report.combined.push(p);
            let lifted = if let Some(lifted) = lifting.take() {
                lifting.insert(lifted)
            } else {
                // q-combine-threads.15 design-checked -- the lift takes the call's crew where it makes its lifting on more than one thread, Error::Threads where the system refuses a helper, not the crew taken at the first window that spreads, whose Stop cannot carry the refusal, nor the replays' workers as the windows' jobs, which wait for replays in the order the lift draws them (not measured)
                let crew = if budget.threads().get() > 1 {
                    Some(budget.crew_error()?)
                } else {
                    None
                };
                match Lifting::new(&current.leads, n, image.shape(), how, crew, budget) {
                    Ok(lifted) => lifting.insert(lifted),
                    Err(why) => return Ok(stopped(why, current.stats)),
                }
            };
            // The open elements, the attempts, and the windows spread before
            // the absorb, where the call report is on.
            let before = budget
                .report()
                .map(|_| (lifted.open(), report.reconstructed, lifted.fanned));
            // An absorb attempts at a replay's image alone where M holds a
            // prime, and at a pair's second prime, not at its first
            // (q-lift-rest-time.2).
            let attempts = match &image {
                Absorb::Image(_) => !lifted.crt.primes().is_empty(),
                Absorb::First(..) => false,
                Absorb::Second(_) => true,
            };
            // q-combine-eight-threads.1 design-checked -- on more than one thread an absorb that would attempt defers its attempt where the call's thread is behind its replays, and merges, appends, and takes the Chinese remainder step, and the next absorb that is not behind attempts from M as it then stands, so that the attempts take the call's thread only where it would wait for the replays, not every absorb attempting, the attempts spaced by count or by the replays' work since the last attempt that kept nothing, nor the attempts on a helper beside the appends (log 0201-2)
            // q-combine-eight-threads.5 design-checked -- an absorb defers its attempt only where the lifting's last attempt kept no element, so that after an attempt that kept one the next attempt follows at once and the lift's end overshoots the prime that keeps every element by little, not the deferral wherever the call's thread is behind, which on eight threads put the attempts at the call's own jobs alone, once in T jobs, nor the deferral only where the attempt is estimated to keep nothing (log 0201-2)
            let deferred = attempts
                && lifted.kept_none
                && pending.is_empty()
                && jobs.as_mut().is_some_and(Jobs::behind);
            report.deferred += u64::from(deferred);
            let attempt = attempts && !deferred;
            budget.open();
            // q-lift.10 design-checked -- each replay's image is combined once the replay returns, one prime at a time, not images computed in batches and combined together (not measured)
            // q-lift.11 design-checked -- the replays' images alone are combined, not the learn run's basis as the first image (not measured)
            let absorbed = match image {
                Absorb::Image(mut image) => {
                    let taken = match image.derivation.take() {
                        Some(own) => Lifted::take(&mut derivation, *own, &[p]),
                        None => Ok(()),
                    };
                    taken.and_then(|()| parts(image, budget)).and_then(|parts| {
                        lifted.absorb(parts, p, named, n, attempt, budget, report)
                    })
                }
                // q-lift-rest-time.2 design-checked -- the lift merges a pair image once for both primes and appends the first prime's coefficients without an attempt, the attempt running at the second prime, from M·p, not an attempt at each prime of a pair (log 0088-1)
                Absorb::First(mut image, q) => {
                    let taken = match image.derivation.take() {
                        Some(own) => Lifted::take(&mut derivation, *own, &[p, q]),
                        None => Ok(()),
                    };
                    taken
                        .and_then(|()| lifted.absorb_first(image, p, named, n, budget, report))
                        .map(|coefs| pending.push_back(Next::Second(q, coefs)))
                }
                Absorb::Second(coefs) => lifted.absorb_second(&coefs, p, attempt, budget, report),
            };
            if let Err(why) = absorbed {
                return Ok(stopped(why, current.stats));
            }
            if let Some((open, attempts, fanned)) = before {
                let done = (
                    report.reconstructed - attempts,
                    lifted.fanned - fanned,
                    deferred,
                );
                report_combine(budget, p, lifted, open, done);
            }
            let Some(lifted) = lifted.complete() else {
                continue;
            };
            if let Some(own) = derivation.as_mut() {
                match own.complete(budget) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(why) => return Ok(stopped(why, current.stats)),
                }
            }
            // q-replay-time.15 design-checked -- the shape is dropped before the verification's run, whose matrices would stand beside it, not the shape kept through the verification (log 0022-3)
            kept.clear();
            jobs = None;
            // q-lift.22 cited-checked: demin-2024 §4.3 -- not a full check but a relaxed randomized check, which verifies that the basis recovered over the rationals is a Gröbner basis modulo a randomly chosen prime; berthomieu-2021 §4.5 -- until a solution whose image by reduction to some prime p coincides with the output there
            let (q, image) = loop {
                // q-learn-time.7 design-checked -- the verification takes the second lane's image where q divides no denominator of the lifted basis, and otherwise skips q and runs at a fresh prime, not the lift learning afresh where q divides a denominator (not measured)
                // The verification takes the image, so a record dropped after it
                // leaves none behind (q-learn-time.8).
                if let Some((q, image)) = second.take() {
                    // q-lift.25 cited-checked: arnold-2003 Theorem 5.12 -- if p is a lucky prime, then p does not divide d(G)
                    match lifted.divides_a_denominator(q, budget) {
                        Ok(false) => break (q, image),
                        Ok(true) => {}
                        Err(why) => return Ok(stopped(why, current.stats)),
                    }
                    line(
                        budget,
                        "skip",
                        format_args!(" prime={q} why=lifted-denominator"),
                    );
                    report.skipped.push(q);
                }
                let q = primes.next();
                // q-lift.25 cited-checked: arnold-2003 Theorem 5.12 -- if p is a lucky prime, then p does not divide d(G)
                let divides = match lifted.divides_a_denominator(q, budget) {
                    Ok(divides) => divides,
                    Err(why) => return Ok(stopped(why, current.stats)),
                };
                if divides {
                    line(
                        budget,
                        "skip",
                        format_args!(" prime={q} why=lifted-denominator"),
                    );
                    report.skipped.push(q);
                    continue;
                }
                // q-later-runs-time.7 design-checked -- the verification's run at its fresh prime records nothing, a run with no learner apart from the record whose plain run combines rows where a call over GF(q) would, not a learn run at q (q-lift.23, withdrawn), nor a replay of the record; idrees-2011 §2's pTestSB computes the standard basis of I_p at a fresh prime and is silent on a trace (log 0037-1, 0039-1)
                // q-lift.31 design-checked -- a call over Q tells its trace every matrix of every run in turn, not the learn run's matrices alone (not measured)
                let got = image_in(
                    Gf31::prime(q),
                    &learn,
                    None,
                    named,
                    header,
                    budget,
                    trace,
                    &mut NoLearner,
                    None,
                );
                match got {
                    // q-lift.21 cited-checked: boehm-2015 §3 -- a bad prime of type-1, where the reduction of the input is not defined, e.g. at the prime factors of a denominator, is detected and rejected from the beginning
                    Err(Error::NoInverse { .. }) => {
                        line(budget, "skip", format_args!(" prime={q} why=denominator"));
                        report.skipped.push(q);
                    }
                    Err(e) => return Err(e),
                    Ok(Imaged::Stopped(outcome)) => return Ok(outcome),
                    Ok(Imaged::Image(image)) => break (q, image),
                    #[allow(
                        clippy::unreachable,
                        reason = "`image_in` makes one image over `Gf31`, of one lane as the assert at the top checks"
                    )]
                    Ok(Imaged::Lanes(_) | Imaged::Pair(_)) => {
                        unreachable!("the run at {q} made more than one image")
                    }
                }
            };
            // q-later-runs-time.8 cited-checked: parisse-2013 §4, Modular algorithm, step 3 -- where a prime's output has other leading terms than the outputs reconstructed so far, clearing all learning data is probably a good idea; where only coefficients differ, result-time.16
            if image.leads != current.leads {
                report_verify(budget, q, "leads-differ", false);
                report.verified.push((q, false));
                drop_record(budget, &mut drops, Why::Leads)?;
                (learned, lifting, derivation, misfits) = (None, None, None, 0);
                pending.clear();
                continue;
            }
            budget.open();
            let passed = match lifted.verify(&image, q, n, budget) {
                Ok(passed) => passed,
                Err(why) => return Ok(stopped(why, current.stats)),
            };
            budget.mark(Stage::Verify);
            report_verify(budget, q, if passed { "passed" } else { "failed" }, true);
            report.verified.push((q, passed));
            // result-time.16 design-checked -- a verification at which an element differs drops the record and the lifting, and the next prime learns afresh, as one whose leading monomials differ does, not the elements that differ reopened by a catch-up and the lift going on at the next prime (not measured)
            if !passed {
                drop_record(budget, &mut drops, Why::Verification)?;
                (learned, lifting, derivation, misfits) = (None, None, None, 0);
                pending.clear();
                continue;
            }
            // q-lift.32 design-checked -- a call over Q's stats are those of the learn run whose record the result comes from, not sums over every run (not measured)
            let stats = current.stats;
            let generators = match header.generator_count(budget) {
                Ok(count) => count,
                Err(why) => return Ok(stopped(why, stats)),
            };
            // freed-heap-text-peak.4 design-checked -- the record, the verification's image, the pair's second image, and the images pending stay until the lift returns, not dropped before the trim before the texts (log 0116-1)
            return Ok(finish(
                lifted,
                generators,
                derivation.as_ref(),
                checked.as_ref(),
                params,
                named,
                header.variables,
                &header.names,
                stats,
                budget,
            ));
        }
    })
}

// call-report.14 design-checked -- the lift writes a line per prime whose image or skip it takes, in the order of use, with what became of it and why, not the lists of lift::Report at the end (not measured)
/// The call report's line of `kind` with `fields`, where `budget` holds
/// the report.
fn line(budget: &mut Budget, kind: &str, fields: fmt::Arguments<'_>) {
    if let Some(report) = budget.report() {
        report.line(kind, fields);
    }
}

/// A prime, or a pair's two primes joined by `,`, as the call report
/// writes them.
#[derive(Clone, Copy)]
struct Lanes(u64, Option<u64>);

impl fmt::Display for Lanes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.1 {
            Some(q) => write!(f, "{p},{q}", p = self.0),
            None => write!(f, "{p}", p = self.0),
        }
    }
}

/// The call report's `learn` line: the learn at `primes` came to
/// `outcome`, `recorded`, `unpaired`, or `skipped`, for `why`; a record
/// that skips `skipped` counted rows (`trace::cut`).
fn report_learn(
    budget: &mut Budget,
    primes: Lanes,
    outcome: &str,
    why: Option<&str>,
    skipped: Option<usize>,
) {
    line(
        budget,
        "learn",
        format_args!(
            " primes={primes} outcome={outcome}{why}{skipped}",
            why = Opt("why", why),
            skipped = Opt("skipped", skipped)
        ),
    );
}

/// The pair (p, q) learns no record together, for `why`: its `learn` line,
/// and its place among the report's unpaired pairs.
fn report_unpaired(budget: &mut Budget, report: &mut Report, (p, q): (u64, u64), why: &str) {
    report_learn(budget, Lanes(p, Some(q)), "unpaired", Some(why), None);
    report.unpaired.push((p, q));
}

/// The call report's `drop` line for `why`, and the drop counted in
/// `drops`: `Error::Drops` where it brings them to `DROPS`.
fn drop_record(budget: &mut Budget, drops: &mut Drops, why: Why) -> Result<(), Error> {
    let name = why.name();
    line(budget, "drop", format_args!(" why={name}"));
    drops.count(why)
}

// call-report.15 cited-checked: monagan-2015 §2.6, Table 4 -- the time over ℚ broken into the Gröbner bases modulo p, the Chinese remaindering, and the rational reconstruction; parisse-2019 §2 -- the lift is a loop of three steps, a basis modulo a prime, Chinese remaindering, and reconstruction attempts
// q-lift-growth-time.11 design-checked -- the combine line keeps its fields, crt timing the step and the append and reconstruct the attempts with their conversions, not a field of the conversion's own (not measured)
/// The call report's `combine` line: the image at p absorbed into
/// `lifting`, whose elements were `open` before, after `attempts`
/// reconstructions, `fanned` of its windows spread over the call's crew
/// and whether it `deferred` its attempt where the call may use more than
/// one thread, with the times of its merge, of its attempts with their
/// conversions, and of its step and append.
fn report_combine(
    budget: &mut Budget,
    p: u64,
    lifting: &Lifting,
    open: usize,
    (attempts, fanned, deferred): (u64, u64, bool),
) {
    let threads = budget.threads().get() > 1;
    // q-combine-threads.12 design-checked -- the combine line names fanned=<w>, the windows of the absorb that spread over the crew, where the call may use more than one thread, not no figure nor the elements spread (not measured)
    let fanned = threads.then_some(fanned);
    // q-combine-eight-threads.4 design-checked -- the lift's report counts the absorbs that deferred their attempt, and the combine line names deferred=<0|1> where the call may use more than one thread, so that the test code sees a call defer and a reader of the call report tells a deferred attempt from one that reconstructed nothing, not no figure nor a line of its own per deferral (not measured)
    let deferred = threads.then_some(u64::from(deferred));
    let Some(report) = budget.report() else {
        return;
    };
    let primes = lifting.crt.primes().len();
    let kept = lifting.elements.len() - lifting.open();
    let [merge, reconstruct, crt] =
        [Stage::Merge, Stage::Reconstruct, Stage::Crt].map(|s| Secs(report.time(s)));
    report.line(
        "combine",
        format_args!(
            " prime={p} primes={primes} open={open} kept={kept} attempts={attempts}{fanned}\
             {deferred} merge={merge} reconstruct={reconstruct} crt={crt}",
            fanned = Opt("fanned", fanned),
            deferred = Opt("deferred", deferred)
        ),
    );
}

/// The call report's `verify` line: the lifted basis at q came to
/// `outcome`, with the time of `Lifting::verify` where `timed`.
fn report_verify(budget: &mut Budget, q: u64, outcome: &str, timed: bool) {
    let Some(report) = budget.report() else {
        return;
    };
    let time = timed.then(|| Secs(report.time(Stage::Verify)));
    report.line(
        "verify",
        format_args!(
            " prime={q} outcome={outcome}{time}",
            time = Opt("time", time)
        ),
    );
}

// q-modulus-time.9 design-checked -- a replay's field follows its prime, Gf31 below 2^31 and Gf64 from 2^31, so that a forced prime below 2^31 replays in Gf31, not every replay in Gf64 nor forced primes past 2^31 alone for the replays (not measured)
/// The replay of `record` at p, in `Gf31` where p < 2^31 and in `Gf64`
/// from 2^31, as `image_in` runs it on `on`, from the shape in `kept` or
/// keeping one there where it tracks no cofactors.
fn replay_at<T: Trace>(
    p: u64,
    on: Instance<'_, '_>,
    record: &Record,
    budget: &mut Budget,
    trace: &mut T,
    kept: &mut Kept,
) -> Result<Imaged, Error> {
    let Instance {
        params,
        named,
        header,
    } = on;
    let (record, learner, kept) = (Some(record), &mut NoLearner, Some(kept));
    if p < 1 << 31 {
        let field = Gf31::prime(p);
        image_in(
            field, params, record, named, header, budget, trace, learner, kept,
        )
    } else {
        let field = Gf64::prime(p);
        image_in(
            field, params, record, named, header, budget, trace, learner, kept,
        )
    }
}

/// The replay of `record` at p and q at once, in `Gf64Pair`, as
/// `image_in` runs it on `on`, from the shape in `kept` or keeping one
/// there.
fn replay_pair_at<T: Trace>(
    p: u64,
    q: u64,
    on: Instance<'_, '_>,
    record: &Record,
    budget: &mut Budget,
    trace: &mut T,
    kept: &mut Kept,
) -> Result<Imaged, Error> {
    image_in(
        Gf64Pair::primes(p, q),
        on.params,
        Some(record),
        on.named,
        on.header,
        budget,
        trace,
        &mut NoLearner,
        Some(kept),
    )
}

// silent-fallbacks.7 design-checked -- an image holds a cofactor row per element or none, checked on entry, and an element takes its row by expect where there are rows, not unwrap_or_default on every element, which gives the elements of a short image no cofactors in silence, nor an error of the call
/// An image's elements as the lift reads them: per element its parts,
/// part 0 the basis polynomial but its leading term, part j generator j's
/// cofactor, j from 1. Each element spends a unit of `budget` per part at
/// `Site::Merge`; a stop where the budget's check stops the call.
#[allow(
    clippy::expect_used,
    reason = "`Cofactors::image` returns a row per element and `NoCofactors` none, as the assert at the top checks"
)]
fn parts(image: Image, budget: &mut Budget) -> Result<Vec<Vec<Sparse>>, Stop> {
    debug_assert!(
        image.cofactors.is_empty() || image.cofactors.len() == image.basis.len(),
        "a cofactor row per element, or none"
    );
    let tracked = !image.cofactors.is_empty();
    let mut cofactors = image.cofactors.into_iter();
    let mut out = Vec::with_capacity(image.basis.len());
    for g in image.basis {
        let mut parts = vec![g];
        if tracked {
            parts.extend(
                cofactors
                    .next()
                    .expect("a cofactor row per element, where the image tracked cofactors"),
            );
        }
        // call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
        budget.spend(parts.len(), Site::Merge)?;
        out.push(parts);
    }
    Ok(out)
}

/// What the replays of one record lifted.
struct Lifting {
    crt: Crt,
    elements: Vec<Element>,
    how: Reconstruct,
    /// The most limbs of a numerator or a chain denominator any element
    /// has held: every radix that reduces them has as many powers. One
    /// that an attempt makes past them takes `Radix::residue_big`'s Horner
    /// rule.
    width: usize,
    // q-combine-threads.9 cited-checked: monagan-2007 §2.2 -- to further amortize the cost of memory allocation the merge buffers are reused in the next call rather than freed each time
    /// The attempts' buffers, one per job of a group, job 0's, the call's
    /// thread's, first.
    scratches: Vec<Scratch>,
    /// The call's crew, over which a window's elements spread, where the
    /// call may use more than one thread (`spread`).
    crew: Option<Arc<Crew>>,
    // q-combine-threads.11 practice-checked: cooperative cancellation -- the call's thread, its elements done, waits for the helpers while it ticks its budget at each turn of the wait, and a stop raises the window's abort flag, which a helper reads at each spend and tick, and the window returns the stop once every helper has left, not the crew's wait, which checks nothing, nor the helpers left to finish their elements (not measured)
    /// Whether a spread window's helpers leave their elements: raised at a
    /// stop of the call's thread.
    abort: Flag,
    /// The absorbs that attempted (q-lift-rest-time.3).
    attempts: u64,
    /// The windows spread over the crew.
    fanned: u64,
    // q-combine-eight-threads.5 design-checked -- an absorb defers its attempt only where the lifting's last attempt kept no element, so that after an attempt that kept one the next attempt follows at once and the lift's end overshoots the prime that keeps every element by little, not the deferral wherever the call's thread is behind, which on eight threads put the attempts at the call's own jobs alone, once in T jobs, nor the deferral only where the attempt is estimated to keep nothing (log 0201-2)
    /// Whether the last attempt kept no element, false before the first.
    kept_none: bool,
    prefixes: Prefixes,
}

// q-combine-threads.3 tuned-checked -- a window holds WINDOW, 128, open elements, not 8, 16, 32, 64, or 256 (log 0190-1, 0190-3)
/// The open elements an attempt's window holds (`window`).
const WINDOW: usize = 128;

/// The open elements a window holds: `WINDOW`, or in the test profile
/// what `WINDOW_FORCED` sets on this thread.
fn window_size() -> usize {
    #[cfg(test)]
    if let Some(size) = WINDOW_FORCED.get() {
        return size;
    }
    WINDOW
}

// q-combine-threads.6 tuned-checked -- a window spreads where its estimated work reaches ATTEMPT_WORK, 2^18 units, not every window on more than one thread, nor 2^20 or 2^22 (log 0190-3)
/// The estimated work at which a window's elements spread over the call's
/// crew (`spreads`), in units of `Site::Reconstruct` (`estimate`).
const ATTEMPT_WORK: u64 = 1 << 18;

/// Whether a window of an estimated `work` spreads where it may:
/// `ATTEMPT_WORK` or more, and always where the test profile's
/// `ATTEMPT_FORCED` holds on this thread.
fn spreads(work: u64) -> bool {
    #[cfg(test)]
    if ATTEMPT_FORCED.get() {
        return true;
    }
    work >= ATTEMPT_WORK
}

/// What a job's attempts counted, which the lift adds to its `Report`
/// after the group, in job order.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    /// The reconstructions (`Report::reconstructed`).
    reconstructed: u64,
    /// Those that ran the Euclidean algorithm (`Report::euclid`).
    euclid: u64,
}

impl Counts {
    /// Adds the counts to `report`'s.
    fn add_to(self, report: &mut Report) {
        report.reconstructed += self.reconstructed;
        report.euclid += self.euclid;
    }

    /// Adds `other`'s counts to these.
    fn add(&mut self, other: Counts) {
        self.reconstructed += other.reconstructed;
        self.euclid += other.euclid;
    }
}

// rule-breaches.6 practice-checked: smart constructor (parse, don't validate) -- the verification and the texts take a view of a lifting that keeps every element, which `Lifting::complete` alone makes, not a variant of `Error` for a lifting with an open element, nor a debug assertion per element (not measured)
/// A lifting with a prime combined that keeps every element. Only
/// `Lifting::complete` makes one.
#[derive(Clone, Copy)]
struct Complete<'a>(&'a Lifting);

// q-lift-rest-time.8 design-checked -- a prefix holds a multiple of PREFIX, 4, primes and at most k − 4 of M's k, and the lifting keeps the MQRR of each prefix it took, made once from the product of its primes, not a prefix of any length with its MQRR made at each coefficient (log 0088-1)
/// The primes a prefix of M grows by, and the fewest of M's primes past a
/// prefix.
const PREFIX: usize = 4;

// q-lift-rest-time.7 design-checked -- a prefix holds SLACK, 128 bits, past its part's need, so that a coefficient larger than the ones before by up to two primes still fits there, not no slack nor one prime's 61 bits (log 0088-1)
/// The bits past a part's need a prefix holds.
const SLACK: u64 = 128;

// q-lift-rest-time.5 design-checked -- once a coefficient of an element fitted in an attempt, a further coefficient of a part that holds a rational is converted from its images at the first j primes and reconstructed modulo their product, j from the part's need, and taken modulo M where it does not fit there, not every coefficient modulo M, nor the prefix from the attempt's first coefficient on, which converts every failing probe twice (log 0088-1)
/// The prefixes of M's primes an attempt reconstructs a coefficient
/// modulo. The lifting's primes only grow, so a prefix's product never
/// changes.
#[derive(Default)]
struct Prefixes {
    // q-lift-rest-time.9 design-checked -- a prefix's bits are bounded below by the sum of L(p) − 1 over its primes, kept as primes join, as a prime of L bits is at least 2^(L−1), not the product's exact length made per prefix nor a sum of log₂ in floating point (not measured)
    /// At j − 1, for the first j of M's primes, Σ (L(pᵢ) − 1) over them: a
    /// lower bound on the bits of their product. Extended as primes join.
    bits: Vec<u64>,
    // q-combine-threads.7 practice-checked: lazy initialization -- the prefixes' bounds are extended to M's primes before the attempt's groups, and each prefix's MQRR is made once in a OnceLock that any job may make first, not a lock around the prefixes nor the prefixes each job's own (not measured)
    /// At j/`PREFIX` − 1, MQRR modulo the product of the first j primes,
    /// made at its first use by whichever attempt uses it first.
    mqrr: Vec<OnceLock<Mqrr>>,
}

impl Prefixes {
    // q-combine-threads.7 practice-checked: lazy initialization -- the prefixes' bounds are extended to M's primes before the attempt's groups, and each prefix's MQRR is made once in a OnceLock that any job may make first, not a lock around the prefixes nor the prefixes each job's own (not measured)
    /// Extends the bounds in `bits` to every prime of `primes`, M's, and the
    /// MQRR slots to every prefix `length` may give for them: the attempts
    /// at M then only read the prefixes.
    fn extend(&mut self, primes: &[u64]) {
        for &p in &primes[self.bits.len()..] {
            let before = self.bits.last().copied().unwrap_or(0);
            self.bits.push(before + u64::from(p.bit_width()) - 1);
        }
        let slots = primes.len() / PREFIX;
        if self.mqrr.len() < slots {
            self.mqrr.resize_with(slots, OnceLock::new);
        }
    }

    /// The fewest of `primes`, M's, j a multiple of `PREFIX`, whose bound
    /// in `bits` reaches `need`, where j + `PREFIX` ≤ the primes of M; None
    /// elsewhere. The bounds are extended to `primes` (`extend`).
    fn length(&self, primes: &[u64], need: u64) -> Option<usize> {
        debug_assert_eq!(
            self.bits.len(),
            primes.len(),
            "the bounds extended to M's primes"
        );
        let j = (self.bits.partition_point(|&b| b < need) + 1).next_multiple_of(PREFIX);
        (j + PREFIX <= primes.len()).then_some(j)
    }

    /// MQRR modulo the product of `primes[..j]`, j a multiple of `PREFIX`
    /// that `length` gave for `primes`, M's, made here where no attempt
    /// made it before.
    fn mqrr(&self, primes: &[u64], j: usize) -> &Mqrr {
        debug_assert!(
            j > 0 && j.is_multiple_of(PREFIX) && j / PREFIX <= self.mqrr.len(),
            "a prefix of {j} of {len} primes, {slots} slots",
            len = primes.len(),
            slots = self.mqrr.len()
        );
        self.mqrr[j / PREFIX - 1].get_or_init(|| {
            let product = primes[..j].iter().fold(BigUint::one(), |m, &p| m * p);
            Mqrr::new(&product)
        })
    }
}

/// An element's coefficients at one prime, per part, aligned with the
/// part's terms: what an attempt checks and the append appends, read by
/// the jobs of a spread window at once.
trait Aligned: Sync {
    /// Part j's coefficients.
    fn part(&self, j: usize) -> &[u64];
}

/// A replay alone's element, merged: its parts.
impl Aligned for Vec<Sparse> {
    fn part(&self, j: usize) -> &[u64] {
        &self[j].coefs
    }
}

/// A pair image's element at its first prime, merged: one part.
impl Aligned for Sparse {
    fn part(&self, j: usize) -> &[u64] {
        debug_assert_eq!(j, 0, "a pair image's element has one part");
        &self.coefs
    }
}

/// A pair image's element at its second prime, aligned: one part.
impl Aligned for Vec<u64> {
    fn part(&self, j: usize) -> &[u64] {
        debug_assert_eq!(j, 0, "a pair image's element has one part");
        self
    }
}

// q-lift-growth-time.9 cited-checked: monagan-2007 §2.2 -- buffers reused rather than freed amortize the cost of memory allocation
/// The attempts' buffers, kept from attempt to attempt.
#[derive(Default)]
struct Scratch {
    /// The images of u·l.
    scaled: Vec<u64>,
    /// The mixed-radix digits of the conversion.
    digits: Vec<u64>,
    // q-crt-time.6 design-checked -- a residue lies on 64-bit limbs of the lift's own, as lehmer.rs holds a number, not num-bigint's BigUint (log 0023-1)
    /// The limbs the conversion's form names.
    limbs: Vec<u64>,
}

/// A conversion of `Crt`: `Crt::convert` or `Crt::convert_small`.
type Conversion = fn(&Crt, &[u64], &mut Vec<u64>, &mut Vec<u64>) -> (Converted, usize);

impl Scratch {
    /// The conversion of the images of u·l at the primes of `crt`'s M by
    /// `conversion`: `images` u's, and `by` l's residues at those primes
    /// and their Shoup factors, or None for l = 1. Its form, with its limbs
    /// in `limbs`, and whether it ended below the top digit. The
    /// conversion's multiply-adds are spent on `spend` after it; a stop
    /// where the spend stops the attempt.
    fn convert(
        &mut self,
        images: &[u64],
        by: Option<(&[u64], &[u64])>,
        crt: &Crt,
        conversion: Conversion,
        spend: &mut impl Spend,
    ) -> Result<(Converted, bool), Stop> {
        let v = match by {
            Some((residues, factors)) => {
                scale_images(images, residues, factors, crt.primes(), &mut self.scaled);
                &self.scaled[..]
            }
            None => images,
        };
        let (form, products) = conversion(crt, v, &mut self.digits, &mut self.limbs);
        let ended = self.digits.len() < v.len();
        // q-lift-growth-time.10 design-checked -- the append spends LIMB units a word it writes, its moves included, COMBINED coefficients at a time, and an attempt spends its conversion's multiply-adds after the conversion, not the combination's LIMB·(w′ + 4) a coefficient (cofactor-stop-latency.6), nor conversions that tick alone (not measured)
        spend.spend(products, Site::Reconstruct)?;
        Ok((form, ended))
    }
}

// q-lift.17 design-checked -- an element is its basis polynomial and, where tracked, its row of cofactors, reconstructed, cleared, and kept as one, not the cofactors lifted apart once the basis is kept (log 0016-1)
/// An element of the basis over Q: its basis polynomial and, where the
/// call tracks cofactors, its cofactor row.
struct Element {
    // q-image-exponents-peak.9 design-checked -- the leading monomials stay in `u32`, one per element against a part's many terms, not in bytes too (not measured)
    /// The leading monomial's exponents; its coefficient is 1.
    lead: Vec<u32>,
    /// Part 0: the basis polynomial's terms but the leading one. Part j:
    /// generator j's cofactor, j from 1.
    parts: Vec<Part>,
    /// Per part, the rationals of its first terms, in order. They form a
    /// prefix over the parts: a part holds rationals only where every part
    /// before it holds one per term. Each fit the image at the prime of the
    /// step that reconstructed it, which lies past every prime it was
    /// reconstructed modulo, a prefix of the lifting's primes as well.
    rationals: Vec<Rationals>,
    /// Whether every part holds one rational per term, and they all fit
    /// the image at the prime where the last of them was reconstructed.
    /// The element is open where not. Only the verification checks a kept
    /// element again.
    kept: bool,
}

/// The terms of a part, in decreasing order, and while its element is
/// open the images of each coefficient at the lifting's primes, all in one
/// vector. A kept element's parts hold no image.
pub(crate) struct Part {
    exponents: Exponents,
    // q-lift-growth-time.1 design-checked -- each open coefficient keeps its image at every prime combined, one word a prime, and no residue modulo M is formed before an attempt asks for one, not the residue modulo M made by a Chinese remainder step of every open coefficient at every prime (log 0083-1)
    // cofactor-stop-latency.7 design-checked -- a part's images lie in one vector, each term's on the words of a capacity, not a vector per term (log 0058-1)
    /// Per term, its images at the lifting's first `count` primes, in
    /// their order: term t's at `images[t·cap..t·cap + count]`.
    images: Vec<u64>,
    /// The words of a term: a power of two, at least 1 and `count`.
    cap: usize,
    /// The primes combined into the part.
    count: usize,
}

impl Part {
    /// No term.
    pub(crate) fn new() -> Part {
        Part {
            exponents: Exponents::new(),
            images: Vec::new(),
            cap: 1,
            count: 0,
        }
    }

    /// The terms whose images are held: every term while the element is
    /// open.
    pub(crate) fn len(&self) -> usize {
        self.images.len() / self.cap
    }

    /// Each term's images, at the first `count` primes.
    pub(crate) fn images(&self) -> impl Iterator<Item = &[u64]> {
        let count = self.count;
        self.images
            .chunks_exact(self.cap)
            .map(move |term| &term[..count])
    }
}

// q-rational-time.4 design-checked -- a part keeps its rationals as numerators over a chain of denominators, 1 and then each the lcm of the one before and a denominator an attempt found, a numerator over the chain's last at its reconstruction and unreduced, not each rational in lowest terms with a denominator of its own (log 0028-1)
/// A part's rationals: numerators over a chain of denominators. The
/// chain's last is the lcm of the denominators of the part's rationals in
/// lowest terms.
#[derive(Clone)]
struct Rationals {
    /// The chain: `dens[0] = 1`, and each next the lcm of the one before
    /// and the denominator of a rational in lowest terms an attempt found
    /// for the part. Each divides the next.
    dens: Vec<BigUint>,
    // q-teardown-stop-latency.1 practice-checked: arena (region) allocation -- a part's numerators lie in one Numerators, their magnitudes' limbs one after the other in one vector and a record per numerator that owns no memory in a second, not a (BigInt, u32) per numerator, which num-bigint gives a block of its own past one limb (log 0140-1)
    /// Per term, in order, its numerator and the index of its denominator
    /// in `dens`: the rational `num / dens[den]`, not in lowest terms. The
    /// indices do not fall from one term to the next.
    numerators: Numerators,
    // q-lift-growth-time.5 design-checked -- the residues of a part's chain's last at the lifting's primes, and their Shoup factors, are kept with the part's rationals, taken once per chain denominator and prime, and the unit test of the chain's last reads them, not the residues taken at each coefficient's attempt (not measured)
    /// The last denominator's residues at the lifting's first primes, in
    /// their order: those `extend` has taken, and those a growth by the
    /// denominator MQRR found carried from the last before (`grow`). A
    /// growth by the lcm empties them. None while the chain is `[1]`.
    residues: Vec<u64>,
    /// Each residue's Shoup factor, `shoup_factor(residue, p)`.
    factors: Vec<u64>,
    /// Whether the last denominator is a unit modulo the product of the
    /// primes `coprime` was last given. Where it is not, the attempt
    /// scales the part's images by 1 until the part is cleared.
    unit: bool,
    /// The most limbs of a numerator or a denominator here.
    width: usize,
    // q-lift-rest-time.6 design-checked -- a part's need is the bits its second coefficient asked for, then the largest over its coefficients from the second on, as the part's first coefficient reconstructs the element's denominator and the later ones a small factor of it beside their numerators, not the last coefficient's need alone, which fails where a larger coefficient follows, nor every coefficient's, the first's among them, which asks for about twice (log 0088-1)
    /// The bits a modulus needs for the part's next coefficient
    /// (`note_need`): 0 while the part holds no rational.
    need: u64,
}

impl Rationals {
    /// No term, and the chain `[1]`.
    fn new() -> Rationals {
        Rationals {
            dens: vec![BigUint::one()],
            numerators: Numerators::new(),
            residues: Vec::new(),
            factors: Vec::new(),
            unit: true,
            width: 1,
            need: 0,
        }
    }

    /// No term, and the chain `[1]`.
    fn clear(&mut self) {
        self.dens.truncate(1);
        self.numerators.clear();
        self.residues.clear();
        self.factors.clear();
        self.unit = true;
        self.width = 1;
        self.need = 0;
    }

    /// The need after the fit of the part's last term, i its index, `chain`
    /// the chain's length and its last's bits before the fit, and `t` MQRR's
    /// threshold T modulo M: the bits the term asked for, L(n′) + L(f) + T +
    /// 2 for its numerator n′ over the chain's last and the factor f the
    /// chain grew by, where i ≤ 1, and the larger of that and the need
    /// before past i = 1. L(f) is L(last after) − L(last before) + 1 where
    /// the chain grew, else 0. By monagan-2004 §3, Lemma 1, the quotient
    /// after n′/f exceeds m/(3·|n′|·f), so a modulus of these bits finds it.
    fn note_need(&mut self, (dens, bits): (usize, u64), t: u64) {
        let numerator = self.numerators.last().map_or(0, |(num, _)| num.bits());
        let factor = if self.dens.len() > dens {
            self.last().bits() - bits + 1
        } else {
            0
        };
        let asked = numerator + factor + t + 2;
        self.need = if self.numerators.len() <= 2 {
            asked
        } else {
            self.need.max(asked)
        };
    }

    fn len(&self) -> usize {
        self.numerators.len()
    }

    /// The chain's last denominator.
    #[allow(
        clippy::expect_used,
        reason = "dens starts as [1], clear keeps its first, and push alone adds"
    )]
    fn last(&self) -> &BigUint {
        self.dens.last().expect("the chain starts at 1")
    }

    // q-rational-time.10 design-checked -- gcd(L, M) = 1 is checked by L's residue at each prime of M, each prime once while the part's chain stands, not gcd(L, M) by Lehmer's Euclid at each attempt (not measured)
    /// Whether the last denominator is a unit modulo the product of
    /// `primes`, the lifting's primes: its residues at the primes past
    /// those taken (`extend`), until one is 0. A denominator an attempt
    /// finds is prime to the primes it was reconstructed modulo: it divides
    /// l·f, l the unit the residue was scaled by and f MQRR's, whose gcd
    /// with M divides n′ and so is 1. One found modulo a prefix of M's
    /// primes is taken only where f is a unit at the rest (`push_found`).
    /// Its lcm with the chain's last is thus a unit wherever the last is.
    fn coprime(&mut self, primes: &[u64]) -> bool {
        if self.unit && self.dens.len() > 1 {
            self.unit = self.extend(primes);
        }
        self.unit
    }

    /// Takes the last denominator's residues, and their Shoup factors, at
    /// the primes of `primes` past those taken, in order, until one is 0:
    /// whether none is.
    fn extend(&mut self, primes: &[u64]) -> bool {
        let Rationals {
            dens,
            residues,
            factors,
            ..
        } = self;
        #[allow(
            clippy::expect_used,
            reason = "dens starts as [1], clear keeps its first, and push alone adds"
        )]
        let last = dens.last().expect("the chain starts at 1");
        for &p in &primes[residues.len()..] {
            let r = residue(last, p);
            if r == 0 {
                return false;
            }
            residues.push(r);
            factors.push(shoup_factor(r, p));
        }
        true
    }

    /// The rationals whose chain's last is the guess for the part of the
    /// elements of the next group (q-prime-count-time.8,
    /// q-combine-threads.2), where that last is not 1 and is a unit modulo
    /// the product of `primes` (`coprime`): its residues at every prime of
    /// `primes` are taken.
    fn guess(&mut self, primes: &[u64]) -> Option<&Rationals> {
        (self.dens.len() > 1 && self.coprime(primes)).then_some(&*self)
    }

    /// l's residues at `primes`, M's primes, and their Shoup factors, l as
    /// `over` names it, those of the part's chain's last taken where they
    /// are not: None for l = 1.
    fn by<'s>(&'s mut self, over: &'s Over<'_>, primes: &[u64]) -> Option<(&'s [u64], &'s [u64])> {
        match over {
            Over::Last(_) if self.dens.len() == 1 => None,
            Over::Last(_) => {
                // The last is a unit modulo M where the one before it was
                // (`coprime`), so none of its residues is 0.
                let unit = self.extend(primes);
                debug_assert!(unit, "the chain's last is a unit modulo M");
                Some((&self.residues, &self.factors))
            }
            Over::Guess(guess) => Some((&guess.residues, &guess.factors)),
            Over::One => None,
        }
    }

    /// The last denominator's residue at p, `radix`'s prime, which `at`
    /// keeps with the chain's length it was taken at: taken again where
    /// the chain has grown since.
    fn last_residue(&self, at: &mut (usize, u64), radix: &Radix) -> u64 {
        if at.0 != self.dens.len() {
            *at = (self.dens.len(), radix.residue_big(self.last()));
        }
        at.1
    }

    /// The term v over the last denominator; a stop where `blocks::room`
    /// refuses the numerators' growth.
    fn push_over_last(&mut self, v: &BigInt) -> Result<(), Stop> {
        self.width = self.width.max(limbs(v.magnitude()));
        let last = self.dens.len() - 1;
        self.numerators.push(v, last.narrow())
    }

    /// The term n/d, in lowest terms: n·(L/d) over the last denominator L
    /// where d divides it, else n·(L'/d) over L' = lcm(L, d), which the
    /// chain gains. A stop where `blocks::room` refuses the chain's or the
    /// numerators' growth.
    fn push_rational(&mut self, r: Rational) -> Result<(), Stop> {
        let (q, rem) = self.last().div_rem(&r.den);
        let num = if rem.is_zero() {
            r.num * BigInt::from(q)
        } else {
            // q-rational-time.9 practice-checked: Lehmer's gcd algorithm -- gcd(|v|, L) and gcd(L, d) are Lehmer's Euclid on limbs, as `coprime_limbs` runs it, not num-integer's binary `gcd` on `BigUint`
            let g = gcd(self.last(), &r.den);
            // L' = (L/g)·d, and L'/d = L/g.
            let f = self.last() / g;
            let next = &f * &r.den;
            self.width = self.width.max(limbs(&next));
            blocks::room_for(&self.dens, 1)?;
            self.dens.push(next);
            self.residues.clear();
            self.factors.clear();
            r.num * BigInt::from(f)
        };
        self.width = self.width.max(limbs(num.magnitude()));
        let last = self.dens.len() - 1;
        self.numerators.push(&num, last.narrow())
    }

    // q-attempt-time.2 practice-checked: residue number system arithmetic -- the residues of the chain's next l·f at M's primes, and their Shoup factors, are those of l, taken, times f's residues, not l·f's residues taken again from its limbs at the next coefficient (log 0085-1)
    /// The chain gains its next, l·f, l its last, and the term n over it.
    /// The residues taken become l·f's at their primes, the first of
    /// `primes`: l's times f's. f is a unit modulo their product, so none
    /// becomes 0. A stop where `blocks::room` refuses the chain's or the
    /// numerators' growth.
    fn grow(&mut self, f: &BigUint, n: &BigInt, primes: &[u64]) -> Result<(), Stop> {
        let next = self.last() * f;
        blocks::room_for(&self.dens, 1)?;
        let taken = self.residues.iter_mut().zip(&mut self.factors);
        for ((r, factor), &p) in taken.zip(primes) {
            *r = mul_mod(*r, residue(f, p), p);
            debug_assert_ne!(*r, 0, "f is a unit modulo {p}");
            *factor = shoup_factor(*r, p);
        }
        self.width = self.width.max(limbs(&next)).max(limbs(n.magnitude()));
        self.dens.push(next);
        let last = self.dens.len() - 1;
        self.numerators.push(n, last.narrow())
    }

    /// Whether r, in lowest terms, reduces to c at p, `radix`'s prime; it
    /// is pushed where it does. A stop where `blocks::room` refuses the
    /// push's growth.
    fn push_if_fits(&mut self, r: Rational, c: u64, radix: &Radix) -> Result<bool, Stop> {
        // q-crt-time.8 design-checked -- a rational n/d fits c at p where d mod p ≠ 0 and n mod p = c·(d mod p) mod p, not n·d⁻¹ mod p by an extended Euclid compared with c (log 0023-1)
        let fits = radix.fits(&r, c);
        if fits {
            self.push_rational(r)?;
        }
        Ok(fits)
    }

    // q-prime-count-time.1 cited-checked: monagan-2004 §3 -- MQRR outputs n/d with high probability once m is only a modest number of bits longer than 2|n|d, where N = D = ⌊√(m/2)⌋ requires up to twice as many primes as are necessary; traverso-1989 §Reconstruction algorithms -- the coefficients are lifted one at a time, and the others are multiplied by the denominator found
    /// The next coefficient under `Reconstruct::Chain`, whose image at p,
    /// `at`'s prime, is c, and whose v = u·l mod M, u its residue modulo M
    /// and l as `over` names it, is `v`, as `mqrr.classify` gives it.
    /// Where v is small the rational is v/l. Else it is n′/(l·f) for MQRR's
    /// n′/f on v: first the rational before its first quotient of at least
    /// 2^T, and where that does not fit, the one before its largest.
    /// Whether one was found that fits c at p, and it was pushed. Where
    /// none was, nothing changed but the residue at p `over` keeps.
    /// `euclid` counts MQRR's runs. M is `modulo`'s: all of the lifting's
    /// primes, or a prefix of them. A stop where `blocks::room` refuses a
    /// push's growth.
    fn take(
        &mut self,
        v: Scaled,
        c: u64,
        over: &mut Over,
        modulo: Modulo,
        at: &At,
        euclid: &mut u64,
    ) -> Result<bool, Stop> {
        let mqrr = modulo.mqrr;
        let radix = at.radix;
        match v {
            // q-prime-count-time.2 cited-checked: traverso-1989 §Reconstruction algorithms -- the coefficients are lifted one at a time and the others multiplied by the denominator found, and the remaining coefficients that fall below the bound are lifted with denominator 1
            Scaled::Small(small) => match over {
                Over::Last(last) => {
                    let l = self.last_residue(last, radix);
                    // Where p divides L, the rational in lowest terms is
                    // checked, as one MQRR finds is.
                    let fits = if l != 0 {
                        radix.fits_over(&small, l, c)
                    } else {
                        radix.fits(&lowest(&small, self.last()), c)
                    };
                    if fits {
                        self.push_over_last(&small)?;
                    }
                    Ok(fits)
                }
                Over::Guess(guess) => self.push_if_fits(lowest(&small, guess.last()), c, radix),
                Over::One => self.push_if_fits(lowest(&small, &self.dens[0]), c, radix),
            },
            Scaled::Residue(residue) => {
                *euclid += 1;
                // q-attempt-time.3 invented-checked -- MQRR's first pass ends at the first quotient, in the order of the steps, that reaches 2^T, and the attempt takes the rational before it where it fits at p, MQRR running to its largest quotient only where it does not, not the first pass to the remainder below the largest quotient at every coefficient, nor the pass ended at a quotient past √M (log 0085-1)
                match mqrr.first(&residue) {
                    First::Nothing => return Ok(false),
                    First::Rational(found) => {
                        if self.push_found(found, c, over, modulo.rest, at)? {
                            return Ok(true);
                        }
                    }
                    First::Shared => {}
                }
                match mqrr.reconstruct(&residue) {
                    Some(found) => self.push_found(found, c, over, modulo.rest, at),
                    None => Ok(false),
                }
            }
        }
    }

    /// The coefficient n′/(l·f) for MQRR's `found` = n′/f on v = u·l mod
    /// M, l as `over` names it, pushed where it fits c at p, `at`'s prime:
    /// whether it was. M is a prefix of the lifting's primes, `rest` the
    /// primes past it, none where M is all of them. Where it was not,
    /// nothing changed but the residue at p `over` keeps.
    fn push_found(
        &mut self,
        found: Rational,
        c: u64,
        over: &mut Over,
        rest: &[u64],
        at: &At,
    ) -> Result<bool, Stop> {
        let radix = at.radix;
        match over {
            // q-lift-rest-time.10 design-checked -- a denominator f that MQRR found modulo a prefix of M's primes is taken only where it is a unit at each prime past the prefix, so that the chain's last stays a unit modulo M (`coprime`), not f taken as found, whose residue 0 at a later prime would leave the chain's last no unit there (not measured)
            Over::Last(_) if rest.iter().any(|&q| residue(&found.den, q) == 0) => Ok(false),
            Over::Last(last) => {
                let l = self.last_residue(last, radix);
                // q-attempt-time.1 cited-checked: traverso-1989 §Reconstruction algorithms -- a better version lifts the coefficients one at a time, and multiplies the other coefficients by the denominator that one has found at this step
                // For the coefficient a/d in lowest terms and h = gcd(l, d),
                // n′ = a·l/h and f = d/h, so lcm(l, d) = l·f, over which the
                // coefficient is n′.
                if found.den.is_one() {
                    if l != 0 {
                        let fits = radix.fits_over(&found.num, l, c);
                        if fits {
                            self.push_over_last(&found.num)?;
                        }
                        return Ok(fits);
                    }
                } else {
                    let next = radix.mul(l, radix.residue_big(&found.den));
                    if next != 0 {
                        let fits = radix.fits_over(&found.num, next, c);
                        if fits {
                            self.grow(&found.den, &found.num, at.crt.primes())?;
                            **last = (self.dens.len(), next);
                        }
                        return Ok(fits);
                    }
                }
                // p divides l·f: the rational in lowest terms is checked.
                let rational = lowest(&found.num, &(self.last() * &found.den));
                self.push_if_fits(rational, c, radix)
            }
            Over::Guess(guess) => {
                let rational = lowest(&found.num, &(guess.last() * &found.den));
                self.push_if_fits(rational, c, radix)
            }
            Over::One => self.push_if_fits(found, c, radix),
        }
    }

    // q-rational-time.5 design-checked -- the checks at a prime take each chain denominator's residue once per part, and each numerator's once per term, not a residue of the denominator per term (log 0028-1)
    /// Whether the first `coefs.len()` rationals reduce mod p, `radix`'s
    /// prime, to `coefs`, the image's coefficients of their terms: each
    /// chain denominator's residue is taken once. Each term spends a unit
    /// on `spend` and its numerator's limbs, and each chain denominator its
    /// limbs, at `Site::Reconstruct`; a stop where the spend stops the
    /// attempt.
    fn fits(&self, coefs: &[u64], radix: &Radix, spend: &mut impl Spend) -> Result<bool, Stop> {
        debug_assert!(coefs.len() <= self.numerators.len());
        let mut at = (u32::MAX, 0);
        for ((num, den), &c) in self.numerators.run().iter().zip(coefs) {
            let mut units = 1 + num.limbs();
            if at.0 != den {
                let d = &self.dens[den as usize];
                at = (den, radix.residue_big(d));
                units += limbs(d);
            }
            // call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
            spend.spend(units, Site::Reconstruct)?;
            if !radix.fits_over(&num, at.1, c) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    // q-rational-time.5 design-checked -- the verification takes each chain denominator's inverse once per part and prime, and each numerator's residue once per term, not an inverse per term (log 0028-1)
    /// Each rational's residue mod p, `radix`'s prime: None where p
    /// divides its chain denominator. Each chain denominator's inverse is
    /// taken once.
    fn images<'a>(&'a self, radix: &'a Radix) -> impl Iterator<Item = Option<u64>> + 'a {
        let mut at = (u32::MAX, None);
        self.numerators.run().iter().map(move |(num, den)| {
            if at.0 != den {
                at = (den, radix.inverse(&self.dens[den as usize]));
            }
            at.1.map(|di| radix.over(&num, di))
        })
    }

    // q-rational-time.6 design-checked -- the basis text's integers are the numerators times the last denominator over their own, and the leading integer is the last denominator, not the lcm of every term's denominator folded by num-integer's gcd and a division per term (log 0028-1)
    /// Each rational at `terms` times the last denominator L, an integer:
    /// `num` where its denominator is L, else `num·(L/dens[den])`, the
    /// quotient `L/dens[den]` taken from `quotients[den]`, made there where
    /// no earlier reader made it.
    fn integers_in<'q>(
        &'q self,
        terms: Range<usize>,
        quotients: &'q [OnceLock<BigInt>],
    ) -> impl Iterator<Item = BigInt> + 'q {
        debug_assert_eq!(
            quotients.len(),
            self.dens.len() - 1,
            "a quotient a chain denominator below the last"
        );
        let last: u32 = (self.dens.len() - 1).narrow();
        let run = self.numerators.run().range(terms);
        run.iter().map(move |(num, den)| {
            if den == last {
                return num.to_bigint();
            }
            let den = den as usize;
            let quotient =
                quotients[den].get_or_init(|| BigInt::from(self.last() / &self.dens[den]));
            num.to_bigint() * quotient
        })
    }
}

impl Lifting {
    /// No prime combined: per leading monomial of `leads` an open element,
    /// `shape` the elements and the parts of each, every part without a
    /// term. Its attempts reconstruct as `how` says, and its windows spread
    /// over `crew`, the call's where the call may use more than one thread.
    /// Each element spends `PROBE` units of `budget` a part, for its
    /// rationals' allocations, and a unit a variable of its leading
    /// monomial, at `Site::Merge`; a stop where the budget's check stops
    /// the call.
    fn new(
        leads: &[u32],
        n: usize,
        (elements, parts): (usize, usize),
        how: Reconstruct,
        crew: Option<Arc<Crew>>,
        budget: &mut Budget,
    ) -> Result<Lifting, Stop> {
        debug_assert_eq!(leads.len(), elements * n, "n exponents per element");
        let mut made = Vec::with_capacity(elements);
        for i in 0..elements {
            made.push(Element {
                lead: leads[i * n..(i + 1) * n].to_vec(),
                parts: (0..parts).map(|_| Part::new()).collect(),
                rationals: vec![Rationals::new(); parts],
                kept: false,
            });
            // call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
            budget.spend(parts * PROBE + n, Site::Merge)?;
        }
        Ok(Lifting {
            crt: Crt::new(),
            elements: made,
            how,
            width: 1,
            scratches: vec![Scratch::default()],
            crew,
            abort: Flag(AtomicBool::new(false)),
            attempts: 0,
            fanned: 0,
            kept_none: false,
            prefixes: Prefixes::default(),
        })
    }

    /// Absorbs the replay's image at p, as `parts` gives it: merges the
    /// terms of the open elements, reconstructs the open ones from their
    /// images at the primes of M in groups until one holds an element that
    /// fails (`attempt_open`) where `attempt` holds, which M holding a prime
    /// takes, and appends the image at p to the open elements' images. A
    /// kept element's image is not read. `report` counts the
    /// reconstructions and the images appended. The merge, the attempts'
    /// conversions, and the append spend units of `budget` as they work
    /// (`merge`, `Scratch::convert`, `append`). The call report's stages
    /// `Merge`, `Reconstruct`, and `Crt` take their times, `Crt` the step's
    /// and the append's. The bound that stopped it, where one did.
    #[allow(
        clippy::too_many_arguments,
        reason = "the image, its prime, the order and the variables the merge reads, whether to attempt, and the budget and report it spends on, none of which belongs with another"
    )]
    fn absorb(
        &mut self,
        mut image: Vec<Vec<Sparse>>,
        p: u64,
        named: &MonomialOrder,
        n: usize,
        attempt: bool,
        budget: &mut Budget,
        report: &mut Report,
    ) -> Result<(), Stop> {
        debug_assert!(
            !attempt || !self.crt.primes().is_empty(),
            "an attempt's M holds a prime"
        );
        let step = self.crt.step(p, self.width);
        budget.mark(Stage::Crt);
        // q-lift.18 cited-checked: parisse-2019 §1 -- the basis has about 20 millions monomials, 19825931 or a little less for some primes, because of cancellation
        // A part takes the union of its images' terms; a term an image lacks
        // reads coefficient 0 at its prime.
        for (element, parts) in self.elements.iter_mut().zip(&mut image) {
            // result-time.15 design-checked -- the lift reads no image of a kept element, so an image that lacks a term of a kept element, or holds a term it lacks, changes nothing, not a catch-up before the merge with the element reopened where the image gains a term and checked where it lacks one (not measured)
            if element.kept {
                continue;
            }
            let mut gained = false;
            for (part, sparse) in element.parts.iter_mut().zip(parts) {
                gained |= merge(part, sparse, None, named, n, budget)?;
            }
            if gained {
                element.clear();
            }
        }
        budget.mark(Stage::Merge);
        // q-combine-eight-threads.1 design-checked -- on more than one thread an absorb that would attempt defers its attempt where the call's thread is behind its replays, and merges, appends, and takes the Chinese remainder step, and the next absorb that is not behind attempts from M as it then stands, so that the attempts take the call's thread only where it would wait for the replays, not every absorb attempting, the attempts spaced by count or by the replays' work since the last attempt that kept nothing, nor the attempts on a helper beside the appends (log 0201-2)
        if attempt {
            self.attempt_open(&image, &step, budget, report)?;
        }
        budget.mark(Stage::Reconstruct);
        self.append_open(&image, budget, report)?;
        self.crt.push(step)?;
        budget.mark(Stage::Crt);
        Ok(())
    }

    // q-lift-rest-time.2 design-checked -- the lift merges a pair image once for both primes and appends the first prime's coefficients without an attempt, the attempt running at the second prime, from M·p, not an attempt at each prime of a pair (log 0088-1)
    /// Absorbs a pair image at its first prime p, as `absorb` does, with no
    /// attempt: merges each open element's terms with the image's, and the
    /// second prime's coefficients take the merged terms beside the
    /// first's; appends the image at p. Per element, its coefficients at
    /// the second prime, aligned with its part's terms, for
    /// `absorb_second`, and none for an element kept before. The bound that
    /// stopped it, where one did.
    fn absorb_first(
        &mut self,
        image: PairImage,
        p: u64,
        named: &MonomialOrder,
        n: usize,
        budget: &mut Budget,
        report: &mut Report,
    ) -> Result<Vec<Vec<u64>>, Stop> {
        let PairImage {
            mut first,
            mut second,
            ..
        } = image;
        let step = self.crt.step(p, self.width);
        budget.mark(Stage::Crt);
        let images = self.elements.iter_mut().zip(&mut first).zip(&mut second);
        for ((element, sparse), at_second) in images {
            // result-time.15 design-checked -- the lift reads no image of a kept element, so an image that lacks a term of a kept element, or holds a term it lacks, changes nothing, not a catch-up before the merge with the element reopened where the image gains a term and checked where it lacks one (not measured)
            if element.kept {
                *at_second = Vec::new();
                continue;
            }
            debug_assert_eq!(element.parts.len(), 1, "a pair replay tracks no cofactors");
            if merge(
                &mut element.parts[0],
                sparse,
                Some(at_second),
                named,
                n,
                budget,
            )? {
                element.clear();
            }
        }
        budget.mark(Stage::Merge);
        self.append_open(&first, budget, report)?;
        self.crt.push(step)?;
        budget.mark(Stage::Crt);
        Ok(second)
    }

    /// Absorbs a pair image at its second prime q, whose coefficients
    /// `absorb_first` aligned with the parts' terms: the attempts at q from
    /// the open elements on (`attempt_open`) where `attempt` holds, then the
    /// append, as `absorb` runs them. The bound that stopped it, where one
    /// did.
    fn absorb_second(
        &mut self,
        coefs: &[Vec<u64>],
        q: u64,
        attempt: bool,
        budget: &mut Budget,
        report: &mut Report,
    ) -> Result<(), Stop> {
        let step = self.crt.step(q, self.width);
        budget.mark(Stage::Crt);
        // q-combine-eight-threads.1 design-checked -- on more than one thread an absorb that would attempt defers its attempt where the call's thread is behind its replays, and merges, appends, and takes the Chinese remainder step, and the next absorb that is not behind attempts from M as it then stands, so that the attempts take the call's thread only where it would wait for the replays, not every absorb attempting, the attempts spaced by count or by the replays' work since the last attempt that kept nothing, nor the attempts on a helper beside the appends (log 0201-2)
        if attempt {
            self.attempt_open(coefs, &step, budget, report)?;
        }
        budget.mark(Stage::Reconstruct);
        self.append_open(coefs, budget, report)?;
        self.crt.push(step)?;
        budget.mark(Stage::Crt);
        Ok(())
    }

    /// The attempts at `step`'s prime, from M: the open elements in groups,
    /// in order, each open element of a group reconstructed from its images
    /// and checked against `image`, its coefficients there, until a group
    /// holds an element that is not kept (`attempt_group`). A window of two
    /// open elements or more whose estimated work reaches the bound
    /// (`estimate`, `spreads`) spreads over the lifting's crew, where it has
    /// one (`spread`). `report` counts the reconstructions. M holds a
    /// prime. The bound that stopped them, where one did.
    fn attempt_open<E: Aligned>(
        &mut self,
        image: &[E],
        step: &CrtStep,
        budget: &mut Budget,
        report: &mut Report,
    ) -> Result<(), Stop> {
        let Lifting {
            crt,
            elements,
            how,
            width,
            scratches,
            crew,
            abort,
            attempts,
            fanned,
            kept_none,
            prefixes,
        } = self;
        let modulus = crt.modulus();
        debug_assert!(modulus.bits() > 1, "M holds a prime");
        debug_assert_eq!(
            image.len(),
            elements.len(),
            "an image's element per element"
        );
        prefixes.extend(crt.primes());
        // q-lift.15 cited-checked: parisse-2019 §2 -- an attempt is made to reconstruct the first basis element that is not yet reconstructed and check that it fits with the last prime; if successful, try the next one until reconstruction fails; parisse-2013 §4 step 4 -- reconstruct with all primes but the last one, and check the value modulo the last prime
        // The elements go in groups, and the attempt ends at the first group
        // that holds an element that fails (q-combine-threads.2).
        let at = At {
            by: match how {
                Reconstruct::Chain => By::Chain(Mqrr::new(modulus)),
                #[cfg(test)]
                Reconstruct::Wang => By::Wang(Wang::new(modulus)),
            },
            radix: step.radix(),
            crt,
            prefixes,
            guess: attempts.is_multiple_of(2),
        };
        *attempts += 1;
        let (crew, abort) = (crew.as_deref(), &abort.0);
        // q-combine-threads.4 design-checked -- an attempt's first open element goes alone, and the windows follow only where it was kept, not the windows from the first open element on, which would attempt WINDOW elements where most attempts keep none (log 0190-1)
        let Some(first) = elements.iter().position(|e| !e.kept) else {
            return Ok(());
        };
        // q-combine-threads.2 design-checked -- an attempt's open elements go in groups, the first open element alone and then windows of WINDOW open elements, each element of a group taking its guess from the element before the group's first and every element's result standing, and the next group follows where every element of one was kept, on every thread count, not the one-thread loop, each element's guess from the element before it and the attempt ended at the first that fails, nor windows whose guesses and ends the thread count sets (log 0190-1)
        let mut group = first..first + 1;
        // The crew of a group that spreads: none for the first.
        let mut over = None;
        // Whether a group was kept, the first open element alone first.
        let mut kept_one = false;
        while !group.is_empty() {
            *fanned += u64::from(over.is_some());
            let mut counts = Counts::default();
            let kept = Self::attempt_group(
                elements,
                group.clone(),
                image,
                &at,
                scratches,
                over,
                budget,
                &mut counts,
            );
            counts.add_to(report);
            for element in &elements[group.clone()] {
                *width = (*width).max(element.width());
            }
            if !kept? {
                break;
            }
            kept_one = true;
            group = window(elements, group.end);
            // q-combine-threads.6 tuned-checked -- a window spreads where its estimated work reaches ATTEMPT_WORK, 2^18 units, not every window on more than one thread, nor 2^20 or 2^22 (log 0190-3)
            over = crew
                .filter(|_| {
                    let (open, work) = estimate(&elements[group.clone()], at.crt.primes().len());
                    open > 1 && spreads(work)
                })
                .map(|crew| (crew, abort));
        }
        *kept_none = !kept_one;
        Ok(())
    }

    /// The attempts at `at`'s prime of the open elements of
    /// `elements[group]`, a group of the attempt, each attempted whatever
    /// another returns, its result standing: over the crew of `over`, whose
    /// helpers read the abort flag beside it, where it is given (`spread`),
    /// else in order on the call's thread, in the first of `scratches` and
    /// on `budget`. Each takes the guesses of the element before the group,
    /// the group's source, which is kept, where `at` takes the guess and an
    /// element of the group holds a part with terms and no rational
    /// (`Element::guesses`). `image` holds every element's coefficients at
    /// p, and `counts` counts the reconstructions. Whether every element of
    /// the group was kept; the bound that stopped them, where one did.
    #[allow(
        clippy::too_many_arguments,
        reason = "the elements, the group, the image, what an attempt reads, the scratches, the crew, the budget, and the counts, none of which belongs with another"
    )]
    fn attempt_group<E: Aligned>(
        elements: &mut [Element],
        group: Range<usize>,
        image: &[E],
        at: &At,
        scratches: &mut Vec<Scratch>,
        over: Option<(&Crew, &AtomicBool)>,
        budget: &mut Budget,
        counts: &mut Counts,
    ) -> Result<bool, Stop> {
        debug_assert!(
            !group.is_empty() && group.end <= elements.len(),
            "a group of the elements"
        );
        let (before, rest) = elements.split_at_mut(group.start);
        let members = &mut rest[..group.len()];
        let wanted = at.guess && members.iter().any(|e| !e.kept && e.unguessed());
        // q-combine-threads.2 design-checked -- an attempt's open elements go in groups, the first open element alone and then windows of WINDOW open elements, each element of a group taking its guess from the element before the group's first and every element's result standing, and the next group follows where every element of one was kept, on every thread count, not the one-thread loop, each element's guess from the element before it and the attempt ended at the first that fails, nor windows whose guesses and ends the thread count sets (log 0190-1)
        let guesses = match before.last_mut().filter(|_| wanted) {
            Some(source) => source.guesses(at.crt.primes(), budget)?,
            None => Vec::new(),
        };
        // result-time.13 design-checked -- the lift checks no kept element at the primes after its keep, the verification its one check after the attempt's, not every kept element's rationals checked against the image at every further prime (log 0042-1)
        let open = members
            .iter_mut()
            .zip(&image[group])
            .filter(|(element, _)| !element.kept);
        match over {
            Some((crew, abort)) => {
                spread(crew, abort, open, at, &guesses, scratches, budget, counts)
            }
            None => attempt_all(open, at, &mut scratches[0], &guesses, budget, counts),
        }
    }

    /// Appends `image`, the coefficients at the next prime aligned with the
    /// parts' terms, to the open elements' images (`append`). `report`
    /// counts the images appended. The bound that stopped it, where one
    /// did.
    fn append_open<E: Aligned>(
        &mut self,
        image: &[E],
        budget: &mut Budget,
        report: &mut Report,
    ) -> Result<(), Stop> {
        for (element, coefs) in self.elements.iter_mut().zip(image) {
            // q-crt-time.1 design-checked -- a kept element is left out of the append, not every element's images appended at every prime (log 0023-1)
            if element.kept {
                continue;
            }
            for (j, part) in element.parts.iter_mut().enumerate() {
                // q-lift.42 design-checked -- the append ticks the budget once per part of an element, the reconstruction once per coefficient, not once per element (log 0016-2)
                budget.tick(Site::Append)?;
                report.steps += part.len() as u64;
                append(part, coefs.part(j), budget)?;
            }
        }
        Ok(())
    }

    /// The elements not kept.
    fn open(&self) -> usize {
        self.elements.iter().filter(|e| !e.kept).count()
    }

    /// The lifting as `Complete` where a prime is combined and every
    /// element kept, None where not.
    fn complete(&self) -> Option<Complete<'_>> {
        let done = !self.crt.primes().is_empty() && self.elements.iter().all(|e| e.kept);
        done.then_some(Complete(self))
    }
}

/// The window that follows the elements before `from`: the elements from
/// the first open one at or after `from` to the `window_size`th open one,
/// or to the last open one where fewer are open, both included; empty
/// where none is open.
fn window(elements: &[Element], from: usize) -> Range<usize> {
    let mut open = elements
        .iter()
        .enumerate()
        .skip(from)
        .filter(|(_, e)| !e.kept)
        .map(|(i, _)| i)
        .take(window_size());
    let Some(start) = open.next() else {
        return from..from;
    };
    let end = open.last().unwrap_or(start) + 1;
    start..end
}

/// The open elements of `elements`, a window, and the units their
/// attempts would spend at `Site::Reconstruct` were each to take every
/// coefficient past its rationals: `RECONSTRUCTION`·m² a coefficient, m
/// the larger of `primes`, M's primes, and its part's widest number, as
/// `Element::attempt` spends them.
fn estimate(elements: &[Element], primes: usize) -> (usize, u64) {
    let mut open = 0;
    let mut work: u64 = 0;
    for element in elements.iter().filter(|e| !e.kept) {
        open += 1;
        for (part, rationals) in element.parts.iter().zip(&element.rationals) {
            let m = primes.max(rationals.width) as u64;
            let left = part.len().saturating_sub(rationals.len()) as u64;
            let each = (RECONSTRUCTION as u64).saturating_mul(m.saturating_mul(m));
            work = work.saturating_add(left.saturating_mul(each));
        }
    }
    (open, work)
}

/// The attempts of `elements`, open elements with their coefficients at
/// p, in order, each whatever another returns (`Element::attempt`), with
/// `at` and `guesses`, in `scratch` and on `spend`: whether every one was
/// kept; the stop where the spend stops them. `counts` counts the
/// reconstructions.
fn attempt_all<'e, E: Aligned + 'e>(
    elements: impl IntoIterator<Item = (&'e mut Element, &'e E)>,
    at: &At,
    scratch: &mut Scratch,
    guesses: &[Option<&Rationals>],
    spend: &mut impl Spend,
    counts: &mut Counts,
) -> Result<bool, Stop> {
    let mut all = true;
    for (element, coefs) in elements {
        all &= element.attempt(coefs, at, scratch, guesses, spend, counts)?;
    }
    Ok(all)
}

// q-combine-threads.16 design-checked -- the spread of a window's elements over the crew stands in lift.rs, beside the attempts, not in a module of its own as fanout.rs holds the reducer's jobs, which would make an element, its rationals, the prefixes, and At the crate's (not measured)
/// A helper's part of a spread window: its elements with their
/// coefficients at p, its scratch, and what its attempts counted and how
/// they ended.
struct Share<'e, E> {
    elements: Vec<(&'e mut Element, &'e E)>,
    scratch: &'e mut Scratch,
    counts: Counts,
    spent: Spent,
    ended: Result<bool, Stop>,
}

// q-combine-threads.1 design-checked -- on more than one thread a window's elements are attempted at once over the call's crew, an element a job's unit, not the coefficients of one element over the crew, which chain, nor the Chinese remainder steps and appends, nor the attempts left on the call's thread (log 0190-1)
/// The attempts of `open`, a window's open elements with their
/// coefficients at p, over a claim of `crew`'s helpers, each as
/// `attempt_all` runs it with `at` and `guesses`: element k on job k mod J,
/// J the claim's helpers and the call's thread, the claim of at most the
/// window's elements after the first (crew-tasks-at-once.7), job 0 on the
/// call's thread in the first of `scratches`, which grow to J, and job i on
/// the claim's helper i in the ith; every element on the call's thread, as
/// `attempt_all` runs them, where the claim holds no helper. Job 0 spends
/// on `budget` as it runs, and a helper counts its units
/// and ticks, which the call's thread spends after the window, job by job
/// (`Spent::spend`), as `counts` takes each job's counts. Whether every
/// element was kept; a stop of `budget`, in the call's thread's elements or
/// in its wait for the helpers, with `abort` raised, returned once every
/// helper has left its elements.
#[allow(
    clippy::too_many_arguments,
    reason = "the crew and its abort flag, the elements, what an attempt reads, its guesses, the scratches, the budget, and the counts, none of which belongs with another"
)]
fn spread<'e, E: Aligned + 'e>(
    crew: &Crew,
    abort: &AtomicBool,
    open: impl Iterator<Item = (&'e mut Element, &'e E)>,
    at: &At,
    guesses: &[Option<&Rationals>],
    scratches: &mut Vec<Scratch>,
    budget: &mut Budget,
    counts: &mut Counts,
) -> Result<bool, Stop> {
    let open: Vec<_> = open.collect();
    debug_assert!(open.len() > 1, "a spread window of two elements or more");
    let claim = crew.claim(open.len() - 1);
    if claim.helpers() == 0 {
        return attempt_all(open, at, &mut scratches[0], guesses, budget, counts);
    }
    let jobs = claim.helpers() + 1;
    if scratches.len() < jobs {
        scratches.resize_with(jobs, Scratch::default);
    }
    let (own_scratch, theirs) = scratches[..jobs].split_at_mut(1);
    let mut shares: Vec<Share<'_, E>> = theirs
        .iter_mut()
        .map(|scratch| Share {
            elements: Vec::new(),
            scratch,
            counts: Counts::default(),
            spent: Spent::default(),
            ended: Ok(true),
        })
        .collect();
    let mut own = Vec::new();
    // q-combine-threads.5 practice-checked: static round-robin (cyclic) scheduling -- element k of a window goes on job k mod J, job 0 the call's thread, so that the call's thread attempts the same elements of a window under every schedule, not a counter the jobs take elements from (log 0190-1)
    for (k, element) in open.into_iter().enumerate() {
        match (k % jobs).checked_sub(1) {
            None => own.push(element),
            Some(i) => shares[i].elements.push(element),
        }
    }
    let shares: Vec<Mutex<Share<'_, E>>> = shares.into_iter().map(Mutex::new).collect();
    let helpers = shares.len();
    // The helpers whose elements are done.
    let finished = AtomicUsize::new(0);
    abort.store(false, atomic::Ordering::Relaxed);
    let part = |i: usize| {
        let mut share = lock(&shares[i - 1]);
        let Share {
            elements,
            scratch,
            counts,
            spent,
            ended,
        } = &mut *share;
        let mut units = Units::new(abort);
        *ended = attempt_all(elements.drain(..), at, scratch, guesses, &mut units, counts);
        *spent = units.spent();
        finished.fetch_add(1, atomic::Ordering::Release);
    };
    let ran = claim.run(&part, || {
        // q-combine-threads.10 design-checked -- job 0 spends on the call's budget as it runs, and a helper counts its units and ticks, which the call's thread spends after the window in job order, not every job on a budget of its own, nor every job's units spent after the window (not measured)
        let mut done = attempt_all(own, at, &mut own_scratch[0], guesses, budget, counts);
        // q-combine-threads.11 practice-checked: cooperative cancellation -- the call's thread, its elements done, waits for the helpers while it ticks its budget at each turn of the wait, and a stop raises the window's abort flag, which a helper reads at each spend and tick, and the window returns the stop once every helper has left, not the crew's wait, which checks nothing, nor the helpers left to finish their elements (not measured)
        let mut wait = Wait::new();
        while done.is_ok() && finished.load(atomic::Ordering::Acquire) < helpers {
            wait.turn();
            if let Err(why) = budget.tick(Site::Reconstruct) {
                done = Err(why);
            }
        }
        if done.is_err() {
            abort.store(true, atomic::Ordering::Relaxed);
        }
        done
    });
    let mut all = ran?;
    for share in &shares {
        let share = lock(share);
        // A helper's attempts stop only at the abort flag, which only a stop
        // of the call's thread raises.
        all &= share.ended?;
        share.spent.spend(Site::Reconstruct, budget)?;
        counts.add(share.counts);
    }
    Ok(all)
}

impl Complete<'_> {
    /// Whether q divides a denominator of a kept basis polynomial: the last
    /// of its chain. Each element spends a unit of `budget` and the limbs of
    /// its chain's last at `Site::Verify`; a stop where the budget's check
    /// stops the call.
    fn divides_a_denominator(self, q: u64, budget: &mut Budget) -> Result<bool, Stop> {
        for e in &self.0.elements {
            let last = e.rationals[0].last();
            // call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
            budget.spend(1 + limbs(last), Site::Verify)?;
            if residue(last, q) == 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether each kept basis polynomial modulo q, the terms whose residue
    /// is 0 left out, is the element of `image` without its leading term, a
    /// run's reduced basis at q whose leading monomials are the lifting's.
    /// Spends at `Site::Verify` per element `INVERSE` units and the limbs of
    /// its chain's last per chain denominator, for its inverse, and per term
    /// a unit, its numerator's limbs, and a unit per 8 exponents compared;
    /// a stop where the budget's check stops the call.
    fn verify(self, image: &Image, q: u64, n: usize, budget: &mut Budget) -> Result<bool, Stop> {
        let radix = Radix::new(q, self.0.width);
        for (element, g) in self.0.elements.iter().zip(&image.basis) {
            let rationals = &element.rationals[0];
            // call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
            // Each chain denominator divides the last, so none has more limbs.
            let inverses = rationals.dens.len() * (INVERSE + limbs(rationals.last()));
            budget.spend(inverses, Site::Verify)?;
            let exponents = &element.parts[0].exponents;
            let mut k = 0;
            let numerators = rationals.numerators.run().iter();
            for ((t, c), (num, _)) in rationals.images(&radix).enumerate().zip(numerators) {
                budget.spend(1 + num.limbs() + n / 8, Site::Verify)?;
                #[allow(
                    clippy::expect_used,
                    reason = "the verification runs where q divides no denominator, and each divides the last"
                )]
                let c = c.expect("q divides no denominator of the basis");
                if c == 0 {
                    continue;
                }
                if k == g.coefs.len()
                    || g.coefs[k] != c
                    || !g
                        .exponents
                        .same(k * n..(k + 1) * n, exponents, t * n..(t + 1) * n)
                {
                    return Ok(false);
                }
                k += 1;
            }
            if k != g.coefs.len() {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// What an attempt at p reads: how it reconstructs modulo M, p's radix,
/// the primes of M with their conversion, the prefixes of M's primes, and
/// whether it takes the guess at a part's first coefficient
/// (q-prime-count-time.8): at the lifting's attempts of even index, from 0
/// (q-lift-rest-time.3).
struct At<'a> {
    by: By,
    radix: &'a Radix,
    crt: &'a Crt,
    prefixes: &'a Prefixes,
    guess: bool,
}

/// What an attempt reconstructs a coefficient modulo: M, or the product of
/// a prefix of M's primes (q-lift-rest-time.5).
#[derive(Clone, Copy)]
struct Modulo<'a> {
    mqrr: &'a Mqrr,
    /// M's primes past the prefix, none for M.
    rest: &'a [u64],
}

/// An attempt's reconstruction as `Reconstruct` names it, prepared once
/// modulo M.
enum By {
    /// `Reconstruct::Chain`.
    Chain(Mqrr),
    /// `Reconstruct::Wang`.
    #[cfg(test)]
    Wang(Wang),
}

/// What the attempt scales a coefficient's images by, l.
enum Over<'a> {
    /// The part's chain's last, a unit modulo M, with its residue at p and
    /// the chain's length where it was taken.
    Last(&'a mut (usize, u64)),
    /// The rationals of the part of the element before the element's
    /// group, whose chain's last is not 1 and a unit modulo M, with its
    /// residues at M's primes, at the part's first coefficient
    /// (q-prime-count-time.8, q-combine-threads.2).
    Guess(&'a Rationals),
    /// 1, where the part's chain's last is no unit modulo M.
    One,
}

impl Element {
    // q-reconstruct-time.10 design-checked -- a rational that fails the completion check clears every rational of its element, not the rationals from the failing one on with those before it kept (log 0018-1)
    /// Empties every part's rationals and its chain: the element is open,
    /// and its next attempt starts at its first coefficient.
    fn clear(&mut self) {
        self.rationals.iter_mut().for_each(Rationals::clear);
        self.kept = false;
    }

    /// The most limbs of a number its rationals hold.
    fn width(&self) -> usize {
        self.rationals.iter().map(|r| r.width).max().unwrap_or(1)
    }

    /// Whether a part holds terms and no rational: an attempt that takes
    /// the guess takes it at the part's first coefficient.
    fn unguessed(&self) -> bool {
        let mut parts = self.parts.iter().zip(&self.rationals);
        parts.any(|(part, r)| part.len() > 0 && r.numerators.is_empty())
    }

    // q-combine-threads.8 design-checked -- the group's source's chain residues at M's primes are taken before the group, where the attempt takes the guess and an element of the group holds a part without a rational, and the group's elements read the source unchanged, not each element taking its guess's residues as it reaches them, which several jobs would write at once (not measured)
    /// Per part, the guess at a part's first coefficient the element gives
    /// as a group's source (`Rationals::guess`): its rationals of the part
    /// where their chain's last is not 1 and is a unit modulo the product
    /// of `primes`, M's, with its residues at them taken, and None
    /// elsewhere. Each part spends a unit of `budget` per prime and limb of
    /// its widest number at `Site::Reconstruct`; a stop where the budget's
    /// check stops the call.
    fn guesses(
        &mut self,
        primes: &[u64],
        budget: &mut Budget,
    ) -> Result<Vec<Option<&Rationals>>, Stop> {
        let mut out = Vec::with_capacity(self.rationals.len());
        for r in &mut self.rationals {
            // call-stop-latency.31 design-checked -- a coefficient's reconstruction spends RECONSTRUCTION, 6, units per square of the larger of M's primes and its part's widest number beside its conversion's multiply-adds, and a part's chain residues a unit per prime and limb, not the conversion's multiply-adds alone (q-lift-growth-time.10) (log 0138-7)
            budget.spend(primes.len() * r.width, Site::Reconstruct)?;
            out.push(r.guess(primes));
        }
        Ok(out)
    }

    /// The attempt at p, `at`'s prime, on an open element, whose parts hold
    /// the images at `at`'s primes of M and whose coefficients at p, merged,
    /// are `image`: each coefficient past the element's rationals, part 0
    /// first, converted in `scratch`, reconstructed, and checked at p. Over
    /// the chain, once a coefficient of the element fitted in the attempt,
    /// a further coefficient of a part that holds a rational is first
    /// converted and reconstructed modulo the product of the first primes
    /// of M its part needs, a prefix `at` keeps. Otherwise, or where it
    /// does not fit there, it is converted at M's primes: the conversion
    /// ends at its first digit 0 or pⱼ − 1 below the top, and where the
    /// value it gives does not fit, the coefficient is converted in full
    /// and taken again. `guesses` holds, per part, the guess at its first
    /// coefficient that the element's group's source gives
    /// (`Element::guesses`), and nothing where `at` takes no guess. Every
    /// unit and tick is spent on `spend`. Whether the element is kept now;
    /// a stop where the spend stops the attempt. `counts` counts the
    /// reconstructions and those that ran the Euclidean algorithm.
    fn attempt(
        &mut self,
        image: &impl Aligned,
        at: &At,
        scratch: &mut Scratch,
        guesses: &[Option<&Rationals>],
        spend: &mut impl Spend,
        counts: &mut Counts,
    ) -> Result<bool, Stop> {
        let (radix, primes) = (at.radix, at.crt.primes());
        // The rationals of earlier attempts: every part before j, and part
        // j's first t.
        let j = self
            .rationals
            .iter()
            .zip(&self.parts)
            .position(|(r, part)| r.len() < part.len())
            .unwrap_or(self.parts.len());
        let t = self.rationals.get(j).map_or(0, Rationals::len);
        // Whether a coefficient of the element fitted in this attempt.
        let mut fitted = false;
        let parts = self.parts.iter().zip(&mut self.rationals);
        for (index, (part, rationals)) in parts.enumerate().skip(j) {
            // call-stop-latency.31 design-checked -- a coefficient's reconstruction spends RECONSTRUCTION, 6, units per square of the larger of M's primes and its part's widest number beside its conversion's multiply-adds, and a part's chain residues a unit per prime and limb, not the conversion's multiply-adds alone (q-lift-growth-time.10) (log 0138-7)
            // The chain's last has at most the part's widest number's limbs.
            spend.spend(primes.len() * rationals.width, Site::Reconstruct)?;
            // q-rational-time.10 design-checked -- gcd(L, M) = 1 is checked by L's residue at each prime of M, each prime once while the part's chain stands, not gcd(L, M) by Lehmer's Euclid at each attempt (not measured)
            let unit = rationals.coprime(primes);
            // q-prime-count-time.8 design-checked -- at a part's first coefficient, at every other attempt, the residue is scaled by the previous element's chain denominator of the part, not by 1 alone, the guess at every prime, both at every prime with the guess where 1 fails, nor the lcm of every element's denominator before (log 0076-1)
            // q-lift-rest-time.3 design-checked -- the guess at a part's first coefficient is taken at the lifting's attempts of even index, counted from 0, which alternates by the pair where the attempts run once a pair and agrees with M of an odd number of primes where every prime attempts, not at M of an odd number of primes (q-prime-count-time.8 as written), at which every attempt once a pair would guess (log 0088-1)
            // q-combine-threads.2 design-checked -- an attempt's open elements go in groups, the first open element alone and then windows of WINDOW open elements, each element of a group taking its guess from the element before the group's first and every element's result standing, and the next group follows where every element of one was kept, on every thread count, not the one-thread loop, each element's guess from the element before it and the attempt ended at the first that fails, nor windows whose guesses and ends the thread count sets (log 0190-1)
            let mut guess = if rationals.numerators.is_empty() {
                guesses.get(index).copied().flatten()
            } else {
                None
            };
            let mut last = (0, 0);
            // q-reconstruct-time.8 design-checked -- an attempt goes on at the first coefficient past the element's rationals, which earlier attempts reconstructed and checked, not the element reconstructed again from its first coefficient at each prime (log 0018-1)
            let terms = part.images().zip(image.part(index));
            for (u, &c) in terms.skip(rationals.len()) {
                // q-lift.42 design-checked -- the append ticks the budget once per part of an element, the reconstruction once per coefficient, not once per element (log 0016-2)
                spend.tick(Site::Reconstruct)?;
                // call-stop-latency.31 design-checked -- a coefficient's reconstruction spends RECONSTRUCTION, 6, units per square of the larger of M's primes and its part's widest number beside its conversion's multiply-adds, and a part's chain residues a unit per prime and limb, not the conversion's multiply-adds alone (q-lift-growth-time.10) (log 0138-7)
                // M has at most a limb a prime.
                let m = primes.len().max(rationals.width);
                spend.spend(RECONSTRUCTION * m * m, Site::Reconstruct)?;
                counts.reconstructed += 1;
                let fits = match &at.by {
                    By::Chain(mqrr) => {
                        let mut over = match guess.take() {
                            Some(guess) => Over::Guess(guess),
                            None if unit => Over::Last(&mut last),
                            None => Over::One,
                        };
                        // The chain before the coefficient, for its need.
                        let chain = (rationals.dens.len(), rationals.last().bits());
                        // The coefficient's runs of the Euclidean algorithm.
                        let mut euclid = 0;
                        let mut fits = false;
                        // q-lift-rest-time.5 design-checked -- once a coefficient of an element fitted in an attempt, a further coefficient of a part that holds a rational is converted from its images at the first j primes and reconstructed modulo their product, j from the part's need, and taken modulo M where it does not fit there, not every coefficient modulo M, nor the prefix from the attempt's first coefficient on, which converts every failing probe twice (log 0088-1)
                        if fitted
                            && rationals.need > 0
                            && let Some(j) = at.prefixes.length(primes, rationals.need + SLACK)
                        {
                            let by = rationals.by(&over, primes);
                            let (form, _) =
                                scratch.convert(&u[..j], by, at.crt, Crt::convert_small, spend)?;
                            let modulo = Modulo {
                                mqrr: at.prefixes.mqrr(primes, j),
                                rest: &primes[j..],
                            };
                            let v = modulo.mqrr.classify(form, &scratch.limbs);
                            fits = rationals.take(v, c, &mut over, modulo, at, &mut euclid)?;
                        }
                        let modulo = Modulo { mqrr, rest: &[] };
                        if !fits {
                            let by = rationals.by(&over, primes);
                            // q-attempt-time.6 design-checked -- every conversion of an attempt over the chain ends at its first digit 0 or p_j − 1 below the top, those whose v MQRR then takes among them, not the ended conversion only where the part's chain's last is past 1 (not measured)
                            let (form, ended) =
                                scratch.convert(u, by, at.crt, Crt::convert_small, spend)?;
                            let v = mqrr.classify(form, &scratch.limbs);
                            fits = rationals.take(v, c, &mut over, modulo, at, &mut euclid)?;
                            // q-attempt-time.5 design-checked -- where the small value of a conversion that ended below the top does not fit at p, the attempt converts the same images in full and takes the coefficient again, not the attempt failed as a misfit fails it (not measured)
                            if !fits && ended {
                                let by = rationals.by(&over, primes);
                                let (form, _) =
                                    scratch.convert(u, by, at.crt, Crt::convert, spend)?;
                                let v = mqrr.classify(form, &scratch.limbs);
                                fits = rationals.take(v, c, &mut over, modulo, at, &mut euclid)?;
                            }
                        }
                        counts.euclid += u64::from(euclid > 0);
                        if fits {
                            rationals.note_need(chain, mqrr.threshold());
                        }
                        fits
                    }
                    #[cfg(test)]
                    By::Wang(wang) => {
                        counts.euclid += 1;
                        let (form, _) = scratch.convert(u, None, at.crt, Crt::convert, spend)?;
                        match wang.reconstruct_converted(form, &scratch.limbs) {
                            Some(r) => rationals.push_if_fits(r, c, radix)?,
                            None => false,
                        }
                    }
                };
                // q-lift.16 cited-checked: collins-1995 §2 -- we abort the attempt upon encountering any coefficient for which the three conditions cannot be satisfied
                if !fits {
                    return Ok(false);
                }
                fitted = true;
            }
        }
        // q-reconstruct-time.9 design-checked -- the rationals of earlier attempts are checked at p once the element's last coefficient reconstructs, and no more, not each rational checked at every prime from its reconstruction on (not measured)
        let mut earlier = true;
        for (i, r) in self.rationals[..j].iter().enumerate() {
            if !r.fits(image.part(i), radix, spend)? {
                earlier = false;
                break;
            }
        }
        if earlier && j < self.parts.len() {
            earlier = self.rationals[j].fits(&image.part(j)[..t], radix, spend)?;
        }
        if earlier {
            self.kept = true;
            // result-time.14 design-checked -- a kept element's images are dropped at its keep, not kept for a catch-up (log 0042-1)
            for part in &mut self.parts {
                part.images = Vec::new();
            }
        } else {
            self.clear();
        }
        Ok(self.kept)
    }
}

/// v/l in lowest terms, l > 0.
pub(crate) fn lowest(v: &BigInt, l: &BigUint) -> Rational {
    // q-rational-time.9 practice-checked: Lehmer's gcd algorithm -- gcd(|v|, L) and gcd(L, d) are Lehmer's Euclid on limbs, as `coprime_limbs` runs it, not num-integer's binary `gcd` on `BigUint`
    let g = gcd(v.magnitude(), l);
    Rational {
        num: v / BigInt::from(g.clone()),
        den: l / g,
    }
}

// cofactor-stop-latency.1 design-checked -- every stage that works on cofactors spends units of work on the call's budget as it works, the absorb's merge and append over Q among them, and a stage stops where the budget's check stops the call, not the ticks per row and generator and per part, and nothing for the image and the merge (log 0058-1)
/// Merges the image's terms `image` into the part's: the part takes the
/// union of both in decreasing order, a term new to it with images 0, its
/// coefficients at the primes combined since every earlier image lacked it.
/// The image takes the part's terms, coefficient 0 where it lacked one, and
/// so does `second`, a pair image's coefficients of the image's terms at
/// its second prime, where there is one.
/// Whether the part gained a term. The comparison of the part's exponents
/// with the image's spends a unit of `budget` per 8 exponents, `COMPARED`
/// exponents at a time, the union `COMBINED`·(`MERGED` + w +
/// `MERGE_PASSES`·n) units before each `COMBINED` terms it writes, w the
/// words of a term's images and n the variables, and the merged terms'
/// copy into the image a unit per 8 exponents. A stop where the budget's
/// check stops the call: in the union, the part and the image then as they
/// were; after the copy, both merged.
pub(crate) fn merge(
    part: &mut Part,
    image: &mut Sparse,
    second: Option<&mut Vec<u64>>,
    named: &MonomialOrder,
    n: usize,
    budget: &mut Budget,
) -> Result<bool, Stop> {
    debug_assert!(
        second.as_ref().is_none_or(|s| s.len() == image.coefs.len()),
        "a coefficient a term at the second prime"
    );
    // The comparison reads both parts' exponents.
    let same = equal_spent(&part.exponents, &image.exponents, budget)?;
    if same {
        return Ok(false);
    }
    match named {
        MonomialOrder::Grevlex => merge_in(part, image, second, &Grevlex, n, budget),
        MonomialOrder::Deglex => merge_in(part, image, second, &Deglex, n, budget),
        MonomialOrder::Lex => merge_in(part, image, second, &Lex, n, budget),
        MonomialOrder::Block(sizes) => {
            #[allow(
                clippy::expect_used,
                reason = "run_in took the same sizes for the same n"
            )]
            let block = Block::new(sizes, n).expect("the run took the order's sizes");
            merge_in(part, image, second, &block, n, budget)
        }
    }
}

// cofactor-stop-latency.1 design-checked -- every stage that works on cofactors spends units of work on the call's budget as it works, the absorb's merge and append over Q among them, and a stage stops where the budget's check stops the call, not the ticks per row and generator and per part, and nothing for the image and the merge (log 0058-1)
// cofactor-stop-latency.8 design-checked -- the append writes a part's images in place, the vector resized and the terms moved from the last to the first, not a new vector per part and prime (log 0058-1)
// q-lift-growth-time.8 design-checked -- a part's images lie term by term in one vector, each term at a capacity that doubles once the primes reach it, the vector resized in place and the terms moved from the last to the first, not one vector per prime of the image's coefficients, every term grown by a word at every prime, nor a fresh vector at each doubling (log 0083-1)
/// Appends `coefs`, the image's coefficients of the part's terms at the
/// next prime, to the part's images, in place: where the primes combined
/// fill the capacity, it doubles, the vector resized and each term's
/// images moved to their new place from the last term to the first, so
/// that none is written over before it moves. Spends `LIMB` units of
/// `budget` a word written, the moves included, `COMBINED` coefficients
/// at a time. A stop where the budget's check stops the call, the part's
/// images then partly moved and appended, for the call to drop.
pub(crate) fn append(part: &mut Part, coefs: &[u64], budget: &mut Budget) -> Result<(), Stop> {
    let (len, old, count) = (part.len(), part.cap, part.count);
    debug_assert_eq!(len, coefs.len(), "a coefficient a term");
    let cap = if count == old { 2 * old } else { old };
    blocks::room_for(&part.images, (len * cap).saturating_sub(part.images.len()))?;
    part.images.resize(len * cap, 0);
    // A term's words written: its image at p, and its images moved where
    // the capacity doubles.
    let words = if cap == old { 1 } else { count + 1 };
    let mut done = 0;
    for t in (0..len).rev() {
        // Term t moves to t·cap, past the old places of the terms before
        // it, which end at t·old.
        if cap != old {
            part.images.copy_within(t * old..t * old + count, t * cap);
        }
        part.images[t * cap + count] = coefs[t];
        done += 1;
        if done == COMBINED {
            done = 0;
            // cofactor-stop-latency.6 design-checked -- the append spends LIMB, 2, units a word it writes after each COMBINED, 2^10, coefficients, beside the tick per part (q-lift.42), not the tick per part alone (log 0058-1)
            // q-lift-growth-time.10 design-checked -- the append spends LIMB units a word it writes, its moves included, COMBINED coefficients at a time, and an attempt spends its conversion's multiply-adds after the conversion, not the combination's LIMB·(w′ + 4) a coefficient (cofactor-stop-latency.6), nor conversions that tick alone (not measured)
            budget.spend(COMBINED * LIMB * words, Site::Append)?;
        }
    }
    part.cap = cap;
    part.count = count + 1;
    // cofactor-stop-latency.6 design-checked -- the append spends LIMB, 2, units a word it writes after each COMBINED, 2^10, coefficients, beside the tick per part (q-lift.42), not the tick per part alone (log 0058-1)
    budget.spend(done * LIMB * words, Site::Append)
}

// cofactor-stop-latency.5 design-checked -- the merge's comparison of a part's exponents with the image's spends a unit per 8 words, COMPARED, 2^16, words at a time, and the merge MERGED + w units a term, MERGED = 16, w the words of a term's images, COMBINED terms at a time, not the comparison and the merge unspent (log 0058-1)
/// Units of work per term a merge writes, beside its images' words.
pub(crate) const MERGED: usize = 16;

// cofactor-stop-latency.6 design-checked -- the append spends LIMB, 2, units a word it writes after each COMBINED, 2^10, coefficients, beside the tick per part (q-lift.42), not the tick per part alone (log 0058-1)
/// Units of work per word the append writes.
pub(crate) const LIMB: usize = 2;

// call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
/// Units of work per variable of a term the merge writes: its passes over
/// the term's exponents, two widenings, two packs, two degree sums, the
/// comparison, and the copy.
const MERGE_PASSES: usize = 8;

// call-stop-latency.31 design-checked -- a coefficient's reconstruction spends RECONSTRUCTION, 6, units per square of the larger of M's primes and its part's widest number beside its conversion's multiply-adds, and a part's chain residues a unit per prime and limb, not the conversion's multiply-adds alone (q-lift-growth-time.10) (log 0138-7)
/// Units of work per square limb of a coefficient's reconstruction: MQRR's
/// two passes over the remainders and their cofactors, 2m² multiply-adds
/// each for m limbs, the gcd of its lowest terms, m², and the residues of
/// its denominator at the primes past a prefix, at most m².
const RECONSTRUCTION: usize = 6;

// cofactor-stop-latency.6 design-checked -- the append spends LIMB, 2, units a word it writes after each COMBINED, 2^10, coefficients, beside the tick per part (q-lift.42), not the tick per part alone (log 0058-1)
/// The terms a merge writes, and the coefficients an append appends,
/// between two spends.
pub(crate) const COMBINED: usize = 1 << 10;

// cofactor-stop-latency.5 design-checked -- the merge's comparison of a part's exponents with the image's spends a unit per 8 words, COMPARED, 2^16, words at a time, and the merge MERGED + w units a term, MERGED = 16, w the words of a term's images, COMBINED terms at a time, not the comparison and the merge unspent (log 0058-1)
// q-image-exponents-peak.7 design-checked -- the comparison spends a unit per 8 exponents and COMPARED counts exponents, cofactor-stop-latency.5's words of a `u32` each, whatever the width they are held in, not a unit per 8 bytes (not measured)
/// The exponents a merge compares between two spends.
const COMPARED: usize = 1 << 16;

// cofactor-stop-latency.5 design-checked -- the merge's comparison of a part's exponents with the image's spends a unit per 8 words, COMPARED, 2^16, words at a time, and the merge MERGED + w units a term, MERGED = 16, w the words of a term's images, COMBINED terms at a time, not the comparison and the merge unspent (log 0058-1)
// q-image-exponents-peak.7 design-checked -- the comparison spends a unit per 8 exponents and COMPARED counts exponents, cofactor-stop-latency.5's words of a `u32` each, whatever the width they are held in, not a unit per 8 bytes (not measured)
/// Whether a and b are equal by value, compared `COMPARED` exponents at a
/// time, each chunk found equal spending a unit of `budget` per 8
/// exponents and one more.
fn equal_spent(a: &Exponents, b: &Exponents, budget: &mut Budget) -> Result<bool, Stop> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for start in (0..a.len()).step_by(COMPARED) {
        let chunk = start..(start + COMPARED).min(a.len());
        if !a.same(chunk.clone(), b, chunk.clone()) {
            return Ok(false);
        }
        budget.spend(chunk.len() / 8 + 1, Site::Merge)?;
    }
    Ok(true)
}

/// As `merge`, in the order `order`. Two terms' exponents are widened to
/// `u32` and packed into `Dense32`'s words (`Format::pack`) before they
/// are compared.
fn merge_in<O: Order<Dense32>>(
    part: &mut Part,
    image: &mut Sparse,
    second: Option<&mut Vec<u64>>,
    order: &O,
    variables: usize,
    budget: &mut Budget,
) -> Result<bool, Stop> {
    let format = Dense32::new(variables);
    let degree = |monomial: &[u32]| monomial.iter().sum::<u32>();
    let (mut part_words, mut image_words) =
        (vec![0u64; format.words()], vec![0u64; format.words()]);
    // q-image-exponents-peak.5 design-checked -- two terms are compared widened into `u32`, packed into `Dense32`'s words, each degree its exponents' sum, not their bytes packed into `Dense8`'s words, whose lanes hold exponents below 128 (log 0120-1)
    let (mut part_exponents, mut image_exponents) = (vec![0u32; variables], vec![0u32; variables]);
    let (part_len, image_len) = (part.len(), image.coefs.len());
    let w = part.cap;
    // The merged exponents and the image's copy of them stand beside the
    // images, the coefficients, and the second prime's.
    let terms = part_len + image_len;
    Exponents::room(terms * variables)?;
    Exponents::room(terms * variables)?;
    blocks::room_of::<u64>(terms * (w + 1 + usize::from(second.is_some())))?;
    let mut exponents = Exponents::with_capacity((part_len + image_len) * variables);
    let mut images: Vec<u64> = Vec::with_capacity((part_len + image_len) * w);
    let mut coefs = Vec::with_capacity(part_len + image_len);
    // The second prime's coefficients, and beside them their new places.
    let mut second = second.map(|s| (s, Vec::with_capacity(part_len + image_len)));
    let (mut part_at, mut image_at) = (0, 0);
    let mut gained = false;
    while part_at < part_len || image_at < image_len {
        // cofactor-stop-latency.5 design-checked -- the merge's comparison of a part's exponents with the image's spends a unit per 8 words, COMPARED, 2^16, words at a time, and the merge MERGED + w units a term, MERGED = 16, w the words of a term's images, COMBINED terms at a time, not the comparison and the merge unspent (log 0058-1)
        // call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
        if coefs.len() % COMBINED == 0 {
            budget.spend(
                COMBINED * (MERGED + w + MERGE_PASSES * variables),
                Site::Merge,
            )?;
        }
        let part_term = part_at * variables..(part_at + 1) * variables;
        let image_term = image_at * variables..(image_at + 1) * variables;
        let next = if image_at == image_len {
            Ordering::Greater
        } else if part_at == part_len {
            Ordering::Less
        } else {
            part.exponents
                .widen_into(part_term.clone(), &mut part_exponents);
            image
                .exponents
                .widen_into(image_term.clone(), &mut image_exponents);
            format.pack(&part_exponents, &mut part_words);
            format.pack(&image_exponents, &mut image_words);
            order.cmp(
                &format,
                &part_words,
                degree(&part_exponents),
                &image_words,
                degree(&image_exponents),
            )
        };
        // The image's term the merged term takes its coefficients from.
        let taken = match next {
            Ordering::Greater => {
                exponents.extend_from(&part.exponents, part_term);
                images.extend_from_slice(&part.images[part_at * w..(part_at + 1) * w]);
                part_at += 1;
                None
            }
            Ordering::Less => {
                exponents.extend_from(&image.exponents, image_term);
                images.resize(images.len() + w, 0);
                image_at += 1;
                gained = true;
                Some(image_at - 1)
            }
            Ordering::Equal => {
                exponents.extend_from(&part.exponents, part_term);
                images.extend_from_slice(&part.images[part_at * w..(part_at + 1) * w]);
                part_at += 1;
                image_at += 1;
                Some(image_at - 1)
            }
        };
        coefs.push(taken.map_or(0, |t| image.coefs[t]));
        if let Some((old, new)) = &mut second {
            new.push(taken.map_or(0, |t| old[t]));
        }
    }
    part.images = images;
    image.exponents.clone_from(&exponents);
    image.coefs = coefs;
    if let Some((old, new)) = second {
        *old = new;
    }
    let copied = exponents.len();
    part.exponents = exponents;
    budget.spend(copied / 8 + 1, Site::Merge)?;
    Ok(gained)
}

// text-stop-latency.4 design-checked -- the scaling of a cofactor term over Q spends SCALE·(m² + 4) units before it, SCALE = 16, m the larger of the limbs of the scaled numerator's factors summed and of the denominator, not nothing nor its bytes alone (log 0057-1)
/// Units of work per square limb of the scaling of a cofactor term over Q.
pub(crate) const SCALE: usize = 16;

// text-stop-latency.4 design-checked -- the scaling of a cofactor term over Q spends SCALE·(m² + 4) units before it, SCALE = 16, m the larger of the limbs of the scaled numerator's factors summed and of the denominator, not nothing nor its bytes alone (log 0057-1)
/// The terms `num/dens[k]` of a cofactor part times l, each in lowest terms.
/// Each term spends `SCALE`·(m² + 4) units of `budget` before its scaling,
/// m the larger of the limbs of l and num summed and of `dens[k]`. A stop
/// where the budget's check stops the call.
#[allow(
    clippy::expect_used,
    reason = "every denominator of the chain is positive"
)]
pub(crate) fn scale_part(
    l: &BigInt,
    terms: Run<'_>,
    dens: &[BigUint],
    budget: &mut Budget,
) -> Result<Vec<Rational>, Stop> {
    terms
        .iter()
        .map(|(num, k)| {
            let den = &dens[k as usize];
            let m = (limbs(l.magnitude()) + num.limbs()).max(limbs(den));
            budget.spend(SCALE * (m * m + 4), Site::Text)?;
            let den = BigInt::from(den.clone());
            Ok(Rational::new(l * num.to_bigint(), den).expect("a denominator is positive"))
        })
        .collect()
}

// q-text-threads.3 tuned-checked -- a piece of the basis text over Q ends at the term that brings its estimated work to TEXT_PIECE_WORK, 2^18 units, not 2^14, 2^16, or 2^20 (log 0191-3)
/// The estimated work at which a piece of the basis text over Q ends
/// (`Cutting`), in the units the text spends (`term_work`).
const TEXT_PIECE_WORK: u64 = 1 << 18;

/// The estimated work at which a piece of the basis text over Q ends:
/// `TEXT_PIECE_WORK`, or in the test profile what `TEXT_PIECE_FORCED` sets
/// on this thread.
fn text_piece_work() -> u64 {
    #[cfg(test)]
    if let Some(work) = TEXT_PIECE_FORCED.get() {
        return work;
    }
    TEXT_PIECE_WORK
}

// q-text-threads.10 design-checked -- a basis text over Q spreads where its estimated work reaches TEXT_WORK, 2^20 units, not every text on more than one thread, nor 2^18 or 2^22 (log 0191-3)
/// The estimated work at which the basis text over Q spreads over the
/// call's crew (`text_spreads`), in the units the text spends
/// (`term_work`).
const TEXT_WORK: u64 = 1 << 20;

/// Whether a basis text over Q of an estimated `work` spreads where it
/// may: `TEXT_WORK` or more, and always where the test profile's
/// `TEXT_FORCED` holds on this thread.
fn text_spreads(work: u64) -> bool {
    #[cfg(test)]
    if TEXT_FORCED.get() {
        return true;
    }
    work >= TEXT_WORK
}

// q-text-threads.4 design-checked -- a term's estimated work is its bound in bytes, twice the square of its integer's limb bound, and two units a variable, what the text spends for it, not its bytes alone nor the terms counted (not measured)
/// The units the basis text over Q spends for a term, estimated before it
/// is written: its bound in bytes, `bound` (`term_bound_q`); the square of
/// the limbs of an integer of `bits` bits twice, as the integer's
/// computation and its writing each spend it (`decimal_units`); and two
/// units a variable of the `n`.
fn term_work(bound: usize, bits: u64, n: usize) -> u64 {
    let limbs = bits_limbs(bits);
    (bound as u64)
        .saturating_add(limbs.saturating_mul(limbs).saturating_mul(2))
        .saturating_add(2 * n as u64)
}

/// A piece's first term in the basis text over Q: element `element`'s term
/// `term`, term 0 its leading one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cut {
    element: usize,
    term: usize,
}

// q-text-threads.2 design-checked -- the basis text over Q is cut into pieces of consecutive terms by their estimated work on every thread count, a piece ending at the term that brings it to the piece's work and crossing elements, not a piece per element nor pieces the thread count sets (not measured)
/// The cut of the basis text over Q into pieces, made as its terms are
/// counted in the text's order: a piece ends at the first term whose
/// estimated work (`term_work`) brings the piece's to `per` units or more,
/// and at the text's last term.
struct Cutting {
    per: u64,
    /// The work of the piece's terms counted so far.
    open: u64,
    /// The work of every term counted.
    work: u64,
    /// The first term of each piece.
    cuts: Vec<Cut>,
}

impl Cutting {
    /// No term counted, a piece ending at `per` units.
    fn new(per: u64) -> Cutting {
        Cutting {
            per,
            open: 0,
            work: 0,
            cuts: vec![Cut {
                element: 0,
                term: 0,
            }],
        }
    }

    /// Element `element`'s term `term`, of its `terms`, of estimated `work`:
    /// the piece ends at it where its work reaches `per`.
    fn term(&mut self, element: usize, term: usize, terms: usize, work: u64) {
        debug_assert!(term < terms, "term {term} of {terms}");
        self.work = self.work.saturating_add(work);
        self.open = self.open.saturating_add(work);
        if self.open < self.per {
            return;
        }
        self.open = 0;
        self.cuts.push(if term + 1 < terms {
            Cut {
                element,
                term: term + 1,
            }
        } else {
            Cut {
                element: element + 1,
                term: 0,
            }
        });
    }

    /// The cuts of a text of `elements` elements, every term counted: the
    /// first term of each piece, then `(elements, 0)`.
    fn end(mut self, elements: usize) -> Vec<Cut> {
        let end = Cut {
            element: elements,
            term: 0,
        };
        if self.cuts.last() != Some(&end) {
            self.cuts.push(end);
        }
        self.cuts
    }
}

/// The basis text over Q in pieces (`Cutting`), each element's terms in
/// the text's order, its leading one first: piece k from `cuts[k]` up to
/// `cuts[k + 1]`, the last cut `(elements.len(), 0)`.
struct BasisPieces<'a> {
    elements: &'a [Element],
    names: &'a [&'a str],
    cuts: Vec<Cut>,
    // q-text-threads.16 practice-checked: lazy initialization -- the quotient of an element's chain's last L over each chain denominator below it is made once per element, in a OnceLock that whichever piece needs it first makes, not at each piece's first term of a denominator nor every quotient before the pieces on the call's thread (not measured)
    /// Element i's quotients from `first[i]` on: L over each chain
    /// denominator below its chain's last L, in the chain's order.
    quotients: Vec<OnceLock<BigInt>>,
    first: Vec<usize>,
}

// q-image-exponents-peak.8 design-checked -- the texts' writers read `u32` exponents: the basis text's vector takes a part's values beside its leading monomial, and a cofactor part's values go into one vector kept from part to part, not writers that read both widths (not measured)
/// A writer's buffers for the basis text's pieces, kept from piece to
/// piece: the integers of a piece's terms in an element, and their
/// exponents.
#[derive(Default)]
struct TextScratch {
    ints: Vec<BigInt>,
    exponents: Vec<u32>,
}

impl BasisPieces<'_> {
    /// Appends element `e`'s terms at `terms` to `out`: `,` and a line
    /// feed before its leading term where it is not the first element, each
    /// integer computed and spent, and the terms written by `write_poly_q`,
    /// the first with its sign or `+` where the terms start past the
    /// leading one. The exponents copied spend a unit each at
    /// `Site::Finish`. A stop where `spend` stops the text.
    fn write_element<S: Spend>(
        &self,
        e: usize,
        terms: Range<usize>,
        out: &mut Vec<u8>,
        scratch: &mut TextScratch,
        spend: &mut S,
    ) -> Result<(), Stop> {
        debug_assert!(terms.start < terms.end, "{terms:?}: a term at least");
        let element = &self.elements[e];
        let r = &element.rationals[0];
        let n = self.names.len();
        if terms.start == 0 && e > 0 {
            out.extend_from_slice(b",\n");
        }
        // Term t past the leading one is part 0's term t − 1.
        let tail = terms.start.saturating_sub(1)..terms.end - 1;
        let TextScratch { ints, exponents } = scratch;
        ints.clear();
        exponents.clear();
        if terms.start == 0 {
            exponents.extend_from_slice(&element.lead);
            // q-rational-time.6 design-checked -- the basis text's integers are the numerators times the last denominator over their own, and the leading integer is the last denominator, not the lcm of every term's denominator folded by num-integer's gcd and a division per term (log 0028-1)
            // The last denominator L is the lcm of the denominators in lowest
            // terms, so the integers are those of `rational::scale`, with no
            // common factor.
            ints.push(BigInt::from(r.last().clone()));
        }
        let from = tail.start * n..tail.end * n;
        copy_exponents(exponents, &element.parts[0].exponents, from, spend)?;
        let quotients = &self.quotients[self.first[e]..self.first[e] + r.dens.len() - 1];
        // text-stop-latency.12 design-checked -- the integers of an element's basis text over Q are computed one at a time, each spending the square of its limbs as it is computed, not the integers computed for the whole element before its first spend (log 0057-1)
        for x in r.integers_in(tail, quotients) {
            spend.spend(decimal_units(x.magnitude()), Site::Text)?;
            ints.push(x);
        }
        // text-stop-latency.1 design-checked -- every text spends a unit of work a byte on the call's budget as it is written, and a writer stops where the budget's check stops the call, not a tick per polynomial or entry nor one full check after each text (log 0057-1)
        write_poly_q(out, self.names, exponents, ints, terms.start > 0, spend)
    }
}

impl Pieces for BasisPieces<'_> {
    type Scratch = TextScratch;

    fn count(&self) -> usize {
        self.cuts.len() - 1
    }

    /// Piece `k`'s terms, element by element (`write_element`).
    fn write<S: Spend>(
        &self,
        k: usize,
        out: &mut Vec<u8>,
        scratch: &mut TextScratch,
        spend: &mut S,
    ) -> Result<(), Stop> {
        debug_assert!(
            k < self.count(),
            "piece {k} of {count}",
            count = self.count()
        );
        let (from, to) = (self.cuts[k], self.cuts[k + 1]);
        // The piece reaches the elements up to its end's, that one where
        // the piece ends inside it.
        let past = to.element + usize::from(to.term > 0);
        for e in from.element..past {
            let start = if e == from.element { from.term } else { 0 };
            let end = if e == to.element {
                to.term
            } else {
                1 + self.elements[e].rationals[0].len()
            };
            self.write_element(e, start..end, out, scratch, spend)?;
        }
        Ok(())
    }
}

/// Whether the lift's replays compose cofactors and the lift writes them:
/// where the call asks for the cofactors.
fn lifts_cofactors(params: &Params) -> bool {
    params.options.cofactors
}

// derivation.7 design-checked -- over Q the replays record the derivation where the call asks for it or for the checker, and the lift reconstructs it, the checker ruling on it, not the lifted cofactor matrix, which the replays compose only where the call asks for the cofactors (not measured)
/// Whether the lift's replays record the derivation and the lift
/// reconstructs it: where the call asks for the derivation or the checker.
fn lifts_derivation(params: &Params) -> bool {
    params.options.derivation || params.options.checker.is_some()
}

/// The outcome of a complete lifting: each element scaled to integers with
/// no common factor, the leading one positive, as the canonical basis text;
/// where the call tracks cofactors, each row times the element's factor as
/// the cofactor matrix; where it asks for the derivation, `derivation` as
/// its text; and the checker's verdict on `derivation` where the call asks
/// for it. `stats` are the outcome's. The basis text's reservation spends a
/// unit of `budget` a term at `Site::Finish`, and cuts the text into pieces
/// (`Cutting`). The basis text is written whole (`pieces::join`), over the
/// lifting's crew where the text holds two pieces or more and its estimated
/// work earns it (`text_spreads`), and otherwise piece by piece in order on
/// the call's thread, each piece spending what `BasisPieces::write_element`
/// says; then the cofactor text (`cofactor_text`) and the derivation text
/// (`write_derivation_q`). Where the budget's check stops the call, the
/// outcome is the stop, with no text. The call report gets a line per text
/// and the checker's.
#[allow(
    clippy::too_many_arguments,
    reason = "the complete lifting and its derivation, the instance, its parameters, order, and names, its counts, and the budget it borrows, none of which belongs with another"
)]
fn finish(
    Complete(lifting): Complete<'_>,
    generators: usize,
    derivation: Option<&Lifted>,
    instance: Option<&terms::Instance>,
    params: &Params,
    order: &MonomialOrder,
    variables: usize,
    names: &[&str],
    stats: Stats,
    budget: &mut Budget,
) -> Ended {
    let with_cofactors = lifts_cofactors(params);
    // freed-heap-text-peak.1 design-checked -- once a call's result is complete, before its basis text, the call gives the allocators' free memory back, not at no point, which leaves what the run freed resident beside the text, nor at every step of the call (log 0116-1)
    trim_before_texts();
    // call-stop-latency.73 design-checked -- the trim before the texts is followed by a full check at Site::Text, so that the allocator's trim ends the stretch it falls in, not the trim left between the result's last spend and the texts' first check (log 0138-8)
    if let Err(why) = budget.check(|| {}, Site::Text) {
        return stopped(why, stats);
    }
    budget.open();
    match params.output {
        Output::Text => {}
        Output::Terms => {
            return finish_terms(
                lifting, generators, derivation, instance, params, order, variables, stats, budget,
            );
        }
    }
    // result-time.12 design-checked -- the basis text over Q is reserved once, before its `[`, at the sum over its terms of the monomial's longest text, a sign and a `*`, and the digits its integer's bits allow, not grown by doubling as a String grows (not measured)
    // The integer of a term num/dens[k] is num·(L/dens[k]), of at most
    // bits(num) + bits(L) − bits(dens[k]) + 1 bits, and the leading one is L.
    // call-stop-latency.67 practice-checked: loop-invariant hoisting -- term_bound_q takes the monomial's longest text, which lift::finish computes once from the names, not the names, whose lengths it summed at every term of the reservation (log 0138-7)
    let longest = monomial_longest(names);
    let n = names.len();
    let mut bound = 4 + 2 * lifting.elements.len().saturating_sub(1);
    let mut cutting = Cutting::new(text_piece_work());
    let mut first = Vec::with_capacity(lifting.elements.len());
    let mut quotients = 0;
    // The cofactor text's brackets and separators: per element `[`, `]`,
    // and `,\n`, per entry a `,` and a `0` where it has no term.
    let mut cofactor_bound = 4;
    for (e, element) in lifting.elements.iter().enumerate() {
        let r = &element.rationals[0];
        let bits = r.last().bits();
        let terms = 1 + r.len();
        let lead = term_bound_q(longest, bits);
        bound += lead;
        cutting.term(e, 0, terms, term_work(lead, bits, n));
        first.push(quotients);
        quotients += r.dens.len() - 1;
        let mut t = 1;
        for chunk in r.numerators.run().chunks(RUN) {
            for (num, den) in chunk.iter() {
                let term_bits = num.bits() + bits - r.dens[den as usize].bits() + 1;
                let term = term_bound_q(longest, term_bits);
                bound += term;
                cutting.term(e, t, terms, term_work(term, term_bits, n));
                t += 1;
            }
            // call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
            if let Err(why) = budget.spend(chunk.len(), Site::Finish) {
                return stopped(why, stats);
            }
        }
        if !with_cofactors {
            continue;
        }
        // call-stop-latency.74 design-checked -- the cofactor text over Q is reserved once, before its `[`, at the sum over its terms of what term_bound_q allows a numerator of `num_bits` bits and a `/` and the digits of a denominator of `den_bits`, capped as the basis text's reservation, not grown by doubling, whose step from half a gigabyte to a gigabyte was one stretch without a check (log 0138-7, 0138-8)
        // A scaled term is l·num/den in lowest terms, l the element's last
        // denominator: its numerator has at most bits(l) + bits(num) bits,
        // its denominator at most bits(den).
        cofactor_bound += 4 + 2 * element.rationals.len();
        for rationals in &element.rationals[1..] {
            for chunk in rationals.numerators.run().chunks(RUN) {
                for (num, den) in chunk.iter() {
                    cofactor_bound += cofactor_term_bound_q(
                        longest,
                        bits + num.bits(),
                        rationals.dens[den as usize].bits(),
                    );
                }
                if let Err(why) = budget.spend(chunk.len(), Site::Finish) {
                    return stopped(why, stats);
                }
            }
        }
    }
    let work = cutting.work;
    if let Err(why) = blocks::room_of::<OnceLock<BigInt>>(quotients) {
        return stopped(why, stats);
    }
    let basis_pieces = BasisPieces {
        elements: &lifting.elements,
        names,
        cuts: cutting.end(lifting.elements.len()),
        quotients: (0..quotients).map(|_| OnceLock::new()).collect(),
        first,
    };
    // q-text-threads.17 design-checked -- the basis text over Q takes the lifting's crew, the call's, which the lift took where the call may use more than one thread and whose helpers idle once the lift is complete, not a crew of the text's own (not measured)
    // q-text-threads.1 practice-checked: dynamic scheduling (self-scheduling) -- on more than one thread the basis text over Q is written over the call's crew, a piece of consecutive terms a job's unit, each job taking the lowest piece no job has taken, not the elements as the jobs' unit, a static split of the pieces among the jobs, nor the text left on the call's thread (log 0191-1)
    // q-text-threads.10 design-checked -- a basis text over Q spreads where its estimated work reaches TEXT_WORK, 2^20 units, not every text on more than one thread, nor 2^18 or 2^22 (log 0191-3)
    let over = lifting
        .crew
        .as_deref()
        .filter(|_| basis_pieces.count() >= 2 && text_spreads(work));
    if let Err(why) = blocks::room(reservation(bound)) {
        return stopped(why, stats);
    }
    let mut basis = String::with_capacity(reservation(bound));
    basis.push('[');
    // result-time.3 design-checked -- the text is written as bytes into the vector under the String, ASCII and each name whole, not characters pushed into the String or a vector checked by `String::from_utf8` at the end (log 0042-1)
    // SAFETY: every byte a piece writes is ASCII or a byte of a name, and
    // `write_poly_q` writes each name, a `&str`, whole, so the String stays
    // UTF-8, a text cut short by a stop among them.
    let bytes = unsafe { basis.as_mut_vec() };
    if let Err(why) = pieces::join(&basis_pieces, over, bytes, budget) {
        return stopped(why, stats);
    }
    basis.push_str("]:\n");
    budget.mark(Stage::Text);
    let matrix = if with_cofactors {
        match cofactor_text(lifting, names, reservation(cofactor_bound), budget) {
            Ok(matrix) => matrix,
            Err(why) => return stopped(why, stats),
        }
    } else {
        String::from("[]:\n")
    };
    let count = basis_pieces.count();
    let fanned = (budget.threads().get() > 1).then_some(over.is_some());
    report_text(
        budget,
        "basis",
        basis.len(),
        Some((count, fanned)),
        Stage::Text,
    );
    if with_cofactors {
        report_text(budget, "cofactors", matrix.len(), None, Stage::Cofactors);
    }
    let derivation_text = match derivation.filter(|_| params.options.derivation) {
        Some(lifted) => {
            budget.open();
            let mut out = String::new();
            if let Err(why) = write_derivation_q(&mut out, names, lifting, lifted, budget) {
                return stopped(why, stats);
            }
            budget.mark(Stage::Text);
            report_text(budget, "derivation", out.len(), None, Stage::Text);
            Some(out)
        }
        None => None,
    };
    // text-stop-latency.11 design-checked -- no full check of the texts' own follows the last text, not a full check after the texts (not measured)
    // The checker, where the call asks for it, comes after the texts
    // and ticks the budget as it polls: a stop there drops them.
    let checked = if params.options.checker.is_some() {
        match terms_basis(lifting, names.len(), budget) {
            Ok(terms) => certify(
                instance,
                &terms,
                derivation,
                lifting,
                params,
                order,
                names.len(),
                budget,
            ),
            Err(why) => Err(why),
        }
    } else {
        Ok(None)
    };
    let flaw = match checked {
        Ok(flaw) => flaw,
        Err(why) => return stopped(why, stats),
    };
    Ended {
        basis: Some(basis),
        terms: None,
        stopped: None,
        cofactors: params.options.cofactors.then_some(matrix),
        cofactor_terms: None,
        derivation: derivation_text,
        derivation_terms: None,
        flaw,
        stats,
        report: None,
        sink_error: None,
    }
}

// derivation.15 design-checked -- the derivation over Q ends in a step per element of G, its scale times its monic step, the scale the leading integer of its basis text, so that each element is its step as the checker reads it, not the monic steps named by the basis line (not measured)
/// Writes the derivation text over Q of `derivation`, whose coefficients
/// are all kept, for the basis of `lifting` (`OBJECTIVES.md`,
/// _Derivation_): its steps, each multiplier as `write_cofactor_q` writes
/// it, and then a step per element, the element's leading integer of its
/// basis text times its monic step, which the `basis:` line names. A
/// multiplier spends what `write_cofactor_q` says, and every other byte
/// written a unit of `budget`; a stop where the budget's check stops the
/// call.
fn write_derivation_q(
    out: &mut String,
    names: &[&str],
    lifting: &Lifting,
    derivation: &Lifted,
    budget: &mut Budget,
) -> Result<(), Stop> {
    let shape = derivation.shape();
    let coefs = derivation.coefficients();
    let n = names.len();
    let mut start = 0usize;
    for (k, &end) in shape.ends.iter().enumerate() {
        let mut mark = out.len();
        out.push_str("e[");
        out.push_str(&k.to_string());
        out.push_str("] = ");
        let end = end as usize;
        if start == end {
            // A void step, which only an element that is one leaves.
            out.push_str("(0)*f[0]");
        }
        let mut s = start;
        while s < end {
            let source = shape.sources[s];
            let group = s + shape.sources[s..end].partition_point(|&r| r == source);
            if s > start {
                out.push_str(" + ");
            }
            out.push('(');
            budget.spend(out.len() - mark, Site::Text)?;
            write_cofactor_q(
                out,
                names,
                &shape.exponents[s * n..group * n],
                &coefs[s..group],
                budget,
            )?;
            mark = out.len();
            out.push_str(")*");
            out.push(if source & 1 == 1 { 'e' } else { 'f' });
            out.push('[');
            out.push_str(&(source >> 1).to_string());
            out.push(']');
            s = group;
        }
        out.push('\n');
        start = end;
        budget.spend(out.len() - mark, Site::Text)?;
    }
    let steps = shape.ends.len();
    for (m, element) in lifting.elements.iter().enumerate() {
        let mark = out.len();
        out.push_str("e[");
        out.push_str(&(steps + m).to_string());
        out.push_str("] = (");
        out.push_str(&element.rationals[0].last().to_string());
        out.push_str(")*e[");
        out.push_str(&shape.basis[m].to_string());
        out.push_str("]\n");
        budget.spend(out.len() - mark, Site::Text)?;
    }
    write_basis_line(out, steps..steps + lifting.elements.len(), budget)
}

/// The outcome of a complete lifting as terms: each element's integers
/// with no common factor, the leading one positive, the integers of its
/// basis text, on `n` variables. The exponents copied spend as
/// `copy_exponents` spends, and each term as `terms::Integers::push`
/// spends. Where the budget's check stops the call, the outcome is the stop.
#[allow(
    clippy::too_many_arguments,
    reason = "the lifting and its derivation, the instance as terms, the parameters, order, and variables, the counts, and the budget, none of which belongs with another"
)]
fn finish_terms(
    lifting: &Lifting,
    generators: usize,
    derivation: Option<&Lifted>,
    instance: Option<&terms::Instance>,
    params: &Params,
    order: &MonomialOrder,
    n: usize,
    stats: Stats,
    budget: &mut Budget,
) -> Ended {
    let basis = match terms_basis(lifting, n, budget) {
        Ok(basis) => basis,
        Err(why) => return stopped(why, stats),
    };
    budget.mark(Stage::Text);
    let mut matrix = None;
    if lifts_cofactors(params) {
        matrix = match cofactor_terms(lifting, n, generators, budget) {
            Ok(matrix) => Some(matrix),
            Err(why) => return stopped(why, stats),
        };
    }
    let mut derivation_terms = None;
    if let Some(lifted) = derivation.filter(|_| params.options.derivation) {
        budget.open();
        derivation_terms = match terms_derivation(lifting, lifted, n, budget) {
            Ok(derivation) => Some(Box::new(derivation)),
            Err(why) => return stopped(why, stats),
        };
        budget.mark(Stage::Text);
    }
    let checked = certify(
        instance, &basis, derivation, lifting, params, order, n, budget,
    );
    let flaw = match checked {
        Ok(flaw) => flaw,
        Err(why) => return stopped(why, stats),
    };
    Ended {
        basis: None,
        terms: Some(basis),
        stopped: None,
        cofactors: None,
        cofactor_terms: matrix,
        derivation: None,
        derivation_terms,
        flaw,
        stats,
        report: None,
        sink_error: None,
    }
}

/// The basis of a complete lifting as terms (`terms::Integers`), each
/// element's integers with no common factor, the leading one positive.
/// The exponents copied spend as `copy_exponents` spends, and each term as
/// `terms::Integers::push` spends. A stop where the budget's check stops
/// the call.
fn terms_basis(lifting: &Lifting, n: usize, budget: &mut Budget) -> Result<terms::Basis, Stop> {
    debug_assert!(n > 0, "an instance names a variable");
    let terms = lifting
        .elements
        .iter()
        .map(|e| 1 + e.rationals[0].numerators.len())
        .sum();
    let mut basis = terms::Integers::new(n, terms)?;
    let mut exponents = Vec::new();
    for element in &lifting.elements {
        let kept = &element.rationals[0];
        exponents.clear();
        exponents.extend_from_slice(&element.lead);
        let from = &element.parts[0].exponents;
        copy_exponents(&mut exponents, from, 0..from.len(), budget)?;
        let l = BigInt::from(kept.last().clone());
        let quotients: Vec<OnceLock<BigInt>> =
            (1..kept.dens.len()).map(|_| OnceLock::new()).collect();
        std::iter::once(l)
            .chain(kept.integers_in(0..kept.numerators.len(), &quotients))
            .zip(exponents.chunks_exact(n))
            .try_for_each(|(x, e)| basis.push(e, &x, budget))?;
        basis.end_element();
    }
    Ok(basis.finish())
}

/// The derivation `lifted` of a complete lifting on `n` variables, as
/// terms. Its terms spend a unit and an exponent each at `Site::Finish`; a
/// stop where the budget's check stops the call.
fn terms_derivation(
    lifting: &Lifting,
    lifted: &Lifted,
    n: usize,
    budget: &mut Budget,
) -> Result<terms::Derivation, Stop> {
    let shape = lifted.shape();
    for chunk in shape.sources.chunks(RUN) {
        budget.spend(chunk.len() * (1 + n), Site::Finish)?;
    }
    let leads = lifting.elements.iter().map(|e| e.rationals[0].last());
    terms::Derivation::of_lifted(shape, lifted.coefficients(), leads, n)
}

/// The checker's verdict on `basis`, with the derivation `derivation` of
/// the lifting, where the call asks for it (`entry::check`); None where it
/// asks for none. Spends as `terms_derivation`, and a stop where the
/// budget's check stops the call.
#[cfg(feature = "checker")]
#[allow(
    clippy::too_many_arguments,
    reason = "the instance as terms, the basis and the derivation, the lifting, the parameters, order, and variables, and the budget, none of which belongs with another"
)]
fn certify(
    instance: Option<&terms::Instance>,
    basis: &terms::Basis,
    derivation: Option<&Lifted>,
    lifting: &Lifting,
    params: &Params,
    order: &MonomialOrder,
    n: usize,
    budget: &mut Budget,
) -> Result<Option<String>, Stop> {
    let Some(mode) = params.options.checker else {
        return Ok(None);
    };
    #[allow(
        clippy::expect_used,
        reason = "a call with the checker has its instance (`lift`), and its replays record the derivation (`lifts_derivation`)"
    )]
    let (instance, lifted) = (
        instance.expect("the checker's instance"),
        derivation.expect("the checker's derivation"),
    );
    let derivation = terms_derivation(lifting, lifted, n, budget)?;
    check(instance, basis, &derivation, order, n, mode, budget)
}

/// A build without the feature `checker` certifies nothing: None, since
/// `call::built` refuses a call that asks for the checker.
#[cfg(not(feature = "checker"))]
#[allow(
    clippy::too_many_arguments,
    reason = "the signature of the build with the checker, which its callers take"
)]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the build with the checker returns the bound that stopped it"
)]
fn certify(
    _instance: Option<&terms::Instance>,
    _basis: &terms::Basis,
    _derivation: Option<&Lifted>,
    _lifting: &Lifting,
    params: &Params,
    _order: &MonomialOrder,
    _n: usize,
    _budget: &mut Budget,
) -> Result<Option<String>, Stop> {
    debug_assert!(
        params.options.checker.is_none(),
        "call::built refuses the checker in a build without it"
    );
    Ok(None)
}

// q-text-threads.11 design-checked -- with cofactors the basis text over Q is written whole before the cofactor text, which follows element by element on the call's thread, each text timed by its marks, not the two written element by element in one loop, whose entries the basis text's pieces would follow one by one (not measured)
/// The cofactor text of a complete lifting, after its basis text: per
/// element its row of entries, each generator's cofactor scaled by the
/// element's last denominator, into a text of `capacity` bytes reserved.
/// Each entry spends `ENTRY` units of `budget`, its scaling what
/// `scale_part` spends, its exponents copied a unit each at
/// `Site::Finish`, then what `write_cofactor_q` spends; the report's mark
/// of `Stage::Cofactors` follows each element's row. A stop where the
/// budget's check stops the call.
fn cofactor_text(
    lifting: &Lifting,
    names: &[&str],
    capacity: usize,
    budget: &mut Budget,
) -> Result<String, Stop> {
    blocks::room(capacity)?;
    let mut matrix = String::with_capacity(capacity);
    matrix.push('[');
    // q-image-exponents-peak.8 design-checked -- the texts' writers read `u32` exponents: the basis text's vector takes a part's values beside its leading monomial, and a cofactor part's values go into one vector kept from part to part, not writers that read both widths (not measured)
    let mut part_exponents = Vec::new();
    for (i, element) in lifting.elements.iter().enumerate() {
        let kept = &element.rationals;
        let l = BigInt::from(kept[0].last().clone());
        if i > 0 {
            matrix.push_str(",\n");
        }
        matrix.push('[');
        for (j, (part, rationals)) in element.parts.iter().zip(kept).enumerate().skip(1) {
            if j > 1 {
                matrix.push(',');
            }
            let from = &part.exponents;
            let scaled = scaled_entry(&l, from, rationals, &mut part_exponents, budget)?;
            // text-stop-latency.1 design-checked -- every text spends a unit of work a byte on the call's budget as it is written, and a writer stops where the budget's check stops the call, not a tick per polynomial or entry nor one full check after each text (log 0057-1)
            write_cofactor_q(&mut matrix, names, &part_exponents, &scaled, budget)?;
        }
        matrix.push(']');
        budget.mark(Stage::Cofactors);
    }
    matrix.push_str("]:\n");
    Ok(matrix)
}

/// The terms of a cofactor entry over Q, its rationals `rationals` times
/// l, and their exponents `from` into `exponents`, which it clears. Spends
/// `ENTRY` units of `budget`, what `scale_part` spends, and what
/// `copy_exponents` spends; a stop where the budget's check stops the call.
fn scaled_entry(
    l: &BigInt,
    from: &Exponents,
    rationals: &Rationals,
    exponents: &mut Vec<u32>,
    budget: &mut Budget,
) -> Result<Vec<Rational>, Stop> {
    // text-stop-latency.5 design-checked -- each entry of a cofactor text, over GF(p) and over Q, spends ENTRY, 16, units beside its terms, not a tick per entry nor nothing (not measured)
    budget.spend(ENTRY, Site::Text)?;
    let scaled = scale_part(l, rationals.numerators.run(), &rationals.dens, budget)?;
    exponents.clear();
    copy_exponents(exponents, from, 0..from.len(), budget)?;
    Ok(scaled)
}

/// The cofactors of a complete lifting as terms, the matrix `cofactor_text`
/// writes, on `n` variables and `generators` generators. Each entry spends
/// what `scaled_entry` spends and then what `terms::Rationals::push` spends;
/// the report's mark of `Stage::Cofactors` follows each element's row. A
/// stop where the budget's check stops the call.
fn cofactor_terms(
    lifting: &Lifting,
    n: usize,
    generators: usize,
    budget: &mut Budget,
) -> Result<terms::Cofactors, Stop> {
    let count = lifting
        .elements
        .iter()
        .flat_map(|e| e.rationals.iter().skip(1))
        .map(|r| r.numerators.len())
        .sum();
    let mut entries = terms::Rationals::new(n, count)?;
    let mut part_exponents = Vec::new();
    for element in &lifting.elements {
        let kept = &element.rationals;
        debug_assert_eq!(kept.len(), 1 + generators, "a cofactor per generator");
        let l = BigInt::from(kept[0].last().clone());
        for (part, rationals) in element.parts.iter().zip(kept).skip(1) {
            let from = &part.exponents;
            let scaled = scaled_entry(&l, from, rationals, &mut part_exponents, budget)?;
            // A numerator 0 is a term the text leaves out (`write_terms`).
            for (x, e) in scaled.iter().zip(part_exponents.chunks_exact(n)) {
                if !x.num.is_zero() {
                    entries.push(e, x, budget)?;
                }
            }
            entries.end_element();
        }
        budget.mark(Stage::Cofactors);
    }
    let rows = lifting.elements.len();
    Ok(terms::Cofactors::new(rows, generators, entries.finish()))
}

// call-stop-latency.30 design-checked -- the lift's verification, its denominators' test, the result's reservation and exponent copies, the merge's per-term exponent passes and copy, the rationals' fit, and the lifting's set-up spend per term, limb, exponent, or element as they go, not unspent after the last absorb (log 0138-7)
/// Appends `from`'s exponents at `range` to `out`, `RUN` at a time, each
/// chunk spending a unit of `spend` an exponent at `Site::Finish`, and the
/// first the exponents `out` held before. A stop where the spend stops the
/// text.
fn copy_exponents(
    out: &mut Vec<u32>,
    from: &Exponents,
    range: Range<usize>,
    spend: &mut impl Spend,
) -> Result<(), Stop> {
    let mut values = from.values_in(range);
    let mut copied = out.len();
    loop {
        let before = out.len();
        out.extend(values.by_ref().take(RUN));
        let chunk = out.len() - before;
        copied += chunk;
        spend.spend(copied, Site::Finish)?;
        if chunk < RUN {
            return Ok(());
        }
        copied = 0;
    }
}

/// As a call over Q, with the primes `forced` first: the order named, the
/// budget started, the header read, and `lift`, with `NoTrace`, the
/// reconstruction over the chain, and the learn runs at one prime each
/// (q-learn-time.11). For the crate's unit tests.
#[cfg(test)]
pub(crate) fn lift_text(
    text: &str,
    params: &Params,
    forced: Vec<u64>,
    report: &mut Report,
) -> Result<Ended, Error> {
    lift_text_with(text, params, forced, Reconstruct::Chain, report)
}

// q-rational-time.8 design-checked -- the report counts the coefficients tried that ran the Euclidean algorithm, and a test switch makes a lift run Wang's reconstruction on every coefficient, so that the test code compares the two lifts exactly, not the test code timing the call or counts frozen in it (not measured)
/// As `lift_text`, with the attempts reconstructing as `how` says. The
/// learn runs run at one prime each (q-learn-time.11).
#[cfg(test)]
pub(crate) fn lift_text_with(
    text: &str,
    params: &Params,
    forced: Vec<u64>,
    how: Reconstruct,
    report: &mut Report,
) -> Result<Ended, Error> {
    lift_text_as(
        text,
        params,
        forced,
        how,
        Replays::Pairs,
        Learns::Alone,
        &mut crate::trace::NoTrace,
        report,
    )
}

/// As `lift_text_with`, the replays run as `replays` says, the learn runs
/// as `learns` says, and every run telling `trace` its matrices. The call
/// report's lines of the call, its read, and its end are those
/// `call::call` writes. For the crate's unit tests.
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "the instance, its parameters and forced primes, the choices of the reconstruction, the replays, and the learn runs, and the trace and report the test reads, none of which belongs with another"
)]
pub(crate) fn lift_text_as<T: Trace>(
    text: &str,
    params: &Params,
    forced: Vec<u64>,
    how: Reconstruct,
    replays: Replays,
    learns: Learns,
    trace: &mut T,
    report: &mut Report,
) -> Result<Ended, Error> {
    let start = std::time::Instant::now();
    let mut budget = Budget::new(start, params)?;
    report_call(&mut budget, params, "groebner", T::LISTENS);
    let header = match Header::read(text, &mut budget) {
        Ok(header) => header,
        Err(Unread::Error(error)) => return Err(error),
        Err(Unread::Stop(why)) => {
            return Ok(report_end(&mut budget, stopped(why, Stats::default())));
        }
    };
    header_read(&mut budget, &header, "q", params.options.threads)?;
    let mut primes = Primes::new(params.options.seed, forced);
    let outcome = lift(
        params,
        &params.order,
        &header,
        &mut budget,
        trace,
        &mut primes,
        how,
        replays,
        learns,
        report,
    )?;
    Ok(report_end(&mut budget, outcome))
}
