//! The checker: rules on a result, an instance with its basis and derivation.
//! It shares no code with the rest of grobx save the data structures it reads
//! (`terms::Instance`, `terms::Basis`, `terms::Derivation`;
//! `OBJECTIVES.md`, _Checker_).
//!
//! Over GF(p) and over Q, in the monomial order the call names, the checker
//! gives two verdicts. G is a Gröbner basis of ⟨F⟩ when every generator of F
//! reduces to zero modulo G, every nonzero element of G is a step of the
//! derivation from F, and every S-polynomial the criteria do not excuse
//! reduces to zero modulo G. G is reduced when every element is nonzero and
//! scaled as the canonical basis, and no term of an element is divisible by
//! the leading term of another.
//!
//! Over Q every reduction is exact. An element is scaled over GF(p) when it
//! is monic, and over Q when its coefficients are integers with no common
//! factor and its leading coefficient is positive. Leading terms are taken in
//! the order the call names.

mod cheap;
mod check;
mod combined;
mod divisors;
mod field;
mod gf2x;
mod gfp;
mod heap;
mod narrow;
mod order;
mod poll;
mod poly;
mod q;
mod random;
mod rational;
mod read;
mod table;

#[cfg(test)]
#[path = "tests/suite/main.rs"]
mod tests;

use crate::ErrorBound;
use crate::terms::{Basis, Derivation, Instance};

// f4-gfp.26 practice-checked: cooperative cancellation -- the checker calls a poll between its steps and stops where it answers true, not run on a thread of its own that is abandoned at the deadline
/// Rules on the basis `basis` of the instance `instance`, with the derivation
/// `derivation`: the steps of the derivation are sums of summands q·r, r a
/// generator of the instance or an earlier step, and each nonzero element of
/// G must be the step the derivation names for it, exactly.
///
/// The instance's characteristic chooses the field: 0 is Q, and a prime p
/// below 2^64 is GF(p). Over Q every number is read exactly.
///
/// Leading terms, reductions, and the scale of an element are taken in the
/// monomial order `order`. A matrix that is not an order on the instance's
/// variables is refused with `Error::Order`.
///
/// `poll` is called as the check's work goes: at least once per element of G
/// in the reduced verdict, per generator, per step, per pair of nonzero
/// elements i < j, per point drawn, and once per 4096 units of work. A unit
/// is about the work of one term: a term read, a term written into a sum
/// over GF(p), a product the sum over Q takes, a monomial evaluated at a
/// point. Over Q a product, a quotient, and a gcd of integers count as many
/// units as their limbs ask, save the gcd of an S-pair's two leading
/// coefficients and that of a polynomial's content and denominator, and the
/// quotients by these and by a term's gcd. Work is counted before it is
/// done, save a term read, counted after it. Where `poll` returns true, the
/// check stops, the result is `Ok(None)`, and `poll` is not called again.
///
/// # Errors
///
/// An `Error` where a structure does not fit its instance or does not read,
/// where `order` is not an order on the instance's variables, or
/// `Error::Overflow` where a product the check forms passes `u32`: a
/// multiple in a reduction or an S-polynomial, an lcm of two leading
/// monomials, or a step's term times a generator's.
pub(crate) fn check_polled(
    instance: &Instance,
    basis: &Basis,
    derivation: &Derivation,
    order: &Order,
    mode: Mode,
    poll: &mut dyn FnMut() -> bool,
) -> Result<Option<Verdict>, Error> {
    let poll = &mut poll::Poll::new(poll);
    let verdict = check::check(
        instance,
        basis,
        derivation,
        order,
        check::Plan::Mode(mode),
        poll,
    );
    debug_assert!(
        !matches!(verdict, Ok(None)) || poll.stopped(),
        "the check stopped where the poll did not"
    );
    verdict
}

// checker-bounded.7 design-checked -- the check takes the largest probability of certifying a wrong result as a float, 0 for a check that draws nothing, not a mode with a count of points (not measured)
/// As `check_polled`, at the error bound `error` (`OBJECTIVES.md`,
/// _Checker_): for every input, a wrong result is certified with probability
/// at most `error`, over the checker's draws. They are `ChaCha20`'s output
/// under a seed of 32 bytes from the operating system's random source
/// (`random`), and the bound takes this output for uniform. Below
/// `ErrorBound::FLOOR`, which no draws from such a seed keep, as at `error`
/// 0, the check draws nothing and is `check_polled` in `Mode::Exact`.
///
/// Over GF(p) at a bound that draws, the bound is split in halves. The generators
/// and the S-pairs are checked in L random linear combinations, L the bits
/// of 2/`error` over the bits of p rounded down, rounded up, at most 256;
/// where one combination does not reduce to zero, the exact stages rule.
/// The derivation is checked at k random points, over GF(2) points of
/// GF(2^64), k the least with (d/q)^k ≤ `error`/2, d the largest degree
/// bound of an element and its step, deg q + deg r over a step's summands,
/// and q the size of the points' field, at most 256; where d reaches q or k
/// passes 256, the derivation is expanded.
///
/// Over Q the generators and the S-pairs are checked in two random
/// combinations modulo each of k primes uniform in [2^61, 2^62) that
/// divide no leading coefficient of G and no denominator of F, k from a
/// bound on the primes that divide every numerator of a nonzero normal
/// form: (b + C·(log2(A + B) + 1))/61 of them for a polynomial of b bits, C
/// the monomials its full reduction reaches, A the largest leading
/// coefficient of G and B its largest coefficient, among 3.8·10^16 primes.
/// The derivation is read at points, each modulo a prime of its own from the
/// same range, a point whose prime divides a denominator drawn again; a
/// point passes a false identity of degree d with probability at most
/// d/2^61 plus the share of the primes that divide its numerator, whose
/// bits are bounded as the derivation is read: a step's largest coefficient
/// by its summands' 1-norms times their references', and the common
/// denominator by the product of every denominator read, of F, and of G.
///
/// At a bound that draws, `poll` is called per generator only where the
/// exact stages rule, and per prime over Q as the combinations are checked.
///
/// # Errors
///
/// As `check_polled`, `Error::Bound` where `error` is not a float in
/// [0, 1), and at a bound that draws `Error::Random` where the operating
/// system's random source fails.
pub(crate) fn certify_polled(
    instance: &Instance,
    basis: &Basis,
    derivation: &Derivation,
    order: &Order,
    error: f64,
    poll: &mut dyn FnMut() -> bool,
) -> Result<Option<Verdict>, Error> {
    let plan = plan(error)?;
    let poll = &mut poll::Poll::new(poll);
    let verdict = check::check(instance, basis, derivation, order, plan, poll);
    debug_assert!(
        !matches!(verdict, Ok(None)) || poll.stopped(),
        "the check stopped where the poll did not"
    );
    verdict
}

/// The plan of a check at the error bound `error`, which draws a seed where
/// the bound is `ErrorBound::FLOOR` or above.
fn plan(error: f64) -> Result<check::Plan, Error> {
    if !(0.0..1.0).contains(&error) {
        return Err(Error::Bound);
    }
    if error < ErrorBound::FLOOR {
        return Ok(check::Plan::Mode(Mode::Exact));
    }
    let seed = random::os_seed()?;
    Ok(check::Plan::Bounded { error, seed })
}

// checker-orders.2 cited-checked: robbiano-1985 Theorems 4 and 5, via bachmann-1998 §2.1 -- every term ordering is given by orthogonal u_1, …, u_s ∈ R^n, s ≤ n: v > w ⇔ (v·u_1, …, v·u_s) >_lex (w·u_1, …, w·u_s)
/// A monomial order on the instance's variables, numbered in the order the
/// instance lists them, the first numbered 0.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Order {
    /// a > b where deg a > deg b, or the degrees are equal and the last
    /// variable whose exponents differ has the smaller exponent in a.
    Grevlex,
    /// a > b where the first variable whose exponents differ has the larger
    /// exponent in a.
    Lex,
    /// The order of the n × n integer matrix M whose rows these are: a > b
    /// where the first nonzero entry of M·(a − b) is positive. Column j
    /// belongs to variable j. M is nonsingular, and the first nonzero entry
    /// of every column is positive. Block and elimination orders are given
    /// this way.
    Matrix(Vec<Vec<i64>>),
}

/// How the ⟨G⟩ ⊆ ⟨F⟩ direction is checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Mode {
    /// Every step of the derivation is expanded, and every nonzero element
    /// of G is the step the derivation names for it.
    Exact,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Verdict {
    /// Whether G is a Gröbner basis of ⟨F⟩, or the first flaw found.
    pub groebner: Result<(), Flaw>,
    /// Whether G is reduced, or the first flaw found.
    pub reduced: Result<(), Flaw>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Flaw {
    /// Generator j does not reduce to zero modulo G.
    Generator(usize),
    /// The derivation does not name one step per element of G.
    Shape,
    /// The derivation does not make element i from F: it is not the step
    /// the derivation names for it.
    Cofactors(usize),
    /// The S-polynomial of elements i < j does not reduce to zero modulo G.
    SPair(usize, usize),
    /// Element i is zero or not scaled as the canonical basis: over
    /// GF(p) monic, over Q with integer coefficients that have no common
    /// factor and a positive leading coefficient, leading in the order the
    /// call names.
    Scale(usize),
    /// A term of `element` is divisible by the leading term of `by`.
    Divisible { element: usize, by: usize },
}

/// The structure an error was found in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Instance,
    Basis,
    Derivation,
}

/// Why the checker cannot rule. `at` counts from 1: the generator, the
/// element, or the step.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Error {
    /// The structure does not fit its instance: `expected` should stand at
    /// `at`, or the structure as a whole where `at` is 0.
    Structure {
        part: Part,
        at: usize,
        expected: &'static str,
    },
    /// The characteristic is neither 0 nor a prime below 2^64.
    Characteristic,
    /// A term of the instance whose degree passes 2^31 − 1, or an exponent
    /// or a degree past `u32` in the basis, the derivation, or a product.
    Overflow { part: Part, at: usize },
    /// A denominator has no inverse: it is 0 mod p, or over Q it is 0.
    NoInverse { part: Part, at: usize },
    /// The order is a matrix that is not n × n for the instance's n
    /// variables, is singular, or has a column whose first nonzero entry is
    /// negative.
    Order,
    /// The error bound of `certify_polled` is not a float in [0, 1).
    Bound,
    /// The operating system's random source failed, with its message.
    #[cfg_attr(
        all(target_arch = "wasm32", target_os = "unknown"),
        allow(
            dead_code,
            reason = "the page's import, this target's random source, returns no failure"
        )
    )]
    Random(String),
}
