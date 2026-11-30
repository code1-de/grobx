//! Reads the instance, the basis, and the derivation from grobx's own data
//! structures (`terms::Instance`, `terms::Basis`, `terms::Derivation`), the
//! only code of grobx the checker shares.
//!
//! A coefficient is an integer or a fraction of two, whose limbs become
//! decimal digits for `Numbers`: its arithmetic and its units of work count
//! digits. A term's degree is at most 2^31 − 1 in the instance and at most
//! `u32::MAX` in the basis and the derivation.
//!
//! A structure that does not fit its instance is refused with
//! `Error::Structure`. Positions count from 1: the generator, the element,
//! or the step.

use crate::checker::field;
use crate::checker::narrow::Narrow;
use crate::checker::order::Cmp;
use crate::checker::poll::Poll;
use crate::checker::{Error, Order, Part};
use crate::terms::{Basis, Coefficient, Derivation, Instance, Read as Given};

/// Digits of a term's coefficient that count as one unit of work beside the
/// term's own (`Poll`).
const DIGITS: usize = 16;

/// The largest power of 10 below 2^64, and its exponent.
const CHUNK: u64 = 10_000_000_000_000_000_000;
const CHUNK_DIGITS: usize = 19;

/// An instance term's largest degree, 2^31 − 1, half of `u32::MAX`: the
/// bound of the engine's widest format, in which a sum of two degrees fits
/// a u32.
const INSTANCE_DEGREE: u64 = (u32::MAX / 2) as u64;

// checker-stop-latency.9 design-checked -- the `Numbers` functions take the poll as a parameter, not a poll held in `Eval` behind a `RefCell` or a `Numbers` wrapper that holds the poll for the exact reading (not measured)
/// The arithmetic a side of the checker reads its numbers with: GF(p)'s
/// residues, Q's fractions, or a summand's values at the
/// points (`cheap::Eval`). Each function counts the work of its arithmetic
/// with `poll` before it does it: over Q a product, a quotient, and a gcd
/// as `rational::cost` and `rational::gcd_cost` count them, save the
/// quotients by a term's gcd, and in `finish` the gcd of the content and
/// the denominator and the quotients by it, over GF(p) an
/// inverse `gfp::INVERSE` units, at points a term at a point a
/// unit, and 19 digits of a numerator, and over Q of a denominator, a unit
/// at each point over Q and once for all points over GF(p), over Q with a
/// denominator's inverse `gfp::INVERSE` units at
/// each point, and `finish` the comparisons of its order test. Once `poll`
/// has stopped, what it computes means nothing.
pub trait Numbers {
    /// A term's coefficient while the term is read.
    type Term;
    /// A polynomial's terms as they are read.
    type Terms: Default;
    /// A polynomial once read.
    type Poly: Default;
    fn one(&self) -> Self::Term;
    /// c times the integer whose decimal digits are `digits`.
    fn times(&self, c: &mut Self::Term, digits: &[u8], poll: &mut Poll);
    /// c over the integer whose decimal digits are `digits`; None where that
    /// integer has no inverse.
    fn over(&self, c: &mut Self::Term, digits: &[u8], poll: &mut Poll) -> Option<()>;
    /// Appends c·m, negated where `negative`, unless c is zero.
    fn push(
        &self,
        terms: &mut Self::Terms,
        m: &[u32],
        c: Self::Term,
        negative: bool,
        poll: &mut Poll,
    );
    /// The sum of `terms` into `out`, its terms in the ring's order, and
    /// `terms` emptied.
    fn finish(&self, terms: &mut Self::Terms, ring: &Ring, out: &mut Self::Poly, poll: &mut Poll);
}

/// The variables and the characteristic of an instance, and the order the
/// check rules in.
pub struct Ring {
    /// p for GF(p), a prime below 2^64, or 0 for Q.
    pub characteristic: u64,
    /// The width of a monomial: the degree and one exponent per variable.
    pub w: usize,
    pub order: Cmp,
}

/// The ring of `instance` and `order` resolved against its variables:
/// `Error::Structure` where the instance has no variable,
/// `Error::Characteristic` unless its characteristic is 0 or a prime below
/// 2^64, `Error::Order` where `order` is no order on its variables.
pub fn ring(instance: &Instance, order: &Order) -> Result<Ring, Error> {
    let n = instance.variables();
    if n == 0 {
        return Err(Error::Structure {
            part: Part::Instance,
            at: 0,
            expected: "a variable",
        });
    }
    let p = instance.characteristic();
    // instance-grammar-agreement.3 design-checked -- a characteristic that is neither 0 nor a prime below 2^64 is refused as the instance is read, not left untested with a missing inverse an error where it is needed (checker-gfp.5, withdrawn) (not measured)
    if p != 0 && !field::is_prime(p) {
        return Err(Error::Characteristic);
    }
    Ok(Ring {
        characteristic: p,
        w: n + 1,
        order: Cmp::new(order, n)?,
    })
}

/// A coefficient as the structures give it: the integer's or the
/// fraction's limbs, little-endian.
#[derive(Clone, Copy)]
enum Coef<'a> {
    Integer {
        negative: bool,
        magnitude: &'a [u64],
    },
    Fraction {
        negative: bool,
        numerator: &'a [u64],
        denominator: &'a [u64],
    },
}

/// The decimal digits of integers given as limbs, and the buffers that
/// make them.
#[derive(Default)]
struct Digits {
    out: Vec<u8>,
    limbs: Vec<u64>,
    chunks: Vec<u64>,
}

impl Digits {
    /// The digits of the integer whose little-endian limbs are `limbs`, the
    /// most significant first: `0` for no limb or zero limbs.
    fn of(&mut self, limbs: &[u64]) -> &[u8] {
        self.out.clear();
        self.limbs.clear();
        self.limbs.extend_from_slice(limbs);
        self.chunks.clear();
        trim(&mut self.limbs);
        while !self.limbs.is_empty() {
            let mut rest = 0u128;
            for limb in self.limbs.iter_mut().rev() {
                let cur = rest << 64 | u128::from(*limb);
                *limb = (cur / u128::from(CHUNK)).narrow();
                rest = cur % u128::from(CHUNK);
            }
            self.chunks.push(rest.narrow());
            trim(&mut self.limbs);
        }
        match self.chunks.split_last() {
            None => self.out.push(b'0'),
            Some((&top, below)) => {
                push_chunk(&mut self.out, top, false);
                for &chunk in below.iter().rev() {
                    push_chunk(&mut self.out, chunk, true);
                }
            }
        }
        &self.out
    }
}

fn trim(limbs: &mut Vec<u64>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

/// `v` in decimal, padded to `CHUNK_DIGITS` digits where `pad`.
fn push_chunk(out: &mut Vec<u8>, mut v: u64, pad: bool) {
    let mut buf = [b'0'; CHUNK_DIGITS];
    let mut at = CHUNK_DIGITS;
    while v != 0 {
        at -= 1;
        let digit: u8 = (v % 10).narrow();
        buf[at] = b'0' + digit;
        v /= 10;
    }
    out.extend_from_slice(&buf[if pad { 0 } else { at }..]);
}

/// What a reading keeps from term to term: a term's exponents and digits,
/// and a polynomial's terms.
struct Reader<N: Numbers> {
    part: Part,
    /// The largest degree of a term.
    bound: u64,
    exps: Vec<u32>,
    terms: N::Terms,
    digits: Digits,
}

impl<N: Numbers> Reader<N> {
    fn new(part: Part, bound: u64) -> Reader<N> {
        Reader {
            part,
            bound,
            exps: Vec::new(),
            terms: N::Terms::default(),
            digits: Digits::default(),
        }
    }

    /// The term of position `at` with the exponents `exponents` and the
    /// coefficient `coef`, appended to the polynomial being read unless the
    /// coefficient is zero. A degree past the bound is `Error::Overflow`
    /// once the term is read, a denominator without an inverse
    /// `Error::NoInverse`.
    fn term(
        &mut self,
        ring: &Ring,
        numbers: &N,
        at: usize,
        exponents: impl Iterator<Item = u64>,
        coef: Coef<'_>,
        poll: &mut Poll,
    ) -> Result<(), Error> {
        self.exps.clear();
        self.exps.resize(ring.w, 0);
        let mut degree = 0u64;
        for (v, e) in exponents.enumerate() {
            debug_assert!(v + 1 < ring.w, "an exponent per variable");
            degree = degree.saturating_add(e);
            self.exps[1 + v] = e.min(u64::from(u32::MAX)).narrow();
        }
        let mut c = numbers.one();
        let (negative, numerator, denominator) = match coef {
            Coef::Integer {
                negative,
                magnitude,
            } => (negative, magnitude, None),
            Coef::Fraction {
                negative,
                numerator,
                denominator,
            } => (negative, numerator, Some(denominator)),
        };
        let digits = self.digits.of(numerator);
        let mut read = digits.len();
        numbers.times(&mut c, digits, poll);
        if let Some(denominator) = denominator.filter(|&d| d != [1]) {
            let digits = self.digits.of(denominator);
            read += digits.len();
            numbers.over(&mut c, digits, poll).ok_or(Error::NoInverse {
                part: self.part,
                at,
            })?;
        }
        if degree > self.bound {
            return Err(Error::Overflow {
                part: self.part,
                at,
            });
        }
        // Every exponent is at most the degree, so none saturated.
        self.exps[0] = degree.narrow();
        numbers.push(&mut self.terms, &self.exps, c, negative, poll);
        poll.count(1 + read / DIGITS);
        Ok(())
    }

    /// As `term`, the coefficient an instance's or a derivation's.
    fn given(
        &mut self,
        ring: &Ring,
        numbers: &N,
        at: usize,
        exponents: impl Iterator<Item = u64>,
        given: Given<'_>,
        poll: &mut Poll,
    ) -> Result<(), Error> {
        match given {
            Given::Integer(v) => self.term(
                ring,
                numbers,
                at,
                exponents,
                Coef::Integer {
                    negative: false,
                    magnitude: &[v],
                },
                poll,
            ),
            Given::Rational {
                negative,
                numerator,
                denominator,
            } => self.term(
                ring,
                numbers,
                at,
                exponents,
                Coef::Fraction {
                    negative,
                    numerator,
                    denominator,
                },
                poll,
            ),
        }
    }

    /// As `term`, the coefficient a basis element's.
    fn basis(
        &mut self,
        ring: &Ring,
        numbers: &N,
        at: usize,
        exponents: impl Iterator<Item = u64>,
        coefficient: Coefficient<'_>,
        poll: &mut Poll,
    ) -> Result<(), Error> {
        let coef = match coefficient {
            Coefficient::Residue(v) => {
                return self.term(
                    ring,
                    numbers,
                    at,
                    exponents,
                    Coef::Integer {
                        negative: false,
                        magnitude: &[v],
                    },
                    poll,
                );
            }
            Coefficient::Integer {
                negative,
                magnitude,
            } => Coef::Integer {
                negative,
                magnitude,
            },
            Coefficient::Rational {
                negative,
                numerator,
                denominator,
            } => Coef::Fraction {
                negative,
                numerator,
                denominator,
            },
        };
        self.term(ring, numbers, at, exponents, coef, poll)
    }

    /// The polynomial of the terms read since the last, into `out`.
    fn finish(&mut self, ring: &Ring, numbers: &N, out: &mut N::Poly, poll: &mut Poll) {
        numbers.finish(&mut self.terms, ring, out, poll);
    }
}

/// The generators of an instance. Where `poll` stops, the reading ends
/// there, and the generators mean nothing.
pub fn generators<N: Numbers>(
    instance: &Instance,
    ring: &Ring,
    numbers: &N,
    poll: &mut Poll,
) -> Result<Vec<N::Poly>, Error> {
    let mut reader = Reader::<N>::new(Part::Instance, INSTANCE_DEGREE);
    let mut out = Vec::new();
    for (g, terms) in instance.generators().enumerate() {
        for t in terms {
            reader.given(
                ring,
                numbers,
                g + 1,
                instance.exponents(t).iter().copied(),
                instance.coefficient(t),
                poll,
            )?;
            if poll.stopped() {
                return Ok(out);
            }
        }
        let mut p = N::Poly::default();
        reader.finish(ring, numbers, &mut p, poll);
        if poll.stopped() {
            return Ok(out);
        }
        out.push(p);
    }
    Ok(out)
}

/// The elements of the basis `basis`. Where `poll` stops, the reading ends
/// there, and the basis means nothing.
pub fn basis<N: Numbers>(
    basis: &Basis,
    ring: &Ring,
    numbers: &N,
    poll: &mut Poll,
) -> Result<Vec<N::Poly>, Error> {
    if basis.variables() + 1 != ring.w {
        return Err(Error::Structure {
            part: Part::Basis,
            at: 0,
            expected: "the instance's variables",
        });
    }
    if basis.over_q() != (ring.characteristic == 0) {
        return Err(Error::Structure {
            part: Part::Basis,
            at: 0,
            expected: "coefficients of the instance's field",
        });
    }
    let mut reader = Reader::<N>::new(Part::Basis, u64::from(u32::MAX));
    let mut out = Vec::with_capacity(basis.len());
    for (i, element) in basis.elements().enumerate() {
        for term in element.terms() {
            reader.basis(
                ring,
                numbers,
                i + 1,
                term.exponents.iter().map(|&e| u64::from(e)),
                term.coefficient,
                poll,
            )?;
            if poll.stopped() {
                return Ok(out);
            }
        }
        let mut p = N::Poly::default();
        reader.finish(ring, numbers, &mut p, poll);
        if poll.stopped() {
            return Ok(out);
        }
        out.push(p);
    }
    Ok(out)
}

/// What a summand of a derivation's step multiplies: generator j of the
/// instance or step i of the derivation, both counted from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ref {
    Generator(usize),
    Step(usize),
}

/// One summand q·r of a step.
pub struct Summand<P> {
    pub r: Ref,
    pub q: P,
}

impl<P: Default> Default for Summand<P> {
    fn default() -> Summand<P> {
        Summand {
            r: Ref::Generator(0),
            q: P::default(),
        }
    }
}

/// The steps of a derivation, read one at a time. Step k is the k-th,
/// counted from 0. A term's source `i << 1 | 1` names an earlier step, i < k,
/// and `j << 1` a generator of the instance; the terms of a step that
/// follow one another with one source are one summand. The derivation's
/// `basis` names a step for each element of G, in G's order.
pub struct Steps<'a, N: Numbers> {
    derivation: &'a Derivation,
    /// The steps read so far.
    count: usize,
    /// The instance's generators.
    generators: usize,
    reader: Reader<N>,
}

impl<'a, N: Numbers> Steps<'a, N> {
    pub fn new(
        derivation: &'a Derivation,
        ring: &Ring,
        generators: usize,
    ) -> Result<Steps<'a, N>, Error> {
        if derivation.variables() + 1 != ring.w {
            return Err(Error::Structure {
                part: Part::Derivation,
                at: 0,
                expected: "the instance's variables",
            });
        }
        Ok(Steps {
            derivation,
            count: 0,
            generators,
            reader: Reader::new(Part::Derivation, u64::from(u32::MAX)),
        })
    }

    /// Reads the next step's summands into the front of `summands`, and
    /// returns the step's position and how many summands it has; None after
    /// the last step. Where `poll` stops, the reading ends there, and the
    /// step means nothing.
    pub fn next(
        &mut self,
        ring: &Ring,
        numbers: &N,
        summands: &mut Vec<Summand<N::Poly>>,
        poll: &mut Poll,
    ) -> Result<Option<(usize, usize)>, Error> {
        let k = self.count;
        if k == self.derivation.len() {
            return Ok(None);
        }
        let at = k + 1;
        let terms = self.derivation.step_terms(k);
        let mut n = 0;
        let mut t = terms.start;
        while t < terms.end {
            let source = self.derivation.term_source(t);
            let mut end = t + 1;
            while end < terms.end && self.derivation.term_source(end) == source {
                end += 1;
            }
            if summands.len() == n {
                summands.push(Summand::default());
            }
            let summand = &mut summands[n];
            summand.r = self.reference(source, at)?;
            for u in t..end {
                self.reader.given(
                    ring,
                    numbers,
                    at,
                    self.derivation.exponents(u).iter().map(|&e| u64::from(e)),
                    self.derivation.coefficient(u),
                    poll,
                )?;
                if poll.stopped() {
                    return Ok(Some((at, n + 1)));
                }
            }
            self.reader.finish(ring, numbers, &mut summand.q, poll);
            n += 1;
            if poll.stopped() {
                return Ok(Some((at, n)));
            }
            t = end;
        }
        self.count += 1;
        Ok(Some((at, n)))
    }

    /// The step of each element of G, once every step is read.
    pub fn basis(&self) -> Result<&'a [usize], Error> {
        let basis = self.derivation.basis();
        for (m, &step) in basis.iter().enumerate() {
            if step >= self.count {
                return Err(Error::Structure {
                    part: Part::Derivation,
                    at: m + 1,
                    expected: "a step of the derivation for each element",
                });
            }
        }
        Ok(basis)
    }

    /// The reference a term's `source` names, from the step at position
    /// `at`: a generator of the instance, or an earlier step.
    fn reference(&self, source: u64, at: usize) -> Result<Ref, Error> {
        // An index past usize names no step and no generator either.
        let index = usize::try_from(source >> 1).unwrap_or(usize::MAX);
        if source & 1 == 1 {
            if index < at - 1 {
                Ok(Ref::Step(index))
            } else {
                Err(Error::Structure {
                    part: Part::Derivation,
                    at,
                    expected: "an earlier step",
                })
            }
        } else if index < self.generators {
            Ok(Ref::Generator(index))
        } else {
            Err(Error::Structure {
                part: Part::Derivation,
                at,
                expected: "a generator of the instance",
            })
        }
    }
}
