//! Instances and bases as terms: per term an exponent vector and a
//! coefficient, the form a caller that holds its polynomials in memory
//! hands over and takes back in place of the instance text and the basis
//! text (`groebner_terms`, `Output::Terms`).

use std::fmt;
use std::ops::Range;

use num_bigint::{BigInt, BigUint};
use num_traits::Zero;

use crate::blocks;
use crate::budget::{Budget, Site};
use crate::cofactors::DerivationImage;
use crate::field::Field;
use crate::limbs::{big, is_negative};
use crate::module::Module;
use crate::monomial::Format;
use crate::poly::Poly;
use crate::rational::Rational;
use crate::table::Table;
use crate::text::CHUNK;
use crate::{BadGenerator, Stop};

/// An instance as terms: generators on `variables` variables, named `x0`,
/// `x1`, … in the order of each exponent vector, the first the largest in
/// every order, over GF(p) or over Q. A generator is the terms pushed
/// since the generator before it ended; the terms after the last end form
/// the last generator, where there are any. A call reads it as it reads an
/// instance text: like terms are added, zero terms are dropped, and a
/// generator's terms may come in any order. An error of the call that a
/// generator causes names it by `BadGenerator`, the string written from its
/// terms on these variables.
#[derive(Clone, Debug)]
pub struct Instance {
    variables: usize,
    characteristic: u64,
    /// Per generator ended, the end of its terms.
    ends: Vec<usize>,
    /// `variables` exponents per term, term after term.
    exponents: Vec<u64>,
    coefficients: Coefs,
}

/// A term's coefficient as pushed: an integer of one limb, or a rational
/// whose numerator is `limbs[start..split]` and whose denominator is
/// `limbs[split..end]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Given {
    Integer(u64),
    Rational {
        negative: bool,
        start: usize,
        split: usize,
        end: usize,
    },
}

/// The coefficients of an instance's or a derivation's terms, term after
/// term.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Coefs {
    given: Vec<Given>,
    /// The limbs of every rational coefficient's numerator and denominator.
    limbs: Vec<u64>,
}

impl Coefs {
    fn len(&self) -> usize {
        self.given.len()
    }

    fn push_integer(&mut self, coefficient: u64) {
        self.given.push(Given::Integer(coefficient));
    }

    fn push_rational(&mut self, negative: bool, numerator: &[u64], denominator: &[u64]) {
        let start = self.limbs.len();
        self.limbs.extend_from_slice(numerator);
        let split = self.limbs.len();
        self.limbs.extend_from_slice(denominator);
        self.given.push(Given::Rational {
            negative,
            start,
            split,
            end: self.limbs.len(),
        });
    }

    /// Appends `coefficient`, a non-negative integer of one limb as
    /// `push_integer` holds it.
    fn push(&mut self, coefficient: Coefficient<'_>) {
        match coefficient {
            Coefficient::Residue(value)
            | Coefficient::Integer {
                negative: false,
                magnitude: &[value],
            } => self.push_integer(value),
            Coefficient::Integer {
                negative,
                magnitude,
            } => self.push_rational(negative, magnitude, &[1]),
            Coefficient::Rational {
                negative,
                numerator,
                denominator,
            } => self.push_rational(negative, numerator, denominator),
        }
    }

    fn get(&self, t: usize) -> Read<'_> {
        match self.given[t] {
            Given::Integer(v) => Read::Integer(v),
            Given::Rational {
                negative,
                start,
                split,
                end,
            } => Read::Rational {
                negative,
                numerator: &self.limbs[start..split],
                denominator: &self.limbs[split..end],
            },
        }
    }
}

/// A term's coefficient as the call reads it.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Read<'a> {
    Integer(u64),
    /// `±numerator/denominator`, each little-endian 64-bit limbs.
    Rational {
        negative: bool,
        numerator: &'a [u64],
        denominator: &'a [u64],
    },
}

impl Instance {
    /// No generator, on `variables` variables, over GF(p) for a prime
    /// `characteristic` below 2^64 or over Q for 0. The call refuses a
    /// characteristic that is neither as `Error::Characteristic`, no
    /// variable as `Error::Unsupported`, and more variables than a u32 id
    /// numbers as `Error::Size`.
    #[must_use]
    pub fn new(variables: usize, characteristic: u64) -> Instance {
        Instance {
            variables,
            characteristic,
            ends: Vec::new(),
            exponents: Vec::new(),
            coefficients: Coefs::default(),
        }
    }

    #[must_use]
    pub fn variables(&self) -> usize {
        self.variables
    }

    /// The prime, or 0 for Q.
    #[must_use]
    pub fn characteristic(&self) -> u64 {
        self.characteristic
    }

    /// Ends the generator of the terms pushed since the last end, the zero
    /// generator where there are none.
    pub fn end_generator(&mut self) {
        self.ends.push(self.coefficients.len());
    }

    /// Appends a term whose coefficient is the integer `coefficient`, and
    /// returns its exponents, all 0, for the caller to set.
    pub fn push_integer(&mut self, coefficient: u64) -> &mut [u64] {
        self.coefficients.push_integer(coefficient);
        self.term_exponents()
    }

    /// Appends a term whose coefficient is `±numerator/denominator`, each
    /// little-endian 64-bit limbs, a minus where `negative`, and returns its
    /// exponents, all 0, for the caller to set. No limb or zero limbs write
    /// 0; the call refuses a denominator 0 as `Error::NoInverse` in the
    /// generator.
    pub fn push_rational(
        &mut self,
        negative: bool,
        numerator: &[u64],
        denominator: &[u64],
    ) -> &mut [u64] {
        self.coefficients
            .push_rational(negative, numerator, denominator);
        self.term_exponents()
    }

    /// Appends the generator of the terms `source` hands over, and ends it.
    ///
    /// # Errors
    ///
    /// `source`'s, which leaves the terms before it pushed and the generator
    /// open.
    #[doc(hidden)]
    pub fn read<S: TermSource>(&mut self, source: &mut S) -> Result<(), S::Error> {
        loop {
            let at = self.exponents.len();
            self.exponents.resize(at + self.variables, 0);
            match source.next(&mut self.exponents[at..]) {
                Ok(Some(coefficient)) => self.coefficients.push(coefficient),
                Ok(None) => {
                    self.exponents.truncate(at);
                    self.end_generator();
                    return Ok(());
                }
                Err(e) => {
                    self.exponents.truncate(at);
                    return Err(e);
                }
            }
        }
    }

    /// The exponents of a term just pushed, all 0.
    fn term_exponents(&mut self) -> &mut [u64] {
        let at = self.exponents.len();
        self.exponents.resize(at + self.variables, 0);
        &mut self.exponents[at..]
    }

    /// Each generator's terms, the last one's too where it was not ended.
    pub(crate) fn generators(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let terms = self.coefficients.len();
        let open = self.ends.last().map_or(0, |&e| e) < terms;
        let mut start = 0;
        self.ends
            .iter()
            .copied()
            .chain(open.then_some(terms))
            .map(move |end| {
                let range = start..end;
                start = end;
                range
            })
    }

    /// Term `t`'s exponents, `variables` of them.
    pub(crate) fn exponents(&self, t: usize) -> &[u64] {
        &self.exponents[t * self.variables..(t + 1) * self.variables]
    }

    /// Term `t`'s coefficient.
    pub(crate) fn coefficient(&self, t: usize) -> Read<'_> {
        self.coefficients.get(t)
    }

    /// Generator `g` as an error names it: its terms as pushed, in the
    /// spelling of an instance text on the variables `x0`, `x1`, …, and `0`
    /// where it has none.
    pub(crate) fn bad(&self, g: usize) -> BadGenerator {
        let terms = self.generators().nth(g).unwrap_or(0..0);
        BadGenerator::new(
            g,
            Written {
                instance: self,
                terms,
            },
        )
    }
}

/// The terms `terms` of `instance`, as `Instance::bad` writes them.
struct Written<'a> {
    instance: &'a Instance,
    terms: Range<usize>,
}

impl fmt::Display for Written<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return f.write_str("0");
        }
        let one = BigUint::from(1u8);
        for t in self.terms.clone() {
            let (negative, numerator, denominator) = match self.instance.coefficient(t) {
                Read::Integer(v) => (false, BigUint::from(v), one.clone()),
                Read::Rational {
                    negative,
                    numerator,
                    denominator,
                } => (negative, big(numerator), big(denominator)),
            };
            if negative {
                f.write_str("-")?;
            } else if t > self.terms.start {
                f.write_str("+")?;
            }
            let exponents = self.instance.exponents(t);
            let constant = exponents.iter().all(|&e| e == 0);
            let mut separator = "";
            if constant || numerator != one || denominator != one {
                write!(f, "{numerator}")?;
                if denominator != one {
                    write!(f, "/{denominator}")?;
                }
                separator = "*";
            }
            for (i, &e) in exponents.iter().enumerate().filter(|&(_, &e)| e != 0) {
                write!(f, "{separator}x{i}")?;
                if e != 1 {
                    write!(f, "^{e}")?;
                }
                separator = "*";
            }
        }
        Ok(())
    }
}

/// A reduced Gröbner basis as terms: its elements in the order of the
/// basis text, increasing by their leading monomials, each with its terms
/// in decreasing order, as the basis text writes them. Over GF(p) each element is monic, a coefficient its
/// residue in [1, p). Over Q each element's coefficients are integers with
/// no common factor, the leading one positive, as the basis text writes
/// them. The zero ideal's basis has no element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Basis {
    // Boxed, so that `Outcome`, which every call returns, a text's among
    // them, grows by a word and not by the basis's vectors.
    data: Box<BasisData>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BasisData {
    variables: usize,
    /// Per element, the end of its terms.
    ends: Vec<usize>,
    /// `variables` exponents per term, term after term.
    exponents: Vec<u32>,
    coefficients: Coefficients,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Coefficients {
    Residues(Vec<u64>),
    /// Per term its sign and the end of its magnitude's limbs in `limbs`,
    /// which starts where the term before's ends.
    Integers {
        negative: Vec<bool>,
        ends: Vec<usize>,
        limbs: Vec<u64>,
    },
    /// The cofactors' over Q: per term its sign, and the ends of its
    /// numerator's and its denominator's limbs in `limbs`, the numerator's
    /// starting where the term before's denominator ends.
    Rationals {
        negative: Vec<bool>,
        numerators: Vec<usize>,
        denominators: Vec<usize>,
        limbs: Vec<u64>,
    },
}

/// The terms of one generator, as a bridge to another package's polynomials
/// hands them to `Instance::read`. For grobx's own bridges: it may change in
/// any release.
#[doc(hidden)]
pub trait TermSource {
    type Error;

    /// Writes the next term's exponents into `exponents`, one per variable
    /// and all 0 on entry, and returns its coefficient; None after the last
    /// term. The coefficient is taken as `Instance::push_integer` and
    /// `Instance::push_rational` take one: a residue or an integer need not
    /// be reduced, nor a rational be in lowest terms.
    ///
    /// # Errors
    ///
    /// The source's own, where it cannot read the term.
    fn next(&mut self, exponents: &mut [u64]) -> Result<Option<Coefficient<'_>>, Self::Error>;
}

/// One polynomial of a result, as a bridge to another package's polynomials
/// takes it from `Element::write`: `begin`, every term in decreasing order,
/// `end`. For grobx's own bridges: it may change in any release.
#[doc(hidden)]
pub trait TermSink {
    type Error;

    /// Starts a polynomial of `terms` terms, 0 for the zero polynomial.
    ///
    /// # Errors
    ///
    /// The sink's own, where it cannot take the polynomial.
    fn begin(&mut self, terms: usize) -> Result<(), Self::Error>;

    /// Takes the next term, its coefficient as the result holds it: over Q
    /// a basis element's is an integer, which the sink normalizes as its
    /// package wants it.
    ///
    /// # Errors
    ///
    /// The sink's own, where it cannot take the term.
    fn term(&mut self, exponents: &[u32], coefficient: Coefficient<'_>) -> Result<(), Self::Error>;

    /// Ends the polynomial.
    ///
    /// # Errors
    ///
    /// The sink's own, where it cannot finish the polynomial.
    fn end(&mut self) -> Result<(), Self::Error>;
}

/// A term's coefficient, as a `TermSource` hands it over, and in a basis, in
/// the cofactors, or in a derivation, whose forms the variants describe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coefficient<'a> {
    /// Over GF(p): the residue, in [1, p).
    Residue(u64),
    /// Over Q: the integer, its magnitude little-endian 64-bit limbs with
    /// no zero limb at the top.
    Integer {
        negative: bool,
        magnitude: &'a [u64],
    },
    /// Over Q, in the cofactors and the derivation (`Cofactors`,
    /// `Derivation`): `±numerator / denominator` in lowest terms, each
    /// little-endian 64-bit limbs with no zero limb at the top, the
    /// denominator 1 for an integer.
    Rational {
        negative: bool,
        numerator: &'a [u64],
        denominator: &'a [u64],
    },
}

/// A term of a basis element, of a cofactor, or of a summand's polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Term<'a> {
    pub exponents: &'a [u32],
    pub coefficient: Coefficient<'a>,
}

/// An element of a basis.
#[derive(Clone, Copy, Debug)]
pub struct Element<'a> {
    basis: &'a Basis,
    start: usize,
    end: usize,
}

impl Basis {
    fn new(data: BasisData) -> Basis {
        Basis {
            data: Box::new(data),
        }
    }

    #[must_use]
    pub fn variables(&self) -> usize {
        self.data.variables
    }

    /// The elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.ends.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.ends.is_empty()
    }

    /// Whether the basis is over Q, its coefficients integers.
    #[must_use]
    pub fn over_q(&self) -> bool {
        match self.data.coefficients {
            Coefficients::Residues(_) => false,
            Coefficients::Integers { .. } | Coefficients::Rationals { .. } => true,
        }
    }

    /// Element `i`, None past the last.
    #[must_use]
    pub fn element(&self, i: usize) -> Option<Element<'_>> {
        let ends = &self.data.ends;
        let end = *ends.get(i)?;
        let start = match i.checked_sub(1) {
            Some(before) => ends[before],
            None => 0,
        };
        Some(Element {
            basis: self,
            start,
            end,
        })
    }

    /// Every element, in order.
    pub fn elements(&self) -> impl Iterator<Item = Element<'_>> {
        (0..self.len()).filter_map(|i| self.element(i))
    }

    /// Term `t` of the basis, counted over every element.
    fn term(&self, t: usize) -> Term<'_> {
        let data = &*self.data;
        let n = data.variables;
        let coefficient = match &data.coefficients {
            Coefficients::Residues(values) => Coefficient::Residue(values[t]),
            Coefficients::Integers {
                negative,
                ends,
                limbs,
            } => {
                let start = match t.checked_sub(1) {
                    Some(before) => ends[before],
                    None => 0,
                };
                Coefficient::Integer {
                    negative: negative[t],
                    magnitude: &limbs[start..ends[t]],
                }
            }
            Coefficients::Rationals {
                negative,
                numerators,
                denominators,
                limbs,
            } => {
                let start = match t.checked_sub(1) {
                    Some(before) => denominators[before],
                    None => 0,
                };
                Coefficient::Rational {
                    negative: negative[t],
                    numerator: &limbs[start..numerators[t]],
                    denominator: &limbs[numerators[t]..denominators[t]],
                }
            }
        };
        Term {
            exponents: &data.exponents[t * n..(t + 1) * n],
            coefficient,
        }
    }
}

impl<'a> Element<'a> {
    /// The terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    /// Whether the element is 0: a zero entry of the cofactors
    /// (`Cofactors::entry`), as an element of a basis never is.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// The terms, in decreasing order.
    pub fn terms(self) -> impl Iterator<Item = Term<'a>> {
        (self.start..self.end).map(move |t| self.basis.term(t))
    }

    /// Writes the polynomial into `sink`.
    ///
    /// # Errors
    ///
    /// `sink`'s, after which it takes no further call.
    #[doc(hidden)]
    pub fn write<S: TermSink>(self, sink: &mut S) -> Result<(), S::Error> {
        sink.begin(self.len())?;
        for term in self.terms() {
            sink.term(term.exponents, term.coefficient)?;
        }
        sink.end()
    }
}

/// The basis of the reduced elements `polys` over `field` in `table`, as
/// the basis text writes them, each spending a unit of `budget` a term and
/// a unit an exponent at `Site::Text`, after every `CHUNK` terms and at its
/// end. A stop where the budget's check stops the call.
pub(crate) fn of_polys<'p, F: Field, M: Format, D: Module + 'p>(
    table: &Table<M>,
    field: &F,
    polys: impl Iterator<Item = &'p Poly<F, D>> + Clone,
    budget: &mut Budget,
) -> Result<Basis, Stop> {
    let terms: usize = polys.clone().map(Poly::len).sum();
    let mut basis = Residues::new(table.format().variables(), terms)?;
    for p in polys {
        basis.push(table, field, p, budget)?;
    }
    Ok(basis.finish())
}

/// Elements over GF(p), element after element.
pub(crate) struct Residues {
    variables: usize,
    ends: Vec<usize>,
    exponents: Vec<u32>,
    values: Vec<u64>,
}

impl Residues {
    /// No element, on `variables` variables, with room for `terms` terms,
    /// which the elements pushed do not pass; `Stop::Memory` where
    /// `blocks::room` refuses it.
    pub(crate) fn new(variables: usize, terms: usize) -> Result<Residues, Stop> {
        let exponents = terms.saturating_mul(variables);
        blocks::room_of::<u32>(exponents)?;
        blocks::room_of::<u64>(terms)?;
        Ok(Residues {
            variables,
            ends: Vec::new(),
            exponents: vec![0; exponents],
            values: Vec::with_capacity(terms),
        })
    }

    /// Appends `p`, its monomials of `table`, as the next element, spending
    /// as `of_polys` says. A stop where the budget's check stops the call.
    pub(crate) fn push<F: Field, M: Format, D: Module>(
        &mut self,
        table: &Table<M>,
        field: &F,
        p: &Poly<F, D>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let n = self.variables;
        debug_assert_eq!(table.format().variables(), n);
        for (ms, cs) in p.monomials.chunks(CHUNK).zip(p.coefs.chunks(CHUNK)) {
            for (&m, &c) in ms.iter().zip(cs) {
                let at = self.values.len() * n;
                table.unpack(m, &mut self.exponents[at..at + n]);
                self.values.push(field.value(c));
            }
            budget.spend(ms.len() * (n + 1), Site::Text)?;
        }
        blocks::reserve(&mut self.ends, 1)?;
        self.ends.push(self.values.len());
        Ok(())
    }

    pub(crate) fn finish(self) -> Basis {
        debug_assert_eq!(self.exponents.len(), self.values.len() * self.variables);
        Basis::new(BasisData {
            variables: self.variables,
            ends: self.ends,
            exponents: self.exponents,
            coefficients: Coefficients::Residues(self.values),
        })
    }
}

/// Cofactors' entries over Q, term after term and entry after entry.
pub(crate) struct Rationals {
    variables: usize,
    ends: Vec<usize>,
    exponents: Vec<u32>,
    negative: Vec<bool>,
    numerators: Vec<usize>,
    denominators: Vec<usize>,
    limbs: Vec<u64>,
}

impl Rationals {
    /// No entry, on `variables` variables, with room for `terms` terms;
    /// `Stop::Memory` where `blocks::room` refuses it.
    pub(crate) fn new(variables: usize, terms: usize) -> Result<Rationals, Stop> {
        let exponents = terms.saturating_mul(variables);
        blocks::room_of::<u32>(exponents)?;
        blocks::room_of::<bool>(terms)?;
        blocks::room_of::<usize>(terms)?;
        blocks::room_of::<usize>(terms)?;
        Ok(Rationals {
            variables,
            ends: Vec::new(),
            exponents: Vec::with_capacity(exponents),
            negative: Vec::with_capacity(terms),
            numerators: Vec::with_capacity(terms),
            denominators: Vec::with_capacity(terms),
            limbs: Vec::new(),
        })
    }

    /// Appends the term `x`, not 0, times the monomial of `exponents`, of
    /// `variables` exponents, to the entry being built, and spends a unit of
    /// `budget` a limb of x and an exponent at `Site::Text`. A stop where
    /// the budget's check stops the call.
    pub(crate) fn push(
        &mut self,
        exponents: &[u32],
        x: &Rational,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert_eq!(exponents.len(), self.variables);
        debug_assert!(!x.num.is_zero(), "a term of coefficient 0");
        self.exponents.extend_from_slice(exponents);
        let before = self.limbs.len();
        let (num, den) = (x.num.magnitude().iter_u64_digits(), x.den.iter_u64_digits());
        blocks::reserve(&mut self.limbs, num.len() + den.len())?;
        self.limbs.extend(num);
        self.numerators.push(self.limbs.len());
        self.limbs.extend(den);
        self.denominators.push(self.limbs.len());
        self.negative.push(is_negative(&x.num));
        budget.spend(self.limbs.len() - before + exponents.len(), Site::Text)
    }

    /// Ends the entry being built: the terms pushed since the last end.
    pub(crate) fn end_element(&mut self) {
        self.ends.push(self.negative.len());
    }

    pub(crate) fn finish(self) -> Basis {
        Basis::new(BasisData {
            variables: self.variables,
            ends: self.ends,
            exponents: self.exponents,
            coefficients: Coefficients::Rationals {
                negative: self.negative,
                numerators: self.numerators,
                denominators: self.denominators,
                limbs: self.limbs,
            },
        })
    }
}

/// The cofactor matrix as terms: entry (i, j) the cofactor `c_ij` of
/// generator j in element i of the basis, `g_i = Σ_j c_ij·f_j`, each with its
/// terms in decreasing order as the cofactor text writes them. Over GF(p)
/// a coefficient is its residue; over Q a `Coefficient::Rational` in lowest
/// terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cofactors {
    // Boxed, so that `Outcome` grows by a word, as `Basis`.
    data: Box<CofactorData>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CofactorData {
    rows: usize,
    columns: usize,
    /// The entries row after row, each an element.
    entries: Basis,
}

impl Cofactors {
    /// The matrix of `rows` rows and `columns` columns whose entries, row
    /// after row, are the elements of `entries`.
    pub(crate) fn new(rows: usize, columns: usize, entries: Basis) -> Cofactors {
        debug_assert_eq!(entries.len(), rows * columns);
        Cofactors {
            data: Box::new(CofactorData {
                rows,
                columns,
                entries,
            }),
        }
    }

    /// The rows, an element of the basis each.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.data.rows
    }

    /// The columns, a generator each.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.data.columns
    }

    #[must_use]
    pub fn variables(&self) -> usize {
        self.data.entries.variables()
    }

    /// Whether the cofactors are over Q, their coefficients rationals.
    #[must_use]
    pub fn over_q(&self) -> bool {
        self.data.entries.over_q()
    }

    /// The cofactor of generator `j` in element `i`, None past the matrix.
    #[must_use]
    pub fn entry(&self, i: usize, j: usize) -> Option<Element<'_>> {
        let CofactorData {
            rows,
            columns,
            ref entries,
        } = *self.data;
        if i >= rows || j >= columns {
            return None;
        }
        entries.element(i * columns + j)
    }
}

/// A basis over Q, term after term and element after element.
pub(crate) struct Integers {
    variables: usize,
    ends: Vec<usize>,
    exponents: Vec<u32>,
    negative: Vec<bool>,
    term_ends: Vec<usize>,
    limbs: Vec<u64>,
}

impl Integers {
    /// No element, on `variables` variables, with room for `terms` terms;
    /// `Stop::Memory` where `blocks::room` refuses it.
    pub(crate) fn new(variables: usize, terms: usize) -> Result<Integers, Stop> {
        let exponents = terms.saturating_mul(variables);
        blocks::room_of::<u32>(exponents)?;
        blocks::room_of::<bool>(terms)?;
        blocks::room_of::<usize>(terms)?;
        Ok(Integers {
            variables,
            ends: Vec::new(),
            exponents: Vec::with_capacity(exponents),
            negative: Vec::with_capacity(terms),
            term_ends: Vec::with_capacity(terms),
            limbs: Vec::new(),
        })
    }

    /// Appends the term `x` times the monomial of `exponents`, of
    /// `variables` exponents, to the element being built, and spends a unit
    /// of `budget` a limb of x and an exponent at `Site::Text`. A stop
    /// where the budget's check stops the call.
    pub(crate) fn push(
        &mut self,
        exponents: &[u32],
        x: &BigInt,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert_eq!(exponents.len(), self.variables);
        self.exponents.extend_from_slice(exponents);
        let before = self.limbs.len();
        let digits = x.magnitude().iter_u64_digits();
        blocks::reserve(&mut self.limbs, digits.len())?;
        self.limbs.extend(digits);
        self.term_ends.push(self.limbs.len());
        self.negative.push(is_negative(x));
        budget.spend(self.limbs.len() - before + exponents.len(), Site::Text)
    }

    /// Ends the element being built: the terms pushed since the last end.
    pub(crate) fn end_element(&mut self) {
        self.ends.push(self.negative.len());
    }

    pub(crate) fn finish(self) -> Basis {
        Basis::new(BasisData {
            variables: self.variables,
            ends: self.ends,
            exponents: self.exponents,
            coefficients: Coefficients::Integers {
                negative: self.negative,
                ends: self.term_ends,
                limbs: self.limbs,
            },
        })
    }
}

/// A derivation of a basis from an instance's generators (`OBJECTIVES.md`,
/// _Derivation_) as terms: steps, each a sum of summands q·r (`Summand`),
/// q a polynomial and r a generator or an earlier step. `basis_step` names
/// the step that is each element of the basis, with no scale. Over GF(p) a
/// coefficient is a residue, over Q a `Coefficient::Rational`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    variables: usize,
    over_q: bool,
    /// Per step, the end of its terms.
    ends: Vec<usize>,
    /// Per term its source, generator j as `j << 1` and step i as
    /// `i << 1 | 1`; the terms of one step that share a source stand
    /// together and form one summand.
    sources: Vec<u64>,
    /// `variables` exponents per term, term after term.
    exponents: Vec<u32>,
    coefficients: Coefs,
    basis: Vec<usize>,
}

/// What the polynomial of a summand multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Generator `j` of the instance, counted from 0.
    Generator(usize),
    /// Step `i` of the derivation, one before the summand's own.
    Step(usize),
}

/// A step of a derivation: the sum of its summands.
#[derive(Clone, Copy, Debug)]
pub struct Step<'a> {
    derivation: &'a Derivation,
    start: usize,
    end: usize,
}

impl<'a> Step<'a> {
    /// The summands.
    pub fn summands(self) -> impl Iterator<Item = Summand<'a>> {
        let derivation = self.derivation;
        let mut start = self.start;
        derivation.sources[self.start..self.end]
            .chunk_by(|a, b| a == b)
            .map(move |run| {
                let from = start;
                start += run.len();
                Summand {
                    source: derivation.source(from),
                    derivation,
                    start: from,
                    end: start,
                }
            })
    }
}

/// A summand q·r of a step: the polynomial q and the source r.
#[derive(Clone, Copy, Debug)]
pub struct Summand<'a> {
    pub source: Source,
    derivation: &'a Derivation,
    start: usize,
    end: usize,
}

impl<'a> Summand<'a> {
    /// The terms of q.
    pub fn terms(self) -> impl Iterator<Item = Term<'a>> {
        (self.start..self.end).map(move |t| self.derivation.term(t))
    }
}

impl Derivation {
    /// The derivation over GF(p) that `image` holds, one residue per term;
    /// `Stop::Memory` where `blocks::room` refuses its vectors.
    pub(crate) fn of_image(image: DerivationImage, variables: usize) -> Result<Derivation, Stop> {
        debug_assert_eq!(image.coefs.len(), image.sources.len(), "one lane");
        debug_assert_eq!(
            image.exponents.len(),
            image.sources.len() * variables,
            "an exponent per variable and term"
        );
        blocks::room_of::<Given>(image.coefs.len())?;
        blocks::room_of::<usize>(image.ends.len())?;
        blocks::room_of::<usize>(image.basis.len())?;
        let mut coefficients = Coefs {
            given: Vec::with_capacity(image.coefs.len()),
            limbs: Vec::new(),
        };
        for &c in &image.coefs {
            coefficients.push_integer(c);
        }
        Ok(Derivation {
            variables,
            over_q: false,
            ends: image.ends.iter().map(|&e| e as usize).collect(),
            sources: image.sources,
            exponents: image.exponents,
            coefficients,
            basis: image.basis.iter().map(|&b| b as usize).collect(),
        })
    }

    /// The derivation over Q of `shape` with the coefficients `coefs`, in
    /// the order of `shape`'s terms, zero ones left out, and a step per
    /// element of the basis after them: the element's leading integer, from
    /// `leads`, times the step `shape.basis` names for it. Each such step is
    /// then the element as the basis writes it. `Stop::Memory` where
    /// `blocks::room` refuses its vectors.
    pub(crate) fn of_lifted<'l>(
        shape: &DerivationImage,
        coefs: &[Rational],
        leads: impl Iterator<Item = &'l BigUint>,
        variables: usize,
    ) -> Result<Derivation, Stop> {
        debug_assert_eq!(coefs.len(), shape.sources.len(), "a coefficient per term");
        let steps = shape.ends.len() + shape.basis.len();
        let terms = coefs.len() + shape.basis.len();
        let exponents = terms.saturating_mul(variables);
        blocks::room_of::<usize>(steps)?;
        blocks::room_of::<u64>(terms)?;
        blocks::room_of::<u32>(exponents)?;
        blocks::room_of::<Given>(terms)?;
        blocks::room_of::<usize>(shape.basis.len())?;
        let mut out = Derivation {
            variables,
            over_q: true,
            ends: Vec::with_capacity(steps),
            sources: Vec::with_capacity(terms),
            exponents: Vec::with_capacity(exponents),
            coefficients: Coefs {
                given: Vec::with_capacity(terms),
                limbs: Vec::new(),
            },
            basis: Vec::with_capacity(shape.basis.len()),
        };
        let (mut numerator, mut denominator): (Vec<u64>, Vec<u64>) = (Vec::new(), Vec::new());
        let mut start = 0;
        for &end in &shape.ends {
            let end = end as usize;
            for (t, c) in coefs.iter().enumerate().take(end).skip(start) {
                if c.num.is_zero() {
                    continue;
                }
                numerator.clear();
                numerator.extend(c.num.magnitude().iter_u64_digits());
                denominator.clear();
                denominator.extend(c.den.iter_u64_digits());
                out.sources.push(shape.sources[t]);
                out.exponents
                    .extend_from_slice(&shape.exponents[t * variables..(t + 1) * variables]);
                let limbs = numerator.len() + denominator.len();
                blocks::reserve(&mut out.coefficients.limbs, limbs)?;
                out.coefficients
                    .push_rational(is_negative(&c.num), &numerator, &denominator);
            }
            out.ends.push(out.sources.len());
            start = end;
        }
        let steps = out.ends.len();
        for (m, (lead, &step)) in leads.zip(&shape.basis).enumerate() {
            numerator.clear();
            numerator.extend(lead.iter_u64_digits());
            out.sources.push(u64::from(step) << 1 | 1);
            out.exponents.resize(out.exponents.len() + variables, 0);
            blocks::reserve(&mut out.coefficients.limbs, numerator.len() + 1)?;
            out.coefficients.push_rational(false, &numerator, &[1]);
            out.ends.push(out.sources.len());
            out.basis.push(steps + m);
        }
        debug_assert_eq!(out.basis.len(), shape.basis.len(), "a lead per element");
        Ok(out)
    }

    #[must_use]
    pub fn variables(&self) -> usize {
        self.variables
    }

    /// The steps.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Whether the derivation is over Q, its coefficients rationals.
    #[must_use]
    pub fn over_q(&self) -> bool {
        self.over_q
    }

    /// Step `k`, None past the last.
    #[must_use]
    pub fn step(&self, k: usize) -> Option<Step<'_>> {
        (k < self.len()).then(|| {
            let range = self.step_terms(k);
            Step {
                derivation: self,
                start: range.start,
                end: range.end,
            }
        })
    }

    /// Every step, in order.
    pub fn steps(&self) -> impl Iterator<Item = Step<'_>> {
        (0..self.len()).filter_map(|k| self.step(k))
    }

    /// The step that is element `i` of the basis, in the basis's order; None
    /// past the last element.
    #[must_use]
    pub fn basis_step(&self, i: usize) -> Option<usize> {
        self.basis.get(i).copied()
    }

    /// The terms of step `k`, as a range of term numbers.
    pub(crate) fn step_terms(&self, k: usize) -> Range<usize> {
        debug_assert!(k < self.len(), "a step of the derivation");
        let start = match k.checked_sub(1) {
            Some(before) => self.ends[before],
            None => 0,
        };
        start..self.ends[k]
    }

    /// Term `t`'s source as stored, which the checker compares.
    #[cfg(feature = "checker")]
    pub(crate) fn term_source(&self, t: usize) -> u64 {
        self.sources[t]
    }

    /// Term `t`'s source.
    #[allow(
        clippy::expect_used,
        reason = "a source numbers a generator or a step that is held in memory, so it fits a usize"
    )]
    fn source(&self, t: usize) -> Source {
        let stored = self.sources[t];
        let number = usize::try_from(stored >> 1).expect("a number of an item held in memory");
        if stored & 1 == 0 {
            Source::Generator(number)
        } else {
            Source::Step(number)
        }
    }

    fn term(&self, t: usize) -> Term<'_> {
        let coefficient = match self.coefficients.get(t) {
            Read::Integer(residue) => Coefficient::Residue(residue),
            Read::Rational {
                negative,
                numerator,
                denominator,
            } => Coefficient::Rational {
                negative,
                numerator,
                denominator,
            },
        };
        Term {
            exponents: self.exponents(t),
            coefficient,
        }
    }

    /// Term `t`'s exponents, `variables` of them.
    pub(crate) fn exponents(&self, t: usize) -> &[u32] {
        &self.exponents[t * self.variables..(t + 1) * self.variables]
    }

    #[cfg(feature = "checker")]
    pub(crate) fn coefficient(&self, t: usize) -> Read<'_> {
        self.coefficients.get(t)
    }

    /// The step of each element of the basis, in the basis's order.
    #[cfg(feature = "checker")]
    pub(crate) fn basis(&self) -> &[usize] {
        &self.basis
    }
}

// The checker's tests write their bases and derivations as texts, which the
// instance reader takes apart; these build the structures from its terms as
// they stand, unreduced and uncombined, so a test can hand the checker any
// basis or derivation, a malformed one included.
#[cfg(test)]
impl Basis {
    /// The generators of `elements` as the elements of a basis, each term
    /// as written: over GF(p) its residue, over Q its integer, or every
    /// term its fraction where one has a denominator other than 1.
    pub(crate) fn of_generators(elements: &Instance) -> Basis {
        let n = elements.variables();
        let p = elements.characteristic();
        let terms = elements.coefficients.len();
        let exponents: Vec<u32> = elements
            .exponents
            .iter()
            .map(|&e| test_exponent(e))
            .collect();
        let reads = (0..terms).map(|t| elements.coefficient(t));
        let coefficients = if p != 0 {
            Coefficients::Residues(reads.map(|c| test_residue(c, p)).collect())
        } else if reads.clone().all(|c| test_fraction(c).2 == [1]) {
            let (mut negative, mut ends, mut limbs) = (Vec::new(), Vec::new(), Vec::new());
            for c in reads {
                let (sign, numerator, _) = test_fraction(c);
                negative.push(sign);
                limbs.extend_from_slice(numerator);
                ends.push(limbs.len());
            }
            Coefficients::Integers {
                negative,
                ends,
                limbs,
            }
        } else {
            let (mut negative, mut numerators, mut denominators, mut limbs) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for c in reads {
                let (sign, numerator, denominator) = test_fraction(c);
                negative.push(sign);
                limbs.extend_from_slice(numerator);
                numerators.push(limbs.len());
                limbs.extend_from_slice(denominator);
                denominators.push(limbs.len());
            }
            Coefficients::Rationals {
                negative,
                numerators,
                denominators,
                limbs,
            }
        };
        Basis::new(BasisData {
            variables: n,
            ends: elements.ends.clone(),
            exponents,
            coefficients,
        })
    }
}

#[cfg(test)]
impl Derivation {
    /// The derivation of one step per row of a cofactor matrix, step i the
    /// sum over j of `rows[i]`'s generator j times generator j of the
    /// instance `of`, and element i of the basis step i: each term as
    /// written, over GF(p) its residue and over Q its fraction.
    pub(crate) fn of_rows(of: &Instance, rows: &[Instance]) -> Derivation {
        let rows: Vec<Vec<(u64, &Instance, usize)>> = rows
            .iter()
            .map(|row| {
                row.generators()
                    .enumerate()
                    .flat_map(|(j, terms)| terms.map(move |t| ((j as u64) << 1, row, t)))
                    .collect()
            })
            .collect();
        Derivation::of_steps(of, &rows, (0..rows.len()).collect())
    }

    /// The derivation over the instance `of` whose step k holds the terms
    /// `steps[k]`, each a source as `Derivation::sources` stores it and term
    /// t of an instance, its multiplier and coefficient, and whose element i
    /// is step `basis[i]`.
    pub(crate) fn of_steps(
        of: &Instance,
        steps: &[Vec<(u64, &Instance, usize)>],
        basis: Vec<usize>,
    ) -> Derivation {
        let p = of.characteristic();
        let mut out = Derivation {
            variables: of.variables(),
            over_q: p == 0,
            ends: Vec::new(),
            sources: Vec::new(),
            exponents: Vec::new(),
            coefficients: Coefs::default(),
            basis,
        };
        for step in steps {
            for &(source, instance, t) in step {
                out.sources.push(source);
                out.exponents
                    .extend(instance.exponents(t).iter().map(|&e| test_exponent(e)));
                let c = instance.coefficient(t);
                if p == 0 {
                    let (negative, numerator, denominator) = test_fraction(c);
                    out.coefficients
                        .push_rational(negative, numerator, denominator);
                } else {
                    out.coefficients.push_integer(test_residue(c, p));
                }
            }
            out.ends.push(out.sources.len());
        }
        out
    }
}

#[cfg(test)]
fn test_exponent(e: u64) -> u32 {
    u32::try_from(e).expect("a test's exponent fits u32")
}

/// `c` as sign, numerator, and denominator, an integer over 1.
#[cfg(test)]
fn test_fraction(c: Read<'_>) -> (bool, &[u64], &[u64]) {
    match c {
        Read::Integer(_) => panic!("the instance reader writes every coefficient as a fraction"),
        Read::Rational {
            negative,
            numerator,
            denominator,
        } => (negative, numerator, denominator),
    }
}

/// `c` mod p, in [0, p).
#[cfg(test)]
fn test_residue(c: Read<'_>, p: u64) -> u64 {
    let (negative, numerator, denominator) = test_fraction(c);
    let p = BigUint::from(p);
    // A denominator 1 takes no inverse, which a characteristic 1 the checker
    // is to refuse would not have.
    let mut r = crate::limbs::big(numerator) % &p;
    if denominator != [1] {
        let d = crate::limbs::big(denominator) % &p;
        assert!(!d.is_zero(), "a test's denominator is a unit mod p");
        r = r * d.modpow(&(&p - 2u8), &p) % &p;
    }
    if negative && !r.is_zero() {
        r = &p - r;
    }
    u64::try_from(r).expect("a residue is below p")
}
