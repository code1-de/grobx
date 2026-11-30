//! The terms' test code: an instance of terms against the instance text of
//! the same generators, and a basis of terms against the basis text.

use std::fmt::Write as _;
use std::time::Duration;

use num_bigint::{BigInt, BigUint, Sign};
use rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::bad_generator::SHOWN;
use crate::budget::Budget;
use crate::call::groebner_text_terms;
#[cfg(feature = "checker")]
use crate::cofactors::DerivationImage;
use crate::field::limbs_residue;
#[cfg(feature = "checker")]
use crate::rational::Rational;
use crate::report_tests::lines;
use crate::terms::{
    Basis, Coefficient, Cofactors, Element, Instance, Integers, Term, TermSink, TermSource,
};
#[cfg(feature = "cofactors")]
use crate::terms::{Derivation, Source};
use crate::text::{Characteristic, Header};
use crate::{
    BadGenerator, CheckerMode, Error, MonomialOrder, Params, Threads, groebner, groebner_terms,
};

/// The characteristics the tests take: 2, a prime of each field kind, the
/// largest below 2^64, and 0 for Q.
const CHARACTERISTICS: [u64; 6] = [2, 65_521, 2_147_483_647, (1 << 61) - 1, u64::MAX - 58, 0];

fn orders() -> Vec<MonomialOrder> {
    vec![
        MonomialOrder::Grevlex,
        MonomialOrder::Deglex,
        MonomialOrder::Lex,
        MonomialOrder::Block(vec![1]),
    ]
}

fn params(order: MonomialOrder) -> Params {
    Params::new(order, Threads::Count(1.try_into().unwrap()), 7)
}

/// A generator's term: exponents and a rational coefficient.
struct Given {
    exponents: Vec<u64>,
    negative: bool,
    numerator: BigUint,
    denominator: BigUint,
}

/// Random generators on `n` variables: n + 1 of them, each of one to four
/// terms whose exponents are 0 or 1. Fewer generators left ideals of
/// positive dimension, whose runs in lex over Q have no bounded cost. Over
/// Q coefficients are signed fractions, some with numerators
/// or denominators past one limb; over GF(p) they are integers below 2^64
/// or fractions.
fn random_generators(rng: &mut Xoshiro256PlusPlus, n: usize, over_q: bool) -> Vec<Vec<Given>> {
    let below = |rng: &mut Xoshiro256PlusPlus, k: u64| rng.next_u64() % k;
    let mut gens = Vec::new();
    for _ in 0..=n {
        let mut terms = Vec::new();
        for _ in 0..=below(rng, 4) {
            let exponents = (0..n).map(|_| below(rng, 3).saturating_sub(1)).collect();
            let big = |rng: &mut Xoshiro256PlusPlus| match below(rng, 4) {
                0 => BigUint::from(rng.next_u64()) * BigUint::from(rng.next_u64()) + 1u32,
                _ => BigUint::from(1 + below(rng, 50)),
            };
            let numerator = big(rng);
            let denominator = if below(rng, 2) == 0 {
                BigUint::from(1u32)
            } else {
                big(rng)
            };
            terms.push(Given {
                exponents,
                negative: over_q && below(rng, 2) == 0,
                numerator,
                denominator,
            });
        }
        gens.push(terms);
    }
    gens
}

/// The monomial's text on the names `x0`, `x1`, …: `1` for none.
fn monomial(exponents: &[u64]) -> String {
    let factors: Vec<String> = exponents
        .iter()
        .enumerate()
        .filter(|&(_, &e)| e > 0)
        .map(|(i, &e)| {
            if e == 1 {
                format!("x{i}")
            } else {
                format!("x{i}^{e}")
            }
        })
        .collect();
    if factors.is_empty() {
        "1".to_string()
    } else {
        factors.join("*")
    }
}

/// The instance text of `gens` over `p` on `n` variables.
fn text_of(gens: &[Vec<Given>], n: usize, p: u64) -> String {
    let names: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
    let mut text = format!("{names}\n{p}\n", names = names.join(","));
    let polys: Vec<String> = gens
        .iter()
        .map(|terms| {
            let mut s = String::new();
            for t in terms {
                let sign = if t.negative { "-" } else { "+" };
                write!(
                    s,
                    "{sign}{numerator}/{denominator}*{m}",
                    numerator = t.numerator,
                    denominator = t.denominator,
                    m = monomial(&t.exponents)
                )
                .unwrap();
            }
            if s.is_empty() { "0".to_string() } else { s }
        })
        .collect();
    text.push_str(&polys.join(",\n"));
    text.push('\n');
    text
}

/// The instance of terms of `gens` over `p` on `n` variables.
fn instance_of(gens: &[Vec<Given>], n: usize, p: u64) -> Instance {
    let mut instance = Instance::new(n, p);
    for terms in gens {
        for t in terms {
            let e = instance.push_rational(
                t.negative,
                &t.numerator.to_u64_digits(),
                &t.denominator.to_u64_digits(),
            );
            e.copy_from_slice(&t.exponents);
        }
        instance.end_generator();
    }
    instance
}

/// The integer of the little-endian 64-bit limbs `limbs`.
fn big(limbs: &[u64]) -> BigUint {
    limbs
        .iter()
        .rev()
        .fold(BigUint::ZERO, |acc, &l| (acc << 64u32) + l)
}

/// The canonical basis text of `basis`, as the call writes it.
fn basis_text(basis: &Basis) -> String {
    let polys: Vec<String> = basis.elements().map(element_text).collect();
    format!("[{polys}]:\n", polys = polys.join(",\n"))
}

/// The cofactor text of `cofactors`, as the call writes it.
fn cofactor_text(cofactors: &Cofactors) -> String {
    let rows: Vec<String> = (0..cofactors.rows())
        .map(|i| {
            let entries: Vec<String> = (0..cofactors.columns())
                .map(|j| element_text(cofactors.entry(i, j).unwrap()))
                .collect();
            format!("[{entries}]", entries = entries.join(","))
        })
        .collect();
    format!("[{rows}]:\n", rows = rows.join(",\n"))
}

/// The polynomial text of `element`, as the call writes it.
fn element_text(element: Element<'_>) -> String {
    polynomial_text(element.terms())
}

/// The polynomial text of the polynomial of `terms`.
fn polynomial_text<'a>(terms: impl Iterator<Item = Term<'a>>) -> String {
    let mut s = String::new();
    for (k, term) in terms.enumerate() {
        let exponents: Vec<u64> = term.exponents.iter().map(|&e| u64::from(e)).collect();
        let m = monomial(&exponents);
        let one = BigUint::from(1u32);
        let (negative, value, denominator) = match term.coefficient {
            Coefficient::Residue(v) => (false, BigUint::from(v), one.clone()),
            Coefficient::Integer {
                negative,
                magnitude,
            } => (negative, big(magnitude), one.clone()),
            Coefficient::Rational {
                negative,
                numerator,
                denominator,
            } => (negative, big(numerator), big(denominator)),
        };
        if negative {
            s.push('-');
        } else if k > 0 {
            s.push('+');
        }
        let whole = denominator == one;
        let number = if whole {
            value.to_string()
        } else {
            format!("{value}/{denominator}")
        };
        if m == "1" {
            s.push_str(&number);
        } else if whole && value == one {
            s.push_str(&m);
        } else {
            write!(s, "{number}*{m}").unwrap();
        }
    }
    if s.is_empty() { "0".to_string() } else { s }
}

/// `e` without its generator's string.
fn unwritten(e: &Error) -> Error {
    let mut e = e.clone();
    if let Some(at) = e.generator_mut() {
        at.generator.clear();
    }
    e
}

/// A term's sign, numerator, denominator, and exponents on three variables.
type Pushed<'a> = (bool, &'a [u64], &'a [u64], [u64; 3]);

#[test]
fn bad_writes_a_generator_of_terms() {
    let mut instance = Instance::new(3, 0);
    let first: [Pushed; 9] = [
        (true, &[1], &[1], [0, 0, 0]),
        (false, &[1], &[1], [1, 0, 0]),
        (true, &[1], &[1], [0, 2, 1]),
        (false, &[5], &[1, 0], [0, 0, 0]),
        (false, &[3], &[4], [1, 0, 0]),
        (false, &[0, 1], &[1], [0, 0, 1]),
        (false, &[], &[1], [0, 1, 0]),
        (false, &[1], &[], [0, 0, 0]),
        (true, &[2], &[0, 1], [u64::MAX, 0, 1]),
    ];
    for (negative, numerator, denominator, exponents) in first {
        instance
            .push_rational(negative, numerator, denominator)
            .copy_from_slice(&exponents);
    }
    instance.end_generator();
    instance.end_generator();
    instance.push_integer(1).copy_from_slice(&[0, 0, 0]);
    instance.end_generator();
    for k in 0..SHOWN as u64 {
        instance.push_integer(1).copy_from_slice(&[k + 2, 0, 0]);
    }
    instance.end_generator();
    // The last generator, which no end closes.
    instance.push_integer(7).copy_from_slice(&[0, 1, 0]);

    let long: Vec<String> = (2..SHOWN).map(|e| format!("x0^{e}")).collect();
    let long: String = long.join("+").chars().take(SHOWN).chain(['…']).collect();
    let want = [
        "-1+x0-x1^2*x2+5+3/4*x0+18446744073709551616*x2+0*x1+1/0\
         -2/18446744073709551616*x0^18446744073709551615*x2",
        "0",
        "1",
        long.as_str(),
        "7*x1",
    ];
    let mut failures = Vec::new();
    for (g, want) in want.into_iter().enumerate() {
        let got = instance.bad(g);
        if (got.index, got.generator.as_str()) != (g, want) {
            failures.push(format!("{got:?}, not {want}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn an_instance_of_terms_computes_the_basis_of_its_text() {
    let mut failures = Vec::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    for &p in &CHARACTERISTICS {
        for n in [1, 2, 3] {
            for _ in 0..4 {
                let gens = random_generators(&mut rng, n, p == 0);
                let text = text_of(&gens, n, p);
                let instance = instance_of(&gens, n, p);
                for order in orders() {
                    // A block of one variable leaves no second block.
                    let fits = match order {
                        MonomialOrder::Block(_) => n >= 2,
                        MonomialOrder::Grevlex | MonomialOrder::Deglex | MonomialOrder::Lex => true,
                    };
                    if !fits {
                        continue;
                    }
                    let expected = groebner(&text, &params(order.clone()));
                    let as_terms = groebner_terms(&instance, &params(order.clone()));
                    let text_terms = groebner_text_terms(&text, &params(order.clone()));
                    // A denominator 0 mod p is the same error every way, in
                    // the same generator, which the text and the instance of
                    // terms each write their way.
                    let errors = [
                        expected.as_ref().err().map(unwritten),
                        as_terms.as_ref().err().map(unwritten),
                        text_terms.as_ref().err().map(unwritten),
                    ];
                    if errors.iter().any(Option::is_some) {
                        if errors.iter().any(|e| *e != errors[0]) {
                            failures.push(format!("{order:?} {text}: {errors:?}"));
                        }
                        continue;
                    }
                    let (expected, as_terms, text_terms) =
                        (expected.unwrap(), as_terms.unwrap(), text_terms.unwrap());
                    let want = expected.basis.as_str();
                    let terms = &as_terms.basis;
                    let got = basis_text(terms);
                    if got != want {
                        failures.push(format!("{order:?} {text}: terms {got}, not {want}"));
                    }
                    if terms.over_q() != (p == 0) || terms.variables() != n {
                        failures.push(format!("{order:?} {text}: field or variables of {terms:?}"));
                    }
                    if text_terms.basis != *terms {
                        failures.push(format!("{order:?} {text}: the text's terms differ"));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

/// The derivation text of `derivation` of a basis of `elements` elements, as
/// the call writes it.
#[cfg(feature = "cofactors")]
fn derivation_text(derivation: &Derivation, elements: usize) -> String {
    let mut s = String::new();
    for (k, step) in derivation.steps().enumerate() {
        let summands: Vec<String> = step
            .summands()
            .map(|summand| {
                let r = match summand.source {
                    Source::Generator(j) => format!("f[{j}]"),
                    Source::Step(i) => format!("e[{i}]"),
                };
                format!("({q})*{r}", q = polynomial_text(summand.terms()))
            })
            .collect();
        // A void step, which only an element that is one leaves.
        let sum = if summands.is_empty() {
            "(0)*f[0]".to_string()
        } else {
            summands.join(" + ")
        };
        writeln!(s, "e[{k}] = {sum}").unwrap();
    }
    let basis: Vec<String> = (0..elements)
        .map(|i| format!("e[{k}]", k = derivation.basis_step(i).unwrap()))
        .collect();
    writeln!(s, "basis: {basis}", basis = basis.join(", ")).unwrap();
    s
}

#[cfg(feature = "cofactors")]
#[test]
fn the_derivation_of_terms_is_that_of_the_text() {
    let mut failures = Vec::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    // Without the checker and under it, which takes the derivation as well.
    let checkers: &[Option<CheckerMode>] = if cfg!(feature = "checker") {
        &[None, Some(CheckerMode::Exact)]
    } else {
        &[None]
    };
    for &p in &CHARACTERISTICS {
        // The zero ideal, whose derivation names no step for an element.
        let mut zero = Instance::new(2, p);
        zero.end_generator();
        let zero_text = format!("x0,x1\n{p}\n0\n");
        for n in [1, 2, 3] {
            let mut cases = vec![];
            for _ in 0..4 {
                let gens = random_generators(&mut rng, n, p == 0);
                cases.push((text_of(&gens, n, p), instance_of(&gens, n, p)));
            }
            if n == 2 {
                cases.push((zero_text.clone(), zero.clone()));
            }
            for (text, instance) in cases {
                for order in orders() {
                    // A block of one variable leaves no second block.
                    let fits = match order {
                        MonomialOrder::Block(_) => n >= 2,
                        MonomialOrder::Grevlex | MonomialOrder::Deglex | MonomialOrder::Lex => true,
                    };
                    if !fits {
                        continue;
                    }
                    for &checker in checkers {
                        let mut asked = params(order.clone());
                        asked.options.derivation = true;
                        asked.options.checker = checker;
                        // A denominator 0 mod p is the basis's test's case.
                        let Ok(expected) = groebner(&text, &asked) else {
                            continue;
                        };
                        let outcome = groebner_terms(&instance, &asked).unwrap();
                        let derivation = outcome.derivation.as_ref().unwrap();
                        let got = derivation_text(derivation, outcome.basis.len());
                        let want = expected.derivation.as_deref().unwrap();
                        if got != want {
                            failures.push(format!("{order:?} {text}: terms {got}, not {want}"));
                        }
                        if derivation.over_q() != (p == 0)
                            || derivation.variables() != n
                            || derivation.basis_step(outcome.basis.len()).is_some()
                        {
                            failures.push(format!("{order:?} {text}: shape of {derivation:?}"));
                        }
                    }
                    let without = groebner_terms(&instance, &params(order.clone()));
                    if without.is_ok_and(|o| o.derivation.is_some()) {
                        failures.push(format!("{order:?} {text}: a derivation unasked"));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[cfg(feature = "cofactors")]
#[test]
fn the_cofactors_of_terms_are_those_of_the_text() {
    let mut failures = Vec::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    let with_cofactors = |order: MonomialOrder| {
        let mut p = params(order);
        p.options.cofactors = true;
        p
    };
    for &p in &CHARACTERISTICS {
        // The zero ideal, whose matrix has no row and a column a generator.
        let mut zero = Instance::new(2, p);
        zero.end_generator();
        zero.end_generator();
        let outcome = groebner_terms(&zero, &with_cofactors(MonomialOrder::Grevlex)).unwrap();
        let shape = outcome.cofactors.as_ref().map(|c| (c.rows(), c.columns()));
        if shape != Some((0, 2)) {
            failures.push(format!("the zero ideal over {p}: {shape:?}"));
        }
        for n in [1, 2, 3] {
            for _ in 0..4 {
                let gens = random_generators(&mut rng, n, p == 0);
                let text = text_of(&gens, n, p);
                let instance = instance_of(&gens, n, p);
                for order in orders() {
                    // A block of one variable leaves no second block.
                    let fits = match order {
                        MonomialOrder::Block(_) => n >= 2,
                        MonomialOrder::Grevlex | MonomialOrder::Deglex | MonomialOrder::Lex => true,
                    };
                    // A denominator 0 mod p is the basis's test's case.
                    let Ok(expected) = groebner(&text, &with_cofactors(order.clone())) else {
                        continue;
                    };
                    if !fits {
                        continue;
                    }
                    let outcome =
                        groebner_terms(&instance, &with_cofactors(order.clone())).unwrap();
                    let want = expected.cofactors.as_deref().unwrap();
                    let cofactors = outcome.cofactors.as_ref().unwrap();
                    let got = cofactor_text(cofactors);
                    if got != want {
                        failures.push(format!("{order:?} {text}: terms {got}, not {want}"));
                    }
                    let shape = (cofactors.rows(), cofactors.columns());
                    let basis = &outcome.basis;
                    if shape != (basis.len(), gens.len())
                        || cofactors.over_q() != (p == 0)
                        || cofactors.variables() != n
                        || cofactors.entry(shape.0, 0).is_some()
                        || cofactors.entry(0, shape.1).is_some()
                    {
                        failures.push(format!("{order:?} {text}: shape of {cofactors:?}"));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn an_instance_of_terms_is_read_as_its_text() {
    let mut failures = Vec::new();
    let order = || params(MonomialOrder::Grevlex);
    // Like terms added, a zero term dropped, terms in any order, a zero
    // generator, and integers and fractions of one limb alike.
    let mut instance = Instance::new(2, 7);
    instance.push_integer(3).copy_from_slice(&[1, 0]);
    instance
        .push_rational(false, &[0], &[5])
        .copy_from_slice(&[0, 4]);
    instance.push_integer(1).copy_from_slice(&[0, 1]);
    instance
        .push_rational(false, &[4, 0, 0], &[1, 0])
        .copy_from_slice(&[1, 0]);
    instance.end_generator();
    instance.end_generator();
    instance
        .push_rational(false, &[2], &[3])
        .copy_from_slice(&[0, 2]);
    let text = "x0,x1\n7\n3*x0+0*x1^4+x1+4*x0,\n0,\n2/3*x1^2\n";
    let want = groebner(text, &order()).unwrap().basis;
    let got = basis_text(&groebner_terms(&instance, &order()).unwrap().basis);
    if got != want {
        failures.push(format!("{got:?}, not {want:?}"));
    }
    // No generator, and generators of no term alone.
    for (instance, text) in [
        (Instance::new(2, 7), "x0,x1\n7\n"),
        (
            {
                let mut i = Instance::new(2, 0);
                i.end_generator();
                i
            },
            "x0,x1\n0\n0\n",
        ),
    ] {
        let want = groebner(text, &order()).map(|o| o.basis);
        let got = groebner_terms(&instance, &order()).map(|o| basis_text(&o.basis));
        if got != want || got.is_err() {
            failures.push(format!("{text:?}: terms {got:?}, not {want:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn a_header_of_terms_holds_no_text() {
    let instance = Instance::new(2, u64::MAX - 58);
    let Ok(header) = Header::of_terms(&instance, &mut Budget::unbounded()) else {
        panic!("an instance on two variables has a header");
    };
    assert_eq!(header.names, Vec::<&str>::new());
    assert_eq!(header.variables, 2);
    assert!(matches!(
        header.characteristic,
        Characteristic::Given(p) if p == u64::MAX - 58
    ));
}

#[test]
fn an_instance_of_terms_names_its_errors() {
    let mut failures = Vec::new();
    let call = |instance: &Instance, params: &Params| groebner_terms(instance, params).err();
    let grevlex = params(MonomialOrder::Grevlex);
    let mut check = |what: &str, got: Option<Error>, want: Error| {
        if got.as_ref() != Some(&want) {
            failures.push(format!("{what}: {got:?}, not {want:?}"));
        }
    };

    check(
        "no variable",
        call(&Instance::new(0, 7), &grevlex),
        Error::Unsupported {
            what: "an instance of terms on no variable",
        },
    );
    check(
        "characteristic 4",
        call(&Instance::new(1, 4), &grevlex),
        Error::Characteristic {
            value: "4".to_string(),
        },
    );

    let mut zero = Instance::new(1, 0);
    zero.push_integer(1).copy_from_slice(&[1]);
    zero.end_generator();
    zero.push_rational(false, &[1], &[0, 0])
        .copy_from_slice(&[0]);
    check(
        "a denominator 0",
        call(&zero, &grevlex),
        Error::NoInverse {
            at: BadGenerator::new(1, "1/0"),
        },
    );
    let mut modp = Instance::new(1, 7);
    modp.push_rational(true, &[1], &[14]).copy_from_slice(&[1]);
    check(
        "a denominator 0 mod p",
        call(&modp, &grevlex),
        Error::NoInverse {
            at: BadGenerator::new(0, "-1/14*x0"),
        },
    );

    for e in [u64::from(u32::MAX) + 1, u64::MAX, 1 << 31] {
        let mut big = Instance::new(2, 65_521);
        big.push_integer(1).copy_from_slice(&[0, 1]);
        big.end_generator();
        big.push_integer(1).copy_from_slice(&[e, 0]);
        check(
            &format!("an exponent {e}"),
            call(&big, &grevlex),
            Error::Overflow {
                at: Some(BadGenerator::new(1, format!("x0^{e}"))),
            },
        );
    }

    let mut one = Instance::new(2, 65_521);
    one.push_integer(1).copy_from_slice(&[1, 0]);
    let block = params(MonomialOrder::Block(vec![5]));
    check(
        "a block past the variables",
        call(&one, &block),
        Error::Order {
            name: "block:5".to_string(),
        },
    );

    // The checker rules on a call of terms and on a text called into terms:
    // an outcome is its certificate.
    let mut p = params(MonomialOrder::Grevlex);
    p.options.checker = Some(CheckerMode::Exact);
    if let Err(e) = groebner_terms(&one, &p) {
        failures.push(format!("the checker of terms: {e:?}"));
    }
    if let Err(e) = groebner_text_terms("x\n7\nx\n", &p) {
        failures.push(format!("the checker of a text into terms: {e:?}"));
    }

    // A stop returns the stop and no basis.
    let mut cyclic = Instance::new(6, 65_521);
    for k in 1..=6usize {
        for start in 0..6 {
            let e = cyclic.push_integer(1);
            for j in 0..k {
                e[(start + j) % 6] = 1;
            }
        }
        if k == 6 {
            cyclic.push_integer(65_520);
        }
        cyclic.end_generator();
    }
    let mut stopped = params(MonomialOrder::Grevlex);
    stopped.options.deadline = Some(Duration::ZERO);
    match groebner_terms(&cyclic, &stopped) {
        Err(Error::Stopped { .. }) => {}
        Ok(o) => failures.push(format!("a deadline 0: {o:?}")),
        Err(e) => failures.push(format!("a deadline 0: {e}")),
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn limbs_residue_is_the_remainder() {
    let mut failures = Vec::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    for p in [2, 3, 65_521, (1 << 61) - 1, u64::MAX - 58] {
        for len in 0..5 {
            let limbs: Vec<u64> = (0..len).map(|_| rng.next_u64()).collect();
            let want = BigInt::from_biguint(Sign::Plus, big(&limbs)) % BigInt::from(p);
            let got = limbs_residue(&limbs, p);
            if BigInt::from(got) != want {
                failures.push(format!("{limbs:?} mod {p}: {got}, not {want}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn a_basis_of_terms_holds_its_elements() {
    let mut failures = Vec::new();
    let mut instance = Instance::new(2, 0);
    instance.push_integer(2).copy_from_slice(&[1, 0]);
    instance
        .push_rational(true, &[1], &[1])
        .copy_from_slice(&[0, 0]);
    instance.end_generator();
    instance.push_integer(1).copy_from_slice(&[1, 1]);
    instance
        .push_rational(true, &[3], &[1])
        .copy_from_slice(&[0, 0]);
    let outcome = groebner_terms(&instance, &params(MonomialOrder::Grevlex)).unwrap();
    let basis = outcome.basis;
    // 2*x0 - 1 and x0*x1 - 3: x1 - 6 and 2*x0 - 1, the largest first.
    if basis_text(&basis) != "[x1-6,\n2*x0-1]:\n" {
        failures.push(format!("the basis {text}", text = basis_text(&basis)));
    }
    if basis.len() != 2 || basis.is_empty() || !basis.over_q() || basis.element(2).is_some() {
        failures.push(format!("the accessors of {basis:?}"));
    }
    let lens: Vec<usize> = basis.elements().map(|e| e.len()).collect();
    if lens != [2, 2] || basis.elements().any(|e| e.is_empty()) {
        failures.push(format!("the element lengths {lens:?}"));
    }
    // A call of terms makes no basis text: its report ends in a basis of no
    // length, over GF(p) and through the lift over Q.
    let mut reporting = params(MonomialOrder::Grevlex);
    reporting.options.report = true;
    for characteristic in [0, 7] {
        let mut linear = Instance::new(1, characteristic);
        linear.push_integer(1).copy_from_slice(&[1]);
        let report = groebner_terms(&linear, &reporting).unwrap().report.unwrap();
        let ends = lines(&report)
            .iter()
            .any(|l| l.is("end", &[("result", "basis")]) && l.get("bytes").is_none());
        if !ends {
            failures.push(format!("the report over {characteristic}: {report}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

/// A derivation as its public readers give it: per step its summands, each a
/// source and the polynomial's terms.
#[cfg(feature = "checker")]
type Read<'a> = Vec<Vec<(Source, Vec<(Vec<u32>, Coefficient<'a>)>)>>;

#[cfg(feature = "checker")]
fn read(derivation: &Derivation) -> Read<'_> {
    derivation
        .steps()
        .map(|step| {
            step.summands()
                .map(|summand| {
                    let terms = summand
                        .terms()
                        .map(|t| (t.exponents.to_vec(), t.coefficient))
                        .collect();
                    (summand.source, terms)
                })
                .collect()
        })
        .collect()
}

#[cfg(feature = "checker")]
#[test]
fn a_derivation_holds_its_steps() {
    let residue = Coefficient::Residue;
    let mut failures = Vec::new();
    // Over GF(7): e0 = (3·x0 + x1)·f0 + 6·f1, and e1 = 2·x0·e0 + 5·f0; the
    // basis is e1, e0.
    let image = DerivationImage {
        ends: vec![3, 5],
        sources: vec![0, 0, 2, 1, 0],
        exponents: vec![1, 0, 0, 1, 0, 0, 1, 0, 0, 0],
        coefs: vec![3, 1, 6, 2, 5],
        basis: vec![1, 0],
    };
    let d = Derivation::of_image(image, 2).expect("no limit refuses room");
    let want: Read<'_> = vec![
        vec![
            (
                Source::Generator(0),
                vec![(vec![1, 0], residue(3)), (vec![0, 1], residue(1))],
            ),
            (Source::Generator(1), vec![(vec![0, 0], residue(6))]),
        ],
        vec![
            (Source::Step(0), vec![(vec![1, 0], residue(2))]),
            (Source::Generator(0), vec![(vec![0, 0], residue(5))]),
        ],
    ];
    if read(&d) != want {
        failures.push(format!("over GF(7): {got:?}", got = read(&d)));
    }
    let shape = (d.variables(), d.len(), d.is_empty(), d.over_q());
    if shape != (2, 2, false, false) || d.step(2).is_some() {
        failures.push(format!("the accessors of {d:?}"));
    }
    let basis: Vec<Option<usize>> = (0..3).map(|i| d.basis_step(i)).collect();
    if basis != [Some(1), Some(0), None] {
        failures.push(format!("the basis's steps {basis:?}"));
    }

    // Over Q: e0 = (−1/2·x0 + 0)·f0, whose zero term is left out, and the
    // basis's one element is 4·e0.
    let image = DerivationImage {
        ends: vec![2],
        sources: vec![0, 0],
        exponents: vec![1, 0],
        coefs: Vec::new(),
        basis: vec![0],
    };
    let coefs = [
        Rational::new(BigInt::from(-1), BigInt::from(2)).unwrap(),
        Rational::new(BigInt::from(0), BigInt::from(1)).unwrap(),
    ];
    let lead = BigUint::from(4u32);
    let d = Derivation::of_lifted(&image, &coefs, std::iter::once(&lead), 1)
        .expect("no limit refuses room");
    let rational = |negative, numerator, denominator| Coefficient::Rational {
        negative,
        numerator,
        denominator,
    };
    let want: Read<'_> = vec![
        vec![(
            Source::Generator(0),
            vec![(vec![1], rational(true, &[1], &[2]))],
        )],
        vec![(
            Source::Step(0),
            vec![(vec![0], rational(false, &[4], &[1]))],
        )],
    ];
    if read(&d) != want {
        failures.push(format!("over Q: {got:?}", got = read(&d)));
    }
    if !d.over_q() || d.basis_step(0) != Some(1) {
        failures.push(format!("the accessors of {d:?}"));
    }

    // The zero ideal's derivation has no step.
    let empty = DerivationImage {
        ends: Vec::new(),
        sources: Vec::new(),
        exponents: Vec::new(),
        coefs: Vec::new(),
        basis: Vec::new(),
    };
    let d = Derivation::of_image(empty, 2).expect("no limit refuses room");
    if !d.is_empty() || d.step(0).is_some() || d.basis_step(0).is_some() {
        failures.push(format!("the empty derivation {d:?}"));
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

/// A source of the terms `terms`, each its exponents and its coefficient,
/// which fails after the last where `fails`.
struct Listed<'a> {
    terms: std::slice::Iter<'a, ([u64; 2], Coefficient<'a>)>,
    fails: bool,
}

impl TermSource for Listed<'_> {
    type Error = &'static str;

    fn next(&mut self, exponents: &mut [u64]) -> Result<Option<Coefficient<'_>>, &'static str> {
        match self.terms.next() {
            Some(&(e, coefficient)) => {
                assert_eq!(exponents, [0, 0], "the exponents on entry");
                exponents.copy_from_slice(&e);
                Ok(Some(coefficient))
            }
            None if self.fails => {
                // What a source wrote before it failed is no term.
                exponents.fill(9);
                Err("the source failed")
            }
            None => Ok(None),
        }
    }
}

#[test]
fn an_instance_reads_a_source_as_its_pushes() {
    let mut failures = Vec::new();
    let terms: [([u64; 2], Coefficient<'_>); 7] = [
        ([1, 0], Coefficient::Residue(u64::MAX)),
        (
            [0, 1],
            Coefficient::Integer {
                negative: false,
                magnitude: &[5],
            },
        ),
        (
            [2, 0],
            Coefficient::Integer {
                negative: true,
                magnitude: &[5],
            },
        ),
        (
            [0, 2],
            Coefficient::Integer {
                negative: false,
                magnitude: &[1, 2],
            },
        ),
        (
            [3, 0],
            Coefficient::Integer {
                negative: false,
                magnitude: &[],
            },
        ),
        (
            [0, 3],
            Coefficient::Rational {
                negative: true,
                numerator: &[3, 4],
                denominator: &[7],
            },
        ),
        (
            [u64::MAX, 4],
            Coefficient::Rational {
                negative: false,
                numerator: &[1],
                denominator: &[],
            },
        ),
    ];
    let pushed = |instance: &mut Instance| {
        instance.push_integer(u64::MAX).copy_from_slice(&[1, 0]);
        instance.push_integer(5).copy_from_slice(&[0, 1]);
        instance
            .push_rational(true, &[5], &[1])
            .copy_from_slice(&[2, 0]);
        instance
            .push_rational(false, &[1, 2], &[1])
            .copy_from_slice(&[0, 2]);
        instance
            .push_rational(false, &[], &[1])
            .copy_from_slice(&[3, 0]);
        instance
            .push_rational(true, &[3, 4], &[7])
            .copy_from_slice(&[0, 3]);
        instance
            .push_rational(false, &[1], &[])
            .copy_from_slice(&[u64::MAX, 4]);
    };
    let source = |terms, fails| Listed { terms, fails };
    let none: [([u64; 2], Coefficient<'_>); 0] = [];

    // Two generators of the terms, with the zero generator between.
    let mut want = Instance::new(2, 0);
    pushed(&mut want);
    want.end_generator();
    want.end_generator();
    pushed(&mut want);
    want.end_generator();
    let mut got = Instance::new(2, 0);
    for list in [&terms[..], &none[..], &terms[..]] {
        if let Err(e) = got.read(&mut source(list.iter(), false)) {
            failures.push(format!("a source that does not fail: {e}"));
        }
    }
    if format!("{got:?}") != format!("{want:?}") {
        failures.push(format!("read {got:?}, not {want:?}"));
    }

    // A source that fails, after terms and at its first one, leaves the terms
    // before it and an open generator.
    for list in [&terms[..], &none[..]] {
        let mut want = Instance::new(2, 0);
        if !list.is_empty() {
            pushed(&mut want);
        }
        let mut got = Instance::new(2, 0);
        let result = got.read(&mut source(list.iter(), true));
        if result != Err("the source failed") || format!("{got:?}") != format!("{want:?}") {
            failures.push(format!("a failing source: {result:?}, {got:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

/// A sink that notes every call, and fails the one numbered `fails`, counted
/// from 0.
struct Noted {
    calls: Vec<String>,
    fails: Option<usize>,
}

impl Noted {
    fn note(&mut self, call: String) -> Result<(), usize> {
        let at = self.calls.len();
        self.calls.push(call);
        if self.fails == Some(at) {
            return Err(at);
        }
        Ok(())
    }
}

impl TermSink for Noted {
    type Error = usize;

    fn begin(&mut self, terms: usize) -> Result<(), usize> {
        self.note(format!("begin {terms}"))
    }

    fn term(&mut self, exponents: &[u32], coefficient: Coefficient<'_>) -> Result<(), usize> {
        self.note(format!("{exponents:?} {coefficient:?}"))
    }

    fn end(&mut self) -> Result<(), usize> {
        self.note("end".to_string())
    }
}

#[test]
fn an_element_writes_its_terms_into_a_sink() {
    let mut failures = Vec::new();
    let mut instance = Instance::new(2, 7);
    instance.push_integer(1).copy_from_slice(&[1, 0]);
    instance.push_integer(3).copy_from_slice(&[0, 0]);
    let basis = groebner_terms(&instance, &params(MonomialOrder::Grevlex))
        .unwrap()
        .basis;
    let element = basis.element(0).unwrap();
    let want = ["begin 2", "[1, 0] Residue(1)", "[0, 0] Residue(3)", "end"];
    let mut sink = Noted {
        calls: Vec::new(),
        fails: None,
    };
    let result = element.write(&mut sink);
    if result != Ok(()) || sink.calls != want {
        failures.push(format!("written {result:?}: {calls:?}", calls = sink.calls));
    }
    // A failing call is the last, and its error the result.
    for at in 0..want.len() {
        let mut sink = Noted {
            calls: Vec::new(),
            fails: Some(at),
        };
        let result = element.write(&mut sink);
        if result != Err(at) || sink.calls != want[..=at] {
            failures.push(format!(
                "failing call {at}: {result:?}, {calls:?}",
                calls = sink.calls
            ));
        }
    }
    // The zero polynomial, a cofactor's entry, is begun and ended.
    let mut zero = Integers::new(2, 0).expect("room for no term");
    zero.end_element();
    let zero = zero.finish();
    let mut sink = Noted {
        calls: Vec::new(),
        fails: None,
    };
    let result = zero.element(0).unwrap().write(&mut sink);
    if result != Ok(()) || sink.calls != ["begin 0", "end"] {
        failures.push(format!("zero {result:?}: {calls:?}", calls = sink.calls));
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}
