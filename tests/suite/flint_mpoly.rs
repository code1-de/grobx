//! `grobx::flint::groebner` against a real FLINT, the one flint3-sys builds,
//! over Q and over GF(p): its basis is that of the same generators as an
//! instance text, its cofactors give that basis by FLINT's arithmetic, and it
//! refuses what it cannot take. The test command builds no FLINT and leaves
//! this file out; it runs by
//! `cargo test --profile checked -p grobx --features flint --test suite flint_mpoly::`.

#![cfg(feature = "flint")]

use std::num::NonZeroUsize;
use std::ptr;
use std::time::Duration;

use flint_mpoly::generic::{Builder, Context, Poly};
use flint_mpoly::{Fmpq, Fmpz, Order, PrimeField, Rationals, nmod};
use flint3_sys::{fmpq_mpoly_is_canonical, nmod_mpoly_is_canonical};
use grobx::flint::{FlintField, groebner};
use grobx::{BadGenerator, CheckerMode, Error, MonomialOrder, Options, Params, Stop, Threads};

const ORDERS: [(Order, MonomialOrder); 3] = [
    (Order::DegRevLex, MonomialOrder::Grevlex),
    (Order::DegLex, MonomialOrder::Deglex),
    (Order::Lex, MonomialOrder::Lex),
];

/// The smallest primes, one of the size the engine's packed rows end at, and
/// the largest below 2^31 and below 2^64.
const PRIMES: [u64; 5] = [2, 3, 101, 2_147_483_647, 18_446_744_073_709_551_557];

const SYSTEMS: [&[&str]; 10] = [
    &["0"],
    &["x - 1", "x"],
    &["7/3"],
    &["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"],
    &["x/6 - 5*y/7", "0", "-4*y^2 + 2*z", "x/6 - 5*y/7"],
    &["-x^2 + 1/2", "y - x", "z^3 - y*x"],
    &[
        "123456789012345678901234567890*x - y",
        "y^2 - 1/98765432109876543210987654321*z",
        "z^2 - x",
    ],
    &[
        "x^2 + 2*y^2 + 2*z^2 - x",
        "2*x*y + 2*y*z - y",
        "x + 2*y + 2*z - 1",
    ],
    &["x*y - z^2", "x^2*z - y"],
    &["x^40*y - 1", "y^30 - x"],
];

/// As `SYSTEMS` without a division, which is by 0 mod some prime.
const RESIDUE_SYSTEMS: [&[&str]; 10] = [
    &["0"],
    &["x - 1", "x"],
    &["7"],
    &["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"],
    &["5*x - 7*y", "0", "-4*y^2 + 2*z", "5*x - 7*y"],
    &["-x^2 + 3", "y - x", "z^3 - y*x"],
    &[
        "123456789012345678901234567890*x - y",
        "y^2 - 98765432109876543210987654321*z",
        "z^2 - x",
    ],
    &[
        "x^2 + 2*y^2 + 2*z^2 - x",
        "2*x*y + 2*y*z - y",
        "x + 2*y + 2*z - 1",
    ],
    &["x*y - z^2", "x^2*z - y"],
    &["x^40*y - 1", "y^30 - x"],
];

/// What the tests ask of a field beyond what the call does.
trait Tested: FlintField {
    /// The second line of an instance text over the ring's field.
    fn characteristic(ring: &Context<Self>) -> u64;

    fn is_canonical(f: &Poly<'_, Self>) -> bool;

    /// Adds a term of a random small coefficient.
    fn random_term(builder: &mut Builder<'_, Self>, random: &mut Random, exponents: &[u64; 3]);
}

impl Tested for Rationals {
    fn characteristic(_: &Context<Rationals>) -> u64 {
        0
    }

    fn is_canonical(f: &Poly<'_, Rationals>) -> bool {
        // SAFETY: the pointers are those of a polynomial and of its context
        unsafe { fmpq_mpoly_is_canonical(f.as_ptr(), f.context().as_ptr()) != 0 }
    }

    fn random_term(
        builder: &mut Builder<'_, Rationals>,
        random: &mut Random,
        exponents: &[u64; 3],
    ) {
        let numerator = Fmpz::from(i64::from(random.below(19)) - 9);
        let denominator = Fmpz::from(i64::from(random.below(6)) + 1);
        let c = Fmpq::new(&numerator, &denominator).expect("not 0");
        builder.term(c, exponents).expect("three exponents");
    }
}

impl Tested for PrimeField {
    fn characteristic(ring: &nmod::Context) -> u64 {
        ring.modulus()
    }

    fn is_canonical(f: &nmod::Poly<'_>) -> bool {
        // SAFETY: the pointers are those of a polynomial and of its context
        unsafe { nmod_mpoly_is_canonical(f.as_ptr(), f.context().as_ptr()) != 0 }
    }

    fn random_term(builder: &mut nmod::Builder<'_>, random: &mut Random, exponents: &[u64; 3]) {
        let c = i64::from(random.below(19)) - 9;
        builder.term(c, exponents).expect("three exponents");
    }
}

fn options() -> Options {
    Options::new(Threads::Count(NonZeroUsize::MIN), 7)
}

fn parsed<'a, F: Tested>(ring: &'a Context<F>, texts: &[&str]) -> Vec<Poly<'a, F>> {
    texts
        .iter()
        .map(|t| ring.parse(t).expect("a polynomial"))
        .collect()
}

fn written<F: Tested>(polys: &[Poly<'_, F>]) -> Vec<String> {
    polys.iter().map(ToString::to_string).collect()
}

/// The monic basis of the same generators as an instance text.
fn text_basis<'a, F: Tested>(
    ring: &'a Context<F>,
    gens: &[Poly<'a, F>],
    order: &MonomialOrder,
) -> Vec<Poly<'a, F>> {
    let names: Vec<&str> = ring.variable_names().collect();
    let text = format!(
        "{names}\n{p}\n{gens}\n",
        names = names.join(","),
        p = F::characteristic(ring),
        gens = written(gens).join(",\n")
    );
    let mut params = Params::default();
    params.order = order.clone();
    let basis = grobx::groebner(&text, &params)
        .expect("a basis of the text")
        .basis;
    let elements = basis
        .strip_prefix('[')
        .and_then(|b| b.trim_end().strip_suffix("]:"))
        .expect("a basis text");
    elements
        .split(',')
        .filter(|e| !e.trim().is_empty())
        .map(|e| {
            let mut element = ring.parse(e.trim()).expect("a basis element");
            element.make_monic().expect("an element is not zero");
            element
        })
        .collect()
}

/// What is wrong with the call of `gens`, whose ring's order is `order`.
fn flaws<'a, F: Tested>(
    ring: &'a Context<F>,
    gens: &[Poly<'a, F>],
    order: &MonomialOrder,
    options: &Options,
) -> Vec<String> {
    let p = F::characteristic(ring);
    let result = match groebner(gens, options) {
        Ok(result) => result,
        Err(error) => return vec![format!("{gens:?} over {p}: {error}")],
    };
    let mut flaws = Vec::new();
    let want = text_basis(ring, gens, order);
    if result.basis != want {
        flaws.push(format!(
            "{gens:?} over {p} in {order:?}: {basis:?} in place of {want:?}",
            basis = result.basis
        ));
    }
    if !result.basis.iter().all(F::is_canonical) {
        flaws.push(format!(
            "{gens:?} over {p}: a basis element is not canonical"
        ));
    }
    if result.derivation.is_some() || result.cofactors.is_some() != options.cofactors {
        flaws.push(format!("{gens:?} over {p}: what the outcome carries"));
    }
    if let Some(cofactors) = &result.cofactors {
        if cofactors.len() != result.basis.len() {
            flaws.push(format!("{gens:?} over {p}: {n} rows", n = cofactors.len()));
        }
        for (row, element) in cofactors.iter().zip(&result.basis) {
            if row.len() != gens.len() || !row.iter().all(F::is_canonical) {
                flaws.push(format!("{gens:?} over {p}: the row of {element}"));
                continue;
            }
            let mut sum = ring.zero();
            for (cofactor, generator) in row.iter().zip(gens) {
                sum = cofactor
                    .mul(generator)
                    .and_then(|product| sum.add(&product))
                    .expect("one ring");
            }
            if sum != *element {
                flaws.push(format!(
                    "{gens:?} over {p}: {row:?} gives {sum}, not {element}"
                ));
            }
        }
    }
    flaws
}

/// The calls of `systems` in the ring, with and without cofactors.
fn system_flaws<F: Tested>(
    ring: &Context<F>,
    systems: &[&[&str]],
    order: &MonomialOrder,
) -> Vec<String> {
    let mut failures = Vec::new();
    for system in systems {
        let gens = parsed(ring, system);
        for cofactors in [false, true] {
            let mut options = options();
            options.cofactors = cofactors;
            failures.extend(flaws(ring, &gens, order, &options));
        }
    }
    failures
}

#[test]
fn the_basis_of_the_text_and_its_cofactors() {
    let mut failures = Vec::new();
    for (order, theirs) in ORDERS {
        let names = ["x", "y", "z"];
        let ring = flint_mpoly::Context::new(&names, order).expect("three names");
        failures.extend(system_flaws(&ring, &SYSTEMS, &theirs));
        for p in PRIMES {
            let ring = nmod::Context::new(p, &names, order).expect("a prime and three names");
            failures.extend(system_flaws(&ring, &RESIDUE_SYSTEMS, &theirs));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// xorshift64*, seeded: a failing case repeats.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let high = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32;
        u32::try_from(high % u64::from(bound)).expect("below the bound")
    }

    /// Up to four terms in three variables, of a degree below `degrees` in
    /// each, with small coefficients.
    fn poly<'a, F: Tested>(&mut self, ring: &'a Context<F>, degrees: u32) -> Poly<'a, F> {
        let mut builder = ring.builder();
        for _ in 0..self.below(5) {
            let exponents = [0; 3].map(|_| u64::from(self.below(degrees)));
            F::random_term(&mut builder, self, &exponents);
        }
        builder.build()
    }
}

/// The calls of random systems in the ring, whose order is `order`.
fn random_flaws<F: Tested>(ring: &Context<F>, order: &MonomialOrder, seeds: u64) -> Vec<String> {
    // lex bases of random systems of higher degrees take too long
    let degrees = match ring.order() {
        Order::Lex => 2,
        Order::DegLex | Order::DegRevLex => 3,
    };
    let mut failures = Vec::new();
    for seed in 1..=seeds {
        let mut random = Random(seed);
        let gens: Vec<Poly<'_, F>> = (0..=random.below(3))
            .map(|_| random.poly(ring, degrees))
            .collect();
        let mut options = options();
        options.cofactors = seed % 2 == 0;
        failures.extend(flaws(ring, &gens, order, &options));
    }
    failures
}

#[test]
fn random_systems() {
    let mut failures = Vec::new();
    for (order, theirs) in ORDERS {
        let names = ["a", "b_1", "_c"];
        let ring = flint_mpoly::Context::new(&names, order).expect("three names");
        failures.extend(random_flaws(&ring, &theirs, 100));
        for p in PRIMES {
            let ring = nmod::Context::new(p, &names, order).expect("a prime and three names");
            failures.extend(random_flaws(&ring, &theirs, 60));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The basis of two generators in the lex ring, which is in the ring, and the
/// zero ideal's.
fn in_the_ring<F: Tested>(ring: &Context<F>, want: [&str; 2]) {
    let gens = parsed(ring, &["x^2 + y", "x*y - 1"]);
    let result = groebner(&gens, &options()).expect("a basis");
    assert_eq!(written(&result.basis), want);
    assert!(result.basis.iter().all(|g| ptr::eq(g.context(), ring)));
    let zero = groebner(&[ring.zero()], &options()).expect("the zero ideal");
    assert!(zero.basis.is_empty());
    assert!(zero.cofactors.is_none());
    let mut with = options();
    with.cofactors = true;
    let zero = groebner(&[ring.zero()], &with).expect("the zero ideal");
    assert_eq!(zero.cofactors, Some(Vec::new()));
}

#[test]
fn the_basis_in_the_ring() {
    let ring = flint_mpoly::Context::lex(&["x", "y"]).expect("two names");
    in_the_ring(&ring, ["y^3 + 1", "x + y^2"]);
    let ring = nmod::Context::lex(7, &["x", "y"]).expect("a prime and two names");
    in_the_ring(&ring, ["y^3+1", "x+y^2"]);
}

#[test]
fn the_options() {
    let ring = flint_mpoly::Context::degrevlex(&["x", "y", "z"]).expect("three names");
    let gens = parsed(&ring, &["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"]);
    let want = groebner(&gens, &options()).expect("a basis").basis;
    let mut with = options();
    with.threads = Threads::All;
    with.checker = Some(CheckerMode::Exact);
    with.report = true;
    let result = groebner(&gens, &with).expect("a certified basis");
    assert_eq!(result.basis, want);
    assert!(result.report.is_some_and(|r| r.contains("end")));
    assert_eq!(
        groebner(&gens, &Options::default()).expect("a basis").basis,
        want
    );

    let mut stopped = options();
    stopped.deadline = Some(Duration::ZERO);
    assert!(matches!(
        groebner(&gens, &stopped),
        Err(Error::Stopped {
            stop: Stop::Deadline,
            ..
        })
    ));
    let mut derivation = options();
    derivation.derivation = true;
    assert_eq!(
        groebner(&gens, &derivation).err(),
        Some(Error::Unsupported {
            what: "the derivation of a call on FLINT's polynomials"
        })
    );
}

/// A generator of `other`, which is not the ring of the first ones, and
/// exponents the engine cannot hold; `foreign` is how `x - y` of `other` is
/// written.
fn refusals<F: Tested>(ring: &Context<F>, other: &Context<F>, foreign: &str) {
    let gens = [ring.zero(), ring.one(), other.parse("x - y").expect("one")];
    let refused = groebner(&gens, &options()).expect_err("a foreign ring");
    assert_eq!(
        refused,
        Error::Ring {
            at: BadGenerator::new(2, foreign)
        }
    );
    assert_eq!(refused.name(), "Ring");
    assert_eq!(
        refused.to_string(),
        format!("another ring than the first generator's in generator 2: {foreign}")
    );

    for exponent in ["2147483648", "9223372036854775808", "18446744073709551616"] {
        let high = ring.parse(&format!("y^{exponent} - 1")).expect("a power");
        let at = Some(BadGenerator::new(1, &high));
        let gens = [ring.parse("x").expect("a variable"), high];
        assert_eq!(
            groebner(&gens, &options()).err(),
            Some(Error::Overflow { at }),
            "{exponent}"
        );
    }
}

#[test]
fn what_it_refuses() {
    assert_eq!(
        groebner::<Rationals>(&[], &options()).err(),
        Some(Error::Unsupported {
            what: "a call without a generator, which names no ring"
        })
    );

    // the same names and order, another object
    let names = ["x", "y"];
    let ring = flint_mpoly::Context::degrevlex(&names).expect("two names");
    let other = flint_mpoly::Context::degrevlex(&names).expect("two names");
    refusals(&ring, &other, "x - y");
    let ring = nmod::Context::degrevlex(7, &names).expect("a prime and two names");
    let other = nmod::Context::degrevlex(11, &names).expect("a prime and two names");
    refusals(&ring, &other, "x+10*y");

    // cut after 200 characters, a name of more bytes than characters among them
    let ring = flint_mpoly::Context::degrevlex(&names).expect("two names");
    let long = flint_mpoly::Context::lex(&["ä"]).expect("a name");
    let large = long.parse("(ä + 1)^60").expect("a polynomial");
    let want: String = large.to_string().chars().take(200).chain(['…']).collect();
    let mut cut = groebner(&[ring.one(), large], &options()).expect_err("a foreign ring");
    assert_eq!(cut.generator_mut().map(|g| &g.generator), Some(&want));
}
