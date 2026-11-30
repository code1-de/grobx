//! `Rationals::take`, the intake of one coefficient of an attempt, where no lift of a small system
//! leads it: the attempt's prime divides the scaled denominator, and MQRR's first large quotient
//! names no rational. A child of `lift`, whose private types it builds.

use num_bigint::{BigInt, BigUint};
use num_traits::One;
use rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::{At, By, Modulo, Over, Prefixes, Rationals};
use crate::attempt_tests::small;
use crate::lehmer::{First, Mqrr, Scaled};
use crate::mixed_radix_tests::crt_of;
use crate::mqrr_tests::continued;
use crate::rational::{Crt, Radix, Rational};
use crate::shared_tests::{W1, W2, W3, image, limbs};

/// The limbs the tests' radix takes, past every number here.
const LIMBS: usize = 32;

/// What `take` makes of the residue v modulo m, whose image at W1 is c, over `over`, on a part
/// whose chain's last is `last`: whether it was pushed, and the part.
fn taken(m: &BigUint, mqrr: &Mqrr, v: &BigUint, c: u64, last: u64, one: bool) -> (bool, Rationals) {
    let mut part = Rationals::new();
    if last != 1 {
        let first = Rational::new(BigInt::one(), BigInt::from(last)).expect("a denominator");
        part.push_rational(first).expect("no ceiling");
    }
    let radix = Radix::new(W1, LIMBS);
    let crt: Crt = crt_of(&[W2, W3]);
    let prefixes = Prefixes::default();
    let at = At {
        by: By::Chain(Mqrr::new(m)),
        radix: &radix,
        crt: &crt,
        prefixes: &prefixes,
        guess: false,
    };
    let mut residue_at_p = (0, 0);
    let mut over = if one {
        Over::One
    } else {
        Over::Last(&mut residue_at_p)
    };
    let modulo = Modulo { mqrr, rest: &[] };
    let mut euclid = 0;
    let fits = part
        .take(
            Scaled::Residue(limbs(v)),
            c,
            &mut over,
            modulo,
            &at,
            &mut euclid,
        )
        .expect("no ceiling");
    assert_eq!(euclid, 1, "a residue runs MQRR");
    (fits, part)
}

/// The residue of n/d at W1, d prime to it.
fn at_w1(n: u64, d: u64) -> u64 {
    let v = image(&BigInt::from(n), &BigUint::from(d), &BigUint::from(W1)).expect("a unit");
    u64::try_from(v).expect("below W1")
}

/// The case, MQRR's numerator and denominator, the chain's last, the image at p, over 1, and the
/// chain's last after, None where nothing is pushed.
type Case<'a> = (&'a str, &'a BigUint, u64, u64, u64, bool, Option<u64>);

/// q-attempt-time.1 where p, W1, divides l·f, l the chain's last and f MQRR's denominator, and
/// the plain intake over 1: the rational in lowest terms is checked at p, and pushed where it
/// fits, over the chain's last where its denominator divides that, else over their lcm.
#[test]
fn a_prime_that_divides_the_scaled_denominator() {
    let m = BigUint::from(W2) * W3;
    let mqrr = Mqrr::new(&m);
    let residue = |n: &BigUint, d: u64| {
        image(&BigInt::from(n.clone()), &BigUint::from(d), &m).expect("d is a unit modulo m")
    };
    let multiple = BigUint::from(W1) * 5u32;
    let seven = BigUint::from(7u32);
    let five = BigUint::from(5u32);
    let cases: [Case; 8] = [
        (
            "l = 0, f = 1, p divides n",
            &multiple,
            1,
            W1,
            5,
            false,
            Some(W1),
        ),
        (
            "l = 0, f = 1, another image",
            &multiple,
            1,
            W1,
            6,
            false,
            None,
        ),
        ("l = 0, f = 1, n a unit", &seven, 1, W1, 7, false, None),
        (
            "l = 0, f = 3",
            &multiple,
            3,
            W1,
            at_w1(5, 3),
            false,
            Some(3 * W1),
        ),
        (
            "l = 0, f = 3, another image",
            &multiple,
            3,
            W1,
            5,
            false,
            None,
        ),
        ("p divides f", &seven, W1, 1, 7, false, None),
        ("over 1", &five, 3, 1, at_w1(5, 3), true, Some(3)),
        ("over 1, another image", &five, 3, 1, 5, true, None),
    ];
    let mut wrong = Vec::new();
    for (case, n, d, last, c, one, after) in cases {
        let (fits, part) = taken(&m, &mqrr, &residue(n, d), c, last, one);
        let before = usize::from(last != 1);
        let got = fits.then(|| part.last().clone());
        if got != after.map(BigUint::from) || part.len() != before + usize::from(fits) {
            wrong.push(format!("{case}: {got:?}, {len} terms", len = part.len()));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// MQRR's first pass where its rational's terms share a factor (`First::Shared`): the second
/// pass runs to the largest quotient, whose rational is pushed where it fits at p, and nothing is
/// where that one's terms share a factor too.
#[test]
fn a_first_quotient_that_names_no_rational() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x54a2);
    let (mut none, mut some) = (false, false);
    for _ in 0..10_000 {
        let mut a = small(&mut rng, 40);
        a.push(BigUint::one() << 30);
        a.extend(small(&mut rng, 40));
        a.push(BigUint::one() << 45);
        a.extend(small(&mut rng, 40));
        a.push(BigUint::from(2u32));
        let (v, m) = continued(&a);
        let mqrr = Mqrr::with_threshold(&m, 20);
        match mqrr.first(&limbs(&v)) {
            First::Shared => {}
            First::Nothing | First::Rational(_) => continue,
        }
        let largest = mqrr.reconstruct(&limbs(&v));
        match largest {
            Some(r) if !some => {
                let c = r.residue(W1).expect("W1 does not divide d");
                let (fits, part) = taken(&m, &mqrr, &v, c, 1, true);
                assert!(fits && part.len() == 1, "{r:?} fits {c}");
                assert_eq!(part.last(), &r.den);
                let (fits, part) = taken(&m, &mqrr, &v, (c + 1) % W1, 1, true);
                assert!(!fits && part.len() == 0, "{r:?} does not fit");
                some = true;
            }
            None if !none => {
                let (fits, part) = taken(&m, &mqrr, &v, 1, 1, true);
                assert!(!fits && part.len() == 0, "no rational");
                none = true;
            }
            Some(_) | None => {}
        }
        if none && some {
            return;
        }
    }
    panic!("no residue of each kind: with a rational {some}, without {none}");
}
