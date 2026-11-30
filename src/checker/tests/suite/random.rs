//! The checker's random numbers: the generator and its streams, the seeds from the system, and
//! the plan that draws one.

use rand_core::Rng;

use crate::ErrorBound;
use crate::checker::check::Plan;
use crate::checker::random::{self, Seed, Stream};
use crate::checker::tests::common::BOUND;
use crate::checker::{Error, Mode, plan};

/// The first four draws of `stream` under `seed`.
fn draws(seed: Seed, stream: Stream) -> [u64; 4] {
    let mut generator = random::generator(seed, stream);
    std::array::from_fn(|_| generator.next_u64())
}

/// The generator is `ChaCha20`: its first draw under the zero seed is the first eight bytes of the
/// keystream for a zero key and nonce (RFC 8439, A.1, test vector 1), little-endian. A stream
/// repeats under its seed, the two streams differ, and the seed's last byte counts.
#[test]
fn generator() {
    let zero = Seed::default();
    assert_eq!(draws(zero, Stream::Combinations)[0], 0x903d_f1a0_ade0_b876);
    let mut last = zero;
    last[31] = 1;
    for stream in [Stream::Combinations, Stream::Points] {
        assert_eq!(draws(last, stream), draws(last, stream), "{stream:?}");
        assert_ne!(draws(zero, stream), draws(last, stream), "{stream:?}");
    }
    assert_ne!(
        draws(zero, Stream::Combinations),
        draws(zero, Stream::Points)
    );
}

/// Two seeds from the operating system differ, and their last eight bytes are drawn too.
#[test]
fn os_seed() {
    let seed = || random::os_seed().expect("the system's random source");
    let (first, second) = (seed(), seed());
    assert_ne!(first, second);
    assert_ne!(first[24..], [0; 8]);
}

/// At a bound from the floor up each plan has a seed of its own, at 0 and below the floor the
/// check draws nothing, and a bound outside [0, 1) is refused.
#[test]
fn plan_of_a_bound() {
    let seed = |error| match plan(error) {
        Ok(Plan::Bounded { seed, .. }) => Some(seed),
        Ok(Plan::Mode(Mode::Exact)) => None,
        Err(e) => panic!("{error}: {e:?}"),
    };
    let first = seed(BOUND).expect("a bound above 0 draws a seed");
    assert_ne!(seed(BOUND), Some(first));
    assert!(seed(0.0).is_none());
    let floor = ErrorBound::FLOOR;
    assert!(seed(floor).is_some());
    for error in [f64::from_bits(floor.to_bits() - 1), 1e-300, 5e-324] {
        assert!(seed(error).is_none(), "{error:e}");
    }
    for error in [1.0, -0.5, f64::NAN] {
        assert!(matches!(plan(error), Err(Error::Bound)), "{error}");
    }
}
