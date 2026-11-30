//! The checker's random numbers: `ChaCha20` under a seed from the operating
//! system's random source.

use chacha20::ChaCha20Rng;
use rand_core::SeedableRng;

use crate::ErrorBound;
use crate::checker::Error;

/// The seed of a check's draws, `ChaCha20`'s key.
pub type Seed = [u8; ErrorBound::SEED_BYTES];

/// The generator the checker draws from.
pub type Generator = ChaCha20Rng;

/// What a generator draws for.
#[derive(Clone, Copy, Debug)]
pub enum Stream {
    /// The random combinations.
    Combinations,
    /// The points of the rows stage, and over Q their primes.
    Points,
}

// checker-cheap.13 design-checked -- each stage draws from a ChaCha20 stream of its own under the check's seed, not from one generator passed from stage to stage (not measured)
/// The generator of `stream` under `seed`, at the stream's start.
pub fn generator(seed: Seed, stream: Stream) -> Generator {
    let mut generator = Generator::from_seed(seed);
    generator.set_stream(match stream {
        Stream::Combinations => 0,
        Stream::Points => 1,
    });
    generator
}

// checker-bounded.8 practice-checked: operating-system entropy -- the seed is 32 bytes of the operating system's random source, not a seed the caller passes
/// A seed from the operating system's random source.
///
/// # Errors
///
/// `Error::Random` where the source fails.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub fn os_seed() -> Result<Seed, Error> {
    let mut seed = Seed::default();
    getrandom::fill(&mut seed).map_err(|e| Error::Random(e.to_string()))?;
    Ok(seed)
}

// On wasm32-unknown-unknown neither the standard library nor getrandom has a random source of its
// own: the page that loads the module supplies this import from the browser's
// crypto.getRandomValues.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[link(wasm_import_module = "grobx")]
unsafe extern "C" {
    /// Fills the `len` bytes at `bytes` from the browser's cryptographic random source.
    fn random_fill(bytes: *mut u8, len: usize);
}

/// A seed from the browser's cryptographic random source (`random_fill`).
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the signature of the other targets' `os_seed`, whose source can fail"
)]
pub fn os_seed() -> Result<Seed, Error> {
    let mut seed = Seed::default();
    // SAFETY: `random_fill` writes the `len` bytes at `bytes` alone, and the array holds them.
    unsafe { random_fill(seed.as_mut_ptr(), seed.len()) };
    Ok(seed)
}
