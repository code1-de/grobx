//! Test code for the primes from 2^31 to 2^64 (`gfp-large-primes`): the
//! primes the test code runs on and an instance read over another prime.
//! Nothing here leans on the engine.

// gfp-large-primes.13 practice-checked: boundary-value testing -- the test code's primes are the least past 2^31, those on either side of 2^32 and of 2^63, the largest below 2^62, and the largest below 2^64, not random primes
/// The primes of the test code: 2^31 + 11, 2^32 − 5, 2^32 + 15, 2^62 − 57,
/// 2^63 − 25, 2^63 + 29, and 2^64 − 59.
pub const LARGE: [u64; 7] = [
    2_147_483_659,
    4_294_967_291,
    4_294_967_311,
    4_611_686_018_427_387_847,
    9_223_372_036_854_775_783,
    9_223_372_036_854_775_837,
    18_446_744_073_709_551_557,
];

// hygiene.22 design-checked -- the suite's `P64`, the same prime, is this constant, not a constant beside it under a name of its own (not measured)
/// The least prime past 2^31, whose field `Gf64` takes no band.
pub const LEAST: u64 = 2_147_483_659;
/// The largest prime below 2^64.
pub const LARGEST: u64 = 18_446_744_073_709_551_557;

// hygiene.22 design-checked -- the suite's six other `over`, which give the same for every text, are this one, though their tokens differ and the scan pairs two of them with no copy, not a shared definition beside it nor the two left in their files (not measured)
/// The instance `text` with its characteristic line replaced by `p`.
pub fn over(text: &str, p: u64) -> String {
    let mut lines = text.splitn(3, '\n');
    let names = lines.next().expect("a variable line");
    let _ = lines.next();
    let rest = lines.next().unwrap_or("");
    format!("{names}\n{p}\n{rest}")
}
