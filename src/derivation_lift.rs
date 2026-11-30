//! The derivation over Q (`OBJECTIVES.md`, _Derivation_): the derivations
//! of the replays of one record, which share their steps, sources, and
//! multipliers, each coefficient reconstructed as a rational from its
//! residues at the replays' primes.

use num_bigint::BigUint;
use num_traits::{One, Zero};

use crate::Stop;
use crate::blocks;
use crate::budget::{Budget, Site};
use crate::cofactors::DerivationImage;
use crate::field::shoup_factor;
use crate::lehmer::{Mqrr, Scaled, gcd};
use crate::lift::lowest;
use crate::rational::{Crt, Radix, Rational, residue, scale_images};

// derivation.13 design-checked -- a coefficient of the derivation over Q is reconstructed by MQRR from its residues at every prime but the last, and kept where it reduces to its residue at the last, the replays going on until every coefficient is kept, not the basis's lifting with the derivation's coefficients among its parts (not measured)
/// The replays' derivations of one record: the first's steps, sources,
/// and multipliers, and every coefficient's residues at each prime.
pub(crate) struct Lifted {
    shape: DerivationImage,
    /// Per prime, in order, every coefficient's residue.
    residues: Vec<u64>,
    primes: Vec<u64>,
    /// Every prime but the last, combined.
    crt: Crt,
    /// Per coefficient, its rational where kept, below `open`.
    rationals: Vec<Rational>,
    /// The first coefficient not kept; every one before it is.
    open: usize,
    /// Per step, the lcm of the denominators of its coefficients kept.
    scales: Vec<BigUint>,
}

impl Lifted {
    /// Whether a replay's derivation `own` makes it a misfit of the record
    /// whose replays lifted `lifted`: where it has none, or other steps,
    /// sources, multipliers, or written steps of the basis's elements.
    pub(crate) fn misfits(lifted: Option<&Lifted>, own: Option<&DerivationImage>) -> bool {
        match (lifted, own) {
            (Some(lifted), Some(own)) => !lifted.shape.fits(own),
            (None, Some(_)) => false,
            (Some(_) | None, None) => true,
        }
    }

    /// Takes `image`, a replay's derivation at `primes`, its residues one
    /// prime after the other, into `slot`'s lifting, or starts one there.
    /// The image fits (`misfits`), and its primes are new to the lifting. A
    /// stop where `blocks::room` refuses the lifting's growth.
    pub(crate) fn take(
        slot: &mut Option<Lifted>,
        image: DerivationImage,
        primes: &[u64],
    ) -> Result<(), Stop> {
        debug_assert!(!primes.is_empty(), "a replay's prime");
        debug_assert_eq!(
            image.coefs.len(),
            image.sources.len() * primes.len(),
            "a residue per summand and prime"
        );
        let Some(lifted) = slot else {
            let len = image.sources.len();
            blocks::room_of::<u64>(image.coefs.len())?;
            blocks::room_of::<Rational>(len)?;
            blocks::room_of::<BigUint>(image.ends.len())?;
            let zero = Rational {
                num: Zero::zero(),
                den: BigUint::one(),
            };
            let mut lifted = Lifted {
                residues: image.coefs.clone(),
                primes: vec![primes[0]],
                crt: Crt::new(),
                rationals: vec![zero; len],
                open: 0,
                scales: vec![BigUint::one(); image.ends.len()],
                shape: image,
            };
            for &p in &primes[1..] {
                lifted.push_prime(p)?;
            }
            *slot = Some(lifted);
            return Ok(());
        };
        debug_assert!(lifted.shape.fits(&image), "the derivation of the record");
        blocks::room_for(&lifted.residues, image.coefs.len())?;
        lifted.residues.extend_from_slice(&image.coefs);
        for &p in primes {
            lifted.push_prime(p)?;
        }
        Ok(())
    }

    /// Takes p past the primes, the last before it joining the CRT. A stop
    /// where `blocks::room` refuses the growth.
    fn push_prime(&mut self, p: u64) -> Result<(), Stop> {
        #[allow(
            clippy::expect_used,
            reason = "`take` starts a lifting with a prime, and no prime is removed"
        )]
        let last = *self.primes.last().expect("a prime from the first image");
        let step = self.crt.step(last, 1);
        self.crt.push(step)?;
        blocks::room_for(&self.primes, 1)?;
        self.primes.push(p);
        Ok(())
    }

    // derivation.16 cited-checked: traverso-1989 §Reconstruction algorithms -- the coefficients are lifted one at a time, and the others are multiplied by the denominator found; here per step, whose coefficients share their denominators, as the basis's lifting does per element
    // derivation.18 cited-checked: parisse-2019 §2 -- an attempt is made to reconstruct the first basis element that is not yet reconstructed and check that it fits with the last prime; if successful, try the next one until reconstruction fails; here the first coefficient not kept, as the basis's lifting does per element (q-lift.15)
    /// From the first coefficient not kept on, reconstructs each from its
    /// residues at every prime but the last, and keeps it where it reduces
    /// to its residue at the last, until one does not: whether every
    /// coefficient is kept. A coefficient's images are scaled by l, its
    /// step's lcm of the denominators kept: where v = u·l mod M is small the
    /// rational is v/l, else n′/(l·f) for MQRR's n′/f on v. A coefficient
    /// tried spends a unit of `budget` per residue squared, and a scale's
    /// residues a unit per limb and prime; a stop where the budget's check
    /// stops the call.
    pub(crate) fn complete(&mut self, budget: &mut Budget) -> Result<bool, Stop> {
        let len = self.rationals.len();
        let k = self.primes.len();
        if k < 2 || self.open == len {
            return Ok(self.open == len);
        }
        let mqrr = Mqrr::new(self.crt.modulus());
        let last = Radix::new(self.primes[k - 1], 1);
        let before = &self.primes[..k - 1];
        let mut images = Vec::with_capacity(k - 1);
        let (mut scaled, mut digits, mut limbs) = (Vec::new(), Vec::new(), Vec::new());
        let (mut ls, mut factors) = (Vec::with_capacity(k - 1), Vec::with_capacity(k - 1));
        let first = self
            .shape
            .ends
            .partition_point(|&end| end as usize <= self.open);
        for s in first..self.shape.ends.len() {
            let end = self.shape.ends[s] as usize;
            let mut scale = self.scales[s].clone();
            let mut renew = true;
            while self.open < end {
                let c = self.open;
                if renew {
                    budget.spend(k * scale.iter_u64_digits().len(), Site::Merge)?;
                    ls.clear();
                    ls.extend(before.iter().map(|&p| residue(&scale, p)));
                    factors.clear();
                    factors.extend(ls.iter().zip(before).map(|(&l, &p)| shoup_factor(l, p)));
                    renew = false;
                }
                budget.spend(k * k, Site::Merge)?;
                images.clear();
                images.extend((0..k - 1).map(|t| self.residues[t * len + c]));
                scale_images(&images, &ls, &factors, before, &mut scaled);
                let (converted, _) = self.crt.convert(&scaled, &mut digits, &mut limbs);
                let r = match mqrr.classify(converted, &limbs) {
                    Scaled::Small(v) => Some(lowest(&v, &scale)),
                    Scaled::Residue(x) => mqrr
                        .reconstruct(&x)
                        .map(|found| lowest(&found.num, &(&scale * &found.den))),
                };
                match r {
                    Some(r) if last.fits(&r, self.residues[(k - 1) * len + c]) => {
                        let shared = gcd(&scale, &r.den);
                        if !(&r.den / &shared).is_one() {
                            scale = &scale / &shared * &r.den;
                            renew = true;
                        }
                        self.rationals[c] = r;
                        self.open += 1;
                    }
                    Some(_) | None => {
                        self.scales[s] = scale;
                        return Ok(false);
                    }
                }
            }
            self.scales[s] = scale;
        }
        Ok(true)
    }

    /// The derivation's steps, sources, and multipliers.
    pub(crate) fn shape(&self) -> &DerivationImage {
        &self.shape
    }

    /// Every coefficient's rational, in the order of the shape's summands,
    /// once `complete` has kept them all.
    pub(crate) fn coefficients(&self) -> &[Rational] {
        debug_assert_eq!(self.open, self.rationals.len(), "a coefficient not kept");
        &self.rationals
    }
}
