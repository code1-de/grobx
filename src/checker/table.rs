//! The monomials of a check, numbered: an open-addressing table whose keys
//! are kept back to back.

use crate::checker::narrow::Narrow;

/// The multiplier of the table's hash: ⌊2^64/φ⌋, φ the golden ratio.
const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

/// The shift that folds the high half of the hash into its low half.
const FOLD: u32 = u64::BITS / 2;

/// The table's slots at the start, a power of two.
const SLOTS: usize = 1 << 12;

/// The table's slots stay at least this many times its monomials.
const LOAD: usize = 2;

pub struct Monomials {
    w: usize,
    /// The monomials, `w` words each, back to back, by id.
    keys: Vec<u32>,
    /// One more than a monomial's id, or 0 where empty.
    slots: Vec<u32>,
}

impl Monomials {
    pub fn new(w: usize) -> Monomials {
        Monomials {
            w,
            keys: Vec::new(),
            slots: vec![0; SLOTS],
        }
    }

    /// How many monomials the table holds.
    pub fn len(&self) -> usize {
        self.keys.len() / self.w
    }

    /// The monomial of id `id`.
    pub fn key(&self, id: u32) -> &[u32] {
        let at = id as usize * self.w;
        &self.keys[at..at + self.w]
    }

    fn hash(m: &[u32]) -> u64 {
        let mut h = 0u64;
        for &x in m {
            h = (h ^ u64::from(x)).wrapping_mul(MULTIPLIER);
            h ^= h >> FOLD;
        }
        h
    }

    /// The slot of m: where it is, or the empty slot where it would go.
    fn slot(&self, m: &[u32]) -> usize {
        let mask = self.slots.len() - 1;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the mask keeps the slot below the table's size"
        )]
        let mut s = Monomials::hash(m) as usize & mask;
        loop {
            let e = self.slots[s];
            if e == 0 || self.key(e - 1) == m {
                return s;
            }
            s = (s + 1) & mask;
        }
    }

    /// The id of m, and whether the table numbered it anew; None where the
    /// table holds as many monomials as a u32 numbers.
    pub fn intern(&mut self, m: &[u32]) -> Option<(u32, bool)> {
        debug_assert_eq!(m.len(), self.w, "m is a monomial");
        let s = self.slot(m);
        if let Some(id) = self.slots[s].checked_sub(1) {
            return Some((id, false));
        }
        let id = u32::try_from(self.len())
            .ok()
            .filter(|&id| id < u32::MAX - 1)?;
        self.keys.extend_from_slice(m);
        self.slots[s] = id + 1;
        if LOAD * self.len() > self.slots.len() {
            self.grow();
        }
        Some((id, true))
    }

    fn grow(&mut self) {
        let mut slots = vec![0u32; 2 * self.slots.len()];
        let mask = slots.len() - 1;
        for id in 0..self.len() {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "the mask keeps the slot below the table's size"
            )]
            let mut s = Monomials::hash(&self.keys[id * self.w..(id + 1) * self.w]) as usize & mask;
            while slots[s] != 0 {
                s = (s + 1) & mask;
            }
            slots[s] = Narrow::<u32>::narrow(id) + 1;
        }
        self.slots = slots;
    }
}
