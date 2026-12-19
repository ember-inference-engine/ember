//! 512-lane bitmask and inline-64 spillable scratch buffer for cohort planning.
//!
//! Lifts Ember's wave/cohort lane cap from 64 (`u64`) to 512 (`[u64; 8]`) for
//! Slice 3 of `docs/history/step-law-roof-998.md`, while preserving:
//! - single-word fast paths when every lane index is `< 64`,
//! - zero heap allocation on the C1–C64 stack path via [`InlineBuf`], and
//! - backward-compatible JSON serialization (plain `u64` whenever high words
//!   are zero, word array when lanes `>= 64` are set).

use std::fmt;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, Deref, DerefMut, Not};

/// Stack-resident lane capacity matching C1–C64 waves; waves wider than this
/// spill scratch arrays cleanly to heap without inflating C1–C64 stack frames.
pub(crate) const INLINE_WAVE_LANES: usize = 64;

/// Compact 512-lane bitmask (`[u64; 8]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct LaneMask([u64; Self::WORDS]);

impl LaneMask {
    /// Maximum number of lane indices representable by [`LaneMask`].
    pub(crate) const CAPACITY: usize = 512;
    /// Number of 64-bit words backing [`LaneMask`].
    pub(crate) const WORDS: usize = Self::CAPACITY / 64;
    /// Empty mask (no lanes set).
    pub(crate) const EMPTY: Self = Self([0; Self::WORDS]);

    /// Construct a mask from the low 64 lane bits (`0..64`).
    #[inline]
    pub(crate) const fn from_u64(low: u64) -> Self {
        let mut words = [0u64; Self::WORDS];
        words[0] = low;
        Self(words)
    }

    /// Construct a mask from all eight 64-bit words.
    #[inline]
    pub(crate) const fn from_words(words: [u64; Self::WORDS]) -> Self {
        Self(words)
    }

    /// Write this mask's exact JSON form directly into `out`, matching
    /// [`serde::Serialize`] byte-for-byte.
    pub(crate) fn write_json<W: std::io::Write + ?Sized>(self, out: &mut W) -> std::io::Result<()> {
        use crate::planner_ledger::json_wire::write_u64;
        if self.fits_u64() {
            write_u64(out, self.0[0])
        } else {
            out.write_all(b"[")?;
            for (idx, &word) in self.0.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                }
                write_u64(out, word)?;
            }
            out.write_all(b"]")
        }
    }

    /// The low 64 bits (`lanes 0..64`).
    #[cfg(test)]
    #[inline]
    pub(crate) const fn low_u64(self) -> u64 {
        self.0[0]
    }

    /// Mask containing a single lane bit (`EMPTY` if `lane >= CAPACITY`).
    #[cfg(test)]
    #[inline]
    pub(crate) const fn bit(lane: usize) -> Self {
        let mut words = [0u64; Self::WORDS];
        let word = lane >> 6;
        if word < Self::WORDS {
            words[word] = 1u64 << (lane & 63);
        }
        Self(words)
    }

    /// Mask with lanes `0..count.min(CAPACITY)` set.
    #[inline]
    pub(crate) fn all(count: usize) -> Self {
        let count = count.min(Self::CAPACITY);
        if count == 0 {
            return Self::EMPTY;
        }
        if count <= 64 {
            let low = if count == 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            return Self::from_u64(low);
        }
        let mut words = [0u64; Self::WORDS];
        let full = count >> 6;
        let rem = count & 63;
        for slot in &mut words[..full] {
            *slot = u64::MAX;
        }
        if rem > 0 {
            words[full] = (1u64 << rem) - 1;
        }
        Self(words)
    }

    /// Set bit `lane` (no-op if `lane >= CAPACITY`).
    #[inline]
    pub(crate) fn set(&mut self, lane: usize) {
        let word = lane >> 6;
        if word < Self::WORDS {
            self.0[word] |= 1u64 << (lane & 63);
        }
    }

    /// Whether bit `lane` is set.
    #[inline]
    pub(crate) const fn contains(self, lane: usize) -> bool {
        let word = lane >> 6;
        word < Self::WORDS && ((self.0[word] >> (lane & 63)) & 1) != 0
    }

    /// Whether zero bits are set.
    #[inline]
    pub(crate) const fn is_empty(self) -> bool {
        (self.0[0]
            | self.0[1]
            | self.0[2]
            | self.0[3]
            | self.0[4]
            | self.0[5]
            | self.0[6]
            | self.0[7])
            == 0
    }

    /// Whether `self` and `other` share at least one set lane.
    #[inline]
    pub(crate) const fn intersects(self, other: Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3])
            | (self.0[4] & other.0[4])
            | (self.0[5] & other.0[5])
            | (self.0[6] & other.0[6])
            | (self.0[7] & other.0[7]))
            != 0
    }

    /// Whether every set bit lives in `0..64` (all high words zero).
    #[inline]
    pub(crate) const fn fits_u64(self) -> bool {
        (self.0[1] | self.0[2] | self.0[3] | self.0[4] | self.0[5] | self.0[6] | self.0[7]) == 0
    }

    /// Number of set lane bits.
    #[inline]
    pub(crate) const fn count_ones(self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
            + self.0[4].count_ones()
            + self.0[5].count_ones()
            + self.0[6].count_ones()
            + self.0[7].count_ones()
    }

    /// Iterate over every set lane index in ascending order.
    #[inline]
    pub(crate) fn iter_ones(self) -> LaneMaskIter {
        LaneMaskIter {
            words: self.0,
            word_idx: 0,
        }
    }
}

/// Ascending iterator over set lane indices in a [`LaneMask`].
pub(crate) struct LaneMaskIter {
    words: [u64; LaneMask::WORDS],
    word_idx: usize,
}

impl Iterator for LaneMaskIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.word_idx < LaneMask::WORDS {
            let word = self.words[self.word_idx];
            if word != 0 {
                let tz = word.trailing_zeros() as usize;
                self.words[self.word_idx] = word & (word - 1);
                return Some((self.word_idx << 6) + tz);
            }
            self.word_idx += 1;
        }
        None
    }
}

impl From<u64> for LaneMask {
    #[inline]
    fn from(low: u64) -> Self {
        Self::from_u64(low)
    }
}

impl BitOr for LaneMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
            self.0[4] | rhs.0[4],
            self.0[5] | rhs.0[5],
            self.0[6] | rhs.0[6],
            self.0[7] | rhs.0[7],
        ])
    }
}

impl BitOrAssign for LaneMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        for (dst, src) in self.0.iter_mut().zip(rhs.0) {
            *dst |= src;
        }
    }
}

impl BitAnd for LaneMask {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self([
            self.0[0] & rhs.0[0],
            self.0[1] & rhs.0[1],
            self.0[2] & rhs.0[2],
            self.0[3] & rhs.0[3],
            self.0[4] & rhs.0[4],
            self.0[5] & rhs.0[5],
            self.0[6] & rhs.0[6],
            self.0[7] & rhs.0[7],
        ])
    }
}

impl BitAndAssign for LaneMask {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        for (dst, src) in self.0.iter_mut().zip(rhs.0) {
            *dst &= src;
        }
    }
}

impl BitXor for LaneMask {
    type Output = Self;

    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self([
            self.0[0] ^ rhs.0[0],
            self.0[1] ^ rhs.0[1],
            self.0[2] ^ rhs.0[2],
            self.0[3] ^ rhs.0[3],
            self.0[4] ^ rhs.0[4],
            self.0[5] ^ rhs.0[5],
            self.0[6] ^ rhs.0[6],
            self.0[7] ^ rhs.0[7],
        ])
    }
}

impl Not for LaneMask {
    type Output = Self;

    #[inline]
    fn not(self) -> Self {
        Self([
            !self.0[0], !self.0[1], !self.0[2], !self.0[3], !self.0[4], !self.0[5], !self.0[6],
            !self.0[7],
        ])
    }
}

impl fmt::LowerHex for LaneMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.fits_u64() {
            return write!(f, "{:x}", self.0[0]);
        }
        let top = self.0.iter().rposition(|&w| w != 0).unwrap_or(0);
        write!(f, "{:x}", self.0[top])?;
        for &word in self.0[..top].iter().rev() {
            write!(f, "{word:016x}")?;
        }
        Ok(())
    }
}

impl fmt::Display for LaneMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.fits_u64() {
            write!(f, "{}", self.0[0])
        } else {
            write!(f, "0x{self:x}")
        }
    }
}

impl serde::Serialize for LaneMask {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.fits_u64() {
            serializer.serialize_u64(self.0[0])
        } else {
            self.0.serialize(serializer)
        }
    }
}

impl<'de> serde::Deserialize<'de> for LaneMask {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = LaneMask;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a u64 lane mask or an array of up to 8 u64 words")
            }

            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<LaneMask, E> {
                Ok(LaneMask::from_u64(value))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<LaneMask, A::Error> {
                let mut words = [0u64; LaneMask::WORDS];
                let mut idx = 0usize;
                while let Some(word) = seq.next_element::<u64>()? {
                    if idx >= LaneMask::WORDS {
                        return Err(serde::de::Error::custom(
                            "lane mask array exceeds 8 u64 words (512 lanes)",
                        ));
                    }
                    words[idx] = word;
                    idx += 1;
                }
                Ok(LaneMask::from_words(words))
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

#[cfg(test)]
impl PartialEq<u64> for LaneMask {
    #[inline]
    fn eq(&self, other: &u64) -> bool {
        self.fits_u64() && self.0[0] == *other
    }
}

#[cfg(test)]
impl PartialEq<LaneMask> for u64 {
    #[inline]
    fn eq(&self, other: &LaneMask) -> bool {
        other.fits_u64() && other.0[0] == *self
    }
}

/// Fixed-length buffer that lives on the stack up to `N` elements (`<= 64`
/// lanes on C1–C64 waves) and spills to a `Vec<T>` only for wider waves.
pub(crate) enum InlineBuf<T, const N: usize> {
    Inline { buf: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> InlineBuf<T, N> {
    #[inline]
    pub(crate) fn filled(len: usize, value: T) -> Self {
        if len <= N {
            Self::Inline {
                buf: [value; N],
                len,
            }
        } else {
            Self::Heap(vec![value; len])
        }
    }
}

impl<T, const N: usize> Deref for InlineBuf<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl<T, const N: usize> DerefMut for InlineBuf<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_mask_operations_across_all_512_lanes() {
        assert!(LaneMask::EMPTY.is_empty());
        assert_eq!(LaneMask::EMPTY.count_ones(), 0);
        for &count in &[0usize, 1, 63, 64, 65, 128, 255, 256, 257, 511, 512] {
            let mask = LaneMask::all(count);
            assert_eq!(mask.count_ones() as usize, count, "count={count}");
            assert_eq!(mask.fits_u64(), count <= 64, "fits_u64 count={count}");
            let ones: Vec<usize> = mask.iter_ones().collect();
            let expected: Vec<usize> = (0..count).collect();
            assert_eq!(ones, expected, "iter_ones count={count}");
            if count > 0 {
                assert!(mask.contains(0));
                assert!(mask.contains(count - 1));
            }
            if count < LaneMask::CAPACITY {
                assert!(!mask.contains(count));
            }
        }
        // Out-of-range bits are safely ignored.
        let mut m = LaneMask::EMPTY;
        m.set(0);
        m.set(64);
        m.set(255);
        m.set(256);
        m.set(511);
        m.set(512);
        assert_eq!(
            m.iter_ones().collect::<Vec<_>>(),
            vec![0, 64, 255, 256, 511]
        );
        assert!(m.intersects(LaneMask::bit(256)));
        assert!(!m.intersects(LaneMask::bit(257)));
    }

    #[test]
    fn lane_mask_serde_preserves_u64_for_64_lanes_and_roundtrips_512() {
        let low = LaneMask::from_u64(0xdead_beef_cafe_babe);
        let json_low = serde_json::to_string(&low).unwrap();
        assert_eq!(json_low, format!("{}", 0xdead_beef_cafe_babeu64));
        assert_eq!(serde_json::from_str::<LaneMask>(&json_low).unwrap(), low);

        let mut wide = LaneMask::from_u64(0b1011);
        wide.set(64);
        wide.set(256);
        wide.set(511);
        let json_wide = serde_json::to_string(&wide).unwrap();
        assert!(json_wide.starts_with('['), "{json_wide}");
        assert_eq!(serde_json::from_str::<LaneMask>(&json_wide).unwrap(), wide);
    }

    #[test]
    fn inline_buf_stays_inline_up_to_64_and_spills_past_64() {
        let mut small = InlineBuf::<usize, INLINE_WAVE_LANES>::filled(64, 7);
        assert!(matches!(small, InlineBuf::Inline { .. }));
        assert_eq!(small.len(), 64);
        small[63] = 99;
        assert_eq!(small[63], 99);

        let mut wide = InlineBuf::<usize, INLINE_WAVE_LANES>::filled(512, 3);
        assert!(matches!(wide, InlineBuf::Heap(_)));
        assert_eq!(wide.len(), 512);
        wide[511] = 42;
        assert_eq!(wide[511], 42);
    }
}
