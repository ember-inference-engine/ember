//! Operators' diagnostics: the `EMBER_*` switches that make a replay observable.
//!
//! Everything here is a pure parser so it can be tested without a GPU or a
//! package. The switches themselves live at the points they instrument; this
//! module exists because two of them grew their own copy of the same address
//! syntax and drifted.
//!
//! Addresses are virtual addresses in the publisher's own layout, written as
//! `0x…`. Values are little-endian, which is why the parsers return bytes for the
//! word form and integers for the scalar form.

use anyhow::{Context, Result};

/// `0xVA:w1,w2,…[;0xVA2:…]` -> `(va, little-endian u32 words)`.
///
/// `EMBER_POKE` uses this to pre-seed a buffer that the publisher fills from work
/// a replay does not perform (a pipeline counter, a row cache).
pub fn u32_pokes(spec: &str) -> Result<Vec<(u64, Vec<u8>)>> {
    let mut out = Vec::new();
    for entry in spec.split(';').filter(|s| !s.trim().is_empty()) {
        let (addr, vals) = entry.split_once(':').context("want <va>:<u32,...>")?;
        let words: Vec<u32> = vals
            .split(',')
            .map(|x| x.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<u32>, _>>()
            .with_context(|| format!("bad value list {vals}"))?;
        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        out.push((va(addr)?, bytes));
    }
    Ok(out)
}

/// `0xVA:value[,…]` -> `(va, value)`, 64-bit.
///
/// `EMBER_POKE_BEFORE_FOLLOWUP` uses this: the row fields a resumed request needs
/// are 64-bit counters and sentinels (`-1` is passed as `u64::MAX`).
pub fn u64_pokes(spec: &str) -> Result<Vec<(u64, u64)>> {
    let mut out = Vec::new();
    for entry in spec.split(',').filter(|s| !s.trim().is_empty()) {
        let (addr, val) = entry.split_once(':').context("want <va>:<u64>")?;
        let value: u64 = val.trim().parse().context("bad value")?;
        out.push((va(addr)?, value));
    }
    Ok(out)
}

fn va(text: &str) -> Result<u64> {
    u64::from_str_radix(text.trim().trim_start_matches("0x"), 16)
        .with_context(|| format!("bad address {text}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_pokes_parse_two_entries_and_are_little_endian() {
        let p = u32_pokes("0x1000:1,2;0x2000:255").unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].0, 0x1000);
        assert_eq!(p[0].1, vec![1, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(p[1].0, 0x2000);
        assert_eq!(p[1].1, vec![255, 0, 0, 0]);
    }

    #[test]
    fn word_pokes_skip_empty_entries_and_reject_bad_input() {
        assert!(u32_pokes(";;").unwrap().is_empty());
        assert!(u32_pokes("0x1000").is_err(), "no colon");
        assert!(u32_pokes("0x1000:notanumber").is_err());
        assert!(u32_pokes("zzz:1").is_err(), "not an address");
    }

    #[test]
    fn scalar_pokes_parse_comma_separated_pairs() {
        let p = u64_pokes("0x10:1,0x20:18446744073709551615").unwrap();
        assert_eq!(p, vec![(0x10, 1), (0x20, u64::MAX)]);
        assert!(u64_pokes("0x10:-1").is_err(), "u64 has no negative form");
    }
}
