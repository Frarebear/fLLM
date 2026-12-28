//! A face whose head table says unitsPerEm = 0 must not poison the glyphs after it.
//! cosmic-text divides by unitsPerEm when shaping: width inf, x_offset NaN, every later
//! glyph at infinity (measured on macOS: the monospace fallback for Japanese/Chinese is
//! such a face; in a release build the addition wraps and the text simply goes missing).
//! The synthetic face is a copy of the bundled Inter with three changes: head.unitsPerEm
//! zeroed, the full name (id 4) and the PostScript name (id 6) set to a unique name, and
//! the directory checksums left stale (fontdb/ttf-parser do not verify them). Nothing else
//! in the system is named that, so a text laid out with that family first must go through
//! the broken face: infinity before the pass, finite after it.

use iced_graphics::core::text::{Alignment, LineHeight, Paragraph as _, Shaping, Text, Wrapping};
use iced_graphics::core::{alignment::Vertical, Font, Pixels, Size};
use iced_graphics::text::{font_system, Paragraph};

const BROKEN_FAMILY: &str = "fllm zero units test face";

/// The sfnt directory entries (tag, offset) of `bytes`.
fn table_dir(bytes: &[u8]) -> Vec<(Vec<u8>, usize)> {
    let be16 = |at: usize| u16::from_be_bytes([bytes[at], bytes[at + 1]]) as usize;
    let be32 = |at: usize| u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
    (0..be16(4))
        .map(|i| {
            let rec = 12 + i * 16;
            (bytes[rec..rec + 4].to_vec(), be32(rec + 8))
        })
        .collect()
}

/// A copy of `bytes` with head.unitsPerEm zeroed (the u16 at head+18; the directory
/// offset, not a guessed constant) and the family names (name ids 1, 4 and 6) replaced
/// by `family`. The name table is rebuilt and appended at the end of the file (the old
/// one stays orphaned; only its directory offset/length change), so the new name may be
/// longer than the old strings.
fn broken_copy(mut bytes: Vec<u8>, family: &str) -> Vec<u8> {
    let dir = table_dir(&bytes);
    let mut name_off = 0;
    for (tag, off) in &dir {
        if tag == b"head" {
            bytes[off + 18] = 0;
            bytes[off + 19] = 0;
        }
        if tag == b"name" {
            name_off = *off;
        }
    }
    assert!(name_off > 0, "no name table in the bundled font");
    let be16 = |b: &[u8], at: usize| u16::from_be_bytes([b[at], b[at + 1]]);
    let count = be16(&bytes, name_off + 2) as usize;
    let storage = name_off + be16(&bytes, name_off + 4) as usize;
    // copy every string, replacing the family names, into fresh storage
    let new_name: Vec<u8> = family.encode_utf16().flat_map(|u| u.to_be_bytes()).collect();
    let mut records: Vec<[u16; 6]> = Vec::with_capacity(count);
    let mut fresh: Vec<u8> = Vec::new();
    for i in 0..count {
        let rec = name_off + 6 + i * 12;
        let mut r = [0u16; 6];
        for (j, slot) in r.iter_mut().enumerate() {
            *slot = be16(&bytes, rec + j * 2);
        }
        let at = storage + r[5] as usize;
        let string = if matches!(r[3], 1 | 4 | 6) {
            new_name.clone()
        } else {
            bytes[at..at + r[4] as usize].to_vec()
        };
        r[5] = fresh.len() as u16;
        r[4] = string.len() as u16;
        fresh.extend_from_slice(&string);
        records.push(r);
    }
    let mut table: Vec<u8> = Vec::new();
    table.extend_from_slice(&0u16.to_be_bytes()); // format
    table.extend_from_slice(&(count as u16).to_be_bytes());
    table.extend_from_slice(&((6 + 12 * count) as u16).to_be_bytes()); // stringOffset
    for r in &records {
        for v in r {
            table.extend_from_slice(&v.to_be_bytes());
        }
    }
    table.extend_from_slice(&fresh);
    let new_off = bytes.len();
    bytes.extend_from_slice(&table);
    // point the name directory entry at the rebuilt table (checksum left stale: neither
    // fontdb nor ttf-parser verifies it)
    let be32m = |b: &mut [u8], at: usize, v: u32| {
        b[at] = (v >> 24) as u8;
        b[at + 1] = (v >> 16) as u8;
        b[at + 2] = (v >> 8) as u8;
        b[at + 3] = v as u8;
    };
    let num_tables = be16(&bytes, 4) as usize;
    for i in 0..num_tables {
        let rec = 12 + i * 16;
        if &bytes[rec..rec + 4] == b"name" {
            be32m(&mut bytes, rec + 8, new_off as u32);
            be32m(&mut bytes, rec + 12, table.len() as u32);
        }
    }
    bytes
}

fn width_with_family(text: &str, family: &'static str) -> f32 {
    // iced's Font names a static family; the test builds the broken face under a const name
    let font = Font::with_name(family);
    let p = Paragraph::with_text(Text {
        content: text,
        bounds: Size::INFINITE,
        size: Pixels(13.0),
        line_height: LineHeight::default(),
        font,
        align_x: Alignment::Default,
        align_y: Vertical::Top,
        shaping: Shaping::Auto,
        wrapping: Wrapping::default(),
    });
    p.min_bounds().width
}

#[test]
fn a_face_with_zero_units_per_em_is_removed_before_it_poisons_the_line() {
    let broken = broken_copy(fllm_app::app::FONT_REGULAR.to_vec(), BROKEN_FAMILY);
    {
        let mut system = font_system().write().unwrap_or_else(|e| e.into_inner());
        system.load_font(broken.into());
    }
    // Inter has no CJK: with the broken family first, the CJK glyph goes through it and
    // the line width is infinity (the Mac probe's monospace-fallback case, made direct).
    let cjk = "\u{9DBF}ab";
    let before = width_with_family(cjk, BROKEN_FAMILY);
    assert!(!before.is_finite(), "before the pass the line must sit at infinity, widths: {before}");

    let started = std::time::Instant::now();
    let removed = fllm_app::i18n::clean_font_database();
    let elapsed = started.elapsed();
    assert!(removed.iter().any(|n| n == BROKEN_FAMILY), "the broken face must be removed and named: {removed:?}");

    let after = width_with_family(cjk, BROKEN_FAMILY);
    assert!(after.is_finite() && after > 0.0, "after the pass the line is finite, width: {after}");
    eprintln!("[fontpass] one pass over the database took {elapsed:?} and removed {} face(s)", removed.len());
}
