//! A face whose head table says unitsPerEm = 0 must not poison the glyphs after it.
//! cosmic-text divides by unitsPerEm when shaping: width inf, x_offset NaN, every later
//! glyph at infinity (measured on macOS: the monospace fallback for Japanese/Chinese is
//! such a face; in a release build the addition wraps and the text simply goes missing).
//! The synthetic face is a copy of the bundled Inter with three changes: head.unitsPerEm
//! zeroed, the full name (id 4) and the PostScript name (id 6) set to a unique name, and
//! the directory checksums left stale (fontdb/ttf-parser do not verify them). Nothing else
//! in the system is named that, so a text laid out with that family first must go through
//! the broken face: infinity before the pass, finite after it.

use fllm_app::i18n::remove_unusable_faces;
use iced_graphics::text::cosmic_text::{Attrs, Buffer, Family, FontSystem, Metrics, Shaping};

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

/// The width of `text` in the broken family, drawn with the fonts of `db` (a database of its own: other tests use the shared one).
fn width(db: &fontdb::Database, text: &str) -> f32 {
    let mut fonts = FontSystem::new_with_locale_and_db("en-US".into(), db.clone());
    let mut buffer = Buffer::new(&mut fonts, Metrics::new(13.0, 17.0));
    buffer.set_size(&mut fonts, None, None);
    buffer.set_text(&mut fonts, text, &Attrs::new().family(Family::Name(BROKEN_FAMILY)), Shaping::Advanced, None);
    buffer.shape_until_scroll(&mut fonts, false);
    let width = buffer.layout_runs().map(|run| run.line_w).fold(0.0, f32::max);
    width
}

#[test]
fn a_face_with_zero_units_per_em_is_removed_before_it_poisons_the_line() {
    let mut db = fontdb::Database::new();
    db.load_font_data(fllm_app::app::FONT_REGULAR.to_vec());
    db.load_font_data(broken_copy(fllm_app::app::FONT_REGULAR.to_vec(), BROKEN_FAMILY));
    let text = "\u{9DBF}ab";
    let before = width(&db, text);
    assert!(!before.is_finite(), "the broken face puts the line at infinity: {before}");
    assert_eq!(remove_unusable_faces(&mut db), [BROKEN_FAMILY]);
    assert_eq!(db.len(), 1, "the sound face stays");
    let after = width(&db, text);
    assert!(after.is_finite() && after > 0.0, "the line has a width again: {after}");
}

/// Font collections are over 100 MB and hold many faces: the check at the start must look up two bytes, not read the files.
#[cfg(target_os = "linux")]
#[test]
fn the_font_check_does_not_read_whole_files() {
    let read_bytes = || -> u64 {
        let io = std::fs::read_to_string("/proc/self/io").unwrap();
        io.lines().find_map(|l| l.strip_prefix("rchar: ")).unwrap().trim().parse().unwrap()
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large.ttf");
    std::fs::write(&path, fllm_app::app::FONT_REGULAR).unwrap();
    // a sparse file: it takes no room on the disk
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(512 * 1024 * 1024).unwrap();
    let mut db = fontdb::Database::new();
    db.load_font_source(fontdb::Source::File(path));
    assert_eq!(db.len(), 1, "the large font is in the database");
    let before = read_bytes();
    assert!(remove_unusable_faces(&mut db).is_empty(), "a sound font stays");
    let read = read_bytes() - before;
    assert!(read < 256 * 1024 * 1024, "the check read {} MB", read / (1024 * 1024));
}
