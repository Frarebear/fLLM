//! Shared Parquet dataset reader: one row group at a time, JSON rows out.
//!
//! This is the project's single Parquet reader. Data recipes and the training engine both read
//! datasets through [`rows_from_path`] / [`rows_from_bytes`], so a file that loads in one place
//! loads in the other. The reader covers the codecs ordinary writers produce (snappy, zstd,
//! gzip, brotli, lz4), data page v1 and v2, dictionary encoding, and nested columns (lists and
//! structs become JSON arrays and objects). Rows travel one at a time, so memory stays bounded
//! by one row group plus one row, whatever the file size.

use serde_json::{json, Map, Value};
use std::path::Path;

use parquet::file::reader::{ChunkReader, FileReader, SerializedFileReader};
use parquet::record::Field;

/// Opens a Parquet file and yields its rows as JSON objects, one row group at a time.
/// Errors name the file and the row group where reading failed.
pub fn rows_from_path(path: &Path) -> Result<ParquetRows<std::fs::File>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    ParquetRows::new(file, Some(path.display().to_string()))
}

/// Same reader over an in-memory byte source (a Hub download held by the caller).
pub fn rows_from_bytes(bytes: Vec<u8>) -> Result<ParquetRows<bytes::Bytes>, String> {
    ParquetRows::new(bytes::Bytes::from(bytes), None)
}

/// Streaming iterator of JSON rows over one Parquet file.
pub struct ParquetRows<R: ChunkReader + 'static> {
    reader: Option<SerializedFileReader<R>>,
    label: Option<String>,
    group: usize,
    rows_in_group: std::vec::IntoIter<Result<parquet::record::Row, parquet::errors::ParquetError>>,
    done: bool,
}

impl<R: ChunkReader + 'static> ParquetRows<R> {
    fn new(source: R, label: Option<String>) -> Result<Self, String> {
        let reader = SerializedFileReader::new(source).map_err(|e| format!("cannot read the Parquet header{}: {e}", label_suffix(&label)))?;
        Ok(Self { reader: Some(reader), label, group: 0, rows_in_group: Vec::new().into_iter(), done: false })
    }

    fn next_group(&mut self) -> Result<(), String> {
        let Some(reader) = self.reader.as_ref() else {
            self.done = true;
            return Ok(());
        };
        let total = reader.metadata().num_row_groups();
        if self.group >= total {
            self.done = true;
            return Ok(());
        }
        let group_reader = reader.get_row_group(self.group).map_err(|e| format!("row group {}{}: {e}", self.group, label_suffix(&self.label)))?;
        let iter = group_reader.get_row_iter(None).map_err(|e| format!("row group {}{}: {e}", self.group, label_suffix(&self.label)))?;
        self.rows_in_group = iter.collect::<Vec<_>>().into_iter();
        self.group += 1;
        Ok(())
    }
}

fn label_suffix(label: &Option<String>) -> String {
    label.as_ref().map(|l| format!(" of {l}")).unwrap_or_default()
}

impl<R: ChunkReader + 'static> Iterator for ParquetRows<R> {
    type Item = Result<Map<String, Value>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.done {
                return None;
            }
            match self.rows_in_group.next() {
                Some(Ok(row)) => return Some(Ok(row_to_json(&row))),
                Some(Err(e)) => {
                    self.done = true;
                    return Some(Err(format!("cannot read a row{}: {e}", label_suffix(&self.label))));
                }
                None => {
                    if let Err(e) = self.next_group() {
                        self.done = true;
                        return Some(Err(e));
                    }
                    if self.done {
                        return None;
                    }
                }
            }
        }
    }
}

fn decimal_value(d: &parquet::data_type::Decimal) -> f64 {
    // Datasets store decimals rarely; the JSON form is the numeric value at the column scale.
    let scale = d.scale().max(0) as u32;
    let raw = d.data();
    let mut v: i128 = 0;
    for &b in raw {
        v = (v << 8) | b as i128;
    }
    // Sign-extend from the stored width.
    let bits = (raw.len() as u32) * 8;
    if bits > 0 && bits < 128 && (raw.first().copied().unwrap_or(0) & 0x80) != 0 {
        v -= 1i128 << bits;
    }
    v as f64 / 10f64.powi(scale as i32)
}

fn row_to_json(row: &parquet::record::Row) -> Map<String, Value> {
    let mut out = Map::new();
    for (name, field) in row.get_column_iter() {
        out.insert(name.clone(), field_to_json(field));
    }
    out
}

fn field_to_json(field: &Field) -> Value {
    match field {
        Field::Null => Value::Null,
        Field::Bool(b) => Value::Bool(*b),
        Field::Byte(v) => json!(*v as i64),
        Field::Short(v) => json!(*v as i64),
        Field::Int(v) => json!(*v as i64),
        Field::UInt(v) => json!(*v as u64),
        Field::Long(v) => json!(*v),
        Field::ULong(v) => json!(*v),
        Field::Float(f) => json!(*f as f64),
        Field::Double(d) => json!(*d),
        Field::Decimal(d) => json!(decimal_value(d)),
        Field::Str(s) => Value::String(s.clone()),
        Field::Bytes(b) => Value::String(String::from_utf8_lossy(b.data()).into_owned()),
        Field::Date(d) => json!(d),
        Field::TimestampMicros(v) => json!(v),
        Field::TimestampMillis(v) => json!(v),
        Field::UByte(v) => json!(*v as u64),
        Field::UShort(v) => json!(*v as u64),
        Field::Float16(v) => json!(v.to_f32() as f64),
        Field::TimeMillis(v) => json!(v),
        Field::TimeMicros(v) => json!(v),
        Field::Group(g) => {
            let mut out = Map::new();
            for (name, f) in g.get_column_iter() {
                out.insert(name.clone(), field_to_json(f));
            }
            Value::Object(out)
        }
        Field::ListInternal(list) => Value::Array(list.elements().iter().map(field_to_json).collect()),
        Field::MapInternal(map) => {
            let mut out = Map::new();
            for (k, v) in map.entries() {
                out.insert(format!("{k:?}"), field_to_json(v));
            }
            Value::Object(out)
        }
    }
}

/// Reads a whole Parquet file into JSON rows (bounded by the caller's choice; streaming callers
/// use [`ParquetRows`] directly). Kept for tests and small files.
pub fn read_all(path: &Path) -> Result<Vec<Map<String, Value>>, String> {
    rows_from_path(path)?.collect()
}

/// Reads a whole in-memory Parquet source into JSON rows (test and small-file convenience;
/// streaming callers use [`rows_from_bytes`]).
pub fn read_all_bytes(bytes: &[u8]) -> Result<Vec<Map<String, Value>>, String> {
    rows_from_bytes(bytes.to_vec())?.collect()
}
