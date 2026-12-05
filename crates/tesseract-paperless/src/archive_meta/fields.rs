//! Storage paths and custom fields: the two paperless-ngx filing features that
//! are not a [`MetaKind`].
//!
//! # Storage paths
//!
//! A storage path is a named template, such as
//! `{correspondent}/{created_year}/{title}`, that says where a document's
//! original belongs. A document has at most one. The archive stores originals
//! by content hash, so the path never moves bytes: [`render_storage_path`]
//! fills it in for display on the document page. Originals are still
//! downloaded under their upload name.
//!
//! | table | one row per | columns |
//! |---|---|---|
//! | [`STORAGE_PATHS_TABLE`] | storage path | `path_id`, `name`, `template`, `retired`, `created_ms` |
//! | [`DOCUMENT_PATHS_TABLE`] | document with a storage path | `content_sha256_hex`, `path_id`, `assigned_at_unix_ms` |
//!
//! # Custom fields
//!
//! A custom field is a named, typed slot every document can fill:
//!
//! | table | one row per | columns |
//! |---|---|---|
//! | [`CUSTOM_FIELDS_TABLE`] | field | `field_id`, `name`, `data_type`, `retired`, `created_ms` |
//! | [`FIELD_VALUES_TABLE`] | value of a field on a document | `content_sha256_hex`, `field_id`, `value`, `updated_ms` |
//!
//! A value is stored as text in its type's canonical form
//! ([`FieldType::normalize`]); no type is stored as a float. A monetary
//! amount is integer cents with its currency (`EUR12.34`).
//!
//! Ids are allocated `max + 1` and never reused, as for definitions. A retired
//! path or field keeps its row and its existing assignments or values, and
//! takes no new ones.

use super::{
    col, collect, day_shape_ok, delete_hashes, sql_quote, typed, upsert, Arc, BooleanArray,
    DataType, Field, HashSet, ImportRejections, Int64Array, MetaError, MetaSnapshot, MetaStore,
    RecordBatch, Schema, SchemaRef, StoreError, StringArray, UInt32Array,
};

/// `'a', 'b'` for an SQL `IN (...)` list of hashes, each quoted.
fn hash_list(hashes: &[String]) -> String {
    hashes
        .iter()
        .map(|h| format!("'{}'", sql_quote(h)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Storage paths table name.
pub const STORAGE_PATHS_TABLE: &str = "storage_paths";
/// One row per document with a storage path.
pub const DOCUMENT_PATHS_TABLE: &str = "document_paths";
/// Custom fields table name.
pub const CUSTOM_FIELDS_TABLE: &str = "custom_fields";
/// One row per value of a custom field on a document.
pub const FIELD_VALUES_TABLE: &str = "custom_field_values";

/// Longest storage path or custom field name accepted, in characters.
pub const MAX_NAME_CHARS: usize = 128;
/// Longest storage path template accepted, in characters.
pub const MAX_TEMPLATE_CHARS: usize = 512;
/// Longest text value accepted, in characters.
pub const MAX_TEXT_VALUE_CHARS: usize = 128;
/// Longest URL value accepted, in characters.
pub const MAX_URL_CHARS: usize = 2000;

mod fcol {
    pub const PATH_ID: &str = "path_id";
    pub const TEMPLATE: &str = "template";
    pub const FIELD_ID: &str = "field_id";
    pub const DATA_TYPE: &str = "data_type";
    pub const VALUE: &str = "value";
}

/// The placeholders a storage path template may use.
pub const PATH_PLACEHOLDERS: &[&str] = &[
    "correspondent",
    "document_type",
    "title",
    "created_year",
    "created_month",
    "created_day",
    "asn",
    "original_name",
    "tag_list",
];

/// One storage path, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoragePathRow {
    /// Never reused.
    pub path_id: u32,
    /// Display name, unique among storage paths (retired ones included).
    pub name: String,
    /// The template, checked by [`check_template`].
    pub template: String,
    /// A retired path takes no new documents.
    pub retired: bool,
    /// Creation time, milliseconds since the Unix epoch.
    pub created_ms: i64,
}

/// A document's storage path, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentPathRow {
    /// Hex `content_sha256` of the document.
    pub content_sha256_hex: String,
    /// The assigned storage path.
    pub path_id: u32,
    /// Assignment time, milliseconds since the Unix epoch.
    pub assigned_at_unix_ms: i64,
}

/// What a custom field holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldType {
    /// Text, 1 to [`MAX_TEXT_VALUE_CHARS`] characters.
    Text,
    /// A whole number (`i64`).
    Integer,
    /// An amount of money: integer cents and a three-letter currency.
    Monetary,
    /// A day, `YYYY-MM-DD`.
    Date,
    /// Yes or no.
    Boolean,
    /// An `http` or `https` link.
    Url,
}

impl FieldType {
    /// Every type, in the order forms list them.
    pub const ALL: [Self; 6] = [
        Self::Text,
        Self::Integer,
        Self::Monetary,
        Self::Date,
        Self::Boolean,
        Self::Url,
    ];

    /// The stored spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Integer => "integer",
            Self::Monetary => "monetary",
            Self::Date => "date",
            Self::Boolean => "boolean",
            Self::Url => "url",
        }
    }

    /// Inverse of [`Self::as_str`].
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.as_str() == s)
    }

    /// The canonical stored form of `input`, or what is wrong with it.
    ///
    /// - text: trimmed;
    /// - integer: decimal `i64`, without leading `+` or zeros;
    /// - monetary: `CCC` + integer units + `.` + two digits, from input such as
    ///   `12.5`, `12,50`, `EUR 12.50` or `-3`; without a currency, `EUR`;
    /// - date: `YYYY-MM-DD`, a real calendar day;
    /// - boolean: `true` or `false` (`1`, `on`, `yes`, `ja` read as true;
    ///   `0`, `off`, `no`, `nein` as false);
    /// - url: unchanged, must start with `http://` or `https://`.
    ///
    /// # Errors
    /// A short reason when the input is not a value of this type.
    pub fn normalize(self, input: &str) -> Result<String, &'static str> {
        let s = input.trim();
        if s.is_empty() {
            return Err("empty value");
        }
        match self {
            Self::Text => {
                if s.chars().count() > MAX_TEXT_VALUE_CHARS {
                    Err("text is too long")
                } else {
                    Ok(s.to_string())
                }
            }
            Self::Integer => s
                .parse::<i64>()
                .map(|n| n.to_string())
                .map_err(|_| "not a whole number"),
            Self::Monetary => normalize_money(s),
            Self::Date => {
                if real_day(s) {
                    Ok(s.to_string())
                } else {
                    Err("not a date (YYYY-MM-DD)")
                }
            }
            Self::Boolean => match s.to_ascii_lowercase().as_str() {
                "true" | "1" | "on" | "yes" | "ja" => Ok("true".into()),
                "false" | "0" | "off" | "no" | "nein" => Ok("false".into()),
                _ => Err("not yes or no"),
            },
            Self::Url => {
                let lower = s.to_ascii_lowercase();
                if !(lower.starts_with("http://") || lower.starts_with("https://")) {
                    Err("a link starts with http:// or https://")
                } else if s.chars().count() > MAX_URL_CHARS
                    || s.chars().any(char::is_whitespace)
                    || !url_has_host(s)
                {
                    Err("not a link")
                } else {
                    Ok(s.to_string())
                }
            }
        }
    }
}

/// `CCC` + units + `.` + two cents digits. Integer arithmetic only.
fn normalize_money(s: &str) -> Result<String, &'static str> {
    let letters: String = s.chars().take_while(char::is_ascii_alphabetic).collect();
    let currency = match letters.len() {
        0 => "EUR".to_string(),
        3 => letters.to_ascii_uppercase(),
        _ => return Err("a currency is three letters"),
    };
    let rest = s[letters.len()..].trim();
    let (negative, digits) = match rest.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, rest),
    };
    let (units, cents) = match digits.find(['.', ',']) {
        Some(i) => (&digits[..i], &digits[i + 1..]),
        None => (digits, ""),
    };
    let all_digits = |t: &str| t.bytes().all(|b| b.is_ascii_digit());
    if units.is_empty() || !all_digits(units) || !all_digits(cents) || cents.len() > 2 {
        return Err("not an amount (for example 12.50)");
    }
    let units: i64 = units.parse().map_err(|_| "amount too large")?;
    let cents: i64 = match cents.len() {
        0 => 0,
        1 => i64::from(cents.as_bytes()[0] - b'0') * 10,
        _ => cents.parse().map_err(|_| "not an amount")?,
    };
    let total = units
        .checked_mul(100)
        .and_then(|u| u.checked_add(cents))
        .ok_or("amount too large")?;
    let sign = if negative && total != 0 { "-" } else { "" };
    Ok(format!(
        "{currency}{sign}{}.{:02}",
        total / 100,
        total % 100
    ))
}

/// `YYYY-MM-DD` naming a day that exists (leap years included).
fn real_day(s: &str) -> bool {
    if !day_shape_ok(s) {
        return false;
    }
    let (y, m, d): (u32, u32, u32) = (
        s[0..4].parse().unwrap_or(0),
        s[5..7].parse().unwrap_or(0),
        s[8..10].parse().unwrap_or(0),
    );
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let days = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    (1..=days).contains(&d)
}

/// One custom field, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomFieldRow {
    /// Never reused.
    pub field_id: u32,
    /// Display name, unique among fields (retired ones included).
    pub name: String,
    /// What it holds.
    pub data_type: FieldType,
    /// A retired field takes no new values; existing ones stay.
    pub retired: bool,
    /// Creation time, milliseconds since the Unix epoch.
    pub created_ms: i64,
}

/// A custom field's value on a document, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldValueRow {
    /// Hex `content_sha256` of the document.
    pub content_sha256_hex: String,
    /// The field.
    pub field_id: u32,
    /// The canonical value ([`FieldType::normalize`]).
    pub value: String,
    /// When it was last written, milliseconds since the Unix epoch.
    pub updated_ms: i64,
}

/// Check a storage path template: not empty, at most
/// [`MAX_TEMPLATE_CHARS`], every `{...}` a known placeholder, no `..`
/// segment, no leading `/` or `\`, no control characters.
///
/// # Errors
/// A short reason.
pub fn check_template(t: &str) -> Result<(), &'static str> {
    if t.is_empty() || t.chars().count() > MAX_TEMPLATE_CHARS {
        return Err("a template is 1 to 512 characters");
    }
    if t.starts_with('/') || t.starts_with('\\') {
        return Err("a template must not start with a slash");
    }
    if t.chars().any(char::is_control) {
        return Err("a template must not contain control characters");
    }
    if t.split(['/', '\\']).any(|seg| seg == ".." || seg == ".") {
        return Err("a template must not contain . or .. segments");
    }
    // A drive prefix (`C:`) would make the rendered path absolute on Windows;
    // values cannot bring one in, since `path_segment` replaces `:`.
    if t.contains(':') {
        return Err("a template must not contain a colon");
    }
    let mut rest = t;
    while let Some(open) = rest.find('{') {
        if rest[..open].contains('}') {
            return Err("a } without {");
        }
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or("an unclosed {")?;
        if !PATH_PLACEHOLDERS.contains(&&after[..close]) {
            return Err("an unknown placeholder");
        }
        rest = &after[close + 1..];
    }
    if rest.contains('}') {
        return Err("a } without {");
    }
    Ok(())
}

/// `true` when a link that already starts with `http://` or `https://` names
/// a valid host and port: the authority before the first `/`, `\\`, `?` or
/// `#`, without its user info, is a domain or a bracketed IPv6 address,
/// optionally followed by `:` and a port of at most 65535 (an empty port is
/// the default one, as in WHATWG URL).
fn url_has_host(s: &str) -> bool {
    let rest = s.split_once("://").map_or("", |(_, r)| r);
    // http and https treat `\\` as a path separator, as WHATWG URL does.
    let authority = rest.split(['/', '\\', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let (host_ok, port) = if let Some(bracketed) = host_port.strip_prefix('[') {
        let Some((addr, after)) = bracketed.split_once(']') else {
            return false;
        };
        let port = match after.strip_prefix(':') {
            Some(p) => p,
            None if after.is_empty() => "",
            None => return false,
        };
        (addr.parse::<std::net::Ipv6Addr>().is_ok(), port)
    } else {
        let (host, port) = host_port.split_once(':').unwrap_or((host_port, ""));
        // WHATWG's forbidden domain code points, plus `%` (no
        // percent-decoding here, so an encoded host is refused rather than
        // guessed at).
        let ok = !host.is_empty()
            && !host
                .chars()
                .any(|c| c.is_control() || c.is_whitespace() || "#%/:<>?@[\\]^|".contains(c));
        // WHATWG reads a host whose last label is numeric as IPv4 and
        // refuses it unless the address is valid. Only dotted decimal is
        // accepted here; the rarer short, octal and hex forms are refused
        // rather than guessed at.
        let last = host.trim_end_matches('.').rsplit('.').next().unwrap_or("");
        // A `0x` label is numeric only when the rest is hex digits (or
        // nothing); `0xproxy` is an ordinary name.
        let hex = last
            .strip_prefix("0x")
            .or_else(|| last.strip_prefix("0X"))
            .is_some_and(|rest| rest.bytes().all(|b| b.is_ascii_hexdigit()));
        let numeric = !last.is_empty() && (last.bytes().all(|b| b.is_ascii_digit()) || hex);
        let ok = ok && (!numeric || host.parse::<std::net::Ipv4Addr>().is_ok());
        (ok, port)
    };
    host_ok
        && (port.is_empty()
            || (port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok()))
}

/// What [`render_storage_path`] fills placeholders from. Empty values render
/// as `none`, as in paperless-ngx.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PathContext {
    /// The assigned correspondent's name.
    pub correspondent: Option<String>,
    /// The assigned document type's name.
    pub document_type: Option<String>,
    /// The document's title.
    pub title: Option<String>,
    /// `YYYY-MM-DD`.
    pub created_day: Option<String>,
    /// The archive serial number.
    pub asn: Option<u32>,
    /// The uploaded file's name.
    pub original_name: Option<String>,
    /// Tag names; joined with `,` in name order.
    pub tags: Vec<String>,
}

/// Replace characters that would make a value leave its path segment or be
/// refused by a file system.
fn path_segment(v: &str) -> String {
    let cleaned: String = v
        .trim()
        .chars()
        .map(|c| {
            if c.is_control() || "/\\:*?\"<>|".contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches('.').trim();
    // Trimming can expose a new run of dots (` .. ` -> `..`); a segment made
    // only of dots would name the directory itself or its parent.
    if cleaned.is_empty() || cleaned.chars().all(|c| c == '.') {
        "none".to_string()
    } else {
        cleaned.to_string()
    }
}

/// Fill a checked template. Every value is made a single safe path segment
/// ([`path_segment`]), so a value cannot add a directory level or climb out.
#[must_use]
pub fn render_storage_path(template: &str, ctx: &PathContext) -> String {
    let day = ctx.created_day.as_deref().filter(|d| day_shape_ok(d));
    let value = |name: &str| -> String {
        let raw: Option<String> = match name {
            "correspondent" => ctx.correspondent.clone(),
            "document_type" => ctx.document_type.clone(),
            "title" => ctx.title.clone(),
            "created_year" => day.map(|d| d[0..4].to_string()),
            "created_month" => day.map(|d| d[5..7].to_string()),
            "created_day" => day.map(|d| d[8..10].to_string()),
            "asn" => ctx.asn.map(|n| format!("{n:07}")),
            "original_name" => ctx.original_name.clone(),
            "tag_list" => {
                let mut t = ctx.tags.clone();
                t.sort();
                (!t.is_empty()).then(|| t.join(","))
            }
            _ => None,
        };
        path_segment(raw.as_deref().unwrap_or(""))
    };
    let mut out = String::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else {
            out.push_str(&rest[open..]);
            return out;
        };
        out.push_str(&value(&after[..close]));
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

pub(super) fn storage_paths_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(fcol::PATH_ID, DataType::UInt32, false),
        Field::new(col::NAME, DataType::Utf8, false),
        Field::new(fcol::TEMPLATE, DataType::Utf8, false),
        Field::new(col::RETIRED, DataType::Boolean, false),
        Field::new(col::CREATED_MS, DataType::Int64, false),
    ]))
}

pub(super) fn document_paths_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(fcol::PATH_ID, DataType::UInt32, false),
        Field::new(col::ASSIGNED_AT, DataType::Int64, false),
    ]))
}

pub(super) fn custom_fields_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(fcol::FIELD_ID, DataType::UInt32, false),
        Field::new(col::NAME, DataType::Utf8, false),
        Field::new(fcol::DATA_TYPE, DataType::Utf8, false),
        Field::new(col::RETIRED, DataType::Boolean, false),
        Field::new(col::CREATED_MS, DataType::Int64, false),
    ]))
}

pub(super) fn field_values_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(col::HASH, DataType::Utf8, false),
        Field::new(fcol::FIELD_ID, DataType::UInt32, false),
        Field::new(fcol::VALUE, DataType::Utf8, false),
        Field::new(col::UPDATED_AT, DataType::Int64, false),
    ]))
}

fn storage_paths_batch(rows: &[StoragePathRow]) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        storage_paths_schema(),
        vec![
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.path_id),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.name.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.template.as_str()),
            )),
            Arc::new(BooleanArray::from(
                rows.iter().map(|r| r.retired).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|r| r.created_ms),
            )),
        ],
    )
    .map_err(|_| StoreError::Malformed("storage paths batch assembly"))
}

fn storage_paths_from(batches: &[RecordBatch]) -> Result<Vec<StoragePathRow>, StoreError> {
    let mut out = Vec::new();
    for b in batches {
        let id = typed::<UInt32Array>(b, fcol::PATH_ID)?;
        let name = typed::<StringArray>(b, col::NAME)?;
        let template = typed::<StringArray>(b, fcol::TEMPLATE)?;
        let retired = typed::<BooleanArray>(b, col::RETIRED)?;
        let created = typed::<Int64Array>(b, col::CREATED_MS)?;
        for i in 0..b.num_rows() {
            out.push(StoragePathRow {
                path_id: id.value(i),
                name: name.value(i).to_string(),
                template: template.value(i).to_string(),
                retired: retired.value(i),
                created_ms: created.value(i),
            });
        }
    }
    out.sort_by_key(|r| r.path_id);
    Ok(out)
}

fn document_paths_batch(rows: &[DocumentPathRow]) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        document_paths_schema(),
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.content_sha256_hex.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.path_id),
            )),
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|r| r.assigned_at_unix_ms),
            )),
        ],
    )
    .map_err(|_| StoreError::Malformed("document paths batch assembly"))
}

fn document_paths_from(batches: &[RecordBatch]) -> Result<Vec<DocumentPathRow>, StoreError> {
    let mut out = Vec::new();
    for b in batches {
        let hash = typed::<StringArray>(b, col::HASH)?;
        let id = typed::<UInt32Array>(b, fcol::PATH_ID)?;
        let at = typed::<Int64Array>(b, col::ASSIGNED_AT)?;
        for i in 0..b.num_rows() {
            out.push(DocumentPathRow {
                content_sha256_hex: hash.value(i).to_string(),
                path_id: id.value(i),
                assigned_at_unix_ms: at.value(i),
            });
        }
    }
    out.sort_by(|a, b| a.content_sha256_hex.cmp(&b.content_sha256_hex));
    Ok(out)
}

fn custom_fields_batch(rows: &[CustomFieldRow]) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        custom_fields_schema(),
        vec![
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.field_id),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.name.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.data_type.as_str()),
            )),
            Arc::new(BooleanArray::from(
                rows.iter().map(|r| r.retired).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|r| r.created_ms),
            )),
        ],
    )
    .map_err(|_| StoreError::Malformed("custom fields batch assembly"))
}

fn custom_fields_from(batches: &[RecordBatch]) -> Result<Vec<CustomFieldRow>, StoreError> {
    let mut out = Vec::new();
    for b in batches {
        let id = typed::<UInt32Array>(b, fcol::FIELD_ID)?;
        let name = typed::<StringArray>(b, col::NAME)?;
        let ty = typed::<StringArray>(b, fcol::DATA_TYPE)?;
        let retired = typed::<BooleanArray>(b, col::RETIRED)?;
        let created = typed::<Int64Array>(b, col::CREATED_MS)?;
        for i in 0..b.num_rows() {
            out.push(CustomFieldRow {
                field_id: id.value(i),
                name: name.value(i).to_string(),
                data_type: FieldType::parse(ty.value(i))
                    .ok_or(StoreError::Malformed(fcol::DATA_TYPE))?,
                retired: retired.value(i),
                created_ms: created.value(i),
            });
        }
    }
    out.sort_by_key(|r| r.field_id);
    Ok(out)
}

fn field_values_batch(rows: &[FieldValueRow]) -> Result<RecordBatch, StoreError> {
    RecordBatch::try_new(
        field_values_schema(),
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.content_sha256_hex.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.field_id),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.value.as_str()),
            )),
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|r| r.updated_ms),
            )),
        ],
    )
    .map_err(|_| StoreError::Malformed("field values batch assembly"))
}

fn field_values_from(batches: &[RecordBatch]) -> Result<Vec<FieldValueRow>, StoreError> {
    let mut out = Vec::new();
    for b in batches {
        let hash = typed::<StringArray>(b, col::HASH)?;
        let id = typed::<UInt32Array>(b, fcol::FIELD_ID)?;
        let value = typed::<StringArray>(b, fcol::VALUE)?;
        let at = typed::<Int64Array>(b, col::UPDATED_AT)?;
        for i in 0..b.num_rows() {
            out.push(FieldValueRow {
                content_sha256_hex: hash.value(i).to_string(),
                field_id: id.value(i),
                value: value.value(i).to_string(),
                updated_ms: at.value(i),
            });
        }
    }
    out.sort_by(|a, b| {
        a.content_sha256_hex
            .cmp(&b.content_sha256_hex)
            .then(a.field_id.cmp(&b.field_id))
    });
    Ok(out)
}

/// A checked, trimmed name, or the reason it is refused.
fn checked_name(name: &str) -> Result<&str, MetaError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > MAX_NAME_CHARS {
        Err(MetaError::InvalidField("a name is 1 to 128 characters"))
    } else {
        Ok(name)
    }
}

/// The storage paths an import writes, the ids whose rows it restores, and
/// the ids it rejects (sorted, without duplicates, `earlier` included).
struct PathPlan {
    write: Vec<StoragePathRow>,
    ok: HashSet<u32>,
    rejected: Vec<u32>,
}

/// Decide each snapshot storage path against `local`, writing nothing. A
/// snapshot name is checked and trimmed as [`MetaStore::create_storage_path`]
/// does; a name that fails the check rejects the path.
fn decide_paths(
    snapshot: &MetaSnapshot,
    local: &[StoragePathRow],
    held: bool,
    earlier: &ImportRejections,
) -> PathPlan {
    let mut write: Vec<StoragePathRow> = Vec::new();
    let mut ok: HashSet<u32> = HashSet::new();
    let mut names: HashSet<String> = HashSet::new();
    let mut rejected: Vec<u32> = Vec::new();
    let twice = repeated(snapshot.storage_paths.iter().map(|p| p.path_id));
    for p in &snapshot.storage_paths {
        if ok.contains(&p.path_id) {
            continue;
        }
        let template = p.template.trim();
        if twice.contains(&p.path_id)
            || check_template(template).is_err()
            || earlier.storage_paths.contains(&p.path_id)
        {
            rejected.push(p.path_id);
            continue;
        }
        if let (true, Some(l)) = (held, local.iter().find(|l| l.path_id == p.path_id)) {
            // The local path is kept. Its rows are restored only when it is
            // the same definition (same creation time, possibly edited since);
            // another path created later under this id is not.
            if l.created_ms == p.created_ms {
                ok.insert(p.path_id);
            } else {
                rejected.push(p.path_id);
            }
            continue;
        }
        let Ok(name) = checked_name(&p.name) else {
            rejected.push(p.path_id);
            continue;
        };
        let name_taken = names.contains(name)
            || local
                .iter()
                .any(|l| l.path_id != p.path_id && l.name == name);
        if name_taken {
            rejected.push(p.path_id);
            continue;
        }
        names.insert(name.to_string());
        ok.insert(p.path_id);
        write.push(StoragePathRow {
            name: name.to_string(),
            template: template.to_string(),
            ..p.clone()
        });
    }
    rejected.extend(&earlier.storage_paths);
    rejected.sort_unstable();
    rejected.dedup();
    rejected.retain(|id| !ok.contains(id));
    PathPlan {
        write,
        ok,
        rejected,
    }
}

/// [`PathPlan`] for custom fields: `types` holds the type of every field
/// whose values the import restores.
struct FieldPlan {
    write: Vec<CustomFieldRow>,
    types: std::collections::HashMap<u32, FieldType>,
    rejected: Vec<u32>,
}

/// The ids that occur more than once. A snapshot holding two definitions
/// under one id is ambiguous: which one wins would depend on what an earlier,
/// interrupted import already wrote, so both are rejected.
fn repeated(ids: impl Iterator<Item = u32>) -> HashSet<u32> {
    let mut seen = HashSet::new();
    let mut twice = HashSet::new();
    for id in ids {
        if !seen.insert(id) {
            twice.insert(id);
        }
    }
    twice
}

/// Decide each snapshot custom field against `local`, writing nothing. A
/// field whose local definition under the same id has another type is
/// rejected, values included: a value the local type happens to accept still
/// means something else.
fn decide_fields(
    snapshot: &MetaSnapshot,
    local: &[CustomFieldRow],
    held: bool,
    earlier: &ImportRejections,
) -> FieldPlan {
    let mut write: Vec<CustomFieldRow> = Vec::new();
    let mut types: std::collections::HashMap<u32, FieldType> = std::collections::HashMap::new();
    let mut names: HashSet<String> = HashSet::new();
    let mut rejected: Vec<u32> = Vec::new();
    let twice = repeated(snapshot.custom_fields.iter().map(|f| f.field_id));
    for f in &snapshot.custom_fields {
        if types.contains_key(&f.field_id) {
            continue;
        }
        if twice.contains(&f.field_id) || earlier.custom_fields.contains(&f.field_id) {
            rejected.push(f.field_id);
            continue;
        }
        if let Some(l) = local.iter().find(|l| l.field_id == f.field_id) {
            if l.data_type != f.data_type {
                rejected.push(f.field_id);
                continue;
            }
            if held {
                // As for paths: values follow the local field only when it is
                // the same definition, not a later one with this id.
                if l.created_ms == f.created_ms {
                    types.insert(f.field_id, l.data_type);
                } else {
                    rejected.push(f.field_id);
                }
                continue;
            }
        }
        let Ok(name) = checked_name(&f.name) else {
            rejected.push(f.field_id);
            continue;
        };
        let name_taken = names.contains(name)
            || local
                .iter()
                .any(|l| l.field_id != f.field_id && l.name == name);
        if name_taken {
            rejected.push(f.field_id);
            continue;
        }
        names.insert(name.to_string());
        types.insert(f.field_id, f.data_type);
        write.push(CustomFieldRow {
            name: name.to_string(),
            ..f.clone()
        });
    }
    rejected.extend(&earlier.custom_fields);
    rejected.sort_unstable();
    rejected.dedup();
    rejected.retain(|id| !types.contains_key(id));
    FieldPlan {
        write,
        types,
        rejected,
    }
}

impl MetaStore {
    /// Every storage path, retired ones included, by id.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn storage_paths(&self) -> Result<Vec<StoragePathRow>, StoreError> {
        storage_paths_from(&collect(&self.storage_paths, None).await?)
    }

    /// Create a storage path.
    ///
    /// # Errors
    /// [`MetaError::InvalidField`] for a bad name, [`MetaError::InvalidTemplate`]
    /// for a template [`check_template`] refuses, [`MetaError::NameInUse`] when
    /// another path has the name; nothing is written on any of them.
    pub async fn create_storage_path(
        &self,
        name: &str,
        template: &str,
        now_ms: i64,
    ) -> Result<StoragePathRow, MetaError> {
        let name = checked_name(name)?;
        let template = template.trim();
        check_template(template).map_err(MetaError::InvalidTemplate)?;
        let _write = self.writes.lock().await;
        let existing = self.storage_paths().await?;
        if existing.iter().any(|p| p.name == name) {
            return Err(MetaError::NameInUse(name.to_string()));
        }
        let path_id = match existing.iter().map(|p| p.path_id).max() {
            None => 0,
            Some(m) => m
                .checked_add(1)
                .ok_or(StoreError::Malformed("path_id overflow"))?,
        };
        let row = StoragePathRow {
            path_id,
            name: name.to_string(),
            template: template.to_string(),
            retired: false,
            created_ms: now_ms,
        };
        upsert(
            &self.storage_paths,
            &[fcol::PATH_ID],
            storage_paths_batch(std::slice::from_ref(&row))?,
            storage_paths_schema(),
        )
        .await?;
        Ok(row)
    }

    /// Change a storage path's name and template.
    ///
    /// # Errors
    /// As [`Self::create_storage_path`], and [`MetaError::UnknownStoragePath`].
    pub async fn update_storage_path(
        &self,
        path_id: u32,
        name: &str,
        template: &str,
    ) -> Result<(), MetaError> {
        let name = checked_name(name)?;
        let template = template.trim();
        check_template(template).map_err(MetaError::InvalidTemplate)?;
        let _write = self.writes.lock().await;
        let existing = self.storage_paths().await?;
        let Some(mut row) = existing.iter().find(|p| p.path_id == path_id).cloned() else {
            return Err(MetaError::UnknownStoragePath(path_id));
        };
        if existing
            .iter()
            .any(|p| p.path_id != path_id && p.name == name)
        {
            return Err(MetaError::NameInUse(name.to_string()));
        }
        row.name = name.to_string();
        row.template = template.to_string();
        upsert(
            &self.storage_paths,
            &[fcol::PATH_ID],
            storage_paths_batch(&[row])?,
            storage_paths_schema(),
        )
        .await?;
        Ok(())
    }

    /// Retire a storage path: it keeps its documents and takes no new ones.
    ///
    /// # Errors
    /// [`MetaError::UnknownStoragePath`]; [`MetaError::Store`].
    pub async fn retire_storage_path(&self, path_id: u32) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        let Some(mut row) = self
            .storage_paths()
            .await?
            .into_iter()
            .find(|p| p.path_id == path_id)
        else {
            return Err(MetaError::UnknownStoragePath(path_id));
        };
        row.retired = true;
        upsert(
            &self.storage_paths,
            &[fcol::PATH_ID],
            storage_paths_batch(&[row])?,
            storage_paths_schema(),
        )
        .await?;
        Ok(())
    }

    /// Give documents a storage path, or take it away (`None`). One write for
    /// the whole list; an empty list is a no-op.
    ///
    /// # Errors
    /// [`MetaError::UnknownStoragePath`] for an absent or retired path;
    /// nothing is written then.
    pub async fn set_document_path(
        &self,
        hashes: &[String],
        path_id: Option<u32>,
        now_ms: i64,
    ) -> Result<(), MetaError> {
        if hashes.is_empty() {
            return Ok(());
        }
        let _write = self.writes.lock().await;
        let Some(id) = path_id else {
            let predicate = format!("{} IN ({})", col::HASH, hash_list(hashes));
            self.document_paths.delete(&predicate).await?;
            return Ok(());
        };
        if !self
            .storage_paths()
            .await?
            .iter()
            .any(|p| p.path_id == id && !p.retired)
        {
            return Err(MetaError::UnknownStoragePath(id));
        }
        let rows: Vec<DocumentPathRow> = hashes
            .iter()
            .map(|h| DocumentPathRow {
                content_sha256_hex: h.clone(),
                path_id: id,
                assigned_at_unix_ms: now_ms,
            })
            .collect();
        upsert(
            &self.document_paths,
            &[col::HASH],
            document_paths_batch(&rows)?,
            document_paths_schema(),
        )
        .await?;
        Ok(())
    }

    /// A document's storage path id, if it has one.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn path_of(&self, hash: &str) -> Result<Option<u32>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        Ok(
            document_paths_from(&collect(&self.document_paths, Some(predicate)).await?)?
                .first()
                .map(|r| r.path_id),
        )
    }

    /// Every document's storage path, by hash.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_document_paths(&self) -> Result<Vec<DocumentPathRow>, StoreError> {
        document_paths_from(&collect(&self.document_paths, None).await?)
    }

    /// Every custom field, retired ones included, by id.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn custom_fields(&self) -> Result<Vec<CustomFieldRow>, StoreError> {
        custom_fields_from(&collect(&self.custom_fields, None).await?)
    }

    /// Create a custom field.
    ///
    /// # Errors
    /// [`MetaError::InvalidField`] for a bad name, [`MetaError::NameInUse`]
    /// when another field has it.
    pub async fn create_custom_field(
        &self,
        name: &str,
        data_type: FieldType,
        now_ms: i64,
    ) -> Result<CustomFieldRow, MetaError> {
        let name = checked_name(name)?;
        let _write = self.writes.lock().await;
        let existing = self.custom_fields().await?;
        if existing.iter().any(|f| f.name == name) {
            return Err(MetaError::NameInUse(name.to_string()));
        }
        let field_id = match existing.iter().map(|f| f.field_id).max() {
            None => 0,
            Some(m) => m
                .checked_add(1)
                .ok_or(StoreError::Malformed("field_id overflow"))?,
        };
        let row = CustomFieldRow {
            field_id,
            name: name.to_string(),
            data_type,
            retired: false,
            created_ms: now_ms,
        };
        upsert(
            &self.custom_fields,
            &[fcol::FIELD_ID],
            custom_fields_batch(std::slice::from_ref(&row))?,
            custom_fields_schema(),
        )
        .await?;
        Ok(row)
    }

    /// Rename a custom field. Its type never changes: values already stored
    /// are canonical for it.
    ///
    /// # Errors
    /// [`MetaError::InvalidField`], [`MetaError::NameInUse`],
    /// [`MetaError::UnknownField`].
    pub async fn rename_custom_field(&self, field_id: u32, name: &str) -> Result<(), MetaError> {
        let name = checked_name(name)?;
        let _write = self.writes.lock().await;
        let existing = self.custom_fields().await?;
        let Some(mut row) = existing.iter().find(|f| f.field_id == field_id).cloned() else {
            return Err(MetaError::UnknownField(field_id));
        };
        if existing
            .iter()
            .any(|f| f.field_id != field_id && f.name == name)
        {
            return Err(MetaError::NameInUse(name.to_string()));
        }
        row.name = name.to_string();
        upsert(
            &self.custom_fields,
            &[fcol::FIELD_ID],
            custom_fields_batch(&[row])?,
            custom_fields_schema(),
        )
        .await?;
        Ok(())
    }

    /// Retire a custom field: its values stay, it takes no new ones.
    ///
    /// # Errors
    /// [`MetaError::UnknownField`]; [`MetaError::Store`].
    pub async fn retire_custom_field(&self, field_id: u32) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        let Some(mut row) = self
            .custom_fields()
            .await?
            .into_iter()
            .find(|f| f.field_id == field_id)
        else {
            return Err(MetaError::UnknownField(field_id));
        };
        row.retired = true;
        upsert(
            &self.custom_fields,
            &[fcol::FIELD_ID],
            custom_fields_batch(&[row])?,
            custom_fields_schema(),
        )
        .await?;
        Ok(())
    }

    /// Set (`Some`) or clear (`None` or blank) a field's value on a document.
    /// The value is stored in its type's canonical form.
    ///
    /// # Errors
    /// [`MetaError::UnknownField`] for an absent or retired field;
    /// [`MetaError::InvalidValue`] for a value its type refuses. Nothing is
    /// written on either.
    pub async fn set_field_value(
        &self,
        hash: &str,
        field_id: u32,
        value: Option<&str>,
        now_ms: i64,
    ) -> Result<(), MetaError> {
        self.set_field_values(hash, &[(field_id, value)], now_ms)
            .await
    }

    /// Set or clear several of a document's field values at once. Every value
    /// is checked before anything is written, under one write lock, so a field
    /// retired by a concurrent request either fails the whole batch or none of
    /// it.
    ///
    /// # Errors
    /// As [`Self::set_field_value`], for the first value that fails;
    /// [`MetaError::InvalidValue`] when one field appears twice. Nothing is
    /// written then.
    pub async fn set_field_values(
        &self,
        hash: &str,
        values: &[(u32, Option<&str>)],
        now_ms: i64,
    ) -> Result<(), MetaError> {
        let _write = self.writes.lock().await;
        let fields = self.custom_fields().await?;
        let mut rows = Vec::new();
        let mut clear = Vec::new();
        if !repeated(values.iter().map(|&(id, _)| id)).is_empty() {
            return Err(MetaError::InvalidValue(
                "a field appears twice in one change",
            ));
        }
        for &(field_id, value) in values {
            let Some(field) = fields.iter().find(|f| f.field_id == field_id && !f.retired) else {
                return Err(MetaError::UnknownField(field_id));
            };
            match value.map(str::trim).filter(|v| !v.is_empty()) {
                None => clear.push(field_id),
                Some(v) => rows.push(FieldValueRow {
                    content_sha256_hex: hash.to_string(),
                    field_id,
                    value: field
                        .data_type
                        .normalize(v)
                        .map_err(MetaError::InvalidValue)?,
                    updated_ms: now_ms,
                }),
            }
        }
        for field_id in clear {
            let predicate = format!(
                "{} = '{}' AND {} = {}",
                col::HASH,
                sql_quote(hash),
                fcol::FIELD_ID,
                field_id
            );
            self.field_values.delete(&predicate).await?;
        }
        if !rows.is_empty() {
            upsert(
                &self.field_values,
                &[col::HASH, fcol::FIELD_ID],
                field_values_batch(&rows)?,
                field_values_schema(),
            )
            .await?;
        }
        Ok(())
    }

    /// One document's custom field values, by field id.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn values_for(&self, hash: &str) -> Result<Vec<FieldValueRow>, StoreError> {
        let predicate = format!("{} = '{}'", col::HASH, sql_quote(hash));
        field_values_from(&collect(&self.field_values, Some(predicate)).await?)
    }

    /// Every custom field value, by hash then field.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn all_field_values(&self) -> Result<Vec<FieldValueRow>, StoreError> {
        field_values_from(&collect(&self.field_values, None).await?)
    }

    /// What [`Self::import`] would reject from `snapshot` against the archive
    /// as it is now, without writing anything. A first restore saves this
    /// before it imports, so an interruption cannot change the decision: the
    /// import may rename a definition, and deciding again afterwards could
    /// accept a definition the first decision refused.
    ///
    /// # Errors
    /// As [`Self::definitions`].
    pub async fn plan_import_rejections(
        &self,
        snapshot: &MetaSnapshot,
    ) -> Result<ImportRejections, StoreError> {
        let _write = self.writes.lock().await;
        let none = ImportRejections::default();
        let paths = decide_paths(snapshot, &self.storage_paths().await?, false, &none);
        let fields = decide_fields(snapshot, &self.custom_fields().await?, false, &none);
        Ok(ImportRejections {
            storage_paths: paths.rejected,
            custom_fields: fields.rejected,
        })
    }

    /// The storage-path half of [`Self::import_fields_locked`]: write the
    /// accepted snapshot paths, then restore assignments only for paths
    /// that were written or kept.
    async fn import_paths_locked(
        &self,
        snapshot: &MetaSnapshot,
        live_hashes: &HashSet<String>,
        held: bool,
        earlier: &ImportRejections,
    ) -> Result<Vec<u32>, StoreError> {
        let local_paths = self.storage_paths().await?;
        let PathPlan {
            write: paths,
            ok: path_ok,
            rejected,
        } = decide_paths(snapshot, &local_paths, held, earlier);
        if !paths.is_empty() {
            upsert(
                &self.storage_paths,
                &[fcol::PATH_ID],
                storage_paths_batch(&paths)?,
                storage_paths_schema(),
            )
            .await?;
        }
        let doc_paths: Vec<DocumentPathRow> = snapshot
            .document_paths
            .iter()
            .filter(|r| live_hashes.contains(&r.content_sha256_hex))
            .filter(|r| path_ok.contains(&r.path_id))
            .cloned()
            .collect();
        if !doc_paths.is_empty() {
            upsert(
                &self.document_paths,
                &[col::HASH],
                document_paths_batch(&doc_paths)?,
                document_paths_schema(),
            )
            .await?;
        }
        Ok(rejected)
    }

    /// Write a snapshot's storage paths, custom fields and their per-document
    /// rows back, under the caller's write lock. Per-document rows of documents
    /// not in `live_hashes` are skipped, and ids are kept. A definition is
    /// skipped when another id already holds its name, and a field is skipped
    /// when the local field with its id has another type, so a restore never
    /// leaves local values under a type that refuses them. Ids in `earlier`
    /// (an earlier import of this snapshot rejected them) stay rejected. On a
    /// held retry (`held`), a storage path or field
    /// whose id already exists is left as it is, so the retry does not undo a
    /// local rename or retirement; it keeps its rows only when the first
    /// import did not reject that id and its creation time is the snapshot's.
    /// A snapshot definition is rejected when its template is invalid, its
    /// name is taken (locally or by an earlier snapshot definition), or, for
    /// a field, its id has another type locally. Path assignments and field
    /// values are restored only for definitions that were written or kept,
    /// and a value only when its field's type accepts it unchanged. Returns
    /// the rejected ids.
    pub(super) async fn import_fields_locked(
        &self,
        snapshot: &MetaSnapshot,
        live_hashes: &HashSet<String>,
        held: bool,
        earlier: &ImportRejections,
    ) -> Result<ImportRejections, StoreError> {
        let storage_paths = self
            .import_paths_locked(snapshot, live_hashes, held, earlier)
            .await?;
        let local_fields = self.custom_fields().await?;
        let FieldPlan {
            write: fields,
            types,
            rejected,
        } = decide_fields(snapshot, &local_fields, held, earlier);
        if !fields.is_empty() {
            upsert(
                &self.custom_fields,
                &[fcol::FIELD_ID],
                custom_fields_batch(&fields)?,
                custom_fields_schema(),
            )
            .await?;
        }
        let values: Vec<FieldValueRow> = snapshot
            .field_values
            .iter()
            .filter(|v| live_hashes.contains(&v.content_sha256_hex))
            .filter(|v| {
                types
                    .get(&v.field_id)
                    .is_some_and(|t| t.normalize(&v.value).as_deref() == Ok(v.value.as_str()))
            })
            .cloned()
            .collect();
        if !values.is_empty() {
            upsert(
                &self.field_values,
                &[col::HASH, fcol::FIELD_ID],
                field_values_batch(&values)?,
                field_values_schema(),
            )
            .await?;
        }
        Ok(ImportRejections {
            storage_paths,
            custom_fields: rejected,
        })
    }

    /// Delete the per-document path and value rows of documents not in
    /// `live_hashes`. Under the caller's write lock.
    pub(super) async fn reconcile_fields_locked(
        &self,
        live_hashes: &HashSet<String>,
    ) -> Result<(), StoreError> {
        let paths = self.all_document_paths().await?;
        let dead: HashSet<&str> = paths
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        delete_hashes(&self.document_paths, &dead).await?;
        let values = self.all_field_values().await?;
        let dead: HashSet<&str> = values
            .iter()
            .map(|r| r.content_sha256_hex.as_str())
            .filter(|h| !live_hashes.contains(*h))
            .collect();
        delete_hashes(&self.field_values, &dead).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn fresh() -> (tempfile::TempDir, MetaStore) {
        let dir = tempfile::tempdir().expect("tmpdir");
        let db = lancedb::connect(&dir.path().to_string_lossy())
            .execute()
            .await
            .expect("connect");
        let store = MetaStore::open(&db).await.expect("open");
        (dir, store)
    }

    fn h(c: char) -> String {
        c.to_string().repeat(64)
    }

    /// Each type's canonical form, and the inputs it refuses. Monetary is
    /// integer cents: no rounding error can enter. Disable: let `Integer`
    /// accept `12.5`, or make monetary keep a third cents digit.
    #[test]
    fn values_are_stored_in_their_canonical_form() {
        use FieldType::*;
        for (ty, input, want) in [
            (Text, "  Rechnung  ", "Rechnung"),
            (Integer, "+0042", "42"),
            (Integer, "-7", "-7"),
            (Monetary, "12,5", "EUR12.50"),
            (Monetary, "usd 3", "USD3.00"),
            (Monetary, "EUR-0.05", "EUR-0.05"),
            (Monetary, "-0", "EUR0.00"),
            (Date, "2024-02-29", "2024-02-29"),
            (Boolean, "Ja", "true"),
            (Boolean, "off", "false"),
            (Url, "https://example.org/a", "https://example.org/a"),
        ] {
            assert_eq!(ty.normalize(input).as_deref(), Ok(want), "{ty:?} {input:?}");
        }
        for (ty, input) in [
            (Integer, "12.5"),
            (Integer, "9223372036854775808"),
            (Monetary, "12.505"),
            (Monetary, "EURO 1"),
            (Monetary, "1e3"),
            (Date, "2023-02-29"),
            (Date, "2024-13-01"),
            (Boolean, "maybe"),
            (Url, "ftp://x"),
            (Url, "https://a b"),
            (Text, "   "),
        ] {
            assert!(ty.normalize(input).is_err(), "{ty:?} accepted {input:?}");
        }
        let long = "x".repeat(MAX_TEXT_VALUE_CHARS + 1);
        assert!(Text.normalize(&long).is_err());
    }

    #[test]
    fn templates_name_only_known_placeholders_and_stay_relative() {
        assert!(check_template("{correspondent}/{created_year}/{title}").is_ok());
        for bad in [
            "",
            "/abs/{title}",
            "a/../b",
            "{nope}",
            "{title",
            "title}",
            "a\u{7}b",
        ] {
            assert!(check_template(bad).is_err(), "accepted {bad:?}");
        }
    }

    /// A value cannot add a directory or climb out of its segment; empty
    /// values read `none`. Disable: drop the `/` replacement in `path_segment`.
    #[test]
    fn rendering_keeps_every_value_in_one_segment() {
        let ctx = PathContext {
            correspondent: Some("Stadtwerke/../etc".into()),
            title: Some("..".into()),
            created_day: Some("2024-03-09".into()),
            asn: Some(42),
            tags: vec!["b".into(), "a".into()],
            ..PathContext::default()
        };
        let out = render_storage_path(
            "{correspondent}/{created_year}-{created_month}/{title}-{asn}-{tag_list}-{document_type}",
            &ctx,
        );
        assert_eq!(out, "Stadtwerke_.._etc/2024-03/none-0000042-a,b-none");
        assert_eq!(out.split('/').count(), 3, "the template's two slashes only");
    }

    /// Store round trip: create, assign, rename; a retired path takes no new
    /// documents but keeps its own. Disable: drop the `retired` check in
    /// `set_document_path`.
    #[tokio::test(flavor = "multi_thread")]
    async fn storage_paths_assign_and_retire() {
        let (_d, s) = fresh().await;
        let p = s
            .create_storage_path("Rechnungen", "{correspondent}/{title}", 1)
            .await
            .expect("create");
        assert!(matches!(
            s.create_storage_path(" Rechnungen ", "{title}", 2).await,
            Err(MetaError::NameInUse(_))
        ));
        let (a, b) = (h('a'), h('b'));
        s.set_document_path(&[a.clone(), b.clone()], Some(p.path_id), 3)
            .await
            .expect("assign");
        assert_eq!(s.path_of(&a).await.expect("of"), Some(p.path_id));
        s.set_document_path(std::slice::from_ref(&b), None, 4)
            .await
            .expect("clear");
        assert_eq!(s.path_of(&b).await.expect("of"), None);
        s.retire_storage_path(p.path_id).await.expect("retire");
        assert!(matches!(
            s.set_document_path(std::slice::from_ref(&b), Some(p.path_id), 5)
                .await,
            Err(MetaError::UnknownStoragePath(_))
        ));
        assert_eq!(s.path_of(&a).await.expect("of"), Some(p.path_id), "kept");
    }

    /// A value is checked against its field's type before anything is
    /// written, a blank value clears, and a retired field refuses new values.
    #[tokio::test(flavor = "multi_thread")]
    async fn field_values_are_typed_and_clearable() {
        let (_d, s) = fresh().await;
        let amount = s
            .create_custom_field("Betrag", FieldType::Monetary, 1)
            .await
            .expect("field");
        let a = h('a');
        assert!(matches!(
            s.set_field_value(&a, amount.field_id, Some("zwölf"), 2)
                .await,
            Err(MetaError::InvalidValue(_))
        ));
        assert!(
            s.values_for(&a).await.expect("for").is_empty(),
            "nothing written"
        );
        s.set_field_value(&a, amount.field_id, Some("12,5"), 3)
            .await
            .expect("set");
        assert_eq!(s.values_for(&a).await.expect("for")[0].value, "EUR12.50");
        s.set_field_value(&a, amount.field_id, Some("  "), 4)
            .await
            .expect("clear");
        assert_eq!(s.values_for(&a).await.expect("for"), Vec::new());
        s.retire_custom_field(amount.field_id)
            .await
            .expect("retire");
        assert!(matches!(
            s.set_field_value(&a, amount.field_id, Some("1"), 5).await,
            Err(MetaError::UnknownField(_))
        ));
    }

    /// Export then import into an empty store reproduces paths, fields, and
    /// the per-document rows of live documents; rows of documents that are
    /// gone are dropped. Disable: drop `import_fields_locked` from the import.
    #[tokio::test(flavor = "multi_thread")]
    async fn fields_survive_export_and_import() {
        let (_a, src) = fresh().await;
        let p = src
            .create_storage_path("Archiv", "{title}", 1)
            .await
            .expect("path");
        let f = src
            .create_custom_field("Kundennummer", FieldType::Integer, 1)
            .await
            .expect("field");
        let (live, gone) = (h('a'), h('b'));
        src.set_document_path(&[live.clone(), gone.clone()], Some(p.path_id), 2)
            .await
            .expect("paths");
        for d in [&live, &gone] {
            src.set_field_value(d, f.field_id, Some("17"), 2)
                .await
                .expect("value");
        }
        let snap = src.export().await.expect("export");
        let (_b, dst) = fresh().await;
        dst.import(&snap, &std::iter::once(live.clone()).collect())
            .await
            .expect("import");
        assert_eq!(
            dst.storage_paths().await.expect("paths"),
            src.storage_paths().await.expect("paths")
        );
        assert_eq!(
            dst.custom_fields().await.expect("fields"),
            src.custom_fields().await.expect("fields")
        );
        assert_eq!(dst.path_of(&live).await.expect("of"), Some(p.path_id));
        assert_eq!(dst.path_of(&gone).await.expect("of"), None);
        assert_eq!(dst.values_for(&live).await.expect("for").len(), 1);
        assert_eq!(dst.values_for(&gone).await.expect("for"), Vec::new());
    }

    /// A batch with one retired field writes nothing, not even its valid
    /// values; a batch of valid values writes all of them. Disable: write each
    /// value as soon as it is checked.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_field_batch_is_all_or_nothing() {
        let (_d, s) = fresh().await;
        let ok = s
            .create_custom_field("Nummer", FieldType::Integer, 1)
            .await
            .expect("ok");
        let gone = s
            .create_custom_field("Alt", FieldType::Text, 1)
            .await
            .expect("gone");
        s.retire_custom_field(gone.field_id).await.expect("retire");
        let doc = h('a');
        let err = s
            .set_field_values(
                &doc,
                &[(ok.field_id, Some("5")), (gone.field_id, Some("x"))],
                2,
            )
            .await
            .expect_err("retired field");
        assert!(matches!(err, MetaError::UnknownField(id) if id == gone.field_id));
        assert_eq!(s.values_for(&doc).await.expect("for"), Vec::new());
        let other = s
            .create_custom_field("Zweit", FieldType::Text, 3)
            .await
            .expect("other");
        s.set_field_values(
            &doc,
            &[(ok.field_id, Some("5")), (other.field_id, Some("y"))],
            4,
        )
        .await
        .expect("batch");
        assert_eq!(s.values_for(&doc).await.expect("for").len(), 2);
    }

    /// A held retry keeps the live definitions: a field renamed and a path
    /// retired after the first restore stay that way, while the retried
    /// document's rows come back, and definitions missing locally are still
    /// written. Disable: pass `false` for `held` in `import_inner`.
    #[tokio::test(flavor = "multi_thread")]
    async fn held_retry_keeps_local_definition_edits() {
        let (_a, s) = fresh().await;
        let p = s
            .create_storage_path("Archiv", "{title}", 1)
            .await
            .expect("path");
        let f = s
            .create_custom_field("Kundennummer", FieldType::Integer, 1)
            .await
            .expect("field");
        let doc = h('a');
        s.set_document_path(std::slice::from_ref(&doc), Some(p.path_id), 2)
            .await
            .expect("set path");
        s.set_field_value(&doc, f.field_id, Some("17"), 2)
            .await
            .expect("value");
        let snap = s.export().await.expect("export");
        s.rename_custom_field(f.field_id, "Kunde")
            .await
            .expect("rename");
        s.retire_storage_path(p.path_id).await.expect("retire");
        s.forget_document(&doc).await.expect("forget");
        let live: HashSet<String> = std::iter::once(doc.clone()).collect();
        s.import_held(&snap, &live, &ImportRejections::default())
            .await
            .expect("held");
        let fields = s.custom_fields().await.expect("fields");
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "Kunde");
        let paths = s.storage_paths().await.expect("paths");
        assert_eq!(paths.len(), 1);
        assert!(paths[0].retired);
        assert_eq!(s.path_of(&doc).await.expect("of"), Some(p.path_id));
        assert_eq!(s.values_for(&doc).await.expect("for").len(), 1);
        // A definition missing locally is still restored.
        let (_b, empty) = fresh().await;
        empty
            .import_held(&snap, &live, &ImportRejections::default())
            .await
            .expect("held");
        assert_eq!(
            empty.custom_fields().await.expect("fields")[0].name,
            "Kundennummer"
        );
        assert_eq!(empty.storage_paths().await.expect("paths").len(), 1);
    }

    /// Forgetting a document removes its path and values; reconcile sweeps
    /// rows of documents that are gone.
    #[tokio::test(flavor = "multi_thread")]
    async fn forget_and_reconcile_sweep_per_document_rows() {
        let (_d, s) = fresh().await;
        let path = s
            .create_storage_path("P", "{title}", 1)
            .await
            .expect("path");
        let field = s
            .create_custom_field("F", FieldType::Text, 1)
            .await
            .expect("field");
        let (ha, hb, hc) = (h('a'), h('b'), h('c'));
        s.set_document_path(&[ha.clone(), hb.clone(), hc.clone()], Some(path.path_id), 2)
            .await
            .expect("paths");
        for doc in [&ha, &hb, &hc] {
            s.set_field_value(doc, field.field_id, Some("x"), 2)
                .await
                .expect("v");
        }
        s.forget_document(&ha).await.expect("forget");
        assert_eq!(s.path_of(&ha).await.expect("of"), None);
        assert_eq!(s.values_for(&ha).await.expect("for"), Vec::new());
        s.reconcile(&std::iter::once(hb.clone()).collect())
            .await
            .expect("reconcile");
        assert_eq!(s.path_of(&hc).await.expect("of"), None);
        assert_eq!(s.values_for(&hc).await.expect("for"), Vec::new());
        assert_eq!(
            s.path_of(&hb).await.expect("of"),
            Some(path.path_id),
            "live doc kept"
        );
    }

    /// A link needs a host; one with user info, a port or an IPv6 host still
    /// passes. Disable: drop the `url_has_host` check.
    #[test]
    fn a_link_without_a_host_is_refused() {
        for bad in [
            "https://",
            "http:///a",
            "https://user@/x",
            "https://:8080/x",
            "https://[]/",
            "https://\\",
            "https://\\a",
            "https://exa mple.org/",
            "https://exa%6Dple.org/",
            "https://[::::]/",
            "https://[1:2]/",
            "https://[::1]x/",
            "https://example.org:invalid/a",
            "https://example.org:65536/",
            "https://example.org:+80/",
            "https://999.999.999.999/",
            "https://256.1.1.1/",
            "https://example.123/",
            "https://0x7f.1/",
            "https://0x/",
            "https://a.0xff/",
        ] {
            assert!(FieldType::Url.normalize(bad).is_err(), "{bad}");
        }
        for good in [
            "https://example.org/a",
            "http://u:p@example.org:8080/x?y#z",
            "https://[::1]:443/",
            "https://example.org\\a",
            "https://example.org:/a",
            "https://example.org:65535/",
            "https://[2001:db8::1]/",
            "https://127.0.0.1:8080/",
            "https://123.example.org/",
            "https://0xproxy/",
            "https://a.0Xg/",
        ] {
            assert_eq!(FieldType::Url.normalize(good).as_deref(), Ok(good));
        }
    }

    /// A colon (a Windows drive prefix) and a `}` before a placeholder are
    /// refused. Disable: drop either check.
    #[test]
    fn templates_refuse_colons_and_stray_braces() {
        for bad in [
            "C:\\Archive\\{title}",
            "{title}:\\Archive",
            "Archive}/{title}",
        ] {
            assert!(check_template(bad).is_err(), "{bad}");
        }
        assert_eq!(check_template("Archive/{title}"), Ok(()));
    }

    /// A value that is only dots after trimming renders as `none`.
    /// Disable: drop the all-dots check.
    #[test]
    fn a_dot_only_value_renders_as_none() {
        let ctx = PathContext {
            title: Some(". .. .".into()),
            ..PathContext::default()
        };
        assert_eq!(
            render_storage_path("Archive/{title}/scan", &ctx),
            "Archive/none/scan"
        );
    }

    /// A full import keeps a local field whose type differs (and its values),
    /// skips a definition whose name another id holds, and restores a path
    /// assignment only when its path is stored.
    /// Disable: drop the type check, the name check, or the stored-path filter.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_import_does_not_break_local_definitions() {
        let (_d, s) = fresh().await;
        let doc = h('a');
        let local = s
            .create_custom_field("Nummer", FieldType::Integer, 1)
            .await
            .expect("local");
        s.set_field_value(&doc, local.field_id, Some("17"), 2)
            .await
            .expect("value");
        let other = s
            .create_storage_path("Ablage", "{title}", 1)
            .await
            .expect("path");
        let mut snap = MetaSnapshot::default();
        snap.custom_fields.push(CustomFieldRow {
            data_type: FieldType::Boolean,
            ..local.clone()
        });
        snap.field_values.push(FieldValueRow {
            content_sha256_hex: doc.clone(),
            field_id: local.field_id,
            value: "true".into(),
            updated_ms: 3,
        });
        // Same name as the local path, another id.
        snap.storage_paths.push(StoragePathRow {
            path_id: other.path_id + 1,
            ..other.clone()
        });
        snap.document_paths.push(DocumentPathRow {
            content_sha256_hex: doc.clone(),
            path_id: other.path_id + 1,
            assigned_at_unix_ms: 3,
        });
        let live: HashSet<String> = [doc.clone()].into_iter().collect();
        s.import(&snap, &live).await.expect("import");
        let fields = s.custom_fields().await.expect("fields");
        assert_eq!(fields, vec![local.clone()]);
        assert_eq!(
            s.values_for(&doc).await.expect("values")[0].value,
            "17",
            "the local value stays under the local type"
        );
        assert_eq!(s.storage_paths().await.expect("paths"), vec![other]);
        assert_eq!(s.path_of(&doc).await.expect("path"), None);
    }

    /// A rejected snapshot definition takes its rows with it: a held value
    /// under a field id whose local type differs stays local even when the
    /// local type would accept it, an assignment to a path whose snapshot
    /// definition is invalid is not restored onto the local path with that
    /// id, and of two snapshot definitions with one name only the first is
    /// written. Disable: accept same-id fields whatever their type, restore
    /// assignments for every local path id, or drop the snapshot name set.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_rejected_definition_takes_its_rows_with_it() {
        let (_d, s) = fresh().await;
        let doc = h('a');
        let note = s
            .create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        s.set_field_value(&doc, note.field_id, Some("keep"), 2)
            .await
            .expect("value");
        let path = s
            .create_storage_path("Ablage", "{title}", 1)
            .await
            .expect("path");
        let mut snap = MetaSnapshot::default();
        snap.custom_fields.push(CustomFieldRow {
            data_type: FieldType::Boolean,
            ..note.clone()
        });
        // Text accepts "true" unchanged, so only the type conflict refuses it.
        assert_eq!(FieldType::Text.normalize("true").as_deref(), Ok("true"));
        snap.field_values.push(FieldValueRow {
            content_sha256_hex: doc.clone(),
            field_id: note.field_id,
            value: "true".into(),
            updated_ms: 3,
        });
        snap.storage_paths.push(StoragePathRow {
            template: "C:\\{title}".into(),
            ..path.clone()
        });
        snap.document_paths.push(DocumentPathRow {
            content_sha256_hex: doc.clone(),
            path_id: path.path_id,
            assigned_at_unix_ms: 3,
        });
        let live: HashSet<String> = [doc.clone()].into_iter().collect();
        s.import_held(&snap, &live, &ImportRejections::default())
            .await
            .expect("held");
        assert_eq!(s.values_for(&doc).await.expect("values")[0].value, "keep");
        assert_eq!(s.path_of(&doc).await.expect("path"), None);
        assert_eq!(s.custom_fields().await.expect("fields"), vec![note]);

        // Two snapshot definitions with one name, into an empty store.
        let (_e, empty) = fresh().await;
        let first = CustomFieldRow {
            field_id: 0,
            name: "X".into(),
            data_type: FieldType::Text,
            created_ms: 1,
            retired: false,
        };
        let mut dup = MetaSnapshot::default();
        dup.custom_fields.push(first.clone());
        dup.custom_fields.push(CustomFieldRow {
            field_id: 1,
            ..first.clone()
        });
        for (id, v) in [(0, "a"), (1, "b")] {
            dup.field_values.push(FieldValueRow {
                content_sha256_hex: doc.clone(),
                field_id: id,
                value: v.into(),
                updated_ms: 3,
            });
        }
        empty.import(&dup, &live).await.expect("import");
        assert_eq!(empty.custom_fields().await.expect("fields"), vec![first]);
        let values = empty.values_for(&doc).await.expect("values");
        assert_eq!(values.len(), 1);
        assert_eq!(values[0].value, "a");
    }

    /// On a held retry, a local path and field under the snapshot's ids that
    /// are other definitions (created at another time, after the originals
    /// were dropped) keep their own definitions and get neither the
    /// assignment nor the value. Disable: drop either `created_ms` check in
    /// `import_fields_locked`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_held_retry_does_not_restore_rows_onto_another_definition() {
        let doc = h('a');
        let live: HashSet<String> = [doc.clone()].into_iter().collect();
        let (_o, other) = fresh().await;
        let local_path = other
            .create_storage_path("Other", "{title}", 5)
            .await
            .expect("path");
        let local_field = other
            .create_custom_field("Andere", FieldType::Text, 5)
            .await
            .expect("field");
        let mut moved = MetaSnapshot::default();
        moved.storage_paths.push(StoragePathRow {
            name: "Review".into(),
            created_ms: 1,
            ..local_path.clone()
        });
        moved.document_paths.push(DocumentPathRow {
            content_sha256_hex: doc.clone(),
            path_id: local_path.path_id,
            assigned_at_unix_ms: 3,
        });
        moved.custom_fields.push(CustomFieldRow {
            name: "Notiz".into(),
            created_ms: 1,
            ..local_field.clone()
        });
        moved.field_values.push(FieldValueRow {
            content_sha256_hex: doc.clone(),
            field_id: local_field.field_id,
            value: "x".into(),
            updated_ms: 3,
        });
        other
            .import_held(&moved, &live, &ImportRejections::default())
            .await
            .expect("held");
        assert_eq!(other.path_of(&doc).await.expect("path"), None);
        assert_eq!(other.values_for(&doc).await.expect("values"), Vec::new());
        assert_eq!(
            other.storage_paths().await.expect("paths"),
            vec![local_path]
        );
        assert_eq!(
            other.custom_fields().await.expect("fields"),
            vec![local_field]
        );
    }

    /// The case `created_ms` cannot settle: local id 0 "Other" and id 1
    /// "Review", snapshot id 0 "Review" created at the same time as "Other".
    /// The first import rejects snapshot id 0 (its name is taken) and reports
    /// it; the held retry, given that report, restores neither the
    /// assignment nor the value onto "Other". The same for a field of the
    /// same type. Disable: ignore `earlier`'s ids in `import_fields_locked`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_held_retry_keeps_the_first_imports_rejections() {
        let doc = h('a');
        let live: HashSet<String> = [doc.clone()].into_iter().collect();
        let (_d, s) = fresh().await;
        let other = s
            .create_storage_path("Other", "{title}", 1)
            .await
            .expect("path");
        s.create_storage_path("Review", "{title}", 2)
            .await
            .expect("path");
        let andere = s
            .create_custom_field("Andere", FieldType::Text, 1)
            .await
            .expect("field");
        s.create_custom_field("Notiz", FieldType::Text, 2)
            .await
            .expect("field");
        let mut snap = MetaSnapshot::default();
        snap.storage_paths.push(StoragePathRow {
            name: "Review".into(),
            ..other.clone()
        });
        snap.document_paths.push(DocumentPathRow {
            content_sha256_hex: doc.clone(),
            path_id: other.path_id,
            assigned_at_unix_ms: 3,
        });
        snap.custom_fields.push(CustomFieldRow {
            name: "Notiz".into(),
            ..andere.clone()
        });
        snap.field_values.push(FieldValueRow {
            content_sha256_hex: doc.clone(),
            field_id: andere.field_id,
            value: "x".into(),
            updated_ms: 3,
        });
        // The document is held, so the first import writes no rows for it.
        let first = s.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(
            first,
            ImportRejections {
                storage_paths: vec![other.path_id],
                custom_fields: vec![andere.field_id],
            }
        );
        s.import_held(&snap, &live, &first).await.expect("held");
        assert_eq!(s.path_of(&doc).await.expect("path"), None);
        assert_eq!(s.values_for(&doc).await.expect("values"), Vec::new());
        // Without the report the retry has only the creation time to go on,
        // and it matches: this is the case the report exists for.
        let (_e, t) = fresh().await;
        let other_t = t
            .create_storage_path("Other", "{title}", 1)
            .await
            .expect("path");
        assert_eq!(other_t.path_id, other.path_id);
        t.import_held(&snap, &live, &ImportRejections::default())
            .await
            .expect("held");
        assert_eq!(t.path_of(&doc).await.expect("path"), Some(other.path_id));
    }

    /// A first restore interrupted after its import resumes with what that
    /// import rejected. Local id 0 "Other" and id 1 "Review"; the snapshot has
    /// id 0 "Review" and id 1 "Archive". The first import rejects id 0 (its
    /// name is taken) and renames id 1 to "Archive", which frees "Review". A
    /// resumed import deciding afresh would then accept id 0 and overwrite
    /// "Other"; given the first decision it keeps "Other". The same for
    /// fields. Disable: ignore `earlier`'s ids in `import_fields_locked`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_resumed_first_restore_keeps_the_first_rejections() {
        async fn local() -> (tempfile::TempDir, MetaStore) {
            let (d, s) = fresh().await;
            s.create_storage_path("Other", "{title}", 1)
                .await
                .expect("path");
            s.create_storage_path("Review", "{title}", 2)
                .await
                .expect("path");
            s.create_custom_field("Andere", FieldType::Text, 1)
                .await
                .expect("field");
            s.create_custom_field("Notiz", FieldType::Text, 2)
                .await
                .expect("field");
            (d, s)
        }
        async fn names(s: &MetaStore) -> (Vec<String>, Vec<String>) {
            let p = s.storage_paths().await.expect("paths");
            let f = s.custom_fields().await.expect("fields");
            (
                p.into_iter().map(|p| p.name).collect(),
                f.into_iter().map(|f| f.name).collect(),
            )
        }
        let path = |id, name: &str| StoragePathRow {
            path_id: id,
            name: name.into(),
            template: "{title}".into(),
            retired: false,
            created_ms: 9,
        };
        let field = |id, name: &str| CustomFieldRow {
            field_id: id,
            name: name.into(),
            data_type: FieldType::Text,
            retired: false,
            created_ms: 9,
        };
        let snap = MetaSnapshot {
            storage_paths: vec![path(0, "Review"), path(1, "Archive")],
            custom_fields: vec![field(0, "Notiz"), field(1, "Datum")],
            ..MetaSnapshot::default()
        };
        let none = HashSet::new();
        let (_d, s) = local().await;
        let first = s.import(&snap, &none).await.expect("first");
        assert_eq!(
            first,
            ImportRejections {
                storage_paths: vec![0],
                custom_fields: vec![0],
            }
        );
        let resumed = s
            .import_resumed(&snap, &none, &first)
            .await
            .expect("resumed");
        assert_eq!(resumed, first);
        assert_eq!(
            names(&s).await,
            (
                vec!["Other".to_string(), "Archive".to_string()],
                vec!["Andere".to_string(), "Datum".to_string()]
            )
        );
        // Deciding afresh on resume would overwrite the local definitions.
        let (_e, t) = local().await;
        t.import(&snap, &none).await.expect("first");
        t.import(&snap, &none).await.expect("again");
        assert_eq!(
            names(&t).await,
            (
                vec!["Review".to_string(), "Archive".to_string()],
                vec!["Notiz".to_string(), "Datum".to_string()]
            )
        );
    }

    /// Planning decides what the import then decides, and writes nothing.
    /// The snapshot renames local path 0 and brings path 1 under the name
    /// path 0 had, so path 1 is rejected. Disable: plan with `held = true`.
    #[tokio::test]
    async fn planned_rejections_match_the_import_and_write_nothing() {
        let (_d, s) = fresh().await;
        let a = s
            .create_storage_path("Archive", "{title}", 1)
            .await
            .expect("path");
        let f = s
            .create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        let mut snap = MetaSnapshot::default();
        snap.storage_paths.push(StoragePathRow {
            name: "Old".into(),
            ..a.clone()
        });
        snap.storage_paths.push(StoragePathRow {
            path_id: a.path_id + 1,
            name: "Archive".into(),
            ..a.clone()
        });
        snap.custom_fields.push(CustomFieldRow {
            field_id: f.field_id + 1,
            name: "Notiz".into(),
            ..f.clone()
        });
        let plan = s.plan_import_rejections(&snap).await.expect("plan");
        assert_eq!(plan.storage_paths, vec![a.path_id + 1]);
        assert_eq!(plan.custom_fields, vec![f.field_id + 1]);
        assert_eq!(s.storage_paths().await.expect("paths"), vec![a]);
        assert_eq!(s.custom_fields().await.expect("fields"), vec![f]);
        let done = s
            .import_resumed(&snap, &HashSet::new(), &plan)
            .await
            .expect("import");
        assert_eq!(done, plan);
    }

    /// A snapshot name is checked as a new one is: trimmed, and refused when
    /// empty. " Archive " beside a local "Archive" is a taken name, and a
    /// valid " Notiz " is stored trimmed. Disable: compare the raw name.
    #[tokio::test]
    async fn snapshot_names_are_checked_and_trimmed() {
        let (_d, s) = fresh().await;
        let a = s
            .create_storage_path("Archive", "{title}", 1)
            .await
            .expect("path");
        let mut snap = MetaSnapshot::default();
        snap.storage_paths.push(StoragePathRow {
            path_id: a.path_id + 1,
            name: " Archive ".into(),
            ..a.clone()
        });
        snap.custom_fields.push(CustomFieldRow {
            field_id: 0,
            name: " Notiz ".into(),
            data_type: FieldType::Text,
            retired: false,
            created_ms: 1,
        });
        snap.custom_fields.push(CustomFieldRow {
            field_id: 1,
            name: "  ".into(),
            data_type: FieldType::Text,
            retired: false,
            created_ms: 1,
        });
        let r = s.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(r.storage_paths, vec![a.path_id + 1]);
        assert_eq!(r.custom_fields, vec![1]);
        let names: Vec<String> = s
            .custom_fields()
            .await
            .expect("fields")
            .into_iter()
            .map(|f| f.name)
            .collect();
        assert_eq!(names, vec!["Notiz".to_string()]);
        assert_eq!(s.storage_paths().await.expect("paths"), vec![a]);
    }

    /// A batch naming one field twice is refused and writes nothing; a
    /// single clear still works. Disable: drop the repeated-id check.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_batch_naming_a_field_twice_is_refused() {
        let (_d, s) = fresh().await;
        let f = s
            .create_custom_field("Notiz", FieldType::Text, 1)
            .await
            .expect("field");
        let a = h('a');
        s.set_field_value(&a, f.field_id, Some("old"), 2)
            .await
            .expect("set");
        assert!(matches!(
            s.set_field_values(&a, &[(f.field_id, Some("new")), (f.field_id, None)], 3)
                .await,
            Err(MetaError::InvalidValue(_))
        ));
        let values: Vec<String> = s
            .values_for(&a)
            .await
            .expect("values")
            .into_iter()
            .map(|v| v.value)
            .collect();
        assert_eq!(values, vec!["old".to_string()]);
        s.set_field_values(&a, &[(f.field_id, None)], 4)
            .await
            .expect("clear");
        assert_eq!(s.values_for(&a).await.expect("values"), Vec::new());
    }

    /// A snapshot template is checked as an edited one is: trimmed, so a
    /// blank one is refused and " {title} " is stored as "{title}".
    /// Disable: check and store the raw template.
    #[tokio::test]
    async fn snapshot_templates_are_trimmed_before_the_check() {
        let (_d, s) = fresh().await;
        let mut snap = MetaSnapshot::default();
        let row = |id: u32, name: &str, template: &str| StoragePathRow {
            path_id: id,
            name: name.into(),
            template: template.into(),
            retired: false,
            created_ms: 1,
        };
        snap.storage_paths.push(row(0, "Blank", "   "));
        snap.storage_paths.push(row(1, "Padded", " {title} "));
        let r = s.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(r.storage_paths, vec![0]);
        assert_eq!(
            s.storage_paths().await.expect("paths"),
            vec![row(1, "Padded", "{title}")]
        );
    }

    /// Two snapshot definitions under one id are both refused, so the result
    /// cannot depend on what an interrupted import wrote first; the resumed
    /// import decides the same. Disable: keep the first row for an id.
    #[tokio::test]
    async fn a_snapshot_id_given_twice_is_refused() {
        let (_d, s) = fresh().await;
        let path = |id: u32, name: &str| StoragePathRow {
            path_id: id,
            name: name.into(),
            template: "{title}".into(),
            retired: false,
            created_ms: 1,
        };
        let field = |id: u32, name: &str| CustomFieldRow {
            field_id: id,
            name: name.into(),
            data_type: FieldType::Text,
            retired: false,
            created_ms: 1,
        };
        let mut snap = MetaSnapshot::default();
        snap.storage_paths
            .extend([path(0, "Review"), path(0, "Inbox"), path(1, "Archive")]);
        snap.custom_fields
            .extend([field(0, "Notiz"), field(0, "Datum"), field(1, "Betrag")]);
        let r = s.import(&snap, &HashSet::new()).await.expect("import");
        assert_eq!(r.storage_paths, vec![0]);
        assert_eq!(r.custom_fields, vec![0]);
        assert_eq!(
            s.storage_paths().await.expect("paths"),
            vec![path(1, "Archive")]
        );
        assert_eq!(
            s.custom_fields().await.expect("fields"),
            vec![field(1, "Betrag")]
        );
        let again = s
            .import_resumed(&snap, &HashSet::new(), &r)
            .await
            .expect("resume");
        assert_eq!(again, r);
        assert_eq!(
            s.storage_paths().await.expect("paths"),
            vec![path(1, "Archive")]
        );
    }
}
