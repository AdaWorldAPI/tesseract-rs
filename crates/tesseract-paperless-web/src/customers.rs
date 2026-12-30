//! Who may see which customers' documents.
//!
//! The archive decides this itself, from the caller's identity-provider grants;
//! a service calling on a user's behalf (report-rs) adds no authority. A grant
//! is a `(organization id, role key)` pair from the ID token's roles claim, the
//! same pairs report-rs's own policy keys on, so one Zitadel setup drives both.
//!
//! The policy is JSON, from `PAPERLESS_CUSTOMER_POLICY` or the file named by
//! `PAPERLESS_CUSTOMER_POLICY_FILE`:
//!
//! ```json
//! {"version": 1, "grants": [
//!   {"org": "300000000000000001", "role_key": "paperless.user", "customers": ["K01", "K02"]},
//!   {"org": "300000000000000001", "role_key": "paperless.admin", "customers": "*"}
//! ]}
//! ```
//!
//! The grants say which memberships a caller holds; OGAR's RBAC authority
//! decides what those reach ([`crate::iam`]).
//!
//! A caller's scope is the union of every matching grant. A caller no grant
//! matches sees nothing. `"*"` covers every customer and the documents that
//! have none; a list covers only documents filed under one of its codes.
//!
//! Without a policy the archive keeps its earlier behaviour (every admitted
//! user sees every document) and logs that it does. A policy with sign-in off
//! is refused at start: there would be no grants to read it with.
//!
//! # Version 2: collections
//!
//! A document also belongs to a [`Collection`] (archive, contract, docs, wiki).
//! A version 2 policy names the collection of every grant, and a grant on any
//! collection but the archive says whether it may only read or also write:
//!
//! ```json
//! {"version": 2, "grants": [
//!   {"org": "300000000000000001", "role_key": "paperless.user", "collection": "archive", "customers": ["K01"]},
//!   {"org": "300000000000000001", "role_key": "report-servicemanager", "collection": "contract", "access": "write", "customers": ["K01"]},
//!   {"org": "300000000000000001", "role_key": "report-reader", "collection": "docs", "access": "read", "customers": "*"}
//! ]}
//! ```
//!
//! A version 2 grant may also name `requires`: a second role key the caller
//! must hold in the same organization. That is how a role meets a customer:
//! `{"role_key": "kunde-k01", "requires": "report-servicemanager", "collection":
//! "contract", ...}` reaches K01's contracts only for a service manager who is
//! also assigned K01, while `kunde-k01` alone (an operator, a reader) does not.
//!
//! An archive grant keeps the version 1 meaning (see and file), so it takes no
//! `access`. A version 1 policy is read as archive grants only, so it gives no
//! one a contract, a doc or a wiki page. Docs and wiki pages have no customer,
//! so only a `"*"` grant reaches them, as for an unfiled archive document.
//!
//! # Customer keys: `customer-*` (POC)
//!
//! A version 2 grant may name a role key that ends in `*`, such as `customer-*`.
//! It then matches every role key the caller holds that starts with the part
//! before the `*` (`customer-k01`), and reaches the customer the rest names
//! (`K01`, upper case). Its `customers` bounds which codes a key may name (`"*"`:
//! any), and `requires` works as for any grant:
//!
//! ```json
//! {"org": "o1", "role_key": "customer-*", "requires": "report-servicemanager",
//!  "collection": "contract", "access": "write", "customers": "*"}
//! ```
//!
//! So a service manager whom report-rs's role panel gave `customer-k01` reaches
//! K01's contracts, with no grant per customer. A wildcard grant never reaches
//! every customer at once, and never documents without a customer.
//!
//! # Cold stores
//!
//! A version 2 policy may also name, per collection, the cold stores its
//! originals may be copied to (report-rs `RPT-DOCSTORE-1`, O-2):
//!
//! ```json
//! {"version": 2, "cold_stores": {"contract": ["sharepoint", "s3"], "docs": ["onedrive"]},
//!  "grants": [...]}
//! ```
//!
//! An operator or admin then picks one of them per collection. A collection the
//! policy names no store for keeps its originals local (plus the archive's S3
//! copy, which copies everything). The archive collection may name `sharepoint` or
//! `onedrive`; its switch is on the dashboard. Without a policy it may use the
//! drive that is configured (`crate::cold::allowed`).
//!
//! # Retention
//!
//! A version 2 policy may name, per collection, how many days a document must
//! be kept, per mode (O-4): production keeps documents for the period the law
//! requires, a kiosk deployment (`PAPERLESS_MODE=kiosk`) for a shorter one:
//!
//! ```json
//! {"version": 2, "retention": {"contract": {"production_days": 3650, "kiosk_days": 30}},
//!  "grants": [...]}
//! ```
//!
//! Inside that period a document is deleted for good only with a deletion
//! decision on record (`api_collections::record_decision`). A collection or
//! mode the policy names no period for has none.

use std::collections::{BTreeMap, BTreeSet};

use lance_graph_contract::rbac_plug::RbacBinding;
use serde::Deserialize;
use tesseract_paperless::archive_meta::{valid_customer_code, Collection, Tier};

/// What a caller may see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scope {
    /// Every document, with or without a customer.
    All,
    /// Only documents filed under one of these customers. Empty: nothing.
    Customers(BTreeSet<String>),
}

impl Scope {
    /// Whether a document filed under `customer` (`None`: no customer) is
    /// visible. A document without a customer is visible only to [`Scope::All`].
    #[must_use]
    pub fn covers(&self, customer: Option<&str>) -> bool {
        match (self, customer) {
            (Scope::All, _) => true,
            (Scope::Customers(set), Some(c)) => set.contains(c),
            (Scope::Customers(_), None) => false,
        }
    }

    /// The customers a caller may file a document under, for the upload and
    /// detail forms. `None` for [`Scope::All`] (any valid code, or none).
    #[must_use]
    pub fn choices(&self) -> Option<Vec<String>> {
        match self {
            Scope::All => None,
            Scope::Customers(set) => Some(set.iter().cloned().collect()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Customers {
    All,
    List(BTreeSet<String>),
}

#[derive(Debug, Clone)]
struct Grant {
    org: String,
    role_key: String,
    collection: Collection,
    /// May file and change documents, not only see them. Always `true` for an
    /// archive grant.
    write: bool,
    /// A second role key the caller must also hold in `org`, if any.
    requires: Option<String>,
    /// For a `<prefix>*` role key: the prefix. The grant then matches every key
    /// starting with it and reaches the customer the rest of that key names.
    wildcard: Option<String>,
    customers: Customers,
}

/// What a caller wants to do in a collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    /// See and read documents.
    Read,
    /// File, save or change documents.
    Write,
}

/// The parsed policy.
#[derive(Debug, Clone)]
pub struct CustomerPolicy {
    grants: Vec<Grant>,
    /// OGAR's authority over the document class, bound when the policy loads.
    binding: RbacBinding,
    /// The cold stores each collection may use, in the policy's order.
    cold_stores: BTreeMap<Collection, Vec<Tier>>,
    /// Each collection's retention period, per mode.
    retention: BTreeMap<Collection, Retention>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPolicy {
    version: u32,
    grants: Vec<RawGrant>,
    #[serde(default)]
    cold_stores: Option<BTreeMap<String, Vec<String>>>,
    #[serde(default)]
    retention: Option<BTreeMap<String, RawRetention>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRetention {
    #[serde(default)]
    production_days: Option<u32>,
    #[serde(default)]
    kiosk_days: Option<u32>,
}

/// How the archive is deployed, which picks the retention period that applies
/// (`PAPERLESS_MODE`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Mode {
    /// The default: documents are kept for the period the law requires.
    #[default]
    Production,
    /// A kiosk deployment: a shorter retention period.
    Kiosk,
}

impl Mode {
    /// `PAPERLESS_MODE`: `production` (or unset, or blank) or `kiosk`.
    ///
    /// # Errors
    /// Any other value.
    pub fn from_var(v: Option<&str>) -> Result<Self, String> {
        match v.map(str::trim).filter(|v| !v.is_empty()) {
            None | Some("production") => Ok(Self::Production),
            Some("kiosk") => Ok(Self::Kiosk),
            Some(other) => Err(format!(
                "PAPERLESS_MODE is production or kiosk, got {other:?}"
            )),
        }
    }

    /// The spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Kiosk => "kiosk",
        }
    }
}

/// A collection's retention period in days, per mode; `None` keeps no period.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Retention {
    production_days: Option<u32>,
    kiosk_days: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGrant {
    org: String,
    role_key: String,
    customers: serde_json::Value,
    #[serde(default)]
    collection: Option<String>,
    #[serde(default)]
    access: Option<String>,
    #[serde(default)]
    requires: Option<String>,
}

impl CustomerPolicy {
    /// Parse a policy. Every mistake is an error, never a skipped entry: a
    /// skipped grant would silently narrow access, a misread one widen it.
    ///
    /// # Errors
    /// A message naming the problem.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let raw: RawPolicy = serde_json::from_str(json)
            .map_err(|e| format!("customer policy is not valid JSON of the expected shape: {e}"))?;
        if raw.version != 1 && raw.version != 2 {
            return Err(format!(
                "customer policy version {} is not supported (expected 1 or 2)",
                raw.version
            ));
        }
        if raw.grants.is_empty() {
            return Err("customer policy lists no grants".into());
        }
        let cold_stores = parse_cold_stores(raw.version, raw.cold_stores.as_ref())?;
        let retention = parse_retention(raw.version, raw.retention.as_ref())?;
        let mut grants = Vec::with_capacity(raw.grants.len());
        for (i, g) in raw.grants.into_iter().enumerate() {
            let org = g.org.trim();
            let role_key = g.role_key.trim();
            if org.is_empty() || role_key.is_empty() {
                return Err(format!(
                    "customer policy grant {i}: org and role_key are required"
                ));
            }
            let customers = match &g.customers {
                serde_json::Value::String(s) if s == "*" => Customers::All,
                serde_json::Value::Array(items) => {
                    let mut set = BTreeSet::new();
                    for item in items {
                        let code = item
                            .as_str()
                            .filter(|c| valid_customer_code(c))
                            .ok_or_else(|| {
                                format!("customer policy grant {i}: {item} is not a customer code")
                            })?;
                        set.insert(code.to_string());
                    }
                    if set.is_empty() {
                        return Err(format!(
                            "customer policy grant {i}: an empty customer list admits nothing; \
                             remove the grant instead"
                        ));
                    }
                    Customers::List(set)
                }
                _ => {
                    return Err(format!(
                        "customer policy grant {i}: customers must be \"*\" or a list of codes"
                    ))
                }
            };
            let (collection, write) = grant_collection(raw.version, i, &g.collection, &g.access)?;
            let wildcard = match role_key.strip_suffix('*') {
                None if role_key.contains('*') => {
                    return Err(format!(
                        "customer policy grant {i}: a * may only end the role key"
                    ))
                }
                None => None,
                Some(_) if raw.version == 1 => {
                    return Err(format!(
                        "customer policy grant {i}: a role key ending in * needs version 2"
                    ))
                }
                Some(prefix) if prefix.is_empty() || prefix.contains('*') => {
                    return Err(format!(
                        "customer policy grant {i}: a role key ending in * names a prefix before it"
                    ))
                }
                Some(prefix) => Some(prefix.to_string()),
            };
            let requires = match g.requires.as_deref().map(str::trim) {
                None => None,
                Some(_) if raw.version == 1 => {
                    return Err(format!(
                        "customer policy grant {i}: requires needs version 2"
                    ))
                }
                Some("") => {
                    return Err(format!(
                        "customer policy grant {i}: requires names no role key"
                    ))
                }
                Some(r) if r == role_key => {
                    return Err(format!(
                        "customer policy grant {i}: requires repeats the grant's own role key"
                    ))
                }
                Some(r) => Some(r.to_string()),
            };
            grants.push(Grant {
                org: org.to_string(),
                role_key: role_key.to_string(),
                collection,
                write,
                requires,
                wildcard,
                customers,
            });
        }
        let binding = crate::iam::bind()
            .map_err(|e| format!("customer policy: OGAR refuses the archive's roles: {e}"))?;
        Ok(Self {
            grants,
            binding,
            cold_stores,
            retention,
        })
    }

    /// Read `PAPERLESS_CUSTOMER_POLICY` / `PAPERLESS_CUSTOMER_POLICY_FILE`.
    /// `Ok(None)` when neither is set; both set is an error.
    ///
    /// # Errors
    /// A message naming the problem.
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let present = |k: &str| get(k).filter(|v| !v.trim().is_empty());
        match (
            present("PAPERLESS_CUSTOMER_POLICY"),
            present("PAPERLESS_CUSTOMER_POLICY_FILE"),
        ) {
            (None, None) => Ok(None),
            (Some(_), Some(_)) => Err(
                "set PAPERLESS_CUSTOMER_POLICY or PAPERLESS_CUSTOMER_POLICY_FILE, not both".into(),
            ),
            (Some(json), None) => Self::from_json(&json).map(Some),
            (None, Some(path)) => {
                let json = std::fs::read_to_string(path.trim())
                    .map_err(|e| format!("PAPERLESS_CUSTOMER_POLICY_FILE: {e}"))?;
                Self::from_json(&json).map(Some)
            }
        }
    }

    /// The process environment version of [`Self::from_vars`].
    ///
    /// # Errors
    /// As [`Self::from_vars`], and for a value that is not valid Unicode.
    pub fn from_env() -> Result<Option<Self>, String> {
        for name in [
            "PAPERLESS_CUSTOMER_POLICY",
            "PAPERLESS_CUSTOMER_POLICY_FILE",
        ] {
            if std::env::var_os(name).is_some_and(|v| v.to_str().is_none()) {
                return Err(format!("{name} is not valid Unicode"));
            }
        }
        Self::from_vars(|k| std::env::var(k).ok())
    }

    /// The archive scope of a caller holding `grants` (`(org, role_key)`
    /// pairs): what the archive pages show and let it file. Grants on other
    /// collections never count here.
    #[must_use]
    pub fn scope_for(&self, grants: &[(String, String)]) -> Scope {
        self.scope_in(grants, Collection::Archive, Need::Write)
    }

    /// The customers a caller holding `grants` may reach in `collection` for
    /// `need`. A write grant also reads; an archive grant reads and writes.
    #[must_use]
    pub fn scope_in(
        &self,
        grants: &[(String, String)],
        collection: Collection,
        need: Need,
    ) -> Scope {
        crate::iam::decide(&self.binding, &self.held(grants), collection, need)
    }

    /// The memberships the token's `(org, role_key)` pairs are worth.
    fn held(&self, grants: &[(String, String)]) -> crate::iam::Held {
        let mut held = crate::iam::Held::none();
        for g in &self.grants {
            let holds = |key: &str| grants.iter().any(|(o, r)| *o == g.org && r == key);
            if g.requires.as_deref().is_some_and(|req| !holds(req)) {
                continue;
            }
            if let Some(prefix) = &g.wildcard {
                // Every held key with the prefix names one customer; the grant's own
                // customers bound which. Never a whole collection.
                for (o, r) in grants {
                    let Some(rest) = r.strip_prefix(prefix.as_str()).filter(|_| *o == g.org) else {
                        continue;
                    };
                    let code = rest.to_ascii_uppercase();
                    let bounded = match &g.customers {
                        Customers::All => true,
                        Customers::List(codes) => codes.contains(&code),
                    };
                    if bounded && valid_customer_code(&code) {
                        held.customer(g.collection, &code, g.write);
                    }
                }
                continue;
            }
            if !holds(&g.role_key) {
                continue;
            }
            match &g.customers {
                Customers::All => held.whole(g.collection, g.write),
                Customers::List(codes) => {
                    for code in codes {
                        held.customer(g.collection, code, g.write);
                    }
                }
            }
        }
        held
    }

    /// The cold stores `collection` may use, in the policy's order; empty
    /// when the policy names none.
    #[must_use]
    pub fn cold_stores(&self, collection: Collection) -> &[Tier] {
        self.cold_stores.get(&collection).map_or(&[], Vec::as_slice)
    }

    /// The days a document of `collection` must be kept in `mode`, if the
    /// policy names a period (never `Some(0)`).
    #[must_use]
    pub fn retention_days(&self, collection: Collection, mode: Mode) -> Option<u32> {
        let r = self.retention.get(&collection)?;
        match mode {
            Mode::Production => r.production_days,
            Mode::Kiosk => r.kiosk_days,
        }
    }

    /// One log line, naming counts only.
    #[must_use]
    pub fn summary(&self) -> String {
        format!("customer policy with {} grant(s)", self.grants.len())
    }
}

/// The `cold_stores` map: version 2 only; every collection and store name
/// must be known, none repeated, no list empty.
fn parse_cold_stores(
    version: u32,
    raw: Option<&BTreeMap<String, Vec<String>>>,
) -> Result<BTreeMap<Collection, Vec<Tier>>, String> {
    let Some(raw) = raw else {
        return Ok(BTreeMap::new());
    };
    if version == 1 {
        return Err("customer policy: cold_stores needs version 2".into());
    }
    let mut out = BTreeMap::new();
    for (name, tiers) in raw {
        let collection = match Collection::parse(name) {
            Some(c) => c,
            None => {
                return Err(format!(
                    "customer policy cold_stores: unknown collection {name:?}"
                ))
            }
        };
        if tiers.is_empty() {
            return Err(format!(
                "customer policy cold_stores: {name} lists no store; remove it instead"
            ));
        }
        let mut list = Vec::with_capacity(tiers.len());
        for t in tiers {
            let tier = Tier::parse(t).ok_or_else(|| {
                format!("customer policy cold_stores: {name}: unknown store {t:?}")
            })?;
            if collection == Collection::Archive && tier == Tier::S3 {
                return Err(
                    "customer policy cold_stores: the archive collection is copied to S3 by \
                     the archive's own S3 copy; name sharepoint or onedrive for it"
                        .into(),
                );
            }
            if list.contains(&tier) {
                return Err(format!(
                    "customer policy cold_stores: {name}: {t} is listed twice"
                ));
            }
            list.push(tier);
        }
        out.insert(collection, list);
    }
    Ok(out)
}

/// The `retention` map: version 2 only; every collection must be known and
/// name at least one positive period.
fn parse_retention(
    version: u32,
    raw: Option<&BTreeMap<String, RawRetention>>,
) -> Result<BTreeMap<Collection, Retention>, String> {
    let Some(raw) = raw else {
        return Ok(BTreeMap::new());
    };
    if version == 1 {
        return Err("customer policy: retention needs version 2".into());
    }
    let mut out = BTreeMap::new();
    for (name, r) in raw {
        let collection = Collection::parse(name)
            .ok_or_else(|| format!("customer policy retention: unknown collection {name:?}"))?;
        if r.production_days == Some(0) || r.kiosk_days == Some(0) {
            return Err(format!(
                "customer policy retention: {name}: a period of 0 days keeps nothing; leave it out"
            ));
        }
        if r.production_days.is_none() && r.kiosk_days.is_none() {
            return Err(format!(
                "customer policy retention: {name} names no period; remove it instead"
            ));
        }
        out.insert(
            collection,
            Retention {
                production_days: r.production_days,
                kiosk_days: r.kiosk_days,
            },
        );
    }
    Ok(out)
}

/// A grant's collection and whether it writes. Version 1 knows only the
/// archive, so it takes neither field. In version 2 the collection is
/// required; an archive grant takes no `access` (it always sees and files), any
/// other grant must say `read` or `write`.
fn grant_collection(
    version: u32,
    i: usize,
    collection: &Option<String>,
    access: &Option<String>,
) -> Result<(Collection, bool), String> {
    if version == 1 {
        if collection.is_some() || access.is_some() {
            return Err(format!(
                "customer policy grant {i}: collection and access need version 2"
            ));
        }
        return Ok((Collection::Archive, true));
    }
    let name = collection
        .as_deref()
        .ok_or_else(|| format!("customer policy grant {i}: collection is required in version 2"))?;
    let collection = Collection::parse(name.trim())
        .ok_or_else(|| format!("customer policy grant {i}: {name:?} is not a collection"))?;
    match (collection, access.as_deref().map(str::trim)) {
        (Collection::Archive, None) => Ok((Collection::Archive, true)),
        (Collection::Archive, Some(_)) => Err(format!(
            "customer policy grant {i}: an archive grant always sees and files; remove access"
        )),
        (c, Some("read")) => Ok((c, false)),
        (c, Some("write")) => Ok((c, true)),
        (_, Some(other)) => Err(format!(
            "customer policy grant {i}: access must be \"read\" or \"write\", not {other:?}"
        )),
        (c, None) => Err(format!(
            "customer policy grant {i}: a {} grant needs access \"read\" or \"write\"",
            c.as_str()
        )),
    }
}

/// The start rule: a policy needs sign-in to have grants to read.
///
/// # Errors
/// When a policy is set but sign-in is off.
pub fn check_policy_needs_sign_in(policy: bool, sign_in: bool) -> Result<(), String> {
    if policy && !sign_in {
        return Err("a customer policy is set but sign-in is not configured \
                    (PAPERLESS_OIDC_ISSUER unset): refusing to start"
            .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const POLICY: &str = r#"{"version": 1, "grants": [
        {"org": "o1", "role_key": "paperless.user", "customers": ["K01", "K02"]},
        {"org": "o1", "role_key": "paperless.extra", "customers": ["K03"]},
        {"org": "o1", "role_key": "paperless.admin", "customers": "*"}
    ]}"#;

    fn g(org: &str, role: &str) -> (String, String) {
        (org.to_string(), role.to_string())
    }

    fn codes(c: &[&str]) -> Scope {
        Scope::Customers(c.iter().map(|s| (*s).to_string()).collect())
    }

    /// Disable: return `Scope::All` from `scope_for` when nothing matched, or
    /// match on the role key alone.
    #[test]
    fn scope_is_the_union_of_matching_grants_and_empty_otherwise() {
        let p = CustomerPolicy::from_json(POLICY).expect("parse");
        assert_eq!(
            p.scope_for(&[g("o1", "paperless.user")]),
            codes(&["K01", "K02"])
        );
        assert_eq!(
            p.scope_for(&[g("o1", "paperless.user"), g("o1", "paperless.extra")]),
            codes(&["K01", "K02", "K03"])
        );
        assert_eq!(p.scope_for(&[g("o1", "paperless.admin")]), Scope::All);
        // Same role key under another organization is a different grant.
        assert_eq!(p.scope_for(&[g("o2", "paperless.user")]), codes(&[]));
        assert_eq!(p.scope_for(&[]), codes(&[]));
    }

    /// Disable: make `covers(None)` true for a customer list.
    #[test]
    fn a_document_without_a_customer_is_visible_only_to_all() {
        let s = codes(&["K01"]);
        assert!(s.covers(Some("K01")));
        assert!(!s.covers(Some("K02")));
        assert!(
            !s.covers(None),
            "an unfiled document must not leak to a scoped caller"
        );
        assert!(Scope::All.covers(None));
        assert!(!codes(&[]).covers(Some("K01")));
    }

    #[test]
    fn malformed_policies_are_refused_not_skipped() {
        for bad in [
            "{}",
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","customers":"*"}]}"#,
            r#"{"version": 1, "grants": []}"#,
            r#"{"version": 1, "grants": [{"org":"","role_key":"r","customers":"*"}]}"#,
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","customers":"all"}]}"#,
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","customers":[]}]}"#,
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","customers":["K 01"]}]}"#,
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","customers":[1]}]}"#,
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","customers":"*","x":1}]}"#,
        ] {
            assert!(
                CustomerPolicy::from_json(bad).is_err(),
                "{bad} must be refused"
            );
        }
    }

    #[test]
    fn from_vars_reads_one_source_and_refuses_both() {
        let none = CustomerPolicy::from_vars(|_| None).expect("unset");
        assert!(none.is_none());
        let inline = CustomerPolicy::from_vars(|k| {
            (k == "PAPERLESS_CUSTOMER_POLICY").then(|| POLICY.to_string())
        })
        .expect("inline");
        assert!(inline.is_some());
        assert!(CustomerPolicy::from_vars(|_| Some(POLICY.to_string())).is_err());
    }

    const POLICY_V2: &str = r#"{"version": 2, "grants": [
        {"org": "o1", "role_key": "paperless.user", "collection": "archive", "customers": ["K01"]},
        {"org": "o1", "role_key": "report-servicemanager", "collection": "contract", "access": "write", "customers": ["K01"]},
        {"org": "o1", "role_key": "contract-viewer", "collection": "contract", "access": "read", "customers": ["K02"]},
        {"org": "o1", "role_key": "report-reader", "collection": "docs", "access": "read", "customers": "*"},
        {"org": "o1", "role_key": "report-operator", "collection": "docs", "access": "write", "customers": "*"}
    ]}"#;

    /// A grant reaches only its own collection: a contract grant gives no
    /// archive scope and no docs, an archive grant gives no contracts.
    /// Disable: pass one fixed collection to the memberships in `held`.
    #[test]
    fn a_grant_reaches_only_its_own_collection() {
        let p = CustomerPolicy::from_json(POLICY_V2).expect("parse");
        let sm = [g("o1", "report-servicemanager")];
        assert_eq!(
            p.scope_in(&sm, Collection::Contract, Need::Read),
            codes(&["K01"])
        );
        assert_eq!(p.scope_for(&sm), codes(&[]), "no archive scope");
        assert_eq!(p.scope_in(&sm, Collection::Docs, Need::Read), codes(&[]));
        let archive_user = [g("o1", "paperless.user")];
        assert_eq!(p.scope_for(&archive_user), codes(&["K01"]));
        assert_eq!(
            p.scope_in(&archive_user, Collection::Contract, Need::Read),
            codes(&[]),
            "an archive grant on K01 must not reach K01's contracts"
        );
    }

    /// A read grant reads and does not write; a write grant does both.
    /// Disable: ignore `need` in `scope_in`.
    #[test]
    fn read_grants_do_not_write() {
        let p = CustomerPolicy::from_json(POLICY_V2).expect("parse");
        let viewer = [g("o1", "contract-viewer")];
        assert_eq!(
            p.scope_in(&viewer, Collection::Contract, Need::Read),
            codes(&["K02"])
        );
        assert_eq!(
            p.scope_in(&viewer, Collection::Contract, Need::Write),
            codes(&[])
        );
        let reader = [g("o1", "report-reader")];
        assert_eq!(
            p.scope_in(&reader, Collection::Docs, Need::Read),
            Scope::All
        );
        assert_eq!(
            p.scope_in(&reader, Collection::Docs, Need::Write),
            codes(&[])
        );
        let operator = [g("o1", "report-operator")];
        assert_eq!(
            p.scope_in(&operator, Collection::Docs, Need::Write),
            Scope::All
        );
        assert_eq!(
            p.scope_in(&operator, Collection::Docs, Need::Read),
            Scope::All
        );
    }

    /// A version 1 policy is archive-only: the same grants as before, and no
    /// one reaches another collection.
    /// Disable: give version 1 grants any collection but the archive.
    #[test]
    fn a_version_1_policy_reaches_only_the_archive() {
        let p = CustomerPolicy::from_json(POLICY).expect("parse");
        let admin = [g("o1", "paperless.admin")];
        assert_eq!(p.scope_for(&admin), Scope::All);
        for c in [Collection::Contract, Collection::Docs, Collection::Wiki] {
            assert_eq!(p.scope_in(&admin, c, Need::Read), codes(&[]), "{c:?}");
        }
    }

    #[test]
    fn malformed_version_2_grants_are_refused() {
        for bad in [
            // version 1 cannot name a collection or an access
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","collection":"docs","customers":"*"}]}"#,
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","access":"read","customers":"*"}]}"#,
            // version 2 needs a known collection
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","customers":"*"}]}"#,
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","collection":"secret","access":"read","customers":"*"}]}"#,
            // archive grants take no access, others need read or write
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","collection":"archive","access":"read","customers":"*"}]}"#,
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","collection":"contract","customers":["K01"]}]}"#,
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","collection":"contract","access":"admin","customers":["K01"]}]}"#,
            r#"{"version": 3, "grants": [{"org":"o","role_key":"r","collection":"docs","access":"read","customers":"*"}]}"#,
        ] {
            assert!(
                CustomerPolicy::from_json(bad).is_err(),
                "{bad} must be refused"
            );
        }
    }

    /// `cold_stores` reads per collection in the policy's order; a collection
    /// it does not name has none. Every mistake in it is refused.
    /// Disable: drop the `cold_stores` field from `RawPolicy` (version 2 then
    /// refuses it as an unknown field), or skip the duplicate check.
    #[test]
    fn cold_stores_are_read_per_collection_and_checked() {
        let p = CustomerPolicy::from_json(
            r#"{"version": 2, "cold_stores": {"contract": ["sharepoint", "s3"], "docs": ["onedrive"]},
                "grants": [{"org":"o","role_key":"r","collection":"docs","access":"read","customers":"*"}]}"#,
        )
        .expect("parse");
        assert_eq!(
            p.cold_stores(Collection::Contract),
            &[Tier::SharePoint, Tier::S3]
        );
        assert_eq!(p.cold_stores(Collection::Docs), &[Tier::OneDrive]);
        assert!(p.cold_stores(Collection::Wiki).is_empty());
        let grants = r#""grants": [{"org":"o","role_key":"r","collection":"docs","access":"read","customers":"*"}]"#;
        for bad in [
            r#""version": 1, "cold_stores": {"contract": ["s3"]}"#,
            r#""version": 2, "cold_stores": {"secret": ["s3"]}"#,
            r#""version": 2, "cold_stores": {"archive": ["s3"]}"#,
            r#""version": 2, "cold_stores": {"contract": ["glacier"]}"#,
            r#""version": 2, "cold_stores": {"contract": []}"#,
            r#""version": 2, "cold_stores": {"contract": ["s3", "s3"]}"#,
        ] {
            let json = if bad.starts_with(r#""version": 1"#) {
                format!(r#"{{{bad}, "grants": [{{"org":"o","role_key":"r","customers":"*"}}]}}"#)
            } else {
                format!("{{{bad}, {grants}}}")
            };
            assert!(
                CustomerPolicy::from_json(&json).is_err(),
                "{json} must be refused"
            );
        }
    }

    /// `retention` reads per collection and mode; a mode without a period has
    /// none; every mistake is refused; `PAPERLESS_MODE` reads production by
    /// default and refuses anything but production or kiosk.
    /// Disable: answer the production period for kiosk in `retention_days`, or
    /// accept a 0-day period.
    #[test]
    fn retention_is_read_per_collection_and_mode() {
        let grants = r#""grants": [{"org":"o","role_key":"r","collection":"docs","access":"read","customers":"*"}]"#;
        let p = CustomerPolicy::from_json(&format!(
            r#"{{"version": 2, "retention": {{"contract": {{"production_days": 3650, "kiosk_days": 30}}, "docs": {{"production_days": 365}}}}, {grants}}}"#
        ))
        .expect("parse");
        assert_eq!(
            p.retention_days(Collection::Contract, Mode::Production),
            Some(3650)
        );
        assert_eq!(
            p.retention_days(Collection::Contract, Mode::Kiosk),
            Some(30)
        );
        assert_eq!(p.retention_days(Collection::Docs, Mode::Kiosk), None);
        assert_eq!(p.retention_days(Collection::Wiki, Mode::Production), None);
        for bad in [
            r#""retention": {"contract": {"production_days": 0}}"#,
            r#""retention": {"contract": {}}"#,
            r#""retention": {"secret": {"production_days": 1}}"#,
            r#""retention": {"contract": {"production_years": 10}}"#,
        ] {
            let json = format!(r#"{{"version": 2, {bad}, {grants}}}"#);
            assert!(
                CustomerPolicy::from_json(&json).is_err(),
                "{json} must be refused"
            );
        }
        assert!(CustomerPolicy::from_json(
            r#"{"version": 1, "retention": {"archive": {"production_days": 1}}, "grants": [{"org":"o","role_key":"r","customers":"*"}]}"#
        )
        .is_err());
        assert_eq!(Mode::from_var(None), Ok(Mode::Production));
        assert_eq!(Mode::from_var(Some(" kiosk ")), Ok(Mode::Kiosk));
        assert!(Mode::from_var(Some("test")).is_err());
    }

    /// A `customer-*` grant reaches the customer each held `customer-<code>` key
    /// names, only with the required role, only in the grant's organization, only
    /// within the grant's own customers, never every customer; a malformed
    /// wildcard is refused.
    /// Disable: skip the `requires` check for a wildcard grant, ignore the bound,
    /// or match keys of another organization.
    #[test]
    fn a_customer_wildcard_reaches_the_customer_each_key_names() {
        let p = CustomerPolicy::from_json(
            r#"{"version": 2, "grants": [
                {"org": "o1", "role_key": "customer-*", "requires": "report-servicemanager", "collection": "contract", "access": "write", "customers": "*"},
                {"org": "o1", "role_key": "kunde-*", "collection": "docs", "access": "read", "customers": ["K01"]}
            ]}"#,
        )
        .expect("parse");
        let scope = |held: &[(&str, &str)], c: Collection, need: Need| {
            let grants: Vec<(String, String)> = held
                .iter()
                .map(|(o, r)| ((*o).to_string(), (*r).to_string()))
                .collect();
            p.scope_in(&grants, c, need)
        };
        let sm = ("o1", "report-servicemanager");
        assert_eq!(
            scope(
                &[sm, ("o1", "customer-k01")],
                Collection::Contract,
                Need::Write
            ),
            codes(&["K01"])
        );
        assert_eq!(
            scope(
                &[sm, ("o1", "customer-k01"), ("o1", "customer-k02")],
                Collection::Contract,
                Need::Read
            ),
            codes(&["K01", "K02"])
        );
        assert_eq!(
            scope(&[("o1", "customer-k01")], Collection::Contract, Need::Read),
            codes(&[]),
            "the key alone, without the role, reaches nothing"
        );
        assert_eq!(
            scope(
                &[sm, ("o2", "customer-k01")],
                Collection::Contract,
                Need::Read
            ),
            codes(&[]),
            "a customer key held in another organization"
        );
        assert_eq!(
            scope(
                &[sm, ("o1", "customer-x y"), ("o1", "customer-")],
                Collection::Contract,
                Need::Read
            ),
            codes(&[]),
            "a key naming no valid customer"
        );
        assert_eq!(
            scope(
                &[("o1", "kunde-k01"), ("o1", "kunde-k02")],
                Collection::Docs,
                Need::Read
            ),
            codes(&["K01"]),
            "the grant's own customers bound the keys"
        );
        for bad in [
            r#"{"version": 2, "grants": [{"org":"o","role_key":"*","collection":"docs","access":"read","customers":"*"}]}"#,
            r#"{"version": 2, "grants": [{"org":"o","role_key":"a*b","collection":"docs","access":"read","customers":"*"}]}"#,
            r#"{"version": 1, "grants": [{"org":"o","role_key":"customer-*","customers":"*"}]}"#,
        ] {
            assert!(
                CustomerPolicy::from_json(bad).is_err(),
                "{bad} must be refused"
            );
        }
    }

    const POLICY_REQUIRES: &str = r#"{"version": 2, "grants": [
        {"org": "o1", "role_key": "kunde-k01", "requires": "report-servicemanager", "collection": "contract", "access": "write", "customers": ["K01"]},
        {"org": "o1", "role_key": "kunde-k02", "requires": "report-servicemanager", "collection": "contract", "access": "write", "customers": ["K02"]}
    ]}"#;

    /// A grant with `requires` reaches its customers only for a caller holding
    /// both keys in that organization: the customer key alone, the role alone,
    /// or the role in another organization reach nothing.
    /// Disable: ignore `requires` in `scope_in`.
    #[test]
    fn a_required_role_key_must_also_be_held() {
        let p = CustomerPolicy::from_json(POLICY_REQUIRES).expect("parse");
        let need = |held: &[(&str, &str)]| {
            let grants: Vec<(String, String)> = held
                .iter()
                .map(|(o, r)| ((*o).to_string(), (*r).to_string()))
                .collect();
            p.scope_in(&grants, Collection::Contract, Need::Write)
        };
        assert_eq!(
            need(&[("o1", "kunde-k01"), ("o1", "report-servicemanager")]),
            codes(&["K01"])
        );
        assert_eq!(
            need(&[("o1", "kunde-k01")]),
            codes(&[]),
            "customer key alone"
        );
        assert_eq!(
            need(&[("o1", "report-servicemanager")]),
            codes(&[]),
            "role alone"
        );
        assert_eq!(
            need(&[("o1", "kunde-k01"), ("o2", "report-servicemanager")]),
            codes(&[]),
            "role in another organization"
        );
        assert_eq!(
            need(&[
                ("o1", "kunde-k01"),
                ("o1", "kunde-k02"),
                ("o1", "report-servicemanager")
            ]),
            codes(&["K01", "K02"])
        );
        for bad in [
            r#"{"version": 1, "grants": [{"org":"o","role_key":"r","requires":"x","customers":"*"}]}"#,
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","requires":" ","collection":"docs","access":"read","customers":"*"}]}"#,
            r#"{"version": 2, "grants": [{"org":"o","role_key":"r","requires":"r","collection":"docs","access":"read","customers":"*"}]}"#,
        ] {
            assert!(
                CustomerPolicy::from_json(bad).is_err(),
                "{bad} must be refused"
            );
        }
    }

    #[test]
    fn a_policy_without_sign_in_refuses_to_start() {
        assert!(check_policy_needs_sign_in(true, false).is_err());
        assert!(check_policy_needs_sign_in(true, true).is_ok());
        assert!(check_policy_needs_sign_in(false, false).is_ok());
    }
}
