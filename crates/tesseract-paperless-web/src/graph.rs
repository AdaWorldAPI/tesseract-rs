//! A minimal Microsoft Graph drive client for the cold tier (report-rs
//! `RPT-DOCSTORE-1`, A3): `GET`, `PUT`, `DELETE` and listing of files in one
//! drive (a `SharePoint` document library or a `OneDrive`), signed in as the
//! archive's own app registration (client credentials).
//!
//! It reads only the `PAPERLESS_GRAPH_*` variables ([`GraphConfig::from_vars`]).
//! The client secret comes in as a variable, which is how both an `OpenBao`
//! agent and a Railway variable (kiosk mode) hand it over (O-5); it is never
//! logged, and `Debug` redacts it.
//!
//! Errors carry the same stable classes as the S3 client (`crate::s3`), never a
//! URL, token or response body.
//!
//! A download answers with a redirect to a pre-authenticated address. The
//! client follows it only to an `https` address and never sends its token
//! there.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use tesseract_paperless::archive_meta::{Collection, Tier};

use crate::s3::{ObjectError, ObjectStore};

const GRAPH: &str = "https://graph.microsoft.com/v1.0";
const LOGIN: &str = "https://login.microsoftonline.com";

/// The largest file sent with one request: Graph's simple upload limit of
/// "250 MB", read as the smaller of its two meanings.
pub const MAX_SIMPLE_UPLOAD: usize = 250_000_000;

/// The required variables. All set turns the Graph tier on; none set leaves it
/// off; anything in between is an error.
pub const REQUIRED_VARS: [&str; 4] = [
    "PAPERLESS_GRAPH_TENANT_ID",
    "PAPERLESS_GRAPH_CLIENT_ID",
    "PAPERLESS_GRAPH_CLIENT_SECRET",
    "PAPERLESS_GRAPH_DRIVE_ID",
];

/// One drive, signed in as one app registration.
#[derive(Clone)]
pub struct GraphConfig {
    pub tenant_id: String,
    pub client_id: String,
    client_secret: String,
    pub drive_id: String,
    /// The folder under the drive's root the originals go to.
    pub folder: String,
    /// What kind of drive it is, as placements record it. Which collections
    /// are copied here is chosen per collection within the customer policy
    /// (`crate::cold::collections_for`), not configured.
    pub tier: Tier,
}

impl std::fmt::Debug for GraphConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphConfig")
            .field("tenant_id", &self.tenant_id)
            .field("client_id", &self.client_id)
            .field("client_secret", &"<redacted>")
            .field("drive_id", &self.drive_id)
            .field("folder", &self.folder)
            .field("tier", &self.tier)
            .finish()
    }
}

/// An id Graph or Entra hands out: letters, digits and `-_.!`.
fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 256
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.!".contains(&b))
}

/// A path under the drive root that needs no escaping: segments of letters,
/// digits and `-_.`, none of them `.` or `..`.
pub fn valid_path(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 400
        && s.split('/').all(|seg| {
            !seg.is_empty()
                && seg != "."
                && seg != ".."
                && seg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        })
}

/// Characters `SharePoint` and `OneDrive` refuse in a file or folder name.
const REFUSED_IN_NAMES: &[char] = &['"', '*', ':', '<', '>', '?', '/', '\\', '|'];

/// `SharePoint` keeps this for itself, anywhere in a name.
const RESERVED_IN_NAMES: &str = "_vti_";

/// The longest path under the drive root, in characters.
const MAX_KEY: usize = 400;

/// A path under the drive root whose segments may be names people read (spaces,
/// umlauts, `#`); [`GraphStore::item_url`] escapes them. Refused: what the drive
/// refuses in a name, control characters, a segment that starts or ends with a
/// space or ends with a dot, and `.` and `..`.
pub fn valid_key(s: &str) -> bool {
    !s.is_empty()
        && s.chars().count() <= MAX_KEY
        && s.split('/').all(|seg| {
            !seg.is_empty()
                && seg.trim() == seg
                && !seg.ends_with('.')
                && !seg.to_ascii_lowercase().contains(RESERVED_IN_NAMES)
                && !seg
                    .chars()
                    .any(|c| c.is_control() || REFUSED_IN_NAMES.contains(&c))
        })
}

/// `key` with everything but letters, digits, `-_.~` and `/` percent-encoded.
fn escape_key(key: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(key.len());
    for b in key.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~/".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// The longest document name kept in a file name, in characters.
const MAX_STEM: usize = 100;

/// A file name people recognise and that no other document has: the uploaded
/// name, then the start of the original's hash, then the extension
/// (`Rechnung März 3f2a9c1d04be.pdf`), in at most `room` characters as long as
/// the hash and the extension fit. Characters the drive refuses become `_`.
#[must_use]
pub fn readable_name(filename: Option<&str>, hash: &str, room: usize) -> String {
    let given = filename.unwrap_or_default();
    // Only the last part of a name that came with a path.
    let given = given.rsplit(['/', '\\']).next().unwrap_or_default();
    let (stem, ext) = match given.rsplit_once('.') {
        Some((s, e))
            if !s.is_empty()
                && (1..=8).contains(&e.len())
                && e.bytes().all(|b| b.is_ascii_alphanumeric()) =>
        {
            (s, format!(".{}", e.to_ascii_lowercase()))
        }
        _ => (given, String::new()),
    };
    let short = hash.get(..12).unwrap_or(hash);
    let mut stem: String = stem
        .chars()
        .map(|c| {
            if c.is_control() || REFUSED_IN_NAMES.contains(&c) {
                '_'
            } else {
                c
            }
        })
        .take(MAX_STEM.min(room.saturating_sub(1 + short.len() + ext.len())))
        .collect();
    // `_vti_` becomes `-vti-`; replacing ASCII by ASCII keeps every position.
    while let Some(at) = stem.to_ascii_lowercase().find(RESERVED_IN_NAMES) {
        stem.replace_range(at..=at, "-");
        stem.replace_range(at + 4..at + 5, "-");
    }
    // A leading `~$` is the drive's mark for a temporary file.
    let stem = stem.trim().trim_start_matches(['~', '$']).trim_start();
    if stem.is_empty() {
        format!("{short}{ext}")
    } else {
        format!("{stem} {short}{ext}")
    }
}

fn clean(v: String) -> Option<String> {
    let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
    (!v.is_empty()).then_some(v)
}

impl GraphConfig {
    #[cfg(test)]
    pub fn for_tests(tier: Tier) -> Self {
        GraphConfig {
            tenant_id: "tenant".into(),
            client_id: "client".into(),
            client_secret: "secret".into(),
            drive_id: "b!drive".into(),
            folder: "paperless/originals".into(),
            tier,
        }
    }

    /// The configuration in `PAPERLESS_GRAPH_*`, `None` when none of the
    /// required variables is set.
    ///
    /// # Errors
    /// Some but not all required variables set, or a value that is not valid.
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let vals: Vec<Option<String>> = REQUIRED_VARS
            .iter()
            .map(|k| get(k).and_then(clean))
            .collect();
        if vals.iter().all(Option::is_none) {
            return Ok(None);
        }
        let missing: Vec<&str> = REQUIRED_VARS
            .iter()
            .zip(&vals)
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| *k)
            .collect();
        if !missing.is_empty() {
            return Err(format!("Graph tier: missing {}", missing.join(", ")));
        }
        let [tenant_id, client_id, client_secret, drive_id] =
            <[Option<String>; 4]>::try_from(vals).map_err(|_| "Graph tier: variables")?;
        let (tenant_id, client_id, client_secret, drive_id) = (
            tenant_id.unwrap_or_default(),
            client_id.unwrap_or_default(),
            client_secret.unwrap_or_default(),
            drive_id.unwrap_or_default(),
        );
        for (name, v) in [
            ("PAPERLESS_GRAPH_TENANT_ID", &tenant_id),
            ("PAPERLESS_GRAPH_CLIENT_ID", &client_id),
            ("PAPERLESS_GRAPH_DRIVE_ID", &drive_id),
        ] {
            if !valid_id(v) {
                return Err(format!("Graph tier: {name} is not a valid id"));
            }
        }
        let tier = match get("PAPERLESS_GRAPH_TIER").and_then(clean).as_deref() {
            None | Some("sharepoint") => Tier::SharePoint,
            Some("onedrive") => Tier::OneDrive,
            Some(_) => {
                return Err("Graph tier: PAPERLESS_GRAPH_TIER is sharepoint or onedrive".into())
            }
        };
        let folder = get("PAPERLESS_GRAPH_FOLDER")
            .and_then(clean)
            .unwrap_or_else(|| "paperless/originals".to_string());
        let folder = folder.trim_matches('/').to_string();
        if !valid_path(&folder) {
            return Err(
                "Graph tier: PAPERLESS_GRAPH_FOLDER takes letters, digits, '-', '_', '.' and '/'"
                    .into(),
            );
        }
        // The variable chose the copied collections before the choice moved to
        // the policy and the operators; a deployment still setting it is told
        // so rather than silently copying nothing.
        if get("PAPERLESS_GRAPH_COLLECTIONS").and_then(clean).is_some() {
            return Err(
                "Graph tier: PAPERLESS_GRAPH_COLLECTIONS is gone; name the cold stores \
                 per collection in the customer policy's cold_stores and choose one per \
                 collection (POST /api/v1/collections/:collection/cold)"
                    .into(),
            );
        }
        Ok(Some(GraphConfig {
            tenant_id,
            client_id,
            client_secret,
            drive_id,
            folder,
            tier,
        }))
    }

    /// [`Self::from_vars`] over the process environment.
    ///
    /// # Errors
    /// As [`Self::from_vars`].
    pub fn from_env() -> Result<Option<Self>, String> {
        Self::from_vars(|k| std::env::var(k).ok())
    }

    /// Where an original goes: the path under the drive root,
    /// `<folder>/<collection>/<year-month of upload>/<readable name>`. The month
    /// keeps a folder small enough for the library's views. The customer is not
    /// in the path: a document filed elsewhere later would stay in the wrong
    /// customer's folder.
    #[must_use]
    pub fn original_path(
        &self,
        collection: Collection,
        ingested_ms: i64,
        filename: Option<&str>,
        hash: &str,
    ) -> String {
        let day = crate::retention::day_of(ingested_ms);
        let month = day.get(..7).unwrap_or("0000-00");
        let dir = format!("{}/{}/{month}/", self.folder, collection.as_str());
        // The name gets what the folder leaves of the path.
        let room = MAX_KEY.saturating_sub(dir.chars().count());
        format!("{dir}{}", readable_name(filename, hash, room))
    }
}

// ---- HTTP seam ------------------------------------------------------------------

/// One answer: status, `Location` when there is one, body.
pub struct HttpReply {
    pub status: u16,
    pub location: Option<String>,
    pub body: Vec<u8>,
}

/// The outbound HTTP the client needs; blocking, redirects not followed.
pub trait GraphHttp: Send + Sync {
    /// # Errors
    /// A transport failure, as an [`ObjectError`] class.
    fn send(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<HttpReply, ObjectError>;
}

/// reqwest's blocking client: no redirects (the client follows a download's
/// itself), bounded timeouts.
pub struct ReqwestGraphHttp(reqwest::blocking::Client);

impl ReqwestGraphHttp {
    /// # Errors
    /// `transport_init` when the client cannot be built.
    pub fn new() -> Result<Self, ObjectError> {
        reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120))
            .connect_timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .https_only(true)
            .build()
            .map(Self)
            .map_err(|_| ObjectError::new("transport_init"))
    }
}

impl GraphHttp for ReqwestGraphHttp {
    fn send(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<HttpReply, ObjectError> {
        let method = reqwest::Method::from_bytes(method.as_bytes())
            .map_err(|_| ObjectError::new("method"))?;
        let mut rb = self.0.request(method, url);
        for (k, v) in headers {
            rb = rb.header(*k, *v);
        }
        if !body.is_empty() {
            rb = rb.body(body.to_vec());
        }
        let r = rb.send().map_err(|e| {
            ObjectError::new(if e.is_timeout() {
                "timeout"
            } else if e.is_connect() {
                "unavailable"
            } else {
                "transport"
            })
        })?;
        let status = r.status().as_u16();
        let location = r
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let body = r
            .bytes()
            .map_err(|_| ObjectError::new("transport"))?
            .to_vec();
        Ok(HttpReply {
            status,
            location,
            body,
        })
    }
}

// ---- the store -------------------------------------------------------------------

/// The drive as an [`ObjectStore`]: keys are paths under the drive root
/// ([`GraphConfig::original_path`]).
pub struct GraphStore {
    cfg: GraphConfig,
    http: Box<dyn GraphHttp>,
    /// The access token and when to stop using it.
    token: Mutex<Option<(String, Instant)>>,
}

impl GraphStore {
    pub fn new(cfg: GraphConfig, http: Box<dyn GraphHttp>) -> Self {
        Self {
            cfg,
            http,
            token: Mutex::new(None),
        }
    }

    /// A token from the cache, or a new one (client credentials). Taken a
    /// minute before it expires, so a request never carries a stale one.
    fn token(&self) -> Result<String, ObjectError> {
        let mut held = self
            .token
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((t, until)) = held.as_ref() {
            if Instant::now() < *until {
                return Ok(t.clone());
            }
        }
        let form = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("client_id", &self.cfg.client_id)
            .append_pair("client_secret", &self.cfg.client_secret)
            .append_pair("scope", "https://graph.microsoft.com/.default")
            .append_pair("grant_type", "client_credentials")
            .finish();
        let r = self.http.send(
            "POST",
            &format!("{LOGIN}/{}/oauth2/v2.0/token", self.cfg.tenant_id),
            &[("content-type", "application/x-www-form-urlencoded")],
            form.as_bytes(),
        )?;
        if r.status != 200 {
            return Err(match r.status {
                400 | 401 | 403 => ObjectError::new("forbidden"),
                s => crate::s3::class_of_status(s),
            });
        }
        let v: serde_json::Value =
            serde_json::from_slice(&r.body).map_err(|_| ObjectError::new("token_answer"))?;
        let token = v["access_token"]
            .as_str()
            .filter(|t| !t.is_empty())
            .ok_or_else(|| ObjectError::new("token_answer"))?
            .to_string();
        let lifetime = v["expires_in"].as_u64().unwrap_or(0).saturating_sub(60);
        *held = Some((
            token.clone(),
            Instant::now() + Duration::from_secs(lifetime),
        ));
        Ok(token)
    }

    fn forget_token(&self) {
        *self
            .token
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// One authorized request; a 401 drops the token and tries once more.
    fn call(
        &self,
        method: &str,
        url: &str,
        content_type: Option<&str>,
        body: &[u8],
    ) -> Result<HttpReply, ObjectError> {
        for attempt in 0..2 {
            let bearer = format!("Bearer {}", self.token()?);
            let mut headers = vec![("authorization", bearer.as_str())];
            if let Some(ct) = content_type {
                headers.push(("content-type", ct));
            }
            let r = self.http.send(method, url, &headers, body)?;
            if r.status == 401 && attempt == 0 {
                self.forget_token();
                continue;
            }
            return Ok(r);
        }
        Err(ObjectError::new("forbidden"))
    }

    fn item_url(&self, key: &str) -> Result<String, ObjectError> {
        if !valid_key(key) {
            return Err(ObjectError::new("bad_key"));
        }
        Ok(format!(
            "{GRAPH}/drives/{}/root:/{}",
            self.cfg.drive_id,
            escape_key(key)
        ))
    }
}

fn ok_or_class(r: &HttpReply) -> Result<(), ObjectError> {
    if (200..300).contains(&r.status) {
        Ok(())
    } else {
        Err(crate::s3::class_of_status(r.status))
    }
}

impl ObjectStore for GraphStore {
    fn get(&self, key: &str) -> Result<Vec<u8>, ObjectError> {
        let r = self.call(
            "GET",
            &format!("{}:/content", self.item_url(key)?),
            None,
            &[],
        )?;
        match r.status {
            200 => Ok(r.body),
            // The bytes are at a pre-authenticated address: no token goes there.
            301 | 302 | 303 | 307 | 308 => {
                let to = r
                    .location
                    .filter(|l| l.starts_with("https://"))
                    .ok_or_else(|| ObjectError::new("redirect"))?;
                let d = self.http.send("GET", &to, &[], &[])?;
                ok_or_class(&d)?;
                Ok(d.body)
            }
            s => Err(crate::s3::class_of_status(s)),
        }
    }

    fn put(&self, key: &str, body: &[u8], content_type: &str) -> Result<(), ObjectError> {
        if body.len() > MAX_SIMPLE_UPLOAD {
            return Err(ObjectError::new("too_large"));
        }
        let r = self.call(
            "PUT",
            &format!("{}:/content", self.item_url(key)?),
            Some(content_type),
            body,
        )?;
        ok_or_class(&r)
    }

    fn delete(&self, key: &str) -> Result<(), ObjectError> {
        let r = self.call("DELETE", &self.item_url(key)?, None, &[])?;
        if r.status == 404 {
            return Ok(());
        }
        ok_or_class(&r)
    }

    fn list(&self, prefix: &str) -> Result<Vec<String>, ObjectError> {
        let folder = &self.cfg.folder;
        let mut url = format!(
            "{GRAPH}/drives/{}/root:/{folder}:/children?$select=name&$top=999",
            self.cfg.drive_id
        );
        let mut out = Vec::new();
        loop {
            let r = self.call("GET", &url, None, &[])?;
            if r.status == 404 {
                return Ok(out);
            }
            ok_or_class(&r)?;
            let v: serde_json::Value =
                serde_json::from_slice(&r.body).map_err(|_| ObjectError::new("list_answer"))?;
            for item in v["value"].as_array().into_iter().flatten() {
                if let Some(name) = item["name"].as_str() {
                    let key = format!("{folder}/{name}");
                    if key.starts_with(prefix) {
                        out.push(key);
                    }
                }
            }
            // Only a next page on Graph itself is followed: the token goes along.
            match v["@odata.nextLink"].as_str() {
                Some(next) if next.starts_with(GRAPH) => url = next.to_string(),
                _ => return Ok(out),
            }
        }
    }
}

#[cfg(test)]
pub mod fake {
    use std::sync::Mutex;

    use super::{GraphHttp, HttpReply};
    use crate::s3::ObjectError;

    /// One request as the fake saw it.
    #[derive(Debug, Clone)]
    pub struct Seen {
        pub method: String,
        pub url: String,
        pub authorization: Option<String>,
        pub body: Vec<u8>,
    }

    /// A canned answer: method, URL prefix, status, `Location`, body.
    pub type Answer = (String, String, u16, Option<String>, Vec<u8>);

    /// Answers by the longest matching URL prefix (method too); a token
    /// request gets a token unless `deny_token` is set.
    #[derive(Default)]
    pub struct FakeGraph {
        pub seen: Mutex<Vec<Seen>>,
        pub answers: Mutex<Vec<Answer>>,
        pub tokens_issued: Mutex<u32>,
    }

    impl FakeGraph {
        pub fn answer(
            &self,
            method: &str,
            url_prefix: &str,
            status: u16,
            location: Option<&str>,
            body: &[u8],
        ) {
            self.answers.lock().expect("lock").push((
                method.into(),
                url_prefix.into(),
                status,
                location.map(str::to_string),
                body.to_vec(),
            ));
        }
    }

    impl GraphHttp for FakeGraph {
        fn send(
            &self,
            method: &str,
            url: &str,
            headers: &[(&str, &str)],
            body: &[u8],
        ) -> Result<HttpReply, ObjectError> {
            let authorization = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                .map(|(_, v)| (*v).to_string());
            self.seen.lock().expect("lock").push(Seen {
                method: method.into(),
                url: url.into(),
                authorization,
                body: body.to_vec(),
            });
            if url.contains("/oauth2/v2.0/token") {
                let mut n = self.tokens_issued.lock().expect("lock");
                *n += 1;
                let body = format!(r#"{{"access_token":"t{n}","expires_in":3600}}"#);
                return Ok(HttpReply {
                    status: 200,
                    location: None,
                    body: body.into_bytes(),
                });
            }
            let answers = self.answers.lock().expect("lock");
            let hit = answers
                .iter()
                .filter(|(m, p, ..)| m == method && url.starts_with(p.as_str()))
                .max_by_key(|(_, p, ..)| p.len());
            Ok(match hit {
                Some((_, _, status, location, body)) => HttpReply {
                    status: *status,
                    location: location.clone(),
                    body: body.clone(),
                },
                None => HttpReply {
                    status: 404,
                    location: None,
                    body: Vec::new(),
                },
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use super::fake::FakeGraph;
    use super::*;

    fn store(fake: &Arc<FakeGraph>) -> GraphStore {
        struct Shared(Arc<FakeGraph>);
        impl GraphHttp for Shared {
            fn send(
                &self,
                m: &str,
                u: &str,
                h: &[(&str, &str)],
                b: &[u8],
            ) -> Result<HttpReply, ObjectError> {
                self.0.send(m, u, h, b)
            }
        }
        GraphStore::new(
            GraphConfig::for_tests(Tier::SharePoint),
            Box::new(Shared(fake.clone())),
        )
    }

    const ITEM: &str =
        "https://graph.microsoft.com/v1.0/drives/b!drive/root:/paperless/originals/abc";

    /// All four required variables turn it on, none leaves it off, some is an
    /// error; the secret never shows in `Debug`; tier and folder are read and
    /// checked; the retired collections variable is refused, not ignored.
    /// Disable: treat a partial set as off.
    #[test]
    fn the_configuration_is_all_or_nothing_and_checked() {
        let vars = |pairs: &[(&str, &str)]| {
            let m: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |k: &str| m.get(k).cloned()
        };
        assert!(GraphConfig::from_vars(vars(&[])).expect("off").is_none());
        let some = GraphConfig::from_vars(vars(&[("PAPERLESS_GRAPH_TENANT_ID", "t")]));
        assert!(some
            .expect_err("partial")
            .contains("PAPERLESS_GRAPH_CLIENT_SECRET"));
        let all = [
            ("PAPERLESS_GRAPH_TENANT_ID", "tenant-1"),
            ("PAPERLESS_GRAPH_CLIENT_ID", "client-1"),
            ("PAPERLESS_GRAPH_CLIENT_SECRET", "s3cr3t-value"),
            ("PAPERLESS_GRAPH_DRIVE_ID", "b!AbC_d-1"),
            ("PAPERLESS_GRAPH_TIER", "onedrive"),
        ];
        let cfg = GraphConfig::from_vars(vars(&all)).expect("ok").expect("on");
        assert_eq!(cfg.tier, Tier::OneDrive);
        assert_eq!(cfg.folder, "paperless/originals");
        assert!(!format!("{cfg:?}").contains("s3cr3t-value"));
        for (k, bad) in [
            ("PAPERLESS_GRAPH_TIER", "dropbox"),
            ("PAPERLESS_GRAPH_COLLECTIONS", "contract"),
            ("PAPERLESS_GRAPH_FOLDER", "a/../b"),
            ("PAPERLESS_GRAPH_DRIVE_ID", "b!/x"),
        ] {
            let mut v = all.to_vec();
            v.retain(|(n, _)| *n != k);
            v.push((k, bad));
            assert!(GraphConfig::from_vars(vars(&v)).is_err(), "{k}={bad}");
        }
    }

    /// One token serves many requests; a 401 gets a new token and one retry.
    /// Disable: drop the token cache, or the 401 retry.
    #[test]
    fn a_token_is_reused_and_renewed_after_a_401() {
        let fake = Arc::new(FakeGraph::default());
        fake.answer("PUT", ITEM, 201, None, b"{}");
        let s = store(&fake);
        s.put(
            "paperless/originals/abc",
            b"one",
            "application/octet-stream",
        )
        .expect("put");
        s.put(
            "paperless/originals/abc",
            b"two",
            "application/octet-stream",
        )
        .expect("put");
        assert_eq!(*fake.tokens_issued.lock().expect("lock"), 1);
        let puts: Vec<_> = fake
            .seen
            .lock()
            .expect("lock")
            .iter()
            .filter(|r| r.method == "PUT")
            .cloned()
            .collect();
        assert_eq!(puts[0].url, format!("{ITEM}:/content"));
        assert_eq!(puts[0].authorization.as_deref(), Some("Bearer t1"));
        assert_eq!(puts[1].body, b"two");

        fake.answer("DELETE", ITEM, 401, None, b"");
        assert!(
            s.delete("paperless/originals/abc").is_err(),
            "still 401 after one retry"
        );
        assert_eq!(
            *fake.tokens_issued.lock().expect("lock"),
            2,
            "a new token after the 401"
        );
    }

    /// A download follows Graph's redirect to an https address without the
    /// token; a redirect anywhere else is refused.
    /// Disable: send the token along, or follow an http redirect.
    #[test]
    fn a_download_follows_the_redirect_without_the_token() {
        let fake = Arc::new(FakeGraph::default());
        fake.answer(
            "GET",
            ITEM,
            302,
            Some("https://files.example/presigned?x=1"),
            b"",
        );
        fake.answer(
            "GET",
            "https://files.example/presigned",
            200,
            None,
            b"the bytes",
        );
        let s = store(&fake);
        assert_eq!(s.get("paperless/originals/abc").expect("get"), b"the bytes");
        let seen = fake.seen.lock().expect("lock").clone();
        let follow = seen
            .iter()
            .find(|r| r.url.starts_with("https://files.example"))
            .expect("followed");
        assert_eq!(follow.authorization, None);

        let fake = Arc::new(FakeGraph::default());
        fake.answer(
            "GET",
            ITEM,
            302,
            Some("http://files.example/presigned"),
            b"",
        );
        let s = store(&fake);
        assert!(s.get("paperless/originals/abc").is_err());
        assert!(!fake
            .seen
            .lock()
            .expect("lock")
            .iter()
            .any(|r| r.url.starts_with("http://")));
    }

    /// A document keeps its name on the drive, with the start of its hash so two
    /// documents of one name never meet; what the drive refuses becomes `_`, and
    /// the result is always a valid key.
    /// Disable: drop the hash, the `_` replacement, or the `~$` rule.
    #[test]
    fn a_copy_keeps_its_name_and_never_meets_another() {
        let h = "3f2a9c1d04be77";
        for (given, want) in [
            (Some("Rechnung März.PDF"), "Rechnung März 3f2a9c1d04be.pdf"),
            (Some("a:b*c?.pdf"), "a_b_c_ 3f2a9c1d04be.pdf"),
            (Some("C:\\scans\\x.png"), "x 3f2a9c1d04be.png"),
            (Some("~$offen.docx"), "offen 3f2a9c1d04be.docx"),
            (
                Some("scan_vti_backup:VTI:.pdf"),
                "scan-vti-backup-VTI- 3f2a9c1d04be.pdf",
            ),
            (Some("Vertrag Nr. 5"), "Vertrag Nr. 5 3f2a9c1d04be"),
            (Some(".."), ".. 3f2a9c1d04be"),
            (Some(""), "3f2a9c1d04be"),
            (None, "3f2a9c1d04be"),
        ] {
            let got = readable_name(given, h, 400);
            assert_eq!(got, want, "{given:?}");
            assert!(valid_key(&got), "{got:?}");
        }
        assert_ne!(
            readable_name(Some("scan.pdf"), "aaaaaaaaaaaa1", 400),
            readable_name(Some("scan.pdf"), "bbbbbbbbbbbb1", 400)
        );
        let long = "ü".repeat(500);
        let path = GraphConfig::for_tests(Tier::SharePoint).original_path(
            Collection::Archive,
            1_798_657_611_000,
            Some(&long),
            h,
        );
        assert!(path.starts_with("paperless/originals/archive/2026-12/ü"));
        assert!(valid_key(&path));

        // The longest folder the hash-only paths allowed still leaves room for
        // the hash and the extension; the name gives way.
        let mut cfg = GraphConfig::for_tests(Tier::SharePoint);
        cfg.folder = "f".repeat(335);
        let path = cfg.original_path(
            Collection::Contract,
            1_798_657_611_000,
            Some(&format!("{long}.numbers1")),
            &"a".repeat(64),
        );
        assert!(valid_key(&path), "{} characters", path.chars().count());
        assert!(path.ends_with("ü aaaaaaaaaaaa.numbers1"), "{path}");
    }

    /// A readable name is escaped in the address, so `#`, `%` or a space never
    /// changes which file is meant.
    /// Disable: put the key into the address as it is.
    #[test]
    fn a_readable_name_is_escaped_in_the_address() {
        let fake = Arc::new(FakeGraph::default());
        let at =
            "https://graph.microsoft.com/v1.0/drives/b!drive/root:/p/M%C3%A4rz%20%231%20100%25.pdf";
        fake.answer("PUT", at, 201, None, b"{}");
        store(&fake)
            .put("p/März #1 100%.pdf", b"x", "application/pdf")
            .expect("put");
        let seen = fake.seen.lock().expect("lock");
        assert_eq!(seen.last().expect("sent").url, format!("{at}:/content"));
    }

    /// A key that would climb out of the drive root, or that the drive refuses
    /// as a name, is refused before any request.
    /// Disable: drop the `valid_key` check in `item_url`.
    #[test]
    fn a_key_outside_the_plain_path_shape_is_refused_unsent() {
        let fake = Arc::new(FakeGraph::default());
        let s = store(&fake);
        for bad in [
            "a_vti_b",
            "../secret",
            "a /b",
            "a/../b",
            "a?x=1",
            "a:/content",
            "a//b",
            "",
        ] {
            assert!(s.get(bad).is_err(), "{bad:?}");
        }
        assert!(fake.seen.lock().expect("lock").is_empty());
    }
}
