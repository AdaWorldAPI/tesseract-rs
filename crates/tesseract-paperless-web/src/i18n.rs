//! The interface language: German by default, English on request.
//!
//! The viewer's choice is the `lang` cookie (`de` or `en`), set by
//! `GET /lang?set=de|en&back=<path>` (the switch in the top bar). [`negotiate`]
//! reads it once per request and puts it in scope; a template asks for its text
//! with `self.t("English text")`, and [`t`] answers in the request's language.
//! English is the key, so a text without a German entry shows in English rather
//! than as a blank (the test `every_template_text_has_a_german_entry` keeps that
//! from happening unnoticed).
//!
//! The interface language is a presentation choice only: it never changes what a
//! caller may see, and it is independent of the OCR language of a document.

use axum::extract::{Query, Request};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::middleware::Next;
use axum::response::{IntoResponse, Redirect, Response};
use serde::Deserialize;

/// The interface language.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Lang {
    /// German, the default.
    #[default]
    De,
    /// English.
    En,
}

impl Lang {
    /// The `lang` attribute and cookie value.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Lang::De => "de",
            Lang::En => "en",
        }
    }

    /// From a cookie or query value; anything but `en` is German.
    #[must_use]
    pub fn parse(v: &str) -> Self {
        if v.trim() == "en" {
            Lang::En
        } else {
            Lang::De
        }
    }
}

tokio::task_local! {
    static LANG: Lang;
}

/// The current request's interface language; German outside a request.
#[must_use]
pub fn current() -> Lang {
    LANG.try_with(|l| *l).unwrap_or_default()
}

/// The cookie that remembers the choice.
pub const COOKIE: &str = "lang";

/// The language a request's cookie asks for.
#[must_use]
pub fn from_headers(headers: &HeaderMap) -> Lang {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|kv| kv.trim().split_once('='))
        .find(|(k, _)| *k == COOKIE)
        .map(|(_, v)| Lang::parse(v))
        .unwrap_or_default()
}

/// Middleware: put the request's interface language in scope.
pub async fn negotiate(req: Request, next: Next) -> Response {
    let lang = from_headers(req.headers());
    let mut resp = LANG.scope(lang, next.run(req)).await;
    resp.headers_mut()
        .append(header::VARY, HeaderValue::from_static("Cookie"));
    resp
}

/// `GET /lang?set=de|en&back=/path`.
#[derive(Deserialize)]
pub struct Switch {
    set: Option<String>,
    back: Option<String>,
}

/// Remember the language and go back: to `back`, else to the page the switch was
/// clicked on (`Referer`). Only a path on this site is followed, so the switch is
/// no open redirect.
pub async fn switch(headers: HeaderMap, Query(q): Query<Switch>) -> Response {
    let lang = Lang::parse(q.set.as_deref().unwrap_or(""));
    let local = |b: &str| b.starts_with('/') && !b.starts_with("//") && !b.contains('\\');
    let from_referer = headers
        .get(header::REFERER)
        .and_then(|v| v.to_str().ok())
        .and_then(|r| {
            let rest = r.split_once("://")?.1;
            let host = headers.get(header::HOST)?.to_str().ok()?;
            rest.strip_prefix(host).map(str::to_string)
        })
        .filter(|p| local(p) && !p.starts_with("/lang"));
    let back = q
        .back
        .filter(|b| local(b))
        .or(from_referer)
        .unwrap_or_else(|| "/dashboard".to_string());
    let mut r = Redirect::to(&back).into_response();
    if let Ok(v) = HeaderValue::from_str(&format!(
        "{COOKIE}={}; Path=/; Max-Age=31536000; SameSite=Lax",
        lang.code()
    )) {
        r.headers_mut().insert(header::SET_COOKIE, v);
    }
    r
}

/// `en` in the request's language.
#[must_use]
pub fn t(en: &'static str) -> &'static str {
    match current() {
        Lang::En => en,
        Lang::De => de(en).unwrap_or(en),
    }
}

/// The German text for an English key.
#[must_use]
pub fn de(en: &str) -> Option<&'static str> {
    Some(match en {
        // shell
        "Desktop" => "Desktop",
        "Background" => "Hintergrund",
        "Sign out" => "Abmelden",
        "Main" => "Hauptmenü",
        "Main (compact)" => "Hauptmenü (kompakt)",
        "Dashboard" => "Übersicht",
        "Inbox" => "Eingang",
        "Documents" => "Dokumente",
        "Correspondents" => "Korrespondenten",
        "Tags" => "Schlagwörter",
        "Document types" => "Dokumenttypen",
        "Upload" => "Hochladen",
        "Quick actions" => "Schnellzugriff",
        "Language" => "Sprache",
        "Pure-Rust OCR (no libtesseract/leptonica at runtime)" => {
            "Texterkennung in reinem Rust (ohne libtesseract/leptonica zur Laufzeit)"
        }
        "archive" => "Archiv",
        "powered by tesseract-rs" => "mit tesseract-rs",
        // upload
        "document archive" => "Dokumentenarchiv",
        "Upload a document image" => "Dokumentbild hochladen",
        "OR" => "ODER",
        "Fetch an image URL" => "Bild von einer Adresse laden",
        "Private, loopback, and link-local addresses are refused (SSRF guard); 10 MB / 10 s cap." => {
            "Private, Loopback- und Link-Local-Adressen werden abgelehnt (SSRF-Schutz); höchstens 10 MB in 10 s."
        }
        "Document language" => "Dokumentsprache",
        "German" => "Deutsch",
        "English" => "Englisch",
        "Customer" => "Kunde",
        "No customer has been assigned to your account, so you cannot file documents yet." => {
            "Ihrem Konto ist noch kein Kunde zugeordnet, deshalb können Sie noch keine Dokumente ablegen."
        }
        "optional, e.g. K01" => "optional, z. B. K01",
        "Ingest document" => "Dokument erfassen",
        "A document already in the archive (byte-identical content) is recognized as a duplicate and skipped — no repeat OCR spend, and you land straight on the existing record." => {
            "Ein Dokument, das schon im Archiv liegt (byte-gleicher Inhalt), wird als Duplikat erkannt und übersprungen: keine erneute Texterkennung, Sie landen direkt beim vorhandenen Eintrag."
        }
        // list
        "Documents not yet marked reviewed, newest first. Open one, file it, and mark it reviewed to take it off this list." => {
            "Noch nicht geprüfte Dokumente, die neuesten zuerst. Öffnen, ablegen und als geprüft markieren nimmt es von dieser Liste."
        }
        "Search" => "Suchen",
        "Search recognized text…" => "Erkannten Text durchsuchen …",
        "document" => "Dokument",
        "documents" => "Dokumente",
        "matching" => "zu",
        "to review" => "zu prüfen",
        "Nothing to review." => "Nichts zu prüfen.",
        "No documents yet." => "Noch keine Dokumente.",
        "Ingest one" => "Eines erfassen",
        "page" => "Seite",
        "pages" => "Seiten",
        "confidence" => "Konfidenz",
        "unreadable" => "unlesbar",
        "Recognition" => "Texterkennung",
        "read by an older version" => "mit älterer Version gelesen",
        "An older version read this text. A new reading may be better." => {
            "Diesen Text hat eine ältere Version gelesen. Eine neue Lesung kann besser sein."
        }
        "Inbox pages" => "Seiten des Eingangs",
        "Newer" => "Neuere",
        "Older" => "Ältere",
        "Page" => "Seite",
        "Pages" => "Seiten",
        "Previous" => "Zurück",
        "Next" => "Weiter",
        "any" => "beliebig",
        "Add tag" => "Schlagwort hinzufügen",
        "Remove tag" => "Schlagwort entfernen",
        "Added from" => "Erfasst ab",
        "Added to" => "Erfasst bis",
        "Sort" => "Sortierung",
        "Best match" => "Beste Treffer",
        "Newest first" => "Neueste zuerst",
        "Oldest first" => "Älteste zuerst",
        "Title A–Z" => "Titel A–Z",
        "Title Z–A" => "Titel Z–A",
        "Most pages" => "Meiste Seiten",
        "Lowest confidence" => "Niedrigste Konfidenz",
        "Filter" => "Filtern",
        "Reset filters" => "Filter zurücksetzen",
        "No documents match these filters." => "Keine Dokumente passen zu diesen Filtern.",
        "Preview" => "Vorschau",
        "Select a document to preview it." => "Wählen Sie ein Dokument für die Vorschau.",
        "Open document" => "Dokument öffnen",
        "Tasks" => "Aufgaben",
        "This page refreshes while the upload is processed and opens the document when it is done." => {
            "Diese Seite aktualisiert sich, solange der Upload verarbeitet wird, und öffnet das Dokument, sobald es fertig ist."
        }
        "No uploads yet." => "Noch keine Uploads.",
        "Dismiss finished tasks" => "Erledigte Aufgaben entfernen",
        "Started" => "Gestartet",
        "Processing…" => "Wird verarbeitet …",
        "Archived" => "Archiviert",
        "Already in the archive" => "Bereits im Archiv",
        "Failed" => "Fehlgeschlagen",
        "Dismiss" => "Entfernen",
        "Selected documents" => "Ausgewählte Dokumente",
        "Remove" => "Entfernen",
        "Correspondent, document type or tag" => "Korrespondent, Dokumenttyp oder Schlagwort",
        "Apply to selected" => "Auf Auswahl anwenden",
        "Select" => "Auswählen",
        // dashboard
        "All in the inbox" => "Alle im Eingang",
        "Upload a document" => "Dokument hochladen",
        "Copy to" => "Kopie in",
        "On." => "Eingeschaltet.",
        "documents are on the drive, in the folder" => "Dokumente liegen dort im Ordner",
        "could not be copied; the archive tries again every 15 minutes." => {
            "ließen sich nicht kopieren; das Archiv versucht es alle 15 Minuten erneut."
        }
        "Last checked:" => "Zuletzt geprüft:",
        "Off. When it is on, every original is copied to the folder" => {
            "Ausgeschaltet. Eingeschaltet wird jedes Original kopiert, in den Ordner"
        }
        "Everyone with access to that folder can then open the documents." => {
            "Wer Zugriff auf diesen Ordner hat, kann die Dokumente dann öffnen."
        }
        "Deleting a document here, or turning this off, leaves its copy on the drive." => {
            "Beim Löschen eines Dokuments oder beim Ausschalten bleibt die Kopie dort erhalten."
        }
        "It could not be read whether the copy is on." => {
            "Ob die Kopie eingeschaltet ist, ließ sich nicht lesen."
        }
        "Turn on" => "Einschalten",
        "Turn off" => "Ausschalten",
        // document
        "All documents" => "Alle Dokumente",
        "ingested" => "erfasst",
        "Download original" => "Original herunterladen",
        "Preview of the original" => "Vorschau des Originals",
        "This PDF has no page image to preview." => {
            "Dieses PDF hat kein Seitenbild, das als Vorschau gezeigt werden kann."
        }
        "Open archive PDF" => "Archiv-PDF öffnen",
        "Download archive PDF" => "Archiv-PDF herunterladen",
        "The original is not available: this document was stored before originals were kept. Upload the same file again to attach it." => {
            "Das Original fehlt: Dieses Dokument wurde gespeichert, bevor Originale aufbewahrt wurden. Laden Sie dieselbe Datei erneut hoch, um es anzuhängen."
        }
        "Metadata" => "Metadaten",
        "Details" => "Details",
        "Title" => "Titel",
        "Created" => "Erstellt am",
        "Archive serial number" => "Archivnummer (ASN)",
        "Next free" => "Nächste freie",
        "Save details" => "Details speichern",
        "Notes" => "Notizen",
        "Previous and next document" => "Vorheriges und nächstes Dokument",
        "Newer document" => "Neueres Dokument",
        "Previous document" => "Vorheriges Dokument",
        "Next document" => "Nächstes Dokument",
        "Back to the list" => "Zurück zur Liste",
        "Days after which documents in the trash are deleted for good:" => "Tage, nach denen Dokumente im Papierkorb endgültig gelöscht werden:",
        "Documents stay in the trash until they are deleted by hand." => "Dokumente bleiben im Papierkorb, bis sie von Hand gelöscht werden.",
        "deleted for good on" => "endgültig gelöscht am",
        "More like this" => "Ähnliche Dokumente",
        "Documents like" => "Dokumente ähnlich wie",
        "most similar first." => "die ähnlichsten zuerst.",
        "Show all documents" => "Alle Dokumente zeigen",
        "No similar documents." => "Keine ähnlichen Dokumente.",
        "Older document" => "Älteres Dokument",
        "No notes yet." => "Noch keine Notizen.",
        "Delete note" => "Notiz löschen",
        "New note" => "Neue Notiz",
        "Add note" => "Notiz hinzufügen",
        "History" => "Verlauf",
        "Nothing recorded yet." => "Noch nichts aufgezeichnet.",
        "Document added" => "Dokument hinzugefügt",
        "Details changed" => "Details geändert",
        "Assigned" => "Zugewiesen",
        "Removed" => "Entfernt",
        "Suggestion accepted" => "Vorschlag übernommen",
        "Marked reviewed" => "Als geprüft markiert",
        "Marked unreviewed" => "Als ungeprüft markiert",
        "Customer changed" => "Kunde geändert",
        "Note added" => "Notiz hinzugefügt",
        "Note deleted" => "Notiz gelöscht",
        "Read again" => "Neu gelesen",
        "Restored from the trash" => "Aus dem Papierkorb wiederhergestellt",
        "Share links" => "Freigabelinks",
        "No share links yet." => "Noch keine Freigabelinks.",
        "You have no share links." => "Sie haben keine Freigabelinks.",
        "Delete link" => "Link löschen",
        "Delete this share link?" => "Diesen Freigabelink löschen?",
        "Create share link" => "Freigabelink erstellen",
        "File" => "Datei",
        "Expires" => "Läuft ab",
        "expired" => "abgelaufen",
        "in 1 day" => "in 1 Tag",
        "in 7 days" => "in 7 Tagen",
        "in 30 days" => "in 30 Tagen",
        "in 1 year" => "in 1 Jahr",
        "never" => "nie",
        "Original file" => "Originaldatei",
        "Archived PDF" => "Archiv-PDF",
        "not filed under a customer" => "keinem Kunden zugeordnet",
        "Customer code" => "Kundencode",
        "e.g. K01, empty to clear" => "z. B. K01, leer zum Entfernen",
        "Set customer" => "Kunde setzen",
        "Reviewed" => "Geprüft",
        "Mark unreviewed" => "Als ungeprüft markieren",
        "Not reviewed" => "Nicht geprüft",
        "Mark reviewed" => "Als geprüft markieren",
        "Mark reviewed, next" => "Als geprüft markieren, weiter",
        "None assigned." => "Nichts zugeordnet.",
        "Unassign" => "Entfernen",
        "No definitions yet" => "Noch keine Definitionen",
        "create one" => "eine anlegen",
        "Assign" => "Zuordnen",
        "Suggestions" => "Vorschläge",
        "expected" => "erwartet",
        "evidence" => "Belege",
        "Open" => "Offen",
        "Associated" => "Assoziiert",
        "Related" => "Bestätigt assoziiert",
        "Supports" => "Gestützt",
        "Causal candidate" => "Kausalkandidat",
        "Causes" => "Ursächlich",
        "Invalid" => "Ungültig",
        "Accept" => "Übernehmen",
        "because" => "weil",
        "Ignoring a suggestion stores nothing." => "Einen Vorschlag zu übergehen, speichert nichts.",
        "Harvested fields" => "Erkannte Felder",
        "Recognized text" => "Erkannter Text",
        "Regions" => "Bereiche",
        "used elsewhere in this document" => "kommt im Dokument sonst vor",
        "from the word list" => "aus der Wortliste",
        "Corrected words" => "Korrigierte Wörter",
        "Hard to read in the fold of the book. The rest of the document makes these words all but certain, so the text above uses them. On the left is what was read; an ending may still be missing." => "Im Buchfalz schwer lesbar. Der übrige Text macht diese Wörter so gut wie sicher, deshalb stehen sie oben im Text. Links steht, was gelesen wurde; eine Endung kann noch fehlen.",
        "Suggested words" => "Vorgeschlagene Wörter",
        "Hard to read in the fold of the book. The text above shows what was read; these are guesses, not changes." => "Im Buchfalz schwer lesbar. Der Text oben zeigt, was gelesen wurde; dies sind Vermutungen, keine Änderungen.",
        "Extracted facts" => "Extrahierte Aussagen",
        "Subject" => "Subjekt",
        "Predicate" => "Prädikat",
        "Object" => "Objekt",
        "Sentence" => "Satz",
        "Delete this document from the archive?" => "Dieses Dokument aus dem Archiv löschen?",
        "Delete document" => "Dokument löschen",
        // trash
        "Trash" => "Papierkorb",
        "Read the text again" => "Text neu lesen",
        "Replaces the recognized text with a new reading of the original. Title, dates, tags and notes stay." => "Ersetzt den erkannten Text durch eine neue Lesung des Originals. Titel, Daten, Tags und Notizen bleiben.",
        "Move to trash" => "In den Papierkorb",
        "Move this document to the trash?" => "Dieses Dokument in den Papierkorb legen?",
        "Restore" => "Wiederherstellen",
        "Delete permanently" => "Endgültig löschen",
        "Delete this document permanently?" => "Dieses Dokument endgültig löschen?",
        "Empty trash" => "Papierkorb leeren",
        "Delete every document in the trash permanently?" => "Alle Dokumente im Papierkorb endgültig löschen?",
        "The trash is empty." => "Der Papierkorb ist leer.",
        "Moved to the trash" => "In den Papierkorb gelegt",
        "by" => "von",
        // saved views
        "Saved views" => "Gespeicherte Ansichten",
        "No saved views yet." => "Noch keine gespeicherten Ansichten.",
        "A saved view keeps a search and its filters. Save one from the document list." => {
            "Eine gespeicherte Ansicht hält eine Suche und ihre Filter fest. Speichern Sie eine in der Dokumentliste."
        }
        "Show on dashboard" => "Auf der Übersicht zeigen",
        "Show in menu" => "Im Menü zeigen",
        "Save" => "Speichern",
        "Show all" => "Alle zeigen",
        "No documents in this view." => "Keine Dokumente in dieser Ansicht.",
        "Delete view" => "Ansicht löschen",
        "Save view" => "Ansicht speichern",
        "View name" => "Name der Ansicht",
        "Saves the current search and filters under a name." => {
            "Speichert die aktuelle Suche samt Filtern unter einem Namen."
        }
        // definitions
        "Correspondents, document types and tags in one place. Each also has its own page in the menu." => {
            "Korrespondenten, Dokumenttypen und Schlagwörter an einem Ort. Jede Art hat auch eine eigene Seite im Menü."
        }
        "All definitions" => "Alle Definitionen",
        "AUTO model" => "AUTO-Modell",
        "Re-mine now" => "Jetzt neu lernen",
        "A new definition is AUTO: it is suggested from reviewed documents, never assigned without a person accepting it." => {
            "Eine neue Definition ist AUTO: Sie wird aus geprüften Dokumenten vorgeschlagen und nie ohne Zustimmung eines Menschen zugeordnet."
        }
        "None yet." => "Noch keine.",
        "retired" => "stillgelegt",
        "pattern" => "Muster",
        "case-insensitive" => "Groß-/Kleinschreibung egal",
        "yes" => "ja",
        "no" => "nein",
        "Name" => "Name",
        "Rename" => "Umbenennen",
        "Matching algorithm" => "Zuordnungsverfahren",
        "Pattern" => "Muster",
        "ignore case" => "Groß-/Kleinschreibung ignorieren",
        "Save rule" => "Regel speichern",
        "Retire this definition? Its id is never reused." => {
            "Diese Definition stilllegen? Ihre Kennung wird nie wiederverwendet."
        }
        "Retire" => "Stilllegen",
        "New name" => "Neuer Name",
        "Create" => "Anlegen",
        "Correspondent" => "Korrespondent",
        "Document type" => "Dokumenttyp",
        "Tag" => "Schlagwort",
        // desktop
        "Classic view" => "Klassische Ansicht",
        "Folders" => "Ordner",
        "This folder is empty." => "Dieser Ordner ist leer.",
        "Showing" => "Angezeigt",
        "of" => "von",
        "Use the document search for the rest." => "Den Rest finden Sie über die Dokumentsuche.",
        "Archive" => "Archiv",
        // storage paths and custom fields
        "Storage paths and fields" => "Speicherpfade und Felder",
        "Storage paths" => "Speicherpfade",
        "Storage path" => "Speicherpfad",
        "A storage path is a template for where a document is filed. Placeholders:" => {
            "Ein Speicherpfad ist eine Vorlage dafür, wo ein Dokument abgelegt wird. Platzhalter:"
        }
        "Template" => "Vorlage",
        "New storage path" => "Neuer Speicherpfad",
        "Custom fields" => "Eigene Felder",
        "New custom field" => "Neues eigenes Feld",
        "Type" => "Typ",
        "No storage paths yet" => "Noch keine Speicherpfade",
        "No custom fields yet" => "Noch keine eigenen Felder",
        "none" => "keiner",
        "Set storage path" => "Speicherpfad setzen",
        "Filed as" => "Abgelegt als",
        "Save fields" => "Felder speichern",
        "integer" => "Ganzzahl",
        "monetary" => "Geldbetrag",
        "date" => "Datum",
        "boolean" => "Ja/Nein",
        "url" => "URL",
        // labels the code passes to templates (`DYNAMIC` lists them)
        "header" => "Kopfzeile",
        "footer" => "Fußzeile",
        "main" => "Hauptteil",
        "nav" => "Navigation",
        "table" => "Tabelle",
        "figure" => "Abbildung",
        "text" => "Text",
        "None" => "Keine",
        "Any" => "Eines der Wörter",
        "All" => "Alle Wörter",
        "Literal" => "Wörtlich",
        "Regex" => "Regulärer Ausdruck",
        "Fuzzy" => "Unscharf",
        "Auto" => "Auto",
        "Unknown" => "Unbekannt",
        "Workflows" => "Abläufe",
        "A workflow runs when a document is added. It acts when all of its filters match; a workflow without filters acts on every document." => {
            "Ein Ablauf läuft, wenn ein Dokument hinzugefügt wird. Er handelt, wenn alle seine Filter zutreffen; ein Ablauf ohne Filter handelt bei jedem Dokument."
        }
        "No workflows yet." => "Noch keine Abläufe.",
        "disabled" => "deaktiviert",
        "enabled" => "aktiviert",
        "Order" => "Reihenfolge",
        "Filename" => "Dateiname",
        "Content" => "Inhalt",
        "Disable" => "Deaktivieren",
        "Enable" => "Aktivieren",
        "Delete this workflow?" => "Diesen Ablauf löschen?",
        "Delete workflow" => "Ablauf löschen",
        "New workflow" => "Neuer Ablauf",
        "Create a tag, correspondent or document type first; a workflow assigns or removes them." => {
            "Legen Sie zuerst ein Schlagwort, einen Korrespondenten oder einen Dokumenttyp an; ein Ablauf ordnet sie zu oder entfernt sie."
        }
        "Filename filter" => "Dateinamenfilter",
        "Content filter" => "Inhaltsfilter",
        "Action" => "Aktion",
        "Definition" => "Definition",
        "Create workflow" => "Ablauf anlegen",
        _ => return None,
    })
}

/// The labels the code passes to templates instead of literal text: kinds,
/// region kinds, matching algorithms, folder labels.
#[cfg(test)]
const DYNAMIC: &[&str] = &[
    "Correspondent",
    "Tag",
    "Assign",
    "Remove",
    "Document type",
    "Tags",
    "Correspondents",
    "Document types",
    "header",
    "footer",
    "main",
    "nav",
    "table",
    "figure",
    "text",
    "None",
    "Any",
    "All",
    "Literal",
    "Regex",
    "Fuzzy",
    "Auto",
    "Unknown",
    "Archive",
    "All documents",
    "integer",
    "monetary",
    "date",
    "boolean",
    "url",
    "Document added",
    "Details changed",
    "Assigned",
    "Removed",
    "Suggestion accepted",
    "Marked reviewed",
    "Marked unreviewed",
    "Customer changed",
    "Note added",
    "Note deleted",
    "Moved to the trash",
    "Restored from the trash",
    "Read again",
    "Original file",
    "Archived PDF",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_dynamic_label_has_a_german_entry() {
        for k in DYNAMIC {
            assert!(de(k).is_some(), "no German for {k:?}");
        }
    }

    /// Every `self.t("…")` in a template has a German entry, so the German interface
    /// never falls back to English unnoticed. CAN FIRE: add a `self.t("x")` with an
    /// unknown text to any template.
    #[test]
    fn every_template_text_has_a_german_entry() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/templates");
        let mut seen = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap();
            for part in text.split("self.t(\"").skip(1) {
                let key = &part[..part.find("\")").expect("closed t(\"…\")")];
                assert!(
                    de(key).is_some(),
                    "{}: no German for {key:?}",
                    path.display()
                );
                seen += 1;
            }
        }
        assert!(seen > 80, "the templates go through t(): {seen}");
    }

    #[tokio::test]
    async fn german_is_the_default_and_english_is_chosen() {
        assert_eq!(current(), Lang::De);
        assert_eq!(
            LANG.scope(Lang::De, async { t("Documents") }).await,
            "Dokumente"
        );
        assert_eq!(
            LANG.scope(Lang::En, async { t("Documents") }).await,
            "Documents"
        );
        let mut h = HeaderMap::new();
        assert_eq!(from_headers(&h), Lang::De);
        h.insert(header::COOKIE, HeaderValue::from_static("a=1; lang=en"));
        assert_eq!(from_headers(&h), Lang::En);
        h.insert(header::COOKIE, HeaderValue::from_static("lang=fr"));
        assert_eq!(from_headers(&h), Lang::De);
    }

    #[tokio::test]
    async fn the_switch_goes_back_only_to_this_site() {
        for (back, want) in [
            (Some("/documents?q=x"), "/documents?q=x"),
            (Some("//evil.example/"), "/dashboard"),
            (Some("https://evil.example/"), "/dashboard"),
            (Some("/\\evil"), "/dashboard"),
            (None, "/dashboard"),
        ] {
            let r = switch(
                HeaderMap::new(),
                Query(Switch {
                    set: Some("en".into()),
                    back: back.map(str::to_string),
                }),
            )
            .await;
            assert_eq!(r.headers()[header::LOCATION], want, "{back:?}");
            assert!(r.headers()[header::SET_COOKIE]
                .to_str()
                .unwrap()
                .starts_with("lang=en;"));
        }
    }
}
