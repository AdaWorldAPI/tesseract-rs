# Klickwege parity: paperless-ngx vs. tesseract-paperless-web

Status 2026-11-26. This document lists the click paths of the paperless-ngx web UI and what
`tesseract-paperless-web` offers for each one. It also records what the Charon → ruff_charon →
Codegraph pipeline (lance-graph PR #2000) could prove about our side.

## Sources

- **paperless-ngx:** `AdaWorldAPI/paperless-ngx` at `6ce43be`, read from source.
  - Navigation: `src-ui/src/app/app-routing.module.ts`. It has 22 routed views plus redirects.
  - Sidebar links: `components/app-frame/app-frame.component.html`.
  - Detail tabs: `DocumentDetailNavIDs`.
  - Actions: the `(click)` handlers of the document list, the bulk editor and the detail page.
- **tesseract-paperless-web:** this branch. `routes::router()` is the complete list of entry
  points, with 27 routes at the time of the Codegraph run below (29 since the details and ASN routes, 31 since the notes routes). It was read in full, so "missing" below means no route exists.
- **Codegraph:**
  - Charon `c69e231` (the commit the PR #2000 probe used) → `ruff_charon import` →
    `cg_query` (lance-graph `ba04c26`).
  - The commands and the measurements are in § Codegraph below.

## Legend

| Mark | Meaning |
|---|---|
| ✅ | Same click path, same result. |
| ◐ | Reachable, but narrower than paperless-ngx (named in the row). |
| ✗ | No route. |
| ＋ | Ours only. |

The **Codegraph** column gives what the compiler facts show for our handler:
- `H` means the handler is CONFIRMED in the store, as axum's `FnOnce::call_once` for it.
- `body?` means its callees are not observed: the body is not read (see § Codegraph).

## Navigation (sidebar and routes)

| paperless-ngx | Ours | Parity | Codegraph |
|---|---|---|---|
| `/dashboard` | `/dashboard` | ◐ counts and recent documents; no configurable widgets or saved-view widgets | H, body? |
| `/documents` (list, filter, sort) | `/documents?q=&correspondent=&document_type=&tags=&added_from=&added_to=&sort=&page=&preview=` | ◐ full-text search (Tantivy, ranked, snippets), filter bar (correspondent, type, tags combined with AND, added-date range), six sort orders, pages of 50 and a preview pane, and a block of the caller's saved views with a save form (see `/view/:id`); no column choice | H, body? |
| `/view/:id` (saved view) | `GET /views/:id` | ◐ opens a saved view: redirects to `/documents` with the stored search text and filters (known keys only, normalised on the way in and again on the way out). Only the owner (the signed-in subject, or the callers without sign-in) can open it; another owner's view, an absent one and a bad id are the same 404. No sharing between users, no column choice. | not in the Codegraph run (added after it) |
| `/documents/:id` | `/documents/:hash` | ◐ see "Document detail" | H, body? |
| `/documents/:id/:section` | — | ✗ one page, no tabs | — |
| `/asn/:id` | `/asn/:n` | ✅ redirects to the document holding that archive serial number; a number nobody holds, a non-number and a number held by a document the caller may not see are the same 404 | not in the Codegraph run (added after it) |
| `/attributes/tags` | `/definitions?kind=tag` | ◐ create, rename, matching rule, retire; no colour, no inbox tag | H, body? |
| `/attributes/correspondents` | `/definitions?kind=correspondent` | ◐ as tags | H, body? |
| `/attributes/documenttypes` | `/definitions?kind=document_type` | ◐ as tags | H, body? |
| `/attributes/storagepaths` | `/attributes` (storage paths block), `POST /attributes/storage-paths[/:id[/retire]]`, `POST /documents/:hash/storage-path` | ◐ create, edit and retire a named template; placeholders `correspondent`, `document_type`, `title`, `created_year`, `created_month`, `created_day`, `asn`, `original_name`, `tag_list` (an unknown placeholder, `..` or an absolute path is refused); one path per document, and the document page shows it filled in. Originals stay stored by content hash, so a path moves no bytes. No matching rule. Part of the metadata snapshot and its S3 copy. | not in the Codegraph run (added after it) |
| `/attributes/customfields` | `/attributes` (custom fields block), `POST /attributes/custom-fields[/:id[/retire]]`, `POST /documents/:hash/fields` | ◐ create, rename and retire a typed field (text, integer, monetary as integer cents with a currency, date, yes/no, URL; no floats); values are checked against the type, all before any is written; a retired field keeps its values and takes no new ones. No select, document link or user types, no field query in the list. Part of the metadata snapshot and its S3 copy. | not in the Codegraph run (added after it) |
| `/savedviews` | `GET /views`, `POST /views/:id` (rename, flags), `POST /views/:id/delete`; the "Saved views" block on `/documents` | ◐ a management page for the caller's own views: rename, show on the dashboard (a widget listing up to 10 of the view's documents, with the same filter as the list), show in the main menu, delete. Another owner's view is a 404 and is left unchanged. No sharing between users, no column choice. Saved views are part of the metadata snapshot and its S3 copy. | not in the Codegraph run (added after it) |
| `/mail` (mail accounts and rules) | — | ✗ | — |
| `/workflows` | `GET /workflows`, `POST /workflows`, `POST /workflows/:id/enabled`, `POST /workflows/:id/delete` | ◐ one trigger, "document added": after an upload is archived and the matching rules have run, every enabled workflow whose filters hold acts, in order then id. Filters: a case-insensitive filename glob (`*`, `?`; `[...]` sets are literal, where paperless-ngx's `fnmatch` reads them as sets) and a content rule with the matching algorithms none, any, all, literal, regex and fuzzy; a workflow without filters acts on every document. Actions: assign or remove a tag, correspondent or document type (up to 3 in the form, 32 stored); assignments carry `source = rule`. No consumption-started, document-updated or scheduled triggers, no path or has-tags filters, no owner, permission, custom-field, email or webhook actions, no editing (delete and create again). Workflows are part of the metadata snapshot and its S3 copy. | not in the Codegraph run (added after it) |
| `/share-links` | `GET /share-links`, `POST /documents/:hash/share`, `POST /documents/:hash/share/:slug/delete`, public `GET /share/:slug` | ◐ a link serves one file of one document (the original, or the archived PDF inline or with `?download=1`) to anyone with the URL, without sign-in; it expires after 1, 7, 30 or 365 days, or never. Only a caller who sees the document can make or delete its links; the customer policy does not limit who downloads through a link (as in paperless-ngx). An unknown, expired or malformed slug and a link to a document in the trash are the same 404. The slug is 32 random letters and digits. `/share-links` lists the caller's own links on documents it can still see. Links are part of the metadata snapshot and its S3 copy. | not in the Codegraph run (added after it) |
| `/usersgroups` | — | ◐ sign-in through OIDC (ZITADEL); users and groups are managed at the identity provider. Customer scope comes from `PAPERLESS_CUSTOMER_POLICY`. | — |
| `/settings` | — | ◐ branding through Railway variables only; no per-user UI settings | — |
| `/config` | — | ✗ | — |
| `/tasks` | `GET /tasks`, `GET /tasks/:id`, `POST /tasks/:id/dismiss`, `POST /tasks/dismiss` | ◐ an upload becomes a task: the form is checked and the bytes read, then recognition runs in the background and the browser lands on the task's page, which refreshes while it runs and forwards to the document when it ends. `/tasks` lists the caller's tasks (scoped like the archive), newest first, with dismiss and dismiss-all-finished. The list lives in memory: a restart forgets it (a finished upload's document is in the archive; an interrupted one can be uploaded again without recognizing twice). At most 500 tasks, oldest finished dropped first. No Celery-style worker pool, no retry button, no task for consume-folder or mail imports (neither exists). | not in the Codegraph run (added after it) |
| `/trash` | `GET /trash`, `POST /trash/:hash/restore`, `POST /trash/:hash/delete`, `POST /trash/empty` | ◐ the page lists the caller's trashed documents, newest trashed first, with restore, delete permanently and empty trash (the permanent delete also removes the S3 copy). A trashed document is out of every list, search, count and the desktop, and answers 404 on its own pages. Uploading its bytes is refused with a pointer to the trash. Scoped like the archive: another customer's trashed document is a 404. A document is deleted for good automatically once it has been in the trash for `PAPERLESS_EMPTY_TRASH_DELAY` days (paperless-ngx `EMPTY_TRASH_DELAY`, default 30; `0` keeps the trash until it is emptied by hand), checked at start and then hourly; the page states the delay and the date each document goes. No bulk select, no trash permissions beyond the customer scope. The trash is part of the metadata snapshot and its S3 copy. | not in the Codegraph run (added after it) |
| `/logs` | — | ✗ (stdout, Railway logs) | — |
| Upload (drag and drop in the frame) | `/` + `POST /upload` | ◐ file or image URL, optional customer; one file per request; the S-2 dedup gate. A PDF is accepted up to 50 pages: each page is recognized from its largest embedded image; a page without an image takes its text layer (without word positions); there is no page rasterizer, so a page drawn only with vector graphics and no text layer stays empty; an image in an unsupported encoding (CCITT, JBIG2, an unsupported colour space) falls back to the page's text layer. A PDF with more than 50 pages is refused | H, body? |
| — | `/inbox` | ＋ unreviewed documents, paged (paperless uses an inbox tag) | H, body? |
| — | `/desktop`, `/desktop/folders/:source/:key` | ＋ folders as windows | H, body? |
| — | `/api/v1/customers/:code/documents` | ＋ for report-rs | H, body? |

## Document detail

| paperless-ngx tab / action | Ours | Parity |
|---|---|---|
| Details (title, ASN, created date, correspondent, type, storage path, tags) | `POST …/details` (title, created day, ASN); assign / unassign per kind | ◐ title, created day (`YYYY-MM-DD`, a real calendar day), archive serial number (a positive integer, unique across the archive; a taken number is refused with a 409), correspondent, type and tags, storage path and custom fields (see `/attributes/storagepaths` and `/attributes/customfields`); the title replaces the filename in the list and its title sorts. Details are part of the metadata snapshot and its S3 copy. |
| AUTO suggestions | `POST …/accept` | ✅ matching algorithms transcribed (S-8), accept one suggestion |
| Content | text and regions on the page | ✅ read only |
| Metadata | MIME, source, pages, confidence, hash | ◐ no original/archive checksums or PDF metadata |
| Preview (PDF viewer, zoom) | `GET …/preview`, `GET …/archive.pdf` | ◐ the original beside the details (dual page: folders left, preview right) and a searchable archive PDF built on request from the original and its recognized text, branded in its document information; no zoom control of our own (the browser's PDF viewer zooms). For a PDF original the preview is the first page's image; a PDF whose first page has no image shows a note instead of a preview. The archive PDF of a PDF is rebuilt with a recognized text layer when every page has an image; otherwise it is the original, which keeps the text it has. Both need the kept original: for a document stored before originals were kept, the page shows a note instead and the routes return 404; uploading the same file again attaches it |
| Notes | `POST …/notes` (text), `POST …/notes/:id/delete` | ◐ add and delete short notes (1 to 2000 characters, trimmed), listed newest first with the author (the signed-in subject; none without sign-in) and the time; a note id of another document is refused with a 404; no edit. Notes are part of the metadata snapshot and its S3 copy. |
| Permissions | — | ◐ customer field (`POST …/customer`), no per-user permissions |
| History | history card on the document page | ◐ upload, details, assign / remove (one row per document for a bulk edit), suggestion accepted, reviewed / unreviewed, customer, note added / deleted, trash and restore, each with the signed-in subject (none without sign-in), the time and a short detail, newest first. Changes are recorded after they are written, best effort: a failed history write is logged, not turned into an error. No field-level before/after diff. History is part of the metadata snapshot and its S3 copy, and is removed with the document. |
| Duplicates | — | ◐ the S-2 gate stops an exact duplicate at upload (same SHA-256) and opens the existing document; no near-duplicate tab |
| Download | `GET …/original`, `GET …/archive.pdf?download=1` | ✅ original and archive version. Both need the kept original: for a document stored before originals were kept, both routes return 404 and the detail page hides the links; uploading the same file again attaches it |
| Delete | `POST …/delete` | ◐ moves the document to the trash (see `/trash`), after a confirmation; restore from the trash. Nothing is removed until it is deleted from the trash. |
| Mark reviewed (inbox) | `POST …/review` | ✅ ("next" goes to the next unreviewed document) |
| Previous / next document | "Previous document" / "Next document" links above the heading, "Back to the list" | ✅ opened from the document list, they follow that list: its search, filters, sort and "more like this", over the documents the caller may see (`?list=` carries the list's query). Opened elsewhere, or once the document has left the list, they fall back to archive order ("Newer document" / "Older document") |
| Share link | the "Share links" card: create (file, expiry), list, delete | ◐ see `/share-links` |
| More like this | "More like this" link on the document page → `/documents?more_like=<hash>` | ◐ lists the documents sharing the most distinctive words of this one, most similar first: the 25 terms with the highest term frequency times inverse document frequency, English and German stopwords removed (Tantivy's more-like-this query over the plain text field). The document itself is never listed; the list's filters and sort order still apply and the search text is ignored. A document the caller may not see, a trashed one and an unknown hash show the same "No such document." |
| Print, email | — | ✗ |
| Reprocess | `POST …/read-again` | ✅ "Read the text again": the kept original is recognized again, in German or English as chosen, as a task on `/tasks`. Text, facts, word suggestions and the search entry are replaced; name, dates, metadata, notes and customer stay, and no rule or workflow runs. Recorded in the history. Needs the kept original |
| Edit PDF, rotate, split, merge, remove password | — | ✗ |

## Document list actions

| paperless-ngx | Ours | Parity |
|---|---|---|
| Full-text search | `/documents?q=` | ✅ ranked, snippets |
| Filter by correspondent / type / tag (`clickTag` …) | `/documents?correspondent=&document_type=&tags=`, or the desktop folder of one definition | ✓ combined filters in the list; tag chips remove one tag |
| Bulk select and bulk edit (tags, correspondent, type, permissions, delete, download, merge, rotate, reprocess, email) | checkboxes on the list + `POST /documents/bulk` | ◐ assign or remove a tag, correspondent or document type, or move to the trash, for up to two list pages of selected documents; every selected document must be visible to the caller, checked under its lock; one history row per document. No permissions, download, merge, rotate, reprocess or email. |
| Save view / save view as | `POST /views` (name, query) from the form above the list | ◐ saves the current search text and filters (correspondent, type, tags, added-date range, sort order) under a name of 1 to 128 characters; a blank name, a bad date or an over-long query is a 400 and writes nothing. No "save as" over an existing view, no sharing between users, no column choice, no page size. |

## Codegraph: what the compiler facts can show about these click paths

### The run

From `crates/tesseract-paperless-web`, Charon on nightly-2026-09-17:

```sh
charon cargo --no-dedup-serialized-ast --opaque '_' --include 'crate' --include 'crate::_' \
  --hide-marker-traits --start-from 'crate::routes::router' --start-from 'crate::desktop' \
  --start-from 'crate::glass' --dest-file $T/tesseract_paperless_web.llbc
```

Then, from `crates/`:

```sh
ruff_charon import $STORE $T/tesseract_paperless_web.llbc tesseract_paperless_web
cg_query $STORE . sweep
cg_query $STORE . symbols ::call_once
cg_query $STORE . callees tesseract_paperless_web::routes::router
cg_query $STORE . refs tesseract_paperless_web::routes::router
cg_query $STORE . refs tesseract_paperless_web::desktop::folder
cg_query $STORE . callees tesseract_paperless_web::desktop::folder
cg_query $STORE . callers tesseract_paperless_web::desktop::valid_key
```

| Measurement | Value |
|---|---|
| Charon on the whole crate (default start `crate`) | **killed (SIGKILL, out of memory)** after reaching ~10 GB; the machine has 15 GB |
| Whole crate, every foreign crate `--opaque` | killed again: 13.5 GB peak after 28 s |
| Started from `routes::router`, `desktop`, `glass` | 14 s, 0.88 GB peak, 30 MB LLBC |
| `ruff_charon import` | harvested 1,615, represented 1,584, residual 31, dangling 0 |
| `cg_query sweep` | 384 positions, 236 answered, 532 empty, 3 ms (with lance-graph #2215: 497 answered, 271 empty) |
| Charon warnings | 255, all `Coroutine types are not supported yet` / `Coroutines are not supported` |

### What it shows

- **Every route's handler is in the store, and so is the router's edge to it.**
  - Each of the 27 handlers has a CONFIRMED caller row:
    `{impl FnOnce<…> for <handler>}::call_once`. That is axum's `Handler` impl.
  - `router()` has a `REFERENCES` row to each of the 27 handlers (27 of 27), with the
    call-site offset. `refs <handler>` shows it, for example `refs desktop::folder` →
    `REFERENCES tesseract_paperless_web::routes::router`. An earlier version of this document
    said "no route facts"; it had queried `refs router`, which asks the opposite direction.
  - `callees routes::router` lists the axum builder calls (`Router::route`, `get`, `post`,
    `layer`, `with_state`, `DefaultBodyLimit::max`, `RequestBodyLimitLayer::new`) over 60 call
    sites.
- **Synchronous helpers are fully covered.** For example:
  - `desktop::entry_of → routes::format_unix_ms` (CONFIRMED);
  - `desktop::valid_key → str::bytes, RangeInclusive::contains, …`.
- **The harvest names every body it did not read.** `ruff_charon` writes one
  `BODY_NOT_STRUCTURED` residual per function whose body Charon did not translate: 31 of 31
  here (the 27 handlers and 4 async helpers).

### What it cannot show yet: intake gaps, not a reason to replace Codegraph

1. **Handler bodies are not read.**
   - Every axum handler is an `async fn`. Its body is a coroutine, and Charon `c69e231` does
     not translate coroutines (the 255 warnings).
   - Before lance-graph #2215 the answer was an empty set with no UNKNOWN line:
     `callees desktop::folder` returned 0 sites, and `callers desktop::valid_key` returned no
     caller, although its callers are the handlers `desktop` and `folder`.
   - With #2215 (draft) the residual names become per-function UNKNOWN. Measured on the same
     store:
     - `callees desktop::folder` → `UNKNOWN body-not-read … functions=280`.
     - `callers desktop::valid_key` lists the 31 unread bodies as UNKNOWN, `desktop` and
       `folder` among them.
     - `sweep`: 532 → 271 empty answers.
   - This makes the gap honest. It does not close it: the calls inside a handler are still
     not facts.
2. **The URL is not a fact.** The `REFERENCES router → handler` edge exists, but the string
   passed to `.route("…")` at that call site is not stored. The URL ↔ handler column above
   comes from reading `router()`.
3. **Whole-crate extraction does not fit in memory** on this crate (lancedb, arrow, datafusion
   in the dependency tree), even with every foreign crate opaque. Only a narrow
   `--start-from` run completes.

### Verdict

- **Proven by Codegraph:** the handler inventory (27 of 27), the router → handler edges
  (27 of 27, with offsets), the synchronous helper call graph, and the list of unread bodies.
- **Not yet proven:** the URL of each edge, and what each handler calls.

Both gaps belong in Codegraph's intake, in lance-graph, and neither needs this crate to change
shape:

1. **Route literals:** store the string argument of the `.route(…)` call next to the
   `REFERENCES` edge that already has its offset. Route declarations are the source; no
   hand-written route table.
2. **Async bodies:** investigate a targeted intake of `async fn` bodies (in Charon or in
   ruff_charon) before asking for handlers to be rewritten.

The goal is one graph, `View → Action → Route → Handler → Effect → Next View`, with each edge
graded as source-observed, inferred, runtime-confirmed or unknown. For our app the view and
action side comes from the a2ui-rs screen contracts and the Askama templates. For paperless-ngx
it comes from its Angular routes, guards, template `(click)` actions and component
relationships. Playwright then confirms a few selected real task paths at runtime; it is
not a replacement for the graph.

None of this is implemented here. The UNKNOWN half is in lance-graph #2215.
