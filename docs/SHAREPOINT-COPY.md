# A copy of the archive's originals in SharePoint or OneDrive

The archive can copy every original into one SharePoint library (or one OneDrive), under names
people recognise: `<folder>/archive/2026-12/Rechnung März 3f2a9c1d04be.pdf`. The twelve
characters are the start of the file's hash, so two documents of one name never meet.

It is a copy to work with, not the backup. The backup is the S3 copy, which also holds the texts,
assignments and everything else a restore needs.

## What it does and does not do

- A person turns it on, on the dashboard ("Kopie in SharePoint"). Until then nothing is copied.
- Existing documents are copied at once, later ones within 15 minutes.
- Turning it off stops a pass that is running. An upload that has already begun still finishes.
- It only ever adds. A document deleted in the archive, or changed in SharePoint, does not change
  the other side. Whoever must delete a document for good has to delete both.
- **Everyone with access to the library can open every copied document.** The archive's own sign-in
  and customer separation do not apply there. Use a library with its own permissions.
- A file renamed or moved in SharePoint is no longer found there by the archive. That matters only
  for documents whose local original was freed ("Speicherplatz freigeben"); keep the S3 copy on.
- Files over 250 MB are not copied.

## Set up in Microsoft Entra (an administrator, once)

1. New app registration, for example "paperless copy". No redirect address.
2. API permissions, Microsoft Graph, **application** permission `Sites.Selected`, with admin
   consent. It gives access to nothing until step 3. (`Sites.ReadWrite.All` would also work, but
   reaches every site of the tenant.)
3. Give the app write access to the one site. Whoever does this must be a SharePoint administrator
   **and** a member of that site, or the request is refused
   ([Microsoft's reference](https://learn.microsoft.com/en-us/graph/api/site-post-permissions?view=graph-rest-1.0)):

   ```powershell
   Connect-MgGraph -Scopes "Sites.FullControl.All"
   $site = Get-MgSite -SiteId "contoso.sharepoint.com:/sites/Archiv"
   New-MgSitePermission -SiteId $site.Id -BodyParameter @{
     roles = @("write")
     grantedToIdentities = @(@{ application = @{ id = "<client id>"; displayName = "paperless copy" } })
   }
   Get-MgSiteDrive -SiteId $site.Id | Select-Object Name, Id   # the library's drive id
   ```

4. Create a client secret and note when it expires. After that date the copy stops and the
   dashboard says so; the archive itself keeps running.

Microsoft's pages do not say whether `Sites.Selected` covers a person's OneDrive. For a OneDrive,
test it first or use `Files.ReadWrite.All`, which reaches every OneDrive of the tenant.

## Variables

| variable | value |
|---|---|
| `PAPERLESS_GRAPH_TENANT_ID` | directory (tenant) id |
| `PAPERLESS_GRAPH_CLIENT_ID` | the app's client id |
| `PAPERLESS_GRAPH_CLIENT_SECRET` | the secret; enter it in Railway, never in a chat, issue or file |
| `PAPERLESS_GRAPH_DRIVE_ID` | the library's drive id (`b!…`) |
| `PAPERLESS_GRAPH_TIER` | `sharepoint` (default) or `onedrive` |
| `PAPERLESS_GRAPH_FOLDER` | default `paperless/originals`; letters, digits, `-_.` and `/` |

All of the first four or none: a partial set stops the start with a message.

## With a customer policy

The policy decides which collections may go to a drive, the archive collection included:
`"cold_stores": {"archive": ["sharepoint"]}`. Only someone who sees every customer can turn the
copy on.

## Spear

Spear holds the plan for a shared Graph client (`sharepoint-features-v1.md`) and the types of an
upload, but no network code yet. This client is the one that plan starts from; names with umlauts
and spaces are its step D-SPF-2.

## Later: the client secret from OpenBao

Decided 2026-12-11 (EXO-603): the archive's Graph credentials come from OpenBao, and from a Railway
variable only in kiosk mode. State on 2026-12-30:

- OpenBao runs in the report-rs Railway project, private network only, initialised and unsealed,
  with the KV store and the Zitadel login mounted.
- `powershell-rs/crates/ps-openbao` is the working pattern: the service's Zitadel key, then a
  ten-minute OpenBao token, then the read through OGAR's `ogar-secrets-vault`. It is written for
  ps-studio alone (path and variable names), and ps-studio is not configured to use it yet.

What the archive needs:

1. The login part of `ps-openbao` in OGAR, next to `ogar-secrets-vault`, with the consumer as a
   parameter. Not a second copy here.
2. In OpenBao a role and a policy for the archive alone, reading only
   `kv/data/production/tenants/<tenant>/paperless/graph/app`. Self-initialisation ran once, so an
   administrator adds them.
3. A Zitadel service user for the archive. Its key is then the one secret left in Railway.
4. `GraphStore` asks for the secret when it needs a new Microsoft token instead of holding it from
   the start, so a new secret in OpenBao needs no restart. Without OpenBao it uses the variable, as
   ps-studio does.
5. A decision: every release of a tenant credential needs a second person's approval, at most 90
   days old (EXO-571). The copy runs every 15 minutes with nobody present. Either switching it on
   counts as that approval and is renewed every 90 days, or the archive is named as an exception.
