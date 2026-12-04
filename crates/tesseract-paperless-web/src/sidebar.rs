//! The caller's saved views marked for the main menu (paperless-ngx
//! `show_in_sidebar`).
//!
//! The menu is in `base.html`, which every page renders, so the views are read
//! once per page request by [`load`] and put in a task-local scope that the
//! templates read through `self.sidebar_views()`, the same way
//! [`crate::i18n`] carries the language. Only `GET` requests for pages read
//! them: a form post, a download or a static file renders no menu.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::Method;
use axum::middleware::Next;
use axum::response::Response;

use crate::auth::Caller;
use crate::state::AppState;

/// One saved view in the main menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidebarView {
    pub name: String,
    /// `/views/{id}`.
    pub href: String,
}

tokio::task_local! {
    static VIEWS: Vec<SidebarView>;
}

/// The current request's menu views; none outside a page request.
#[must_use]
pub fn current() -> Vec<SidebarView> {
    VIEWS.try_with(Clone::clone).unwrap_or_default()
}

/// Whether a request renders a page with the main menu.
fn renders_menu(method: &Method, path: &str) -> bool {
    if method != Method::GET {
        return false;
    }
    if path.starts_with("/static/") || path.starts_with("/api/") || path == "/healthz" {
        return false;
    }
    // A document's files are downloads, not pages.
    !(path.starts_with("/documents/")
        && (path.ends_with("/original")
            || path.ends_with("/preview")
            || path.ends_with("/archive.pdf")))
}

/// Middleware: read the caller's menu views for a page request. A failed read
/// leaves the menu without them; the page itself does not depend on it.
pub async fn load(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if !renders_menu(req.method(), req.uri().path()) {
        return next.run(req).await;
    }
    let owner = req.extensions().get::<Caller>().map(|c| c.subject.clone());
    let views = match state.store.meta().saved_views_for(owner.as_deref()).await {
        Ok(rows) => rows
            .into_iter()
            .filter(|v| v.in_sidebar)
            .map(|v| SidebarView {
                href: format!("/views/{}", v.view_id),
                name: v.name,
            })
            .collect(),
        Err(e) => {
            eprintln!("menu: saved views read failed: {e}");
            Vec::new()
        }
    };
    VIEWS.scope(views, next.run(req)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pages read the menu views; posts, downloads, static files and the API
    /// do not. Disable: return `true` from `renders_menu`.
    #[test]
    fn only_page_requests_read_the_menu() {
        for p in ["/", "/documents", "/documents/ab", "/views", "/dashboard"] {
            assert!(renders_menu(&Method::GET, p), "{p}");
        }
        for p in [
            "/static/desktop.js",
            "/api/v1/customers/K01/documents",
            "/healthz",
            "/documents/ab/original",
            "/documents/ab/preview",
            "/documents/ab/archive.pdf",
        ] {
            assert!(!renders_menu(&Method::GET, p), "{p}");
        }
        assert!(!renders_menu(&Method::POST, "/views"));
    }
}
