//! OGAR's RBAC authority decides which customers' documents a caller reaches.
//!
//! The pattern is report-rs's `iam.rs` and spear's `mail::iam`: this archive
//! declares one [`RbacPlug`] over the OGAR document class, binds it against
//! `ogar-rbac` once ([`bind`]), and asks the shared kernel for every decision.
//! No role table and no decision rule is kept here.
//!
//! | who | supplies |
//! |---|---|
//! | the identity provider (Zitadel) | the caller's `(organization, role key)` pairs |
//! | `ogar-oidc` / `ogar-auth` | that those pairs are authentic |
//! | the customer policy ([`crate::customers`]) | which memberships a pair is worth |
//! | `ogar-rbac` / `lance-graph-rbac` | the decision, and the places it covers |
//!
//! A membership is a role at a place: a collection, or one customer in it.
//! Everything fails closed: no membership, a refused operation and a place
//! outside every granting membership all reach nothing.

use std::collections::BTreeSet;

use lance_graph_contract::property::PrefetchDepth;
use lance_graph_contract::rbac::{
    ActorId, ClassGrant, ClassId, Membership, OpMask, Operation, RoleId, ScopePath, ScopeSpec,
};
use lance_graph_contract::rbac_plug::{
    ActorSource, RbacAuthority, RbacBinding, RbacDrift, RbacPlug, SubjectRoles,
};
use lance_graph_rbac::access::AccessDecision;
use lance_graph_rbac::authorize::authorize_memberships;
use ogar_rbac::{GrantSource, OgarRbac};
use ogar_vocab::class_ids::DOCUMENT;
use sha2::{Digest, Sha256};
use tesseract_paperless::archive_meta::Collection;

use crate::customers::{Need, Scope};

/// Sees documents.
const READER: RoleId = "document_reader";
/// Sees, files and changes documents.
const WRITER: RoleId = "document_writer";

/// The archive's RBAC declaration.
pub const RBAC_PLUG: RbacPlug = RbacPlug {
    consumer: "tesseract-paperless",
    classids: &[DOCUMENT],
    roles: &[READER, WRITER],
};

/// The document class, without a render prefix.
const DOCUMENT_CLASS: ClassId = (DOCUMENT as u32) << 16;

const READER_GRANTS: &[ClassGrant] = &[ClassGrant::new(DOCUMENT, OpMask::READ)];
const WRITER_GRANTS: &[ClassGrant] =
    &[ClassGrant::new(DOCUMENT, OpMask::READ.union(OpMask::WRITE))];

/// What each role may do. Who holds a role is the policy's business
/// ([`Held`]), so [`roles_of`](GrantSource::roles_of) is empty.
#[derive(Debug, Clone, Copy, Default)]
struct DocumentGrants;

impl GrantSource for DocumentGrants {
    fn roles_of(&self, _actor: ActorId<'_>) -> &[RoleId] {
        &[]
    }

    fn grants_of(&self, role: RoleId) -> &[ClassGrant] {
        match role {
            READER => READER_GRANTS,
            WRITER => WRITER_GRANTS,
            _ => &[],
        }
    }
}

/// Bind [`RBAC_PLUG`] against OGAR's authority.
///
/// # Errors
/// The drift OGAR reports when the plug names a class or role it does not know.
pub fn bind() -> Result<RbacBinding, RbacDrift> {
    OgarRbac::new(DocumentGrants).bind(&RBAC_PLUG)
}

/// The place of a collection: every customer in it, and the documents without
/// a customer.
fn collection_path(collection: Collection) -> Option<ScopePath> {
    ScopePath::new(&[collection_segment(collection)])
}

/// The place of one customer in a collection. The code is 192 bits of its
/// SHA-256, so two codes never share a place.
fn customer_path(collection: Collection, code: &str) -> Option<ScopePath> {
    let digest = Sha256::digest(code.as_bytes());
    let part = |i: usize| {
        digest[i * 8..(i + 1) * 8]
            .iter()
            .fold(0u64, |acc, b| (acc << 8) | u64::from(*b))
    };
    ScopePath::new(&[collection_segment(collection), part(0), part(1), part(2)])
}

fn collection_segment(collection: Collection) -> u64 {
    match collection {
        Collection::Archive => 1,
        Collection::Contract => 2,
        Collection::Docs => 3,
        Collection::Wiki => 4,
    }
}

/// The one subject an actor source built for a request answers for.
const CALLER: &str = "caller";

/// The memberships one caller holds, as the policy reads their token.
#[derive(Debug)]
pub struct Held {
    who: SubjectRoles,
    memberships: Vec<Membership>,
    /// The customer codes the memberships name: what a scoped decision is
    /// checked against.
    codes: BTreeSet<String>,
}

impl Held {
    /// A caller holding nothing.
    #[must_use]
    pub fn none() -> Self {
        Self {
            who: SubjectRoles::new(CALLER, vec![READER, WRITER]),
            memberships: Vec::new(),
            codes: BTreeSet::new(),
        }
    }

    /// Add a role over a whole collection.
    pub fn whole(&mut self, collection: Collection, write: bool) {
        self.at(collection_path(collection), write);
    }

    /// Add a role over one customer of a collection.
    pub fn customer(&mut self, collection: Collection, code: &str, write: bool) {
        self.at(customer_path(collection, code), write);
        self.codes.insert(code.to_string());
    }

    fn at(&mut self, path: Option<ScopePath>, write: bool) {
        // `ScopePath::ROOT` contains every place, so a path that cannot be
        // built is the empty scope, never the root.
        let scope = path.map_or(ScopeSpec::DENY, |path| ScopeSpec {
            path,
            ..ScopeSpec::default()
        });
        self.memberships.push(Membership {
            role: if write { WRITER } else { READER },
            scope: Some(scope),
        });
    }
}

impl ActorSource for &Held {
    fn roles_of(&self, actor: ActorId<'_>) -> &[RoleId] {
        if self.memberships.is_empty() {
            return &[];
        }
        self.who.of(actor)
    }

    fn memberships_of(&self, actor: ActorId<'_>, _class: ClassId) -> Vec<Membership> {
        if self.roles_of(actor).is_empty() {
            return Vec::new();
        }
        self.memberships.clone()
    }
}

/// What `held` reaches in `collection` for `need`, decided by `binding`.
#[must_use]
pub fn decide(binding: &RbacBinding, held: &Held, collection: Collection, need: Need) -> Scope {
    let op = match need {
        Need::Read => Operation::Read {
            depth: PrefetchDepth::Full,
        },
        Need::Write => Operation::Write {
            predicate: "document",
        },
    };
    let decision = authorize_memberships(&binding.with_actors(held), CALLER, DOCUMENT_CLASS, op);
    let nothing = Scope::Customers(BTreeSet::new());
    if !matches!(decision.decision, AccessDecision::Allow) {
        return nothing;
    }
    // Every membership here carries a place, so an unscoped decision is not
    // ours and reaches nothing.
    let Some(scope) = decision.scope else {
        return nothing;
    };
    if collection_path(collection).is_some_and(|p| scope.admits(&p)) {
        return Scope::All;
    }
    Scope::Customers(
        held.codes
            .iter()
            .filter(|c| customer_path(collection, c).is_some_and(|p| scope.admits(&p)))
            .cloned()
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(c: &[&str]) -> Scope {
        Scope::Customers(c.iter().map(|s| (*s).to_string()).collect())
    }

    /// The plug names only what OGAR has minted, and OGAR refuses one that
    /// does not.
    #[test]
    fn the_plug_binds_and_an_unknown_role_is_refused() {
        let b = bind().expect("bind");
        assert_eq!(b.consumer(), "tesseract-paperless");
        let wrong = RbacPlug {
            roles: &["janitor"],
            ..RBAC_PLUG
        };
        assert!(OgarRbac::new(DocumentGrants).bind(&wrong).is_err());
    }

    /// Disable: give [`READER`] the writer's grants.
    #[test]
    fn a_reader_reads_and_does_not_write() {
        let b = bind().expect("bind");
        let mut held = Held::none();
        held.customer(Collection::Contract, "K01", false);
        held.customer(Collection::Contract, "K02", true);
        assert_eq!(
            decide(&b, &held, Collection::Contract, Need::Read),
            codes(&["K01", "K02"])
        );
        assert_eq!(
            decide(&b, &held, Collection::Contract, Need::Write),
            codes(&["K02"])
        );
    }

    /// Disable: drop the collection segment from [`customer_path`], or build
    /// [`collection_path`] as the root.
    #[test]
    fn a_role_counts_only_where_it_is_held() {
        let b = bind().expect("bind");
        let mut held = Held::none();
        held.customer(Collection::Contract, "K01", true);
        held.whole(Collection::Docs, false);
        assert_eq!(
            decide(&b, &held, Collection::Archive, Need::Read),
            codes(&[])
        );
        assert_eq!(decide(&b, &held, Collection::Docs, Need::Read), Scope::All);
        assert_eq!(decide(&b, &held, Collection::Docs, Need::Write), codes(&[]));
        assert_eq!(
            decide(&b, &held, Collection::Contract, Need::Read),
            codes(&["K01"])
        );
    }

    /// Disable: use the root for a path that cannot be built.
    #[test]
    fn no_membership_and_an_unbuildable_place_reach_nothing() {
        let b = bind().expect("bind");
        for need in [Need::Read, Need::Write] {
            assert_eq!(
                decide(&b, &Held::none(), Collection::Archive, need),
                codes(&[])
            );
            let mut held = Held::none();
            held.at(None, true);
            held.codes.insert("K01".into());
            assert_eq!(decide(&b, &held, Collection::Archive, need), codes(&[]));
        }
    }

    /// Disable: count memberships whose role does not permit the operation.
    #[test]
    fn reading_a_whole_collection_does_not_widen_a_write_to_one_customer() {
        let b = bind().expect("bind");
        let mut held = Held::none();
        held.whole(Collection::Contract, false);
        held.customer(Collection::Contract, "K01", true);
        assert_eq!(
            decide(&b, &held, Collection::Contract, Need::Read),
            Scope::All
        );
        assert_eq!(
            decide(&b, &held, Collection::Contract, Need::Write),
            codes(&["K01"])
        );
    }
}
