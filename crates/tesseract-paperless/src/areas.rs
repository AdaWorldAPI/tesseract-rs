//! Area orientation: the producer that writes `CausalEdge64` bits 43..45 from
//! a document's layout.
//!
//! The page structure (header, body and footer bands, and positions on the
//! page tile) is agnostic and lives in `ogar_doc_ir::area`. The meaning comes
//! from an [`AreaMap`]: a DTO that binds windows on the page to a named
//! meaning and the orientation code facts read there carry. A DIN 5008 letter
//! is one such map. Its address field reads as Recipient, its subject line as
//! Purpose, and its reference block ("Ihr Zeichen") as predicative possessor.
//! Every other map works the same way and needs no code here.
//!
//! The code's meaning is the `causal-edge` contract's (D-CGW-1, Haspelmath's
//! dative map); a map only chooses which code an area carries. A region no
//! reading selects is `Core`, the same code every relation no reader has
//! oriented already carries.
//!
//! Only the orientation is decided here. A producer that reads a fact from an
//! area (a harvested field, a sentence triple) builds that fact's edge with its
//! own truth and calls [`orient`]. W stays in its lane, which is MAIN (0) for
//! anything that is not a live thought-git thought.

use causal_edge::orientation::Orientation;
use causal_edge::CausalEdge64;
use ogar_doc_ir::area::{resolve, AreaAddr, AreaMap};
use ogar_doc_ir::DocIr;

/// One top-level region's place and the orientation its facts carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AreaOrientation {
    /// The agnostic address (page, band, ordinal in reading order).
    pub addr: AreaAddr,
    /// The meaning the map binds, or `None` for plain structure.
    pub meaning: Option<String>,
    /// The orientation facts read from this area carry.
    pub orientation: Orientation,
}

/// Resolve every top-level region of every page against `map`.
#[must_use]
pub fn area_orientations(ir: &DocIr, map: &AreaMap) -> Vec<AreaOrientation> {
    ir.pages
        .iter()
        .flat_map(|page| {
            resolve(map, page).into_iter().map(|a| AreaOrientation {
                addr: a.addr,
                meaning: a.reading.map(|r| r.meaning.clone()),
                orientation: Orientation::from_code(a.orientation()),
            })
        })
        .collect()
}

/// Write an area's orientation into a fact's edge. Every other field of the
/// edge (truth, Pearl mask, W, Epi5) is left as the fact's producer set it.
#[must_use]
pub fn orient(mut edge: CausalEdge64, area: &AreaOrientation) -> CausalEdge64 {
    edge.set_orientation(area.orientation);
    edge
}

#[cfg(test)]
mod tests {
    use super::*;
    use ogar_doc_ir::area::{area_map_from_json, Band, DIN5008_LETTER_B_JSON};
    use ogar_doc_ir::{BBoxRail, DocPage, Geometry, Provenance, Rail, Region, RegionKind};

    fn region(order: u16, x0: u8, y0: u8, x1: u8, y1: u8, kind: RegionKind) -> Region {
        Region {
            kind,
            bbox: BBoxRail {
                tl: Rail { x: x0, y: y0 },
                br: Rail { x: x1, y: y1 },
            },
            reading_order: order,
            text: Some(String::new()),
            cells: Vec::new(),
            children: Vec::new(),
        }
    }

    /// A form-B letter as the scan retina reports it.
    fn letter() -> DocIr {
        DocIr {
            version: ogar_doc_ir::DOC_IR_VERSION.into(),
            source: Provenance::Ocr,
            geometry: Geometry::Rendered,
            content_sha256: [0; 32],
            mime: "image/png".into(),
            pages: vec![DocPage {
                number: 0,
                width: 2480,
                height: 3508,
                regions: vec![
                    region(0, 30, 8, 220, 30, RegionKind::Text),
                    region(1, 28, 45, 110, 72, RegionKind::Text),
                    region(2, 160, 46, 236, 70, RegionKind::Text),
                    region(3, 28, 84, 200, 92, RegionKind::Text),
                    region(4, 28, 105, 228, 200, RegionKind::Text),
                    region(5, 28, 240, 228, 252, RegionKind::Footer),
                ],
            }],
            fields: Vec::new(),
        }
    }

    #[test]
    fn a_letter_orients_by_area() {
        let map = area_map_from_json(DIN5008_LETTER_B_JSON).unwrap();
        let got: Vec<Orientation> = area_orientations(&letter(), &map)
            .iter()
            .map(|a| a.orientation)
            .collect();
        assert_eq!(
            got,
            [
                Orientation::Core,
                Orientation::Recipient,
                Orientation::PredicativePossessor,
                Orientation::Purpose,
                Orientation::Core,
                Orientation::Core,
            ]
        );
    }

    /// The map's codes are bytes; the contract's names are the meaning. This
    /// pins that each code the shipped map writes is the variant its meaning
    /// intends, so a renumbered `Orientation` cannot silently re-read the map.
    #[test]
    fn the_shipped_codes_name_the_intended_orientations() {
        let map = area_map_from_json(DIN5008_LETTER_B_JSON).unwrap();
        let named = |m: &str| {
            let r = map.readings.iter().find(|r| r.meaning == m).unwrap();
            Orientation::from_code(r.orientation)
        };
        assert_eq!(named("recipient_address"), Orientation::Recipient);
        assert_eq!(named("subject"), Orientation::Purpose);
        assert_eq!(named("reference_block"), Orientation::PredicativePossessor);
        assert_eq!(named("sender"), Orientation::Core);
    }

    #[test]
    fn orient_writes_only_the_orientation() {
        let map = area_map_from_json(DIN5008_LETTER_B_JSON).unwrap();
        let areas = area_orientations(&letter(), &map);
        let address = &areas[1];
        assert_eq!(address.addr.band, Band::Body);
        let mut fact = CausalEdge64::ZERO;
        fact.set_frequency_u8(200);
        fact.set_confidence_u8(150);
        let oriented = orient(fact, address);
        assert_eq!(oriented.orientation(), Orientation::Recipient);
        assert_eq!(oriented.frequency_u8(), 200);
        assert_eq!(oriented.confidence_u8(), 150);
        assert_eq!(oriented.w_slot(), 0);
        let mut back = oriented;
        back.set_orientation(Orientation::Core);
        assert_eq!(back, fact, "nothing but bits 43..45 moved");
    }
}
